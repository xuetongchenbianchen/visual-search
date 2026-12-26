#!/usr/bin/env python3
"""全局 BS 64 的 RL 后训练。默认预览五个 RL 组，评测需单独指定 --eval。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import secrets
import shlex
import subprocess
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/minio3"
TRAIN = ROOT / "dataset/train/train.json"
QWEN = CACHE / "paper/models/Qwen2.5-VL-7B-Instruct"
MINI = CACHE / "repro/models/Mini-o3-7B-SFT"
RL = ("A", "B", "C", "base-grpo", "qwen25vl-grpo")
FROZEN = ("base-zero-shot", "qwen25vl-zero-shot")
GROUPS = {"all": RL + FROZEN, "rl": RL, "baselines": FROZEN}
ALIASES = {"mini-sft": "base-zero-shot", "mini-grpo": "base-grpo",
           "qwen-zero-shot": "qwen25vl-zero-shot", "qwen-grpo": "qwen25vl-grpo"}
SUITES = ("core", "visualprobe", "mme-realworld", "vistahop", "refcocog")
# Each job gets its own allocation, matching the historical RL topology.
RESOURCES = {"train": (8, 1), "eval": (1, 2)}
BS = 64


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("group", nargs="?", default="rl", choices=(*GROUPS, *RL, *FROZEN, *ALIASES))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只打印计划，不访问集群（默认）")
    mode.add_argument("--prepare", action="store_true", help="查询配额并生成 ACP 请求，不提交")
    mode.add_argument("--submit", action="store_true", help="实际提交 ACP 作业")
    length = p.add_mutually_exclusive_group()
    length.add_argument("--steps", type=positive, help="目标更新总步数，复现旧实验用 60")
    length.add_argument("--epochs", type=positive, help="RL 后训练轮数，默认 1 轮")
    p.add_argument("--cover-all", action="store_true", help="RL 每轮用确定性重复样本补满最后一批")
    p.add_argument("--run-id", default="v1", help="新实验请换一个名称，续跑和评测沿用原名称")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-freq", type=positive, default=10, help="RL 保存间隔")
    p.add_argument("--resume", action="store_true", help="从同一配置的 RL 检查点恢复")
    p.add_argument("--eval", action="store_true", help="单独提交评测，冻结基线为 step 0")
    p.add_argument("--suites", nargs="+", choices=SUITES, help="默认运行全套九项单次评测")
    p.add_argument("--sft-model", type=Path, help="指定已有的 Mini-o3 初始权重目录，不进行 SFT")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", a.run_id) or not 0 <= a.seed < 2**32:
        p.error("run-id 需为 1–32 位字母、数字、下划线或短横线，首位为字母或数字。seed 需在 [0, 2^32)。")
    a.group = ALIASES.get(a.group, a.group)
    a.targets = GROUPS.get(a.group, (a.group,))
    if a.resume and (a.eval or not set(a.targets) <= set(RL)):
        p.error("--resume 仅用于 RL 训练，可指定 rl 或单个 RL 组")
    if not a.eval and set(a.targets) <= set(FROZEN) and (a.prepare or a.submit):
        p.error("冻结基线无需训练。单独评测请加 --eval")
    if a.suites and not a.eval:
        p.error("--suites 只适用于评测")
    return a


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"缺少文件或文件为空：{path}")


def check_model(path):
    require_file(path / "config.json")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        for name in set(json.loads(index.read_text())["weight_map"].values()):
            require_file(path / name)
    else:
        require_file(path / "model.safetensors")


def training_data(a):
    raw = TRAIN.read_bytes()
    rows = json.loads(raw)
    manifest = json.loads(TRAIN.with_name("training-manifest.json").read_text())
    if len(rows) != manifest["rows"] or hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("train.json 与 training-manifest.json 不一致，请核对训练集")
    if len({row["doc_id"] for row in rows}) != len(rows):
        raise ValueError("训练集 doc_id 重复")
    if not a.eval and (a.prepare or a.submit):
        for row in rows:
            if not row.get("images"):
                raise ValueError(f"样本缺少图片：{row['doc_id']}")
            for path in row["images"]:
                require_file(ROOT / path)
    return rows


def padded_file(rows, seed, directory, write):
    # Keep train.json intact and share exactly the same padded data across all arms.
    extra = random.Random(seed).sample(rows, (-len(rows)) % BS)
    data = json.dumps(rows + extra, ensure_ascii=False, indent=2).encode()
    path = directory / f"train-padded-{hashlib.sha256(data).hexdigest()[:12]}.json"
    if write:
        directory.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as out:
                out.write(data)
        if path.read_bytes() != data:
            raise ValueError(f"补齐的训练文件已变化：{path}")
    return path


def plan(a):
    exp = ROOT / "experiment/bs64" / a.run_id
    rows = training_data(a)
    full, tail = divmod(len(rows), BS)
    per_epoch = full + int(a.cover_all and tail > 0)
    steps = a.steps or per_epoch * (a.epochs or 1)
    if a.cover_all and steps % per_epoch:
        raise ValueError("--cover-all 需跑整轮，请用 --epochs 或指定每轮步数的整数倍")
    if not a.eval and any(t in RL for t in a.targets):
        action = f"重复补齐 {(-len(rows)) % BS} 题" if a.cover_all else f"丢弃尾批 {tail} 题"
        print(f"RL 后训练仅用训练集 {len(rows)} 题。全局每步 {BS} 题 × 8 条轨迹 = {BS * 8} 条轨迹，更新一次。")
        print(f"每轮 {per_epoch} 步，{action}。每个训练组目标 {steps} 步，"
              f"{steps * BS} 个题次，{steps * BS * 8} 条轨迹。")
    key = f"step{steps}-seed{a.seed}" + ("-padded" if a.cover_all else "")
    exp = exp / key
    results = ROOT / "results/bs64" / a.run_id / key
    train_file = TRAIN
    if a.cover_all and not a.eval and any(t in RL for t in a.targets):
        train_file = padded_file(rows, a.seed, exp, a.prepare or a.submit)
    jobs = []
    for target in a.targets:
        initial = QWEN if target.startswith("qwen25vl-") else (a.sft_model or MINI).resolve()
        ckpt = exp / target / f"seed{a.seed}-8x1/checkpoints"
        if not a.eval and target in FROZEN:
            print(f"[{target}] 冻结权重，0 步。未安排评测，评测请另加 --eval。")
            continue
        if not a.eval:
            check_model(initial)
            tracker = ckpt / "latest_checkpointed_iteration.txt"
            if a.resume:
                if not tracker.is_file() or not 0 < int(tracker.read_text()) < steps:
                    raise ValueError(f"没有可续训的中间检查点：{tracker}")
            elif tracker.exists() and (a.prepare or a.submit):
                raise ValueError(f"已有检查点：{tracker}，请改用 --resume 或新的 --run-id")
            args = [target, "--steps", steps, "--batch-size", BS, "--seed", a.seed,
                    "--save-freq", a.save_freq, "--checkpoint-root", exp, "--train-file", train_file,
                    "--train-only", "--model-path", initial]
            if a.resume:
                args.append("--resume-latest")
            jobs.append(("train", target, args))
            continue

        suites = a.suites or SUITES
        data = CACHE / "evaluation/data"
        if not (data / "raw").is_dir():
            raise ValueError(f"缺少评测数据：{data}")
        if target in FROZEN:
            check_model(initial)
            source, model = "-", initial
        else:
            source = ckpt / f"global_step_{steps}"
            model = exp / "hf" / target
            if a.prepare or a.submit:
                require_file(source / "actor/huggingface/config.json")
                for rank in range(8):
                    require_file(source / f"actor/model_world_size_8_rank_{rank}.pt")
        args = [source, model, target, "--results-root", results, "--data-dir", data,
                "--tensor-parallel-size", 2, "--suites", *suites]
        if "vistahop" in suites:
            require_file(CACHE / "vistahop-sglang-0.5.6.post2/bin/python")
            check_model(CACHE / "paper/models/Qwen3-VL-32B-Instruct")
            args.append("--launch-vista-judge")
        jobs.append(("eval", target, args))
    return jobs


def main(argv=None):
    a = options(argv)
    jobs = plan(a)
    mode = "submit" if a.submit else "dry-run"
    stamp = datetime.now(timezone.utc).strftime("%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    for kind, target, args in jobs:
        nodes, gpus = RESOURCES[kind]
        name = f"m3-bs64-{kind}-{target.lower()}-{stamp}"
        cmd = ["bash", "scripts/run_acp_crop_credit.sh", f"--{mode}-{kind}", *map(str, args)]
        print(f"\n[{target}] {kind}  {nodes} 节点 × {gpus} GPU\n  "
              f"MINIO3_ACP_TRAIN_NODES={nodes} MINIO3_ACP_TRAIN_GPUS={gpus} {shlex.join(cmd)}", flush=True)
        if not (a.submit or a.prepare):
            continue
        env = dict(os.environ, MINIO3_ACP_JOB_NAME=name, MINIO3_ACP_TRAIN_NODES=str(nodes),
                   MINIO3_ACP_TRAIN_GPUS=str(gpus))
        env.setdefault("MINIO3_SCO_CLUSTER", "share-cluster")
        env.setdefault("MINIO3_ACP_WAIT_FOR_QUOTA", "1")
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        if a.submit:
            run = ROOT / "logs/crop-credit/acp" / name
            print(f"{target} 任务 ID：{(run / 'job-id.txt').read_text().strip()}，日志目录 {run}", flush=True)
    if not (a.submit or a.prepare):
        print("\n仅预览。--prepare 查询配额并生成请求，--submit 实际提交。")
    elif a.prepare:
        print("\n请求已生成，未提交。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"BS64 启动失败：{exc}") from None
