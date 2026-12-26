"""Prepare the full LLaMA-Factory split and check targets and a real Qwen3.5 forward on CPU."""

import argparse
import json
import os
import unicodedata
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import yaml
from llamafactory.data import (
    SFTDataCollatorWith4DAttentionMask,
    get_dataset,
    get_template_and_fix_tokenizer,
)
from llamafactory.hparams import get_train_args
from llamafactory.model import load_tokenizer
from llamafactory.model.model_utils.visual import get_forbidden_modules
from train_qwen35_coldstart import select_target_logits
from transformers import Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "sft_configs/qwen3.5-4b.yaml"


def check_targets(data, directory, tokenizer, cutoff):
    manifest = json.loads((directory / "manifest.json").read_text())
    if len(data) != manifest["trajectories"] or len(data) != 7267:
        raise ValueError(
            f"Expected the entire Coldstart split, found {len(data)} trajectories"
        )
    lengths, targets, images = [], 0, 0
    start, pad, end = tokenizer.convert_tokens_to_ids(
        ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    )
    probes = {}
    with (directory / "train.jsonl").open() as src:
        for i, (line, row) in enumerate(
            zip(src, data.with_format("numpy"), strict=True)
        ):
            raw = json.loads(line)
            ids, labels = row["input_ids"], row["labels"]
            mask = labels != -100
            expected_images = [str(directory / p) for p in raw["images"]]
            starts, ends = np.flatnonzero(ids == start), np.flatnonzero(ids == end)
            if (
                len(starts) != len(expected_images)
                or len(ends) != len(starts)
                or np.any(ends <= starts + 1)
                or np.any(ids[starts + 1] != pad)
                or np.count_nonzero(ids == pad) != np.sum(ends - starts - 1)
            ):
                raise ValueError(f"Missing or malformed visual tokens at {raw['id']}")
            # Compare the actual supervised text with *all* original replies, including historical searches.
            expected = "".join(
                t["value"] + "<|im_end|>\n"
                for t in raw["conversations"]
                if t["from"] == "gpt"
            )
            if (
                list(row["images"]) != expected_images
                or len(ids) > cutoff
                or not np.array_equal(ids[mask], labels[mask])
                or tokenizer.decode(
                    labels[mask].tolist(), clean_up_tokenization_spaces=False
                )
                != unicodedata.normalize("NFC", expected)  # Qwen tokenizer normalizes Unicode before encoding.
            ):
                raise ValueError(
                    f"Changed image order, truncation or wrong target mask at {raw['id']}"
                )
            n = len(expected_images)
            if n in (1, 2) and (n not in probes or len(ids) < lengths[probes[n]]):
                probes[n] = i
            lengths.append(len(ids))
            targets += int(mask.sum())
            images += n
    if images != len(data) + manifest["crops"]:
        raise ValueError("Observation count mismatch")
    print(
        f"trajectories={len(data)} images={images} crops={images - len(data)} tokens={sum(lengths)} "
        f"targets={targets} max_length={max(lengths)} cutoff={cutoff}",
        flush=True,
    )
    return probes


def check_model(path, data, probes, template, module, tuning_args, backward):
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(f"Checkpoint loading errors: {info}")
    forbidden = get_forbidden_modules(model.config, tuning_args)
    for name, p in model.named_parameters():
        p.requires_grad_(not any(key in name for key in forbidden))
    if any(p.requires_grad for p in model.model.visual.parameters()) or not all(
        p.requires_grad for p in model.model.language_model.parameters()
    ):
        raise ValueError(
            "Expected frozen vision and projection modules and full language fine-tuning"
        )
    print(
        f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)} "
        f"total={model.num_parameters()}",
        flush=True,
    )
    collator = SFTDataCollatorWith4DAttentionMask(
        template=template,
        model=model,
        pad_to_multiple_of=8,
        compute_dtype=torch.bfloat16,
        **module,
    )
    model.eval()
    for n in (1, 2):
        do_backward = backward and n == 2
        if do_backward:
            model.train()
            model.model.visual.eval()
            model.model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        batch = collator([data[probes[n]]])
        with torch.no_grad():
            reference = model(**batch, use_cache=False).loss
        batch = select_target_logits(batch)
        with torch.set_grad_enabled(do_backward):
            loss = model(**batch, use_cache=False).loss
            torch.testing.assert_close(loss, reference, rtol=1e-4, atol=1e-5)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            print(
                f"CPU images={n} tokens={batch['input_ids'].shape[-1]} loss={loss.item():.5f}",
                flush=True,
            )
            if do_backward:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.model.language_model.parameters(),
                    float("inf"),
                    error_if_nonfinite=True,
                )
                if norm.item() == 0 or any(
                    p.grad is not None for p in model.model.visual.parameters()
                ):
                    raise ValueError("Unexpected gradients")
                print(
                    f"CPU gradient norm={norm.item():.5f}, no optimizer step",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backward",
        action="store_true",
        help="also check language gradients without updating weights",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = yaml.safe_load(CONFIG.read_text())
    # Preprocessing, chat template, dataset and target masks are identical to GPU SFT.
    cfg.update(
        use_cpu=True,
        bf16=False,
        deepspeed=None,
        flash_attn="sdpa",
        preprocessing_num_workers=6,
    )
    model_args, data_args, train_args, tuning_args, _ = get_train_args(cfg)
    module = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(module["tokenizer"], data_args)
    data = get_dataset(
        template, model_args, data_args, train_args, stage="sft", **module
    )["train_dataset"]
    probes = check_targets(
        data, Path(data_args.dataset_dir), module["tokenizer"], data_args.cutoff_len
    )
    check_model(
        model_args.model_name_or_path,
        data,
        probes,
        template,
        module,
        tuning_args,
        args.backward,
    )


if __name__ == "__main__":
    main()
