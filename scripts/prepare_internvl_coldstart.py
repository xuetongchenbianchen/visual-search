"""Convert Mini-o3 Coldstart into InternVL's multi-image SFT format."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq


PROJECT = Path(__file__).resolve().parents[1]
PAPER = PROJECT / ".cache/minio3/paper/raw"
DATA = Path("/data/Mini-o3")
QUESTION_OPTIONS = re.compile(r"(?:^|(?<=[?\n]))[ \t]*([A-D])[.)][ \t]+", re.MULTILINE)
CALL = re.compile(r"<grounding>(.*?)</grounding>", re.DOTALL)
ANSWER = re.compile(r"<answer>(.*?)</answer>\s*$", re.DOTALL)
OPTION_LABEL = re.compile(r"(?:option\s+)?([A-D])[.)]?", re.IGNORECASE)
OBSERVATION = re.compile(r"observation_(\d+)")
ROLES = {"system": "system", "human": "human", "gpt": "gpt"}
EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif", "BMP": "bmp"}
DCT_BASIS = np.cos(np.pi / 32 * np.arange(8)[:, None] * (np.arange(32) + 0.5))


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(content)
    Path(temporary.name).replace(path)


def image_fingerprint(image):
    gray = ImageOps.exif_transpose(image).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coefficients = (DCT_BASIS @ np.asarray(gray, dtype=float) @ DCT_BASIS.T).flatten()[1:]
    return int.from_bytes(np.packbits(coefficients > np.median(coefficients)).tobytes(), "big")


def read_protected(eval_root):
    paths = {}
    for split in ("dev", "holdout"):
        source = PROJECT / "dataset" / split / f"{split}.json"
        paths[split] = {Path(p) for row in json.loads(source.read_text()) for p in row["images"]}
    for name in ("VisualProbe_Easy", "VisualProbe_Medium", "VisualProbe_Hard", "vstar_bench"):
        directory = eval_root / name
        found = {p for p in directory.rglob("*") if p.is_file() and p.suffix.lower()[1:] in
                 {"jpg", "jpeg", "png", "webp"}}
        if not found:
            raise ValueError(f"No benchmark images found in {directory}")
        paths[name] = found

    exact = {}
    perceptual = []
    for split, images in paths.items():
        for path in sorted(images):
            payload = path.read_bytes()
            exact.setdefault(sha256(payload).hexdigest(), split)
            with Image.open(BytesIO(payload)) as image:
                perceptual.append((image_fingerprint(image), split))
    return exact, perceptual, {k: len(v) for k, v in paths.items()}


def canonical_answer(text):
    text = unicodedata.normalize("NFKC", text).strip()
    boxed = re.fullmatch(r"\\boxed\{(.*)\}", text, re.DOTALL)
    if boxed:
        text = boxed[1]
    return " ".join(text.casefold().rstrip(".").split())


def choice_label(question, answer):
    markers = list(QUESTION_OPTIONS.finditer(question))
    if [match[1] for match in markers] != list("ABCD"):
        return None, False
    options = [
        question[marker.end():markers[i + 1].start() if i < 3 else len(question)].strip()
        for i, marker in enumerate(markers)
    ]
    normalized = canonical_answer(answer)
    matches = {letter for letter, option in zip("ABCD", options) if canonical_answer(option) == normalized}
    symbol = OPTION_LABEL.fullmatch(normalized)
    if symbol:
        matches.add(symbol[1].upper())
    if len(matches) != 1:
        raise ValueError("ambiguous_or_unmapped_choice")
    return matches.pop(), True


def convert_conversation(row, max_crops):
    turns = ast.literal_eval(row["conversations"])
    images = row["images"]
    count = len(images) - 1
    if count > max_crops:
        raise ValueError("above_rollout_crop_budget")
    expected_roles = ["system"] + ["human", "gpt"] * (count + 1)
    if (
        [turn["from"] for turn in turns] != expected_roles
        or row["image_names"] != ["original_image.jpg", *[f"observation_{i}.jpg" for i in range(1, count + 1)]]
    ):
        raise ValueError("unexpected_trajectory_structure")
    for i, turn in enumerate(turns):
        if turn["value"].count("<image>") != int(turn["from"] == "human"):
            raise ValueError("unexpected_image_placeholders")
        if "<|im_start|>" in turn["value"] or "<|im_end|>" in turn["value"]:
            raise ValueError("reserved_chat_token")
        if turn["from"] == "human" and i > 1 and f"(Observation {i//2})" not in turn["value"]:
            raise ValueError("observation_number_mismatch")
    for step, turn in enumerate(turns[2:-1:2], start=1):
        calls = CALL.findall(turn["value"])
        if len(calls) != 1 or not turn["value"].rstrip().endswith("</grounding>"):
            raise ValueError("missing_or_multiple_grounding_calls")
        action = ast.literal_eval(calls[0])
        if not isinstance(action, dict) or set(action) != {"bbox_2d", "source"}:
            raise ValueError("invalid_grounding_fields")
        box = action["bbox_2d"]
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(type(v) in (int, float) and 0 <= v <= 1 for v in box)
            or box[0] >= box[2]
            or box[1] >= box[3]
        ):
            raise ValueError("bad_bbox")
        if action["source"] != "original_image":
            observation = OBSERVATION.fullmatch(action["source"])
            if observation is None or not 1 <= int(observation[1]) < step:
                raise ValueError("invalid_observation_reference")
        turn["value"] = CALL.sub(
            lambda _: "<grounding>" + json.dumps(action, ensure_ascii=False, separators=(",", ":")) + "</grounding>",
            turn["value"],
            count=1,
        )
    last = turns[-1]["value"]
    final = ANSWER.search(last)
    if final is None or CALL.search(last) or not final[1].strip():
        raise ValueError("invalid_terminal_answer")
    letter, multiple_choice = choice_label(turns[1]["value"], final[1])
    if multiple_choice:
        turns[1]["value"] = turns[1]["value"].rstrip() + "\nReturn the option letter A, B, C, or D inside <answer>."
        turns[-1]["value"] = last[:final.start()] + f"<answer>{letter}</answer>"
    return [{"from": ROLES[turn["from"]], "value": turn["value"]} for turn in turns], multiple_choice


def save_images(images, output):
    paths = []
    for image in images:
        payload = image["bytes"]
        digest = sha256(payload).hexdigest()
        with Image.open(BytesIO(payload)) as candidate:
            extension = EXTENSIONS[candidate.format]
        relative = Path("images") / digest[:2] / f"{digest}.{extension}"
        full = output / relative
        if not full.is_file() or full.stat().st_size != len(payload):
            atomic_write(full, payload)
        paths.append(relative.as_posix())
    return paths


def group_rows(rows):
    parents = {}

    def root(value):
        parents.setdefault(value, value)
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    for row in rows:
        first = root("image:" + row["image"][0])
        second = root("question:" + row["sample_index"])
        parents[max(first, second)] = min(first, second)
    grouped = defaultdict(list)
    for row in rows:
        grouped[root("image:" + row["image"][0])].append(row)
    return grouped


def write_splits(rows, output, seed, val_fraction):
    grouped = group_rows(rows)
    groups = sorted(grouped, key=lambda key: sha256(f"{seed}/{key}".encode()).digest())
    val_groups = max(1, round(val_fraction * len(groups)))
    if val_groups >= len(groups):
        raise ValueError("Need at least one original-image group in each SFT split")
    summary = {}
    for split, keys in (("val", groups[:val_groups]), ("train", groups[val_groups:])):
        items = [row for key in keys for row in grouped[key]]
        summary[split] = {
            "rows": len(items),
            "original_image_groups": len(keys),
            "by_crop_count": dict(sorted(Counter(len(row["image"]) - 1 for row in items).items())),
            "by_answer_mode": dict(Counter(row["answer_mode"] for row in items)),
            "by_source": dict(Counter(row["data_source"] for row in items)),
        }
        for suffix, selected in (("", items), ("_mcq", [r for r in items if r["answer_mode"] == "mcq"])):
            filename = f"{split}{suffix}.jsonl"
            atomic_write(output / filename, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected).encode())
            meta = {"minio3_coldstart": {
                "root": str(output), "annotation": str(output / filename),
                "data_augment": False, "repeat_time": 1, "length": len(selected),
            }}
            atomic_write(output / f"meta_{split}{suffix}.json", (json.dumps(meta, indent=2) + "\n").encode())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PAPER / "Mini-o3-Coldstart-Dataset/data")
    parser.add_argument("--output", type=Path, default=DATA / "dataset/internvl-coldstart")
    parser.add_argument("--evaluation-data", type=Path, default=DATA / "evaluation/raw")
    parser.add_argument("--max-crops", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    args = parser.parse_args()
    output = args.output.resolve()
    shards = sorted(args.input.glob("train-*.parquet"))
    if not shards or not 0 < args.val_fraction < 1 or args.max_crops < 0:
        parser.error("Pass Parquet input, a validation fraction between 0 and 1 and a nonnegative crop limit.")
    exact, perceptual, protected_counts = read_protected(args.evaluation_data)
    blocked = {}
    rows = []
    skipped = Counter()
    total = 0
    seen = set()
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=16):
            for raw in batch.to_pylist():
                total += 1
                try:
                    turns, multiple_choice = convert_conversation(raw, args.max_crops)
                except (ValueError, SyntaxError) as error:
                    skipped[str(error) if isinstance(error, ValueError) else "malformed_source_record"] += 1
                    continue
                ident = f"{raw['sample_index']}/{raw['rollout_index']}"
                if ident in seen:
                    raise ValueError(f"Duplicate cold-start trajectory {ident}")
                seen.add(ident)
                original = raw["images"][0]["bytes"]
                digest = sha256(original).hexdigest()
                if digest not in blocked:
                    hit = exact.get(digest)
                    if hit is None:
                        with Image.open(BytesIO(original)) as image:
                            signature = image_fingerprint(image)
                        hit = next((name for other, name in perceptual if (signature ^ other).bit_count() <= 4), None)
                    blocked[digest] = hit
                if blocked[digest]:
                    skipped[f"protected_original:{blocked[digest]}"] += 1
                    continue
                crop_overlap = next((exact[h] for crop in raw["images"][1:]
                                     if (h := sha256(crop["bytes"]).hexdigest()) in exact), None)
                if crop_overlap:
                    skipped[f"protected_crop_exact:{crop_overlap}"] += 1
                    continue
                rows.append({
                    "id": ident,
                    "sample_index": raw["sample_index"],
                    "rollout_index": raw["rollout_index"],
                    "data_source": raw["data_source"],
                    "answer_mode": "mcq" if multiple_choice else "open",
                    "image": save_images(raw["images"], output),
                    "conversations": turns,
                })
        print(f"{shard.name}: {total} rows read, {len(rows)} retained", flush=True)
    summary = {
        "source_shards": [str(path.resolve()) for path in shards],
        "source_rows": total,
        "max_crops": args.max_crops,
        "split_seed": args.seed,
        "val_fraction": args.val_fraction,
        "protected_images": protected_counts,
        "original_phash_hamming_limit": 4,
        "skipped": dict(skipped),
        "splits": write_splits(rows, output, args.seed, args.val_fraction),
    }
    atomic_write(output / "manifest.json", (json.dumps(summary, indent=2) + "\n").encode())
    print(json.dumps(summary["splits"], indent=2), flush=True)


if __name__ == "__main__":
    main()
