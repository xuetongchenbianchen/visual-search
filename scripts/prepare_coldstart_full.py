"""Export every official Mini-o3 Coldstart trajectory to LLaMA-Factory ShareGPT."""

import argparse
import ast
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from threading import Lock

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / ".cache/minio3/paper"
RAW = ROOT / "raw/Mini-o3-Coldstart-Dataset"
DEST = ROOT / "datasets/Mini-o3-Coldstart"
DATASET = "minio3_coldstart"
IMAGE_LOCKS = [Lock() for _ in range(256)]
INFO = {
    "file_name": "train.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "conversations", "images": "images"},
    "tags": {
        "role_tag": "from",
        "content_tag": "value",
        "user_tag": "human",
        "assistant_tag": "gpt",
        "system_tag": "system",
    },
}


def export_image(payload, output):
    digest = sha256(payload).hexdigest()
    with Image.open(BytesIO(payload)) as image:
        ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[image.format]
        size = image.size
        image.verify()
    name = f"images/{digest[:2]}/{digest}.{ext}"
    path = output / name
    with IMAGE_LOCKS[int(digest[:2], 16)]:
        if not path.exists():
            path.write_bytes(payload)
    return name, size


def convert(row, output, sizes):
    turns = ast.literal_eval(row["conversations"])
    count = len(row["images"])
    key = f"{row['sample_index']}/{row['rollout_index']}"
    if not count or [t["from"] for t in turns] != ["system"] + ["human", "gpt"] * count:
        raise ValueError(f"Unexpected roles in {key}")
    if any(t["value"].count("<image>") != int(t["from"] == "human") for t in turns):
        raise ValueError(f"Image alignment in {key}")
    images = []
    for item in row["images"]:
        name, size = export_image(item["bytes"], output)
        sizes[name] = size
        images.append(name)
    return {"id": key, "conversations": turns, "images": images}


def prepare(source, output):
    revision = json.loads((source / "revision.json").read_text())
    shards = sorted(source.glob("data/train-*.parquet"))
    expected = {
        item["rfilename"]: item
        for item in revision["siblings"]
        if item["rfilename"].endswith(".parquet")
    }
    if set(expected) != {str(p.relative_to(source)) for p in shards} or not shards:
        raise ValueError("Missing or unexpected Coldstart shards")
    output.mkdir(parents=True, exist_ok=False)
    for i in range(256):
        (output / f"images/{i:02x}").mkdir(parents=True)
    seen, sizes = set(), {}
    observations = 0
    # Deduplicate the bytes on disk only. Each original trajectory and image slot is retained.
    with ThreadPoolExecutor(8) as pool, (output / "train.jsonl").open("w") as dest:
        for shard in shards:
            print(shard.name, flush=True)
            with shard.open("rb") as f:
                if (
                    file_digest(f, "sha256").hexdigest()
                    != expected[str(shard.relative_to(source))]["lfs"]["sha256"]
                ):
                    raise ValueError(f"Bad checksum for {shard}")
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=32):
                records = list(
                    pool.map(lambda row: convert(row, output, sizes), batch.to_pylist())
                )
                for record in records:
                    if record["id"] in seen:
                        raise ValueError(f"Duplicate trajectory ID {record['id']}")
                    seen.add(record["id"])
                    observations += len(record["images"]) - 1
                    dest.write(json.dumps(record, ensure_ascii=False) + "\n")
    if len(seen) != revision["cardData"]["dataset_info"]["splits"][0]["num_examples"]:
        raise ValueError("Incomplete Coldstart split")
    manifest = {
        "source": revision["id"],
        "revision": revision["sha"],
        "trajectories": len(seen),
        "crops": observations,
        "unique_images": len(sizes),
    }
    for filename, data in [
        ("manifest.json", manifest),
        ("sizes.json", sizes),
        ("dataset_info.json", {DATASET: INFO}),
    ]:
        (output / filename).write_text(json.dumps(data, indent=2) + "\n")
    print(manifest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    prepare(args.source, args.output)
