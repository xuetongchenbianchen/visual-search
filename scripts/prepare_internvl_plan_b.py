"""Select up to two different Mini-o3 search trajectories per training question."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_SOURCE = Path("/data/Mini-o3/dataset/internvl-coldstart")
DEFAULT_OUTPUT = DEFAULT_SOURCE.with_name("internvl-coldstart-b")
CALL = re.compile(r"<grounding>(.*?)</grounding>", re.S)
ANSWER = re.compile(r"<answer>(.*?)</answer>\s*$", re.S)


def search_path(row):
    """Map nested crops into the original image while retaining each source index."""
    turns = row["conversations"]
    if len(turns) != 1 + 2 * len(row["image"]) or not ANSWER.search(turns[-1]["value"]):
        raise ValueError(f"Invalid trajectory {row['id']}")
    frames = [(0., 0., 1., 1.)]
    path = []
    for turn in turns[2:-1:2]:
        calls = CALL.findall(turn["value"])
        if len(calls) != 1:
            raise ValueError(f"Expected one action in {row['id']}")
        action = json.loads(calls[0])
        source = action["source"]
        if source == "original_image":
            parent = 0
        elif re.fullmatch(r"observation_[1-9]\d*", source):
            parent = int(source.split("_")[1])
        else:
            raise ValueError(f"Invalid source in {row['id']}")
        x, y, u, v = action["bbox_2d"]
        if parent >= len(frames) or not (0 <= x < u <= 1 and 0 <= y < v <= 1):
            raise ValueError(f"Invalid crop in {row['id']}")
        a, b, c, d = frames[parent]
        box = (a + x * (c - a), b + y * (d - b), a + u * (c - a), b + v * (d - b))
        frames.append(box)
        path.append((parent, box))
    return tuple(path)


def iou(left, right):
    x, y, u, v = left
    a, b, c, d = right
    overlap = max(0., min(u, c) - max(x, a)) * max(0., min(v, d) - max(y, b))
    return overlap / ((u - x) * (v - y) + (c - a) * (d - b) - overlap)


def distance(first, second):
    """Mean difference at shared steps. An extra suffix alone earns no bonus."""
    if not first or not second:
        return float(bool(first) != bool(second))
    diffs = [(int(p != q) + 1 - iou(a, b)) / 2 for (p, a), (q, b) in zip(first, second)]
    return sum(diffs) / len(diffs)


def choose(group, paths):
    def cost(row):
        return (len(paths[row["id"]]), sum(len(t["value"]) for t in row["conversations"][2::2]), row["id"])

    first = min(group, key=cost)
    if len(group) == 1:
        return [first]
    start = paths[first["id"]]

    def alternative(row):
        path = paths[row["id"]]
        return (path == start, -distance(start, path), cost(row))

    second = min((r for r in group if r is not first), key=alternative)
    return [first, second]


def fix_chart(row):
    # One legacy row has ":A." rather than a newline before its first option.
    if row["data_source"] != "deepeyes_chart" or row["answer_mode"] != "open":
        return row
    turns = [dict(t) for t in row["conversations"]]
    question = re.sub(r"(?<=:)A\. ", "\nA. ", turns[1]["value"])
    options = re.findall(r"^([A-D])\. (.+)$", question, re.M)
    final = ANSWER.search(turns[-1]["value"])
    matches = [k for k, text in options if final[1].strip() == f"{k}. {text.strip()}"]
    if [k for k, _ in options] != list("ABCD") or len(matches) != 1:
        raise ValueError(f"Check chart answer for {row['id']}")
    turns[1]["value"] = question.rstrip() + "\nReturn the option letter A, B, C, or D inside <answer>."
    turns[-1]["value"] = turns[-1]["value"][:final.start()] + f"<answer>{matches[0]}</answer>"
    return dict(row, answer_mode="mcq", conversations=turns)


def read_rows(source, split):
    return [json.loads(line) for line in (source / f"{split}.jsonl").read_text().splitlines()]


def write_split(out, source, name, rows):
    annotation = out / f"{name}.jsonl"
    with annotation.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = dict(root=str(source), annotation=str(annotation), data_augment=False, repeat_time=1, length=len(rows))
    (out / f"meta_{name}.json").write_text(json.dumps({"minio3_coldstart": meta}, indent=2) + "\n")
    counts = Counter(r["sample_index"] for r in rows)
    return dict(rows=len(rows), questions=len(counts), originals=len({r["image"][0] for r in rows}),
                trajectories_per_question=Counter(counts.values()), by_source=Counter(r["data_source"] for r in rows),
                crops=Counter(len(r["image"]) - 1 for r in rows),
                answer_mode=Counter(r["answer_mode"] for r in rows))


def build(source, out):
    train, val = read_rows(source, "train"), read_rows(source, "val")
    groups = defaultdict(list)
    paths = {}
    for row in train + val:
        if row["id"] in paths:
            raise ValueError(f"Duplicate trajectory {row['id']}")
        paths[row["id"]] = search_path(row)
    for row in train:
        groups[row["sample_index"]].append(row)
    if groups.keys() & {r["sample_index"] for r in val}:
        raise ValueError("Train/validation overlap on sample_index")
    if {r["image"][0] for r in train} & {r["image"][0] for r in val}:
        raise ValueError("Train/validation overlap on original image")

    selected, capped, log, conflicts, fixes = [], [], [], [], []
    for key, group in sorted(groups.items()):
        if len({(r["image"][0], r["conversations"][1]["value"]) for r in group}) != 1:
            raise ValueError(f"Inconsistent image or question for {key}")
        pair = choose(group, paths)
        capped.extend(pair)
        ranks = {r["id"]: i for i, r in enumerate(pair, 1)}
        first = paths[pair[0]["id"]]
        answers = {ANSWER.search(r["conversations"][-1]["value"])[1].strip() for r in group}
        conflict = len(answers) > 1 and all(a.isdecimal() for a in answers)
        if conflict:
            conflicts.append(key)
        for row in sorted(group, key=lambda r: (ranks.get(r["id"], 3), r["id"])):
            rid = row["id"]
            path = paths[rid]
            rank = ranks.get(rid, 0)
            if conflict:
                reason = "conflicting_numbers"
            elif not rank:
                reason = "outside_cap"
            elif rank == 2 and path == first:
                reason = "same_actions"
            else:
                reason = "primary" if rank == 1 else "alternative"
                normalized = fix_chart(row)
                if normalized is not row:
                    fixes.append(rid)
                selected.append(normalized)
            log.append([key, rid, len(group), len(path), rank, reason, round(distance(first, path), 6)])

    out.mkdir(parents=True, exist_ok=False)
    with (out / "selection.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_index", "id", "group_size", "crops", "cap_rank", "decision", "distance"])
        writer.writerows(log)
    report = dict(source=str(source), source_rows=len(train), decisions=Counter(r[5] for r in log),
                  numeric_conflicts=conflicts, normalized_chart_ids=fixes)
    for name, rows in (("train", selected), ("train_cap2", capped), ("val", val)):
        report[name] = write_split(out, source, name, rows)
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.source.resolve(), args.output.resolve()), indent=2))
