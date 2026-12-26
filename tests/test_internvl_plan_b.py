import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import prepare_internvl_plan_b as plan


LEFT = ("original_image", [0, 0, 0.5, 1])
RIGHT = ("original_image", [0.5, 0, 1, 1])
NESTED = ("observation_1", [0, 0, 0.5, 0.5])


def row(key, index, *actions, answer="yes"):
    turns = [{"from": "system", "value": "search"}, {"from": "human", "value": "<image> question"}]
    images = [f"{key}.jpg"]
    for i, (source, box) in enumerate(actions):
        call = json.dumps({"bbox_2d": box, "source": source})
        turns.append({"from": "gpt", "value": f"<grounding>{call}</grounding>"})
        turns.append({"from": "human", "value": "<image>"})
        images.append(f"{key}-{index}-{i}.jpg")
    turns.append({"from": "gpt", "value": f"<answer>{answer}</answer>"})
    return dict(id=f"{key}/{index}", sample_index=key, conversations=turns,
                image=images, answer_mode="open", data_source="example")


class PlanBTest(unittest.TestCase):
    def test_nested_frame_and_invalid_reference(self):
        path = plan.search_path(row("a", 0, RIGHT, NESTED))
        self.assertEqual(path[-1], (1, (0.5, 0, 0.75, 0.5)))
        with self.assertRaises(ValueError):
            plan.search_path(row("a", 0, NESTED))

    def test_shortest_then_different_location(self):
        group = [row("a", 0, LEFT), row("a", 1, LEFT), row("a", 2, LEFT, NESTED), row("a", 3, RIGHT)]
        paths = {r["id"]: plan.search_path(r) for r in group}
        for order in (group, group[::-1]):
            self.assertEqual(plan.choose(order, paths), [group[0], group[3]])

    def test_export(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            train = [row("a", 0), row("a", 1), row("b", 0), row("b", 1, LEFT),
                     row("b", 2, RIGHT), row("c", 0, LEFT, answer="4"), row("c", 1, LEFT, answer="5")]
            (folder / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
            (folder / "val.jsonl").write_text(json.dumps(row("v", 0)))
            out = folder / "plan"
            report = plan.build(folder, out)
            self.assertEqual(report["train_cap2"]["rows"], 6)
            self.assertEqual(report["train"]["rows"], 3)
            self.assertEqual(report["numeric_conflicts"], ["c"])
            self.assertEqual(report["decisions"]["same_actions"], 1)
            meta = json.loads((out / "meta_train.json").read_text())["minio3_coldstart"]
            self.assertEqual(meta["root"], str(folder))
            self.assertEqual(meta["length"], len(plan.read_rows(out, "train")))
            (folder / "val.jsonl").write_text(json.dumps(row("a", 99)))
            with self.assertRaisesRegex(ValueError, "overlap"):
                plan.build(folder, folder / "overlap")

    def test_chart_normalization_requires_matching_text(self):
        item = row("chart", 0, answer="B. beta")
        item["data_source"] = "deepeyes_chart"
        item["conversations"][1]["value"] = "<image> Select:A. alpha\nB. beta\nC. gamma\nD. delta"
        fixed = plan.fix_chart(item)
        self.assertEqual(fixed["answer_mode"], "mcq")
        self.assertEqual(fixed["conversations"][-1]["value"], "<answer>B</answer>")
        item["conversations"][-1]["value"] = "<answer>B. alpha</answer>"
        with self.assertRaises(ValueError):
            plan.fix_chart(item)
