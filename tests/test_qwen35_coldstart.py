import json
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image

from scripts.prepare_coldstart_full import prepare
from scripts.train_qwen35_coldstart import select_target_logits


def example(rollout, crops):
    image = BytesIO()
    Image.new("RGB", (32, 32), "green").save(image, format="PNG")
    turns = [{"from": "system", "value": "Find the object."}]
    for i in range(crops + 1):
        turns.append({"from": "human", "value": f"Observation {i} <image>"})
        reply = "<grounding>{}</grounding>" if i < crops else "<answer>green</answer>"
        turns.append({"from": "gpt", "value": "<think>check</think>" + reply})
    return {
        "sample_index": "example",
        "rollout_index": str(rollout),
        "images": [{"bytes": image.getvalue()}] * (1 + crops),
        "conversations": repr(turns),
    }


class FullColdstartTest(unittest.TestCase):
    def test_selective_logits_preserve_causal_loss_and_gradients(self):
        # Include two assistant turns, an answer ending on the last token,
        # padding, and different mask positions across rows.
        labels = torch.tensor(
            [[-100, -100, 1, 2, -100, -100, 5], [-100, 4, -100, 6, -100, 3, -100]]
        )
        hidden = torch.randn(2, 7, 5, dtype=torch.float64, requires_grad=True)
        weight = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)

        def loss_and_grads(states, targets):
            logits = states @ weight
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 7), targets[:, 1:].reshape(-1)
            )
            return loss, torch.autograd.grad(loss, (hidden, weight))

        for rows in (1, 2):
            inputs, targets = hidden[:rows], labels[:rows]
            expected = loss_and_grads(inputs, targets)
            batch = select_target_logits({"labels": targets, "inputs_embeds": inputs})
            self.assertIs(batch["inputs_embeds"], inputs)
            self.assertLess(batch["logits_to_keep"].numel(), targets.shape[1])
            actual = loss_and_grads(inputs[:, batch["logits_to_keep"]], batch["labels"])
            torch.testing.assert_close(actual, expected)

    def test_keeps_every_rollout_and_observation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "data/train-0.parquet"
            shard.parent.mkdir()
            source = [example(i, crops) for i, crops in enumerate([0, 1, 15])]
            pq.write_table(pa.Table.from_pylist(source), shard)
            revision = {
                "id": "test",
                "sha": "test",
                "siblings": [
                    {
                        "rfilename": "data/train-0.parquet",
                        "lfs": {"sha256": sha256(shard.read_bytes()).hexdigest()},
                    }
                ],
                "cardData": {"dataset_info": {"splits": [{"num_examples": 3}]}},
            }
            (root / "revision.json").write_text(json.dumps(revision))
            dest = root / "prepared"
            prepare(root, dest)
            rows = [
                json.loads(line)
                for line in (dest / "train.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [r["id"] for r in rows], ["example/0", "example/1", "example/2"]
            )
            self.assertEqual([len(r["images"]) for r in rows], [1, 2, 16])
            for raw, row in zip(source, rows, strict=True):
                self.assertEqual(repr(row["conversations"]), raw["conversations"])
                for name in row["images"]:
                    self.assertEqual(
                        (dest / name).read_bytes(), raw["images"][0]["bytes"]
                    )
            self.assertFalse((dest / "val.jsonl").exists())

    def test_matches_minio3_training_recipe(self):
        configs = Path(__file__).resolve().parents[1] / "sft_configs"
        old = yaml.safe_load((configs / "qwen2.5-vl.yaml").read_text())
        new = yaml.safe_load((configs / "qwen3.5-4b.yaml").read_text())
        for key in (
            "image_max_pixels",
            "image_min_pixels",
            "finetuning_type",
            "freeze_vision_tower",
            "freeze_multi_modal_projector",
            "freeze_language_model",
            "cutoff_len",
            "flash_attn",
            "learning_rate",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "num_train_epochs",
            "lr_scheduler_type",
            "warmup_ratio",
            "bf16",
        ):
            self.assertEqual(new[key], old[key], key)
        self.assertEqual(new["save_strategy"], "steps")
        self.assertEqual(new["save_steps"], 10)
        self.assertEqual(new["save_total_limit"], 1)
        self.assertFalse(new["save_only_model"])
        self.assertFalse(new.get("load_best_model_at_end", False))
        self.assertEqual(new["template"], "qwen3_5")
        self.assertTrue(new["preserve_thinking"])
        self.assertFalse(new["mask_history"] or new["train_on_prompt"])
        self.assertEqual(new["val_size"], 0)
        self.assertNotIn("max_samples", new)
