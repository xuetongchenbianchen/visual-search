"""Offline launcher checks. No GPUs, project datasets, SCO calls or model downloads."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_bs64 as launch


class BS64Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = self.root / "dataset/train/train.json"
        self.train.parent.mkdir(parents=True)
        image = self.root / "example.jpg"
        image.write_bytes(b"fixture")
        data = [{"doc_id": str(i), "images": [str(image)], "problem": "<image> Q", "solution": "A"}
                for i in range(4000)]
        self.train.write_text(json.dumps(data))
        self.train.with_name("training-manifest.json").write_text(json.dumps(
            {"rows": len(data), "sha256": hashlib.sha256(self.train.read_bytes()).hexdigest()}))
        for name in ("mini", "qwen"):
            path = self.root / name
            path.mkdir()
            (path / "config.json").write_text("{}")
            (path / "model.safetensors").write_bytes(b"fixture")
        (self.root / "evaluation/data/raw").mkdir(parents=True)
        paths = patch.multiple(launch, ROOT=self.root, TRAIN=self.train, CACHE=self.root,
                               QWEN=self.root / "qwen", MINI=self.root / "mini")
        paths.start()
        self.addCleanup(paths.stop)

    def jobs(self, *args):
        with redirect_stdout(io.StringIO()):
            return launch.plan(launch.options(args))

    def test_only_train_and_no_eval_leakage(self):
        with patch.object(launch.subprocess, "run") as run, redirect_stdout(io.StringIO()):
            launch.main(["all"])
            run.assert_not_called()
        jobs = self.jobs("all", "--prepare")
        self.assertEqual([t for _, t, _ in jobs], list(launch.RL))
        for kind, target, args in jobs:
            self.assertEqual(kind, "train")
            cmd = ["bash", "scripts/run_crop_credit_training.sh", *map(str, args),
                   "--nodes", "8", "--gpus", "1", "--dry-run"]
            output = subprocess.check_output(cmd, text=True, env=dict(os.environ, MINIO3_TRAIN_PROJECT_ROOT=str(self.root)))
            cfg = shlex.split(output.splitlines()[-1])
            self.assertIn(f'data.train_files=["{self.train}"]', cfg)
            self.assertIn("data.val_files=null", cfg)
            self.assertNotIn("dev.json", output)
            self.assertNotIn("holdout", output)
            self.assertIn("trainer.total_training_steps=63", cfg)
            self.assertIn("data.train_batch_size=64", cfg)
            self.assertIn("actor_rollout_ref.rollout.n=8", cfg)
            self.assertIn("actor_rollout_ref.actor.ppo_mini_batch_size=64", cfg)
            base = "qwen" if target == "qwen25vl-grpo" else "mini"
            self.assertIn(f'actor_rollout_ref.model.path="{self.root / base}"', cfg)
            if target in ("A", "B", "C"):
                self.assertIn(f"algorithm.crop_credit.assignment={target}", cfg)
                self.assertIn(f"algorithm.crop_credit.local_loss_weight={int(target != 'A')}", cfg)
            else:
                self.assertIn("algorithm.adv_estimator=grpo", cfg)
                self.assertIn("actor_rollout_ref.rollout.crop_credit_probes=0", cfg)

    def test_coverage_and_historical_step_budget(self):
        args = self.jobs("B", "--steps", "60")[0][2]
        self.assertEqual(args[args.index("--steps")+1], 60)
        original = self.train.read_bytes()
        jobs = self.jobs("rl", "--cover-all", "--prepare")
        files = {args[args.index("--train-file")+1] for _, _, args in jobs}
        self.assertEqual(len(files), 1)
        padded = json.loads(files.pop().read_text())
        self.assertEqual(len(padded), 4032)
        self.assertEqual(padded[:4000], json.loads(original))
        self.assertEqual(len(set(x["doc_id"] for x in padded)), 4000)
        self.assertEqual(self.train.read_bytes(), original)
        self.assertTrue(all(args[args.index("--steps")+1] == 63 for _, _, args in jobs))
        with self.assertRaises(ValueError):
            self.jobs("rl", "--cover-all", "--steps", "60")

    def test_eval_only_on_request_and_exact_checkpoint(self):
        jobs = self.jobs("all", "--eval", "--suites", "core")
        self.assertEqual(len(jobs), 7)
        for kind, target, args in jobs:
            self.assertEqual(kind, "eval")
            self.assertEqual(args[2], target)
            self.assertNotIn("--launch-vista-judge", args)
            if target in launch.FROZEN:
                self.assertEqual(args[0], "-")
            else:
                self.assertEqual(args[0].name, "global_step_62")
        with self.assertRaises(ValueError):
            self.jobs("qwen-grpo", "--eval", "--suites", "core", "--prepare")

    def test_resume_and_overwrite_guard(self):
        with self.assertRaises(ValueError):
            self.jobs("C", "--resume")
        args = self.jobs("C")[0][2]
        root = args[args.index("--checkpoint-root")+1]
        tracker = root / "C/seed42-8x1/checkpoints/latest_checkpointed_iteration.txt"
        tracker.parent.mkdir(parents=True)
        tracker.write_text("50")
        self.assertIn("--resume-latest", self.jobs("C", "--resume")[0][2])
        with self.assertRaises(ValueError):
            self.jobs("C", "--prepare")

    def test_default_is_rl_only_and_baselines_cannot_train(self):
        self.assertEqual(self.jobs(), self.jobs("rl"))
        self.assertEqual([name for _, name, _ in self.jobs()], list(launch.RL))
        for group in ("mini-sft", "qwen-zero-shot", "baselines", "sft-train"):
            with self.subTest(group=group), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch.options([group, "--submit"])
        for group in ("mini-sft", "qwen-zero-shot"):
            (kind, _, args), = self.jobs(group, "--eval", "--suites", "core")
            self.assertEqual((kind, args[0]), ("eval", "-"))


if __name__ == "__main__":
    unittest.main()
