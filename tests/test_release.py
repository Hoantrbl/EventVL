"""Check the release without loading weights or constructing a trainer."""

import ast
import json
import os
import shlex
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command(stage):
    env = dict(os.environ, DRY_RUN="1", GPUS="8", BATCH_SIZE="512", PER_DEVICE_BATCH_SIZE="2")
    for key in ("MODEL_PATH", "OUTPUT_DIR", "META_PATH"):
        env.pop(key, None)
    result = subprocess.check_output(["bash", "scripts/train.sh", stage], cwd=ROOT, env=env, text=True)
    argv = shlex.split(result)
    return argv[argv.index("train.py") + 1 :]


class ReleaseTests(unittest.TestCase):
    def test_recipes(self):
        for stage in ("stage1", "stage2", "1-shot", "5-shot", "10-shot", "15-shot", "20-shot"):
            args = command(stage)
            flags = dict(zip(args[::2], args[1::2]))
            self.assertEqual(len(flags) * 2, len(args))
            self.assertEqual(flags["--freeze_event"], str(stage == "stage2"))
            self.assertEqual(flags["--freeze_llm"], str(stage != "stage2"))
            self.assertEqual(flags["--init_event_encoder"], str(stage != "stage2"))
            self.assertEqual(flags["--gradient_accumulation_steps"], "32")
            self.assertEqual(flags["--num_train_epochs"], "3" if stage.endswith("-shot") else "1")
            self.assertEqual(
                json.loads((ROOT / flags["--deepspeed"]).read_text())["zero_optimization"]["stage"], 1
            )
            meta = json.loads((ROOT / flags["--meta_path"]).read_text())
            self.assertAlmostEqual(sum(x["weight"] for x in meta.values()), 1)
            if stage == "stage1":
                self.assertEqual(
                    {k: v["weight"] for k, v in meta.items()},
                    {"nimagenet-caption": 0.6, "dsec": 0.1, "HARDVS-caption": 0.3},
                )

    def test_syntax(self):
        files = list(ROOT.glob("*.py"))
        for folder in ("eventvl", "internvl", "tests"):
            files.extend((ROOT / folder).rglob("*.py"))
        for p in files:
            ast.parse(p.read_text(), filename=str(p))

    def test_alignment(self):
        import torch

        from eventvl.alignment import cosine_alignment_loss

        x = torch.eye(3, requires_grad=True)
        self.assertAlmostEqual(cosine_alignment_loss(x, x).item(), 0)
        self.assertAlmostEqual(cosine_alignment_loss(x, -x).item(), 2)
        cosine_alignment_loss(x, x.detach().roll(1, 0)).backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
