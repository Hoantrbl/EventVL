import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from eventvl.annotate import annotate, corrected, generate, parse_reply
from eventvl.export import relative, sanitize
from eventvl.prepare import balanced_subset, per_group, records, split_legacy
from scripts.check_checkpoint import verify

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "configs/annotation/prompts.json"
BANK = ROOT / "configs/annotation/questions.json"


def sample():
    return {
        "label": "class1",
        "image": "/home/research/data/ImageNet/train/a.jpg",
        "event": "/home/research/data/N-ImageNet/data/a.npz",
        "private_note": "omit",
    }


def reply(dataset, row, prompt, budget):
    if budget == 256:
        return "A sample caption."
    return json.dumps(
        [{"question": q, "answer": "Not visible."} for q in json.loads(BANK.read_text())[dataset]]
    )


class AnnotationTests(unittest.TestCase):
    def test_generation_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in.jsonl"
            target = Path(tmp) / "out.jsonl"
            source.write_text(json.dumps(sample()) + "\n")
            args = SimpleNamespace(
                input=source,
                output=target,
                task="qa",
                dataset="nimagenet",
                prompts=PROMPTS,
                questions=BANK,
                feedback=None,
                resume=True,
                retries=1,
                seed=42,
                limit=None,
            )
            generate(args, reply)
            generate(args, None)
            rows = list(records(target))
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]["conversations"]), 20)
            source.write_text(json.dumps({**sample(), "event": "different"}) + "\n")
            with self.assertRaises(ValueError):
                generate(args, None)

    def test_question_banks_and_review(self):
        questions = json.loads(BANK.read_text())
        for dataset, n in (("hardvs", 20), ("dsec", 20), ("nimagenet", 10)):
            row = annotate(
                sample(), dataset, "qa", reply, json.loads(PROMPTS.read_text()), 42, questions=questions
            )
            self.assertEqual(len(row["conversations"]), 2 * n)
        with self.assertRaises(ValueError):
            parse_reply(json.dumps([{"question": "Where?", "answer": "Here."}] * 2), 2)
        caption = annotate(sample(), "nimagenet", "caption", reply, json.loads(PROMPTS.read_text()), 42)
        result = list(corrected([sample()], [caption], "nimagenet", "caption"))
        self.assertEqual(result[0]["conversations"][1]["value"], "A sample caption.")

    def test_splits(self):
        rows = [{"label": str(i // 4), "id": i} for i in range(12)]
        self.assertEqual(per_group(rows, 2, 42), per_group(rows, 2, 42))
        self.assertEqual(len(per_group(rows, 2, 42)), 6)
        with self.assertRaises(ValueError):
            split_legacy([], "hardvs", {"train": {"1"}, "val": {"1"}})

    def test_short_category(self):
        rows = [{"label": "small", "id": 0}] + [{"label": "large", "id": i} for i in range(1, 6)]
        selected = balanced_subset(rows, 4, 42)
        self.assertEqual({row["label"] for row in selected}, {"small", "large"})
        self.assertEqual(len({row["id"] for row in selected}), 4)
        with self.assertRaises(ValueError):
            balanced_subset(rows, 7, 42)

    def test_release_allowlist(self):
        row = annotate(sample(), "nimagenet", "caption", reply, json.loads(PROMPTS.read_text()), 42)
        public = sanitize(row, "nimagenet", "caption", 0)
        self.assertEqual(public["image"], "data/ImageNet/train/a.jpg")
        self.assertNotIn("private_note", public)
        self.assertNotIn("/home/", json.dumps(public))
        row["conversations"][1]["value"] = "Contact user@example.org"
        with self.assertRaises(ValueError):
            sanitize(row, "nimagenet", "caption", 0)
        for path in ("ImageNet/../private", "/unknown/file", "ImageNet/.env"):
            with self.assertRaises(ValueError):
                relative(path, "ImageNet")

    def test_stage_handoff(self):
        output = subprocess.check_output(
            ["bash", "scripts/train_two_stage.sh"],
            cwd=ROOT,
            env=dict(os.environ, DRY_RUN="1", RUN_ROOT="test-run", SKIP_STAGE1="0"),
            text=True,
        )
        first, second = output.splitlines()
        self.assertIn("--output_dir test-run/stage1", first)
        self.assertIn("--model_name_or_path test-run/stage1", second)
        self.assertIn("--max_seq_length 8192", second)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"event_model.layer": "s1"}})
            )
            with self.assertRaises(ValueError):
                verify(directory)
            (directory / "s1").touch()
            verify(directory)
