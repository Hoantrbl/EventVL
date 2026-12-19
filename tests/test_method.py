import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import torch
from PIL import Image

from eventvl.esr import paired_frames, render_pyramid
from eventvl.fewshot import candidates, held_out, select, verify_selection
from eventvl.judge import aggregate, requests, score, submit
from eventvl.prepare import write_rows


class MethodTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_fixed_canvas(self):
        loader = SimpleNamespace(num_events=1, event_pyramid=True, representation="rgb", use_EventCLIP=False)
        stream = np.array([[1, 1, 0, 1], [1, 1, 1, 1], [7, 5, 2, 0]])
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        np.random.seed(5)
        a = render_pyramid(loader, stream, 16, 12)
        np.random.seed(9)
        b = render_pyramid(loader, stream, 16, 12)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(a[0], a[1]))
        self.assertTrue(torch.equal(a[0, :, :6], a[-1, :, :6]))
        self.assertTrue(torch.equal(a[0, :, 2, 2], a[3, :, 2, 2]))
        loader.sensor_size = (4, 4)
        with self.assertRaises(ValueError):
            render_pyramid(loader, stream)

    def test_frame_identity(self):
        with self.assertRaises(ValueError):
            paired_frames(dict(video=["1.jpg", "2.jpg"], event=["e2.png", "e1.png"]))

    def test_video_without_rgb(self):
        from evaluate_caption import HardvsDataset, collate_fn

        folder = self.root / "events"
        folder.mkdir()
        file = folder / "01.png"
        Image.new("RGB", (8, 8)).save(file)
        for source in (str(folder), [str(file)]):
            path = self.root / "clip.jsonl"
            path.write_text(json.dumps(dict(event=source)))
            ds = HardvsDataset("test", "", path, "", input_size=8, event_only=True)
            pixels, events, _, views = collate_fn([ds[0]])
            self.assertIsNone(pixels)
            self.assertEqual((len(events), views), (1, 1))

    def test_nested_and_disjoint(self):
        rows = [
            dict(
                label="group",
                video=[f"{i}.jpg"],
                event=[f"{i}.png"],
                conversations=[dict(value="q"), dict(value="a")],
            )
            for i in range(4)
        ]
        src = self.root / "full"
        write_rows(src, rows)
        pools, counts = candidates([src], 42, 5)
        training = list(select(pools, counts, 5))
        self.assertEqual(training[:1], list(select(pools, counts, 1)))
        self.assertEqual(len(training), 3)
        train = self.root / "selection"
        write_rows(train, training)
        self.assertEqual(list(held_out([src], train)), [x for x in rows if x not in training])
        with self.assertRaises(ValueError):
            candidates([src, src], 42, 5)
        altered = self.root / "partial"
        write_rows(altered, [dict(training[0], event=["other.png"])])
        with self.assertRaises(ValueError):
            list(held_out([src], altered))

    def test_changed_split(self):
        p = self.root / "annotations/few-shot"
        (p / "1-shot").mkdir(parents=True)
        (p / "1-shot/dsec.jsonl").write_text("{}")
        (p / "index.json").write_text(json.dumps({"splits": {"1-shot/dsec": {"sha256": "bad"}}}))
        with self.assertRaises(ValueError):
            verify_selection(self.root, 1, "dsec")

    def test_judge(self):
        source = self.root / "qa"
        write_rows(source, [dict(id=0, question="q", reference="a", prediction=x) for x in ("a", "b")])
        items = list(requests(source, "example"))

        def result(n):
            return dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(dict(score=n))))])

        client = MagicMock()
        client.chat.completions.create.return_value.model_dump.side_effect = [result(5), result(1)]
        path = self.root / "answers"
        submit(client, items, path)
        self.assertEqual(aggregate(items, path)["mean"], 3)
        with self.assertRaises(ValueError):
            aggregate(requests(source, "other"), path)
        with self.assertRaises(ValueError):
            aggregate(items[:1], path)
        for invalid in (False, 0, 3.5, 6, "4"):
            with self.assertRaises(ValueError):
                score(result(invalid))

    def test_checkpoint_validation(self):
        from internvl.model import validate_encoder_weights

        info = dict(missing_keys=["event_model.embeddings.cls_token"])
        validate_encoder_weights(info, True)
        with self.assertRaises(ValueError):
            validate_encoder_weights(info)
        with self.assertRaises(ValueError):
            validate_encoder_weights(dict(missing_keys=["vision_model.embeddings.cls_token"]), True)

    def test_evaluation_requires_matching_selection(self):
        from evaluate_caption import resolve_shots

        with self.assertRaises(ValueError):
            resolve_shots("5-shot", 1, SimpleNamespace())
        with self.assertRaises(ValueError):
            resolve_shots("5-shot", None, SimpleNamespace())
        self.assertIsNone(resolve_shots("stage1", None, SimpleNamespace()))
