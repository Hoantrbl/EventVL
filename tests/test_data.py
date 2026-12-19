import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from eventvl.annotations import read_annotations, training_turns
from eventvl.esr import paired_frames


class DataTests(unittest.TestCase):
    def test_qa_annotations(self):
        for name, count in (("nimagenet-QA", 10), ("HARDVS-QA", 20), ("dsec-QA", 20)):
            turns = [{"from": role, "value": str(i)} for i in range(count) for role in ("human", "gpt")]
            caption = [{"from": "human", "value": "<video>"}, {"from": "gpt", "value": "description"}]
            self.assertEqual(training_turns(name, turns), turns)
            stream = io.StringIO(json.dumps({"conversations": caption + turns}))
            self.assertEqual(json.loads(read_annotations(stream, name)[0])["conversations"], turns)
            with self.assertRaises(ValueError):
                training_turns(name, turns[:-1])
            with self.assertRaises(ValueError):
                training_turns(name, turns[::-1])

    def test_paired_sampling(self):
        frames = [f"{i}.png" for i in range(29)]
        video, events = paired_frames({"video": frames, "event": ["e" + x for x in frames]})
        self.assertEqual(len(video), 14)
        self.assertEqual(events, ["e" + x for x in video])
        with self.assertRaises(ValueError):
            paired_frames({"video": frames, "event": frames[:-1]})

    def test_directory_order(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ["10.PNG", "2.PNG", "notes.txt"]:
                (Path(directory) / name).touch()
            images, _ = paired_frames({"video": directory, "event": directory})
            self.assertEqual([Path(x).name for x in images], ["2.PNG", "10.PNG"])

    def test_sampler_lengths_follow_resampled_positions(self):
        from internvl.patch.train_sampler_patch import _get_train_sampler

        dataset = SimpleNamespace(datasets=[SimpleNamespace(length=[4, 9, 8])], indices=[2, 0, 2])

        class Batch:
            datasets = dataset.datasets
            indices = dataset.indices

            def __len__(self):
                return len(self.indices)

        args = SimpleNamespace(
            group_by_length=True, train_batch_size=1, world_size=1, gradient_accumulation_steps=1
        )
        trainer = SimpleNamespace(train_dataset=Batch(), args=args, tokenizer=None)
        self.assertEqual(_get_train_sampler(trainer).lengths, [8, 4, 8])

    def test_loss_defaults(self):
        from eventvl.arguments import ModelArguments

        fields = ModelArguments.__dataclass_fields__
        self.assertEqual(fields["w_loss_e_t"].default, 1.0)
        self.assertEqual(fields["w_loss_e_im"].default, 1.0)

    def test_esr_requires_matching_geometry(self):
        import torch
        from PIL import Image

        from eventvl.data.views import paired_views

        with self.assertRaisesRegex(ValueError, "Unaligned"):
            paired_views(
                Image.new("RGB", (16, 8)),
                torch.zeros(6, 3, 16, 8),
                lambda x: x,
                size=8,
                minimum=1,
                maximum=6,
                thumbnail=True,
                dynamic=True,
                pyramid=True,
            )

    def test_training_dataset_esr_options(self):
        from eventvl.data.ncaltech101 import NCaltech101Dataset
        from eventvl.data.nimagenet import NImageNetDataset

        with tempfile.TemporaryDirectory() as directory:
            annotation = Path(directory) / "train.jsonl"
            annotation.write_text("{}\n")
            meta = {"annotation": str(annotation), "root": directory}
            for loader, count in [(NImageNetDataset, 40000), (NCaltech101Dataset, 20000)]:
                dataset = loader(
                    "internlm2-chat", meta, None, None, "test", 256, event_dynamic=True, event_pyramid=True
                )
                self.assertTrue(dataset.event_pyramid)
                self.assertEqual(dataset.num_events, count)
