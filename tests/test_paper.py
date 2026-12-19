import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eventvl.alignment import eventvl_loss
from eventvl.esr import encode_views, temporal_windows, uniform_frames


class PaperTests(unittest.TestCase):
    def test_temporal_split(self):
        stream = np.arange(11)
        windows = list(temporal_windows(stream, 2))
        self.assertEqual([len(x) for x in windows], [2, 2, 2, 4, 4, 11])
        self.assertEqual(windows[4].tolist(), [4, 5, 6, 7])
        self.assertEqual([len(x) for x in temporal_windows(stream[:1], 2)], [1, 0, 0, 1, 0, 1])

    def test_video(self):
        frames = [f"{i}.png" for i in range(29)]
        self.assertEqual(uniform_frames(frames[:4]), frames[:4])
        selected = uniform_frames(frames)
        self.assertEqual((len(selected), selected[0], selected[-1]), (14, frames[0], frames[-1]))

    def test_joint_loss(self):
        x = torch.eye(3)
        self.assertAlmostEqual(eventvl_loss(x, -x, 2.0, 4.0, 2.0, 3.0).item(), 12.0)

    def test_attention_isolation(self):
        from internvl.model.internvl_chat import InternVisionConfig, InternVisionModel

        torch.manual_seed(7)
        config = InternVisionConfig(
            image_size=8,
            patch_size=4,
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            num_hidden_layers=1,
            use_flash_attn=False,
        )
        enc = InternVisionModel(config).eval()
        frames = torch.randn(9, 3, 8, 8, requires_grad=True)
        features = encode_views(enc, frames, [2, 2], [1, 0])
        reverse = torch.cat([frames[:5].flip(0), frames[5:]])
        ordered = encode_views(enc, reverse, [2, 2], [1, 0])
        self.assertGreater((features[:2] - ordered[:2]).abs().max().item(), 0)
        torch.testing.assert_close(features[2:], ordered[2:])
        self.assertEqual(tuple(features.shape), (4, 5, 16))
        features[0, 1, 0].backward()
        self.assertGreater(frames.grad[:5].abs().sum().item(), 0)
        self.assertEqual(frames.grad[7:].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            encode_views(enc, frames, [2, 2], [0, 1, 0])

    def test_image_event_loaders(self):
        from evaluate_caption import CaltechCaptionDataset, ImagenetCaptionDataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (32, 16)).save(root / "image.png")
            np.savez(
                root / "event.npz",
                event_data=np.array([(1, 2, 3, 0), (4, 5, 6, 1)], dtype=[(k, "i4") for k in "xytp"]),
            )
            (root / "event.bin").write_bytes(bytes([1, 2, 0, 0, 3, 4, 5, 128, 0, 6]))
            for loader, filename, base in [
                (ImagenetCaptionDataset, "event.npz", 40000),
                (CaltechCaptionDataset, "event.bin", 20000),
            ]:
                rec = dict(image=str(root / "image.png"), event=str(root / filename))
                path = root / "test.jsonl"
                path.write_text(json.dumps(rec) + "\n")
                obj = loader("test", "", path, "", input_size=16)
                self.assertEqual(obj.num_events, base)
                sample = obj[0]
                self.assertEqual(len(sample["event_values"]), len(sample["pixel_values"]) + 5)
                self.assertTrue(torch.isfinite(sample["event_values"]).all())
                path.write_text(json.dumps(dict(event=rec["event"])) + "\n")
                only = loader("test", "", path, "", input_size=16, event_only=True)[0]
                self.assertIsNone(only["pixel_values"])
                self.assertEqual(len(only["event_values"]), only["num_views"] + 5)

    def test_small_model(self):
        from internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel

        cfg = InternVLChatConfig(
            vision_config=dict(
                image_size=8,
                patch_size=4,
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                use_flash_attn=False,
            ),
            llm_config=dict(
                architectures=["InternLM2ForCausalLM"],
                hidden_size=32,
                vocab_size=48,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                intermediate_size=64,
                max_position_embeddings=64,
                attn_implementation="eager",
            ),
            train_clip_proj=False,
            template="internlm2-chat",
            ps_version="v2",
            event_pyramid=True,
        )
        model = InternVLChatModel(cfg).eval()
        model.img_context_token_id = 5
        model._initialize_event_model()
        model.config.temporal_encoding = "sinusoidal"
        model.config.few_shot = 5
        model.config.few_shot_hashes = {"dsec": "sample"}
        with tempfile.TemporaryDirectory() as folder:
            from internvl.model import validate_encoder_weights

            model.save_pretrained(folder)
            restored, info = InternVLChatModel.from_pretrained(folder, output_loading_info=True)
            validate_encoder_weights(info)
            self.assertEqual(restored.config.temporal_encoding, "sinusoidal")
            self.assertEqual(restored.config.few_shot_hashes, model.config.few_shot_hashes)
            for key, value in model.event_model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.event_model.state_dict()[key]))
        ids = torch.tensor([[2, 5, 7, 8], [2, 5, 9, 10]])
        for module in [model.event_model, model.language_model]:
            model.requires_grad_(False)
            module.requires_grad_(True)
            model.zero_grad(set_to_none=True)
            output = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                labels=ids,
                pixel_values=torch.randn(2, 3, 8, 8),
                event_values=torch.randn(7, 3, 8, 8),
                image_flags=torch.ones(2, dtype=torch.long),
                dynamic_patch=[1, 1],
                need_select=[1, 0],
            )
            self.assertTrue(torch.isfinite(output.loss))
            output.loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
            self.assertTrue(all(p.grad is None for p in model.vision_model.parameters()))

    def test_qa(self):
        from evaluate_vqa import qa_pairs

        pairs = [dict(**{"from": "human"}, value="<video> Where?"), dict(**{"from": "gpt"}, value="left")]
        self.assertEqual(qa_pairs(dict(conversations=pairs)), [("Where?", "left")])

    def test_spatial_split(self):
        from internvl.train.dataset import dynamic_preprocess

        image = Image.new("RGB", (896, 448))
        patches = dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=True)
        self.assertEqual(len(patches), 3)
        self.assertTrue(all(p.size == (448, 448) for p in patches))

    def test_stage2_qa(self):
        root = Path(__file__).resolve().parents[1]
        meta = json.loads((root / "configs/data/stage2.json").read_text())
        self.assertEqual(
            {k: v["weight"] for k, v in meta.items()}, {"nimagenet-QA": 0.6, "HARDVS-QA": 0.3, "dsec-QA": 0.1}
        )
