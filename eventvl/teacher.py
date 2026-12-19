"""Local InternVL2 teacher for paired RGB and event inputs (Section IV)."""

from pathlib import Path


def visual_inputs(dataset, row):
    from PIL import Image
    from torchvision.transforms import ToPILImage

    from eventvl.esr import NCALTECH_EVENTS, NIMAGENET_EVENTS, paired_frames

    def rgb(path):
        with Image.open(path) as source:
            return source.convert("RGB")

    if dataset in ("hardvs", "dsec"):
        images, events = paired_frames(row)
        return [rgb(path) for pair in zip(images, events) for path in pair]

    from eventvl.data.ncaltech101 import NCaltech101Dataset
    from eventvl.data.nimagenet import NImageNetDataset

    cls, count = (
        (NImageNetDataset, NIMAGENET_EVENTS)
        if dataset == "nimagenet"
        else (NCaltech101Dataset, NCALTECH_EVENTS)
    )
    # Reuse the training decoder without initializing a second annotation dataset.
    decoder = cls.__new__(cls)
    decoder.event_pyramid = True
    decoder.use_EventCLIP = dataset == "ncaltech101"
    decoder.representation = "rgb"
    decoder.num_events = count
    image = rgb(row["image"])
    frames = decoder.process_event_stream(row, *image.size)
    return [image, ToPILImage()(frames[-1])]


class Teacher:
    def __init__(self, path):
        import torch
        from transformers import AutoModel, AutoTokenizer

        from internvl.train.dataset import build_transform

        if not Path(path).is_dir():
            raise FileNotFoundError(f"Local InternVL2-76B checkpoint required at {path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=True, use_fast=False, local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map="auto",
        ).eval()
        self.transform = build_transform(is_train=False, input_size=448)

    def __call__(self, dataset, row, prompt, budget):
        import torch

        views = visual_inputs(dataset, row)
        prefix = "".join(f"Pair {i + 1}: RGB <image> Event <image>\n" for i in range(len(views) // 2))
        device = next(self.model.vision_model.parameters()).device
        pixels = torch.stack([self.transform(v) for v in views]).to(device, dtype=torch.bfloat16)
        with torch.inference_mode():
            return self.model.chat(
                self.tokenizer,
                pixels,
                prefix + prompt,
                dict(max_new_tokens=budget, do_sample=False),
                num_patches_list=[1] * len(views),
            )
