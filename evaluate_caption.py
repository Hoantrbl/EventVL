"""Evaluate caption generation on fixed splits or verified few-shot complements."""

import argparse
import itertools
import json
import os
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from decord import VideoReader, cpu
from lmdeploy.vl import load_image
from PIL import Image
from pycocoevalcap.eval import COCOEvalCap
from pycocotools.coco import COCO
from tqdm import tqdm

from eventvl.data.ncaltech101 import NCaltech101Dataset
from eventvl.data.nimagenet import NImageNetDataset
from eventvl.data.views import paired_views
from eventvl.esr import (
    NCALTECH_EVENTS,
    NIMAGENET_EVENTS,
    TEMPORAL_VIEWS,
    VIDEO_FRAMES,
    paired_frames,
    uniform_frames,
)
from eventvl.fewshot import EVAL, SHOTS, evaluation, verify_selection
from internvl.model import load_model_and_tokenizer
from internvl.train.dataset import build_transform, dynamic_preprocess

ds_collections = {
    "coco": {
        "root": "data/coco/",
        "annotation": [
            "data/coco/annotations/coco_karpathy_test.json",
            "data/coco/annotations/coco_karpathy_test_gt.json",
        ],
        "max_new_tokens": 30,
        "min_new_tokens": 8,
    },
    "caltech": {
        "root": "data/Caltech",
        "annotation": [
            "data/Caltech/zs-split/Caltech101-zs-caption-test.jsonl",
            "data/Caltech/zs-split/Caltech101-zs-caption-test-gt.json",
        ],
        "max_new_tokens": 30,
        "min_new_tokens": 8,
    },
    "DVS-Human": {
        "root": "data/DVS-Human/output_videos",
        "annotation": [
            "data/DVS-Human/annotations/DVS-Human-26B-caption-test.jsonl",
            "data/DVS-Human/annotations/DVS-Human-26B-caption-test-gt.json",
        ],
        "max_new_tokens": 30,
        "min_new_tokens": 8,
    },
    "Hardvs": {
        "root": "data/HARDVS",
        "annotation": [
            "data/HARDVS/annotations/zero-shot-split/Hardvs-caption-test.jsonl",
            "data/HARDVS/annotations/zero-shot-split/Hardvs-caption-test-gt.json",
        ],
        "max_new_tokens": 30,
        "min_new_tokens": 8,
    },
    "imagenet": {
        "root": "data",
        "annotation": [
            "data/ImageNet/annotations/zero-shot-split/ImageNet-caption-test.jsonl",
            "data/ImageNet/annotations/zero-shot-split/ImageNet-caption-test-gt.json",
        ],
        "max_new_tokens": 30,
        "min_new_tokens": 8,
    },
    "imagenet-mini": {
        "root": "data",
        "annotation": [
            "data/ImageNet/annotations/20-shot-split/ImageNet-caption-test-mini.jsonl",
            "data/ImageNet/annotations/20-shot-split/ImageNet-caption-test-gt-mini.json",
        ],
        "max_new_tokens": 30,
        "min_new_tokens": 8,
    },
}


class CaptionDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        name,
        root,
        annotation,
        prompt,
        input_size=224,
        dynamic_image_size=False,
        use_thumbnail=False,
        max_num=6,
    ):
        if name == "coco":
            self.images = json.load(open(annotation))
        else:
            self.images = json.load(open(annotation))["images"]
        self.name = name
        self.prompt = prompt
        self.root = root
        self.input_size = input_size
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.max_num = max_num
        self.transform = build_transform(is_train=False, input_size=input_size)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        if self.name == "coco":
            filename = self.images[idx]["image"]
            image_id = int(filename.split("_")[-1].replace(".jpg", ""))
            image_path = os.path.join(self.root, filename)
        else:
            image_id = self.images[idx]["id"]
            if "file_name" in self.images[idx]:
                image_path = os.path.join(self.root, self.images[idx]["file_name"])
            else:
                image_path = os.path.join(self.root, self.images[idx]["image"])

        image = Image.open(image_path)
        if self.dynamic_image_size:
            images = dynamic_preprocess(
                image, image_size=self.input_size, use_thumbnail=self.use_thumbnail, max_num=self.max_num
            )
        else:
            images = [image]
        pixel_values = [self.transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)

        return {"image_id": image_id, "input_text": self.prompt, "pixel_values": pixel_values}


class ImageEventCaptionDataset(torch.utils.data.Dataset):
    """Share the original event decoders with the training pipeline."""

    def __init__(
        self,
        name,
        root,
        annotation,
        prompt,
        input_size=448,
        dynamic_image_size=True,
        use_thumbnail=True,
        max_num=6,
        event_dynamic=True,
        event_pyramid=True,
        event_only=False,
    ):
        self.event_only = event_only
        with open(annotation) as stream:
            self.raw_data = stream.readlines()
        self.prompt = prompt
        self.input_size = input_size
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.max_num = max_num
        self.transform = build_transform(is_train=False, input_size=input_size)
        self.event_dynamic = event_dynamic
        self.event_pyramid = event_pyramid
        self.num_events = self.base_events
        self.representation = "rgb"
        self.pad_frame_255 = False
        self.median_length = self.base_events * 3

    def __len__(self):
        return len(self.raw_data)

    def __getitem__(self, index):
        record = json.loads(self.raw_data[index])
        image = None
        if not self.event_only:
            with Image.open(record["image"]) as source:
                image = source.convert("RGB")
        frames = self.process_event_stream(record, *(image.size if image is not None else (None, None)))
        pixels, events = paired_views(
            image,
            frames,
            self.transform,
            size=self.input_size,
            minimum=1,
            maximum=self.max_num,
            thumbnail=self.use_thumbnail,
            dynamic=self.dynamic_image_size,
            pyramid=self.event_dynamic and self.event_pyramid and self.dynamic_image_size,
        )
        return {
            "id": record.get("image_id", index),
            "input_text": self.prompt,
            "num_views": len(events)
            - (
                TEMPORAL_VIEWS if self.event_dynamic and self.event_pyramid and self.dynamic_image_size else 0
            ),
            "pixel_values": pixels,
            "event_values": events,
        }


class CaltechCaptionDataset(ImageEventCaptionDataset, NCaltech101Dataset):
    base_events = NCALTECH_EVENTS
    use_EventCLIP = True


class ImagenetCaptionDataset(ImageEventCaptionDataset, NImageNetDataset):
    base_events = NIMAGENET_EVENTS
    use_EventCLIP = False


class DVSHumanVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        name,
        root,
        annotation,
        prompt,
        input_size=224,
        dynamic_image_size=False,
        use_thumbnail=False,
        max_num=6,
        min_dynamic_patch=1,
        max_dynamic_patch=6,
        min_num_frame=4,  # for video data
        max_num_frame=VIDEO_FRAMES,  # for video data
        sampling_method="rand",  # for video data
    ):

        with open(annotation, "r") as f:
            self.raw_data = f.readlines()

        self.name = name
        self.prompt = prompt
        self.root = root
        self.input_size = input_size
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.max_num = max_num

        self.min_dynamic_patch = min_dynamic_patch
        self.max_dynamic_patch = max_dynamic_patch

        self.min_num_frame = min_num_frame
        self.max_num_frame = max_num_frame
        self.sampling_method = sampling_method

        self.transform = build_transform(is_train=False, input_size=input_size)

    def __len__(self):
        return len(self.raw_data)

    def get_index(self, bound, fps, max_frame, first_idx=0, num_segments=32):
        if bound:
            start, end = bound[0], bound[1]
        else:
            start, end = -100000, 100000
        start_idx = max(first_idx, round(start * fps))
        end_idx = min(round(end * fps), max_frame)
        seg_size = float(end_idx - start_idx) / num_segments
        frame_indices = np.array(
            [int(start_idx + (seg_size / 2) + np.round(seg_size * idx)) for idx in range(num_segments)]
        )
        return frame_indices

    def load_video(self, video_path, bound=None, input_size=448, max_num=1, num_segments=14):
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        max_frame = len(vr) - 1
        fps = float(vr.get_avg_fps())

        pixel_values_list = []
        frame_indices = self.get_index(bound, fps, max_frame, first_idx=0, num_segments=num_segments)
        for frame_index in frame_indices:
            img = Image.fromarray(vr[frame_index].asnumpy()).convert("RGB")
            img = dynamic_preprocess(img, image_size=input_size, use_thumbnail=True, max_num=max_num)
            pixel_values_list.append(img[0])
        return pixel_values_list

    def __getitem__(self, idx):
        idx = idx % len(self.raw_data)
        data_item = json.loads(self.raw_data[idx])

        video_path = data_item["video"]

        image_list = self.load_video(video_path)
        pixel_values = [self.transform(image) for image in image_list]
        pixel_values = torch.stack(pixel_values)

        event_path = data_item["event"]

        event_list = self.load_video(event_path)

        event_values = [self.transform(event) for event in event_list]
        event_values = torch.stack(event_values)

        special_tokens = "\n".join(["Frame{}: <image>".format(i + 1) for i in range(len(image_list))])

        return {
            "id": data_item["image_id"],
            "input_text": special_tokens + self.prompt,
            "pixel_values": pixel_values,
            "event_values": event_values,
        }


class HardvsDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        name,
        root,
        annotation,
        prompt,
        input_size=224,
        dynamic_image_size=False,
        use_thumbnail=False,
        sampling_method="rand",  # for video data
        max_num_frame=VIDEO_FRAMES,
        event_only=False,
    ):
        self.event_only = event_only

        with open(annotation, "r") as f:
            self.raw_data = f.readlines()

        self.name = name
        self.root = root
        self.input_size = input_size
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.sampling_method = sampling_method
        self.max_num_frame = max_num_frame
        self.prompt = prompt

        self.transform = build_transform(is_train=False, input_size=input_size)

    def __len__(self):
        return len(self.raw_data)

    def get_index(self, bound, fps, max_frame, first_idx=0, num_segments=32):
        if bound:
            start, end = bound[0], bound[1]
        else:
            start, end = -100000, 100000
        start_idx = max(first_idx, round(start * fps))
        end_idx = min(round(end * fps), max_frame)
        seg_size = float(end_idx - start_idx) / num_segments
        frame_indices = np.array(
            [int(start_idx + (seg_size / 2) + np.round(seg_size * idx)) for idx in range(num_segments)]
        )
        return frame_indices

    def __getitem__(self, idx):
        idx = idx % len(self.raw_data)
        data_item = json.loads(self.raw_data[idx])

        if self.event_only:
            events = uniform_frames(data_item["event"], self.max_num_frame)
            pixel_values = None
        else:
            images, events = paired_frames(data_item, self.max_num_frame)
            pixel_values = torch.stack([self.transform(load_image(path)) for path in images])
        event_list = [load_image(path) for path in events]

        event_values = [self.transform(event) for event in event_list]
        event_values = torch.stack(event_values)

        special_tokens = "\n".join(["Frame{}: <image>".format(i + 1) for i in range(len(events))])

        return {
            "id": data_item.get("image_id", idx),
            "num_views": len(events),
            "input_text": special_tokens + self.prompt,
            "pixel_values": pixel_values,
            "event_values": event_values,
        }


def collate_fn(inputs):
    if len(inputs) != 1:
        raise ValueError("Caption generation requires batch size 1.")
    sample = inputs[0]
    pixels = sample["pixel_values"]
    return (
        pixels,
        sample["event_values"],
        [sample["id"]],
        sample["num_views"] if "num_views" in sample else len(pixels),
    )


class InferenceSampler(torch.utils.data.sampler.Sampler):
    def __init__(self, size):
        self._size = int(size)
        assert size > 0
        self._rank = torch.distributed.get_rank()
        self._world_size = torch.distributed.get_world_size()
        self._local_indices = self._get_local_indices(size, self._world_size, self._rank)

    @staticmethod
    def _get_local_indices(total_size, world_size, rank):
        shard_size = total_size // world_size
        left = total_size % world_size
        shard_sizes = [shard_size + int(r < left) for r in range(world_size)]

        begin = sum(shard_sizes[:rank])
        end = min(sum(shard_sizes[: rank + 1]), total_size)
        return range(begin, end)

    def __iter__(self):
        yield from self._local_indices

    def __len__(self):
        return len(self._local_indices)


def resolve_shots(checkpoint, requested, config):
    """Use checkpoint metadata so a few-shot run cannot default to zero-shot references."""
    saved = getattr(config, "few_shot", None)
    if not saved:
        saved = next((n for n in SHOTS if f"{n}-shot" in Path(checkpoint).parts), None)
    if saved and requested and saved != requested:
        raise ValueError("Requested shot count differs from checkpoint training.")
    shots = saved or requested
    if shots:
        hashes = getattr(config, "few_shot_hashes", {})
        if not hashes:
            raise ValueError(
                "This checkpoint lacks training split hashes. Verify the original lists before evaluating."
            )
        for name in EVAL.values():
            _, entry = verify_selection(Path("."), shots, name)
            if hashes and hashes.get(name) != entry["sha256"]:
                raise ValueError("The training split differs from the checkpoint.")
    return shots


def evaluate_chat_model():
    prompt = "Create a compact narrative representing the image presented by using one sentence."
    print("prompt:", prompt)
    random.seed(args.seed)
    summaries = []

    for ds_name in args.datasets:
        annotation = ds_collections[ds_name]["annotation"]
        if type(annotation) == list:
            annotation = annotation[0]

        if ds_name == "caltech":
            dataset = CaltechCaptionDataset(
                name=ds_name,
                root=ds_collections[ds_name]["root"],
                annotation=annotation,
                prompt=prompt,
                input_size=image_size,
                dynamic_image_size=args.dynamic,
                use_thumbnail=use_thumbnail,
                max_num=args.max_num,
                event_dynamic=args.event_dynamic,
                event_pyramid=args.event_pyramid,
                event_only=args.wo_im,
            )
        elif ds_name == "DVS-Human":
            dataset = DVSHumanVideoDataset(
                name=ds_name,
                root=ds_collections[ds_name]["root"],
                annotation=annotation,
                prompt="Describe the video concisely by using one sentence, especially the people motion.",
                input_size=image_size,
                dynamic_image_size=args.dynamic,
                use_thumbnail=use_thumbnail,
                max_num=args.max_num,
            )
        elif ds_name in ("Hardvs", "dsec"):
            dataset = HardvsDataset(
                name=ds_name,
                root=ds_collections[ds_name]["root"],
                annotation=annotation,
                prompt="Describe the video concisely by using one sentence, especially the people motion.",
                input_size=image_size,
                dynamic_image_size=args.dynamic,
                use_thumbnail=use_thumbnail,
                max_num_frame=VIDEO_FRAMES,
                event_only=args.wo_im,
            )
        elif ds_name == "imagenet" or ds_name == "imagenet-mini":
            dataset = ImagenetCaptionDataset(
                name=ds_name,
                root=ds_collections[ds_name]["root"],
                annotation=annotation,
                prompt=prompt,
                input_size=image_size,
                dynamic_image_size=args.dynamic,
                use_thumbnail=use_thumbnail,
                max_num=args.max_num,
                event_dynamic=args.event_dynamic,
                event_pyramid=args.event_pyramid,
                event_only=args.wo_im,
            )
        else:
            raise NotImplementedError(f"Unsupported dataset: {ds_name}")

        dataloader = torch.utils.data.DataLoader(
            dataset=dataset,
            sampler=InferenceSampler(len(dataset)),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn,
        )

        image_ids, captions = [], []
        length = len(dataloader)
        for step, (pixel_values, event_values, ids, n_views) in tqdm(enumerate(dataloader), total=length):
            if pixel_values is not None:
                pixel_values = pixel_values.to(torch.bfloat16).cuda()
            event_values = event_values.to(torch.bfloat16).cuda()

            generation_config = dict(
                num_beams=args.num_beams,
                max_new_tokens=ds_collections[ds_name]["max_new_tokens"],
                min_new_tokens=ds_collections[ds_name]["min_new_tokens"],
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
            )

            video = ds_name in ("DVS-Human", "Hardvs", "dsec")
            question = prompt
            if video:
                prefix = "".join(f"Frame{i + 1}: <image>\n" for i in range(n_views))
                question = prefix + (
                    "Describe this driving scene and its motion."
                    if ds_name == "dsec"
                    else "Describe the video concisely by using one sentence, especially the people motion."
                )

            pred = model.chat(
                tokenizer=tokenizer,
                pixel_values=pixel_values,
                event_values=event_values,
                question=question,
                num_patches_list=[1] * n_views if video else [n_views],
                generation_config=generation_config,
                verbose=True,
                args=args,
            )

            image_ids.extend(ids)
            captions.extend([pred])

        torch.distributed.barrier()

        world_size = torch.distributed.get_world_size()
        merged_ids = [None for _ in range(world_size)]
        merged_captions = [None for _ in range(world_size)]
        torch.distributed.all_gather_object(merged_ids, image_ids)
        torch.distributed.all_gather_object(merged_captions, captions)

        merged_ids = [_ for _ in itertools.chain.from_iterable(merged_ids)]
        merged_captions = [_ for _ in itertools.chain.from_iterable(merged_captions)]
        average_length = sum(len(x.split()) for x in merged_captions) / len(merged_captions)
        print(f"Average caption length: {average_length}")

        if torch.distributed.get_rank() == 0:
            print(f"Evaluating {ds_name} ...")

            results = []
            for image_id, caption in zip(merged_ids, merged_captions):
                results.append(
                    {
                        "image_id": int(image_id),
                        "caption": caption,
                    }
                )
            time_prefix = time.strftime("%y%m%d%H%M%S", time.localtime())
            results_file = f"{ds_name}_{time_prefix}.json"
            results_file = os.path.join(args.out_dir, results_file)
            json.dump(results, open(results_file, "w"))

            annotation = ds_collections[ds_name]["annotation"]
            if type(annotation) == list:
                annotation = annotation[-1]
            coco = COCO(annotation)
            coco_result = coco.loadRes(results_file)
            coco_eval = COCOEvalCap(coco, coco_result)
            coco_eval.evaluate()

            summary = coco_eval.eval.items()
            print(summary)
            summaries.append([args.checkpoint, ds_name, average_length, summary])

        torch.distributed.barrier()

    if torch.distributed.get_rank() != 0:
        return
    out_path = "_".join(args.checkpoint.split("/")[-2:])
    writer = open(os.path.join(args.out_dir, f"{out_path}.txt"), "a")
    print(f"write results to file {os.path.join(args.out_dir, f'{out_path}.txt')}")
    for summary in summaries:
        print(summary)
        writer.write(f"{summary}\n")
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--datasets", type=str, default="imagenet")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dynamic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-num", type=int, default=6)
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--origin", action="store_true")
    parser.add_argument("--shots", type=int, choices=SHOTS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wo-im", dest="wo_im", action="store_true")
    mode.add_argument("--with-image", dest="wo_im", action="store_false")
    mode.add_argument("--wo-e", action="store_true")
    parser.set_defaults(wo_im=True)
    parser.add_argument("--event-dynamic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--event-pyramid", action=argparse.BooleanOptionalAction, default=True)

    args = parser.parse_args()
    if args.wo_e:
        args.wo_im = False

    os.makedirs(args.out_dir, exist_ok=True)

    args.datasets = args.datasets.split(",")
    print("datasets:", args.datasets)
    assert args.batch_size == 1, "Only batch size 1 is supported"

    torch.distributed.init_process_group(
        backend="nccl",
        world_size=int(os.getenv("WORLD_SIZE", "1")),
        rank=int(os.getenv("RANK", "0")),
    )

    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", 0)))

    model, tokenizer = load_model_and_tokenizer(args)  # load the config and the model
    image_size = model.config.force_image_size or model.config.vision_config.image_size
    use_thumbnail = model.config.use_thumbnail

    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    if total_params > 20 or args.dynamic:
        args.num_beams = 1
        print(f"[test] total_params: {total_params}B, use num_beams: {args.num_beams}")
    else:
        print(f"[test] total_params: {total_params}B")
    print(f"[test] image_size: {image_size}")
    print(f"[test] template: {model.config.template}")
    print(f"[test] dynamic_image_size: {args.dynamic}")
    print(f"[test] use_thumbnail: {use_thumbnail}")
    print(f"[test] max_num: {args.max_num}")

    shots = resolve_shots(args.checkpoint, args.shots, model.config)
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        if "dsec" in args.datasets:
            if not shots:
                parser.error("DSEC evaluation requires a held-out split.")
            ds_collections["dsec"] = dict(root="data/DSEC", min_new_tokens=8, max_new_tokens=64)
        for name in args.datasets:
            if shots and name in EVAL:
                files = [None]
                if torch.distributed.get_rank() == 0:
                    files[0] = evaluation(Path("."), shots, EVAL[name], Path(tmp).resolve() / f"{name}.jsonl")
                torch.distributed.broadcast_object_list(files, src=0)
                ds_collections[name]["annotation"] = files[0]
            elif shots and name != "caltech":
                parser.error("Unsupported few-shot evaluation dataset.")
        evaluate_chat_model()
