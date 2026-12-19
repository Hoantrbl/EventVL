"""Load paired RGB images and structured N-ImageNet event streams."""

import gc
import json
import logging
import os
import random
import warnings
from copy import deepcopy
from typing import Dict

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile, PngImagePlugin
from torch.utils.data import Dataset

from eventvl.annotations import read_annotations
from eventvl.data.views import paired_views
from eventvl.esr import NIMAGENET_EVENTS, render_pyramid
from internvl.train.dataset import (
    build_transform,
    dynamic_preprocess,
    preprocess,
    preprocess_internlm,
    preprocess_mpt,
    preprocess_phi3,
)

IGNORE_INDEX = -100
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2**20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

os.environ["TOKENIZERS_PARALLELISM"] = "true"


class NImageNetDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    sensor_size = (640, 480)

    def __init__(
        self,
        template_name,
        meta,
        tokenizer,
        tcs_loader,
        ds_name,
        num_image_token,
        image_size=224,
        is_train=True,
        pad2square=False,
        group_by_length=False,
        dynamic_image_size=False,
        use_thumbnail=False,
        min_dynamic_patch=1,
        max_dynamic_patch=6,
        num_events=NIMAGENET_EVENTS,
        median_length=200000,
        representation="rgb",
        pad_frame_255=False,
        repeat_time=1,
        normalize_type="imagenet",
        random_seed=0,
        imagenet_train_path="data/ImageNet/train/",
        nimagenet_path="data/N-ImageNet/data/",
        event_dynamic=False,
        use_EventCLIP=False,  # default False
        event_pyramid=False,
    ):
        super(NImageNetDataset, self).__init__()
        self.ds_name = ds_name
        self.tokenizer = tokenizer
        self.template_name = template_name
        self.num_image_token = num_image_token
        logger.info(f"[Dataset] num_image_token: {num_image_token}")
        logger.info(f"[Dataset] dynamic_image_size: {dynamic_image_size}")
        logger.info(f"[Dataset] use_thumbnail: {use_thumbnail}")
        logger.info(
            f"[Dataset] min_dynamic_patch: {min_dynamic_patch}, max_dynamic_patch: {max_dynamic_patch}"
        )

        self.image_size = image_size
        self.is_train = is_train
        self.pad2square = pad2square

        self.imagenet_train_path = imagenet_train_path
        self.nimagenet_path = nimagenet_path
        self.event_dynamic = event_dynamic
        self.use_EventCLIP = use_EventCLIP
        self.event_pyramid = event_pyramid

        self.num_events = num_events
        self.median_length = median_length
        self.representation = representation
        self.pad_frame_255 = pad_frame_255

        logger.info("Formatting inputs...Skip in lazy mode")
        assert meta["annotation"].endswith("jsonl"), f"annotation must be jsonl, but got {meta['annotation']}"

        with open(meta["annotation"], "r") as f:
            self.raw_data = read_annotations(f, ds_name)
            if repeat_time < 1:
                self.raw_data = self.raw_data[: int(len(self.raw_data) * repeat_time)]
            if repeat_time > 1:
                assert isinstance(repeat_time, int)
                self.raw_data = self.raw_data * repeat_time

        self.rng = np.random.default_rng(seed=random_seed)
        self.rng.shuffle(self.raw_data)

        gc.collect()
        self.root = meta["root"]
        self.cached_data_dict = {}
        self.tcs_loader = tcs_loader
        self.group_by_length = group_by_length
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.min_dynamic_patch = min_dynamic_patch
        self.max_dynamic_patch = max_dynamic_patch
        self.normalize_type = normalize_type

        # If the precomputed length does not exist, roughly estimate the length of
        # each sample to improve the efficiency of group_by_length.
        if self.group_by_length:
            self.conv2length = {}  # Using a dictionary to speed up token length calculation
            self.length = []
            for data_item in self.raw_data:
                data_item = json.loads(data_item)
                if "length" in data_item:
                    token_length = data_item["length"]  # Use precomputed length if available
                else:
                    conversations = "\n".join([temp["value"] for temp in data_item["conversations"]])
                    str_length = len(conversations)
                    if str_length not in self.conv2length:
                        token_length = tokenizer(
                            conversations,
                            return_tensors="pt",
                            padding=False,
                            truncation=False,
                        ).input_ids.size(1)
                        self.conv2length[str_length] = token_length + num_image_token * (
                            max_dynamic_patch + use_thumbnail
                        )
                    else:
                        token_length = self.conv2length[str_length]
                self.length.append(token_length)
        gc.collect()

    def __len__(self):
        return len(self.raw_data)

    def get_preprocess_function(self):
        if self.template_name == "Hermes-2":
            preprocess_function = preprocess_mpt
        elif self.template_name == "internlm2-chat":
            preprocess_function = preprocess_internlm
        elif self.template_name == "phi3-chat":
            preprocess_function = preprocess_phi3
        else:
            preprocess_function = preprocess
        return preprocess_function

    def load_image(self, image_path):
        if self.tcs_loader is not None and "s3://" in image_path:
            return self.tcs_loader(image_path)
        return Image.open(image_path).convert("RGB")

    def get_image_path(self, image_path):
        if image_path.startswith("s3://"):  # for ceph
            image_path = self.root + image_path
        else:  # for local image
            image_path = os.path.join(self.root, image_path)
        return image_path

    def get_transform(self):
        transform = build_transform(
            is_train=self.is_train,
            input_size=self.image_size,
            pad2square=self.pad2square,
            normalize_type=self.normalize_type,
        )
        return transform

    def process_event_stream(self, data_item, width=None, height=None):
        """Build the temporal pyramid for Event Spatiotemporal Representation (ESR)."""
        with np.load(data_item["event"]) as source:
            event = source["event_data"]
        events_stream = np.vstack([event["x"], event["y"], event["t"], (event["p"] > 0).astype(np.uint8)]).T
        events_stream = events_stream.astype(np.float64)
        # Account for int-type timestamp
        events_stream[:, 2] /= 1000000

        return render_pyramid(self, events_stream, width, height)

    def multi_modal_get_item(self, data_item):
        transform = self.get_transform()

        data_item["conversations"][0]["value"] = data_item["conversations"][0]["value"].replace(
            "<video>", "<image>"
        )
        if "<image>" not in data_item["conversations"][0]["value"]:
            data_item["conversations"][0]["value"] = "<image>\n" + data_item["conversations"][0]["value"]

        image = self.load_image(data_item["image"])
        frames = self.process_event_stream(data_item, *image.size)
        pyramid = self.event_pyramid and self.event_dynamic and self.dynamic_image_size
        pixel_values, event_values = paired_views(
            image,
            frames,
            transform,
            size=self.image_size,
            minimum=self.min_dynamic_patch,
            maximum=self.max_dynamic_patch,
            thumbnail=self.use_thumbnail,
            dynamic=self.dynamic_image_size,
            pyramid=pyramid,
        )
        num_patches = len(pixel_values)
        preprocess_function = self.get_preprocess_function()
        ret = preprocess_function(
            self.template_name,
            [deepcopy(data_item["conversations"])],
            self.tokenizer,
            [self.num_image_token * num_patches],
            group_by_length=self.group_by_length,
            ds_name=self.ds_name,
        )
        ret = dict(
            input_ids=ret["input_ids"][0],
            labels=ret["labels"][0],
            attention_mask=ret["attention_mask"][0],
            pixel_values=pixel_values,
            event_values=event_values,
            image_flags=torch.tensor([1] * num_patches, dtype=torch.long),
            dynamic_patch=num_patches,
            need_select=int(pyramid),
        )
        return ret

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        i %= len(self.raw_data)
        try:
            return self.multi_modal_get_item(json.loads(self.raw_data[i]))
        except Exception as exc:
            raise RuntimeError(f"{self.ds_name} failed to load record {i}: {exc}") from exc


class NImageNetClipDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(
        self,
        template_name,
        meta,
        tokenizer,
        tcs_loader,
        ds_name,
        num_image_token,
        image_size=224,
        is_train=True,
        pad2square=False,
        group_by_length=False,
        dynamic_image_size=False,
        use_thumbnail=False,
        min_dynamic_patch=1,
        max_dynamic_patch=6,
        num_events=NIMAGENET_EVENTS,
        median_length=100000,
        representation="rgb",
        pad_frame_255=False,
        repeat_time=1,
        normalize_type="imagenet",
        random_seed=0,
    ):
        super(NImageNetClipDataset, self).__init__()
        self.ds_name = ds_name
        self.tokenizer = tokenizer
        self.template_name = template_name
        self.num_image_token = num_image_token
        logger.info(f"[Dataset] num_image_token: {num_image_token}")
        logger.info(f"[Dataset] dynamic_image_size: {dynamic_image_size}")
        logger.info(f"[Dataset] use_thumbnail: {use_thumbnail}")
        logger.info(
            f"[Dataset] min_dynamic_patch: {min_dynamic_patch}, max_dynamic_patch: {max_dynamic_patch}"
        )

        self.image_size = image_size
        self.is_train = is_train
        self.pad2square = pad2square

        self.num_events = num_events
        self.median_length = median_length
        self.representation = representation
        self.pad_frame_255 = pad_frame_255

        logger.info("Formatting inputs...Skip in lazy mode")
        assert meta["annotation"].endswith("jsonl"), f"annotation must be jsonl, but got {meta['annotation']}"

        with open(meta["annotation"], "r") as f:
            self.raw_data = f.readlines()
            if repeat_time < 1:
                self.raw_data = self.raw_data[: int(len(self.raw_data) * repeat_time)]
            if repeat_time > 1:
                assert isinstance(repeat_time, int)
                self.raw_data = self.raw_data * repeat_time

        self.rng = np.random.default_rng(seed=random_seed)
        self.rng.shuffle(self.raw_data)

        gc.collect()
        self.root = meta["root"]
        self.cached_data_dict = {}
        self.tcs_loader = tcs_loader
        self.group_by_length = group_by_length
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.min_dynamic_patch = min_dynamic_patch
        self.max_dynamic_patch = max_dynamic_patch
        self.normalize_type = normalize_type

        # If the precomputed length does not exist, roughly estimate the length of
        # each sample to improve the efficiency of group_by_length.
        if self.group_by_length:
            self.conv2length = {}  # Using a dictionary to speed up token length calculation
            self.length = []
            for data_item in self.raw_data:
                data_item = json.loads(data_item)
                if "length" in data_item:
                    token_length = data_item["length"]  # Use precomputed length if available
                else:
                    conversations = "\n".join([temp["value"] for temp in data_item["conversations"]])
                    str_length = len(conversations)
                    if str_length not in self.conv2length:
                        token_length = tokenizer(
                            conversations,
                            return_tensors="pt",
                            padding=False,
                            truncation=False,
                        ).input_ids.size(1)
                        self.conv2length[str_length] = token_length + num_image_token * (
                            max_dynamic_patch + use_thumbnail
                        )
                    else:
                        token_length = self.conv2length[str_length]
                self.length.append(token_length)
        gc.collect()

    def __len__(self):
        return len(self.raw_data)

    def get_preprocess_function(self):
        if self.template_name == "Hermes-2":
            preprocess_function = preprocess_mpt
        elif self.template_name == "internlm2-chat":
            preprocess_function = preprocess_internlm
        elif self.template_name == "phi3-chat":
            preprocess_function = preprocess_phi3
        else:
            preprocess_function = preprocess
        return preprocess_function

    def load_image(self, image_path):
        if self.tcs_loader is not None and "s3://" in image_path:
            return self.tcs_loader(image_path)
        return Image.open(image_path).convert("RGB")

    def get_image_path(self, image_path):
        if image_path.startswith("s3://"):  # for ceph
            image_path = self.root + image_path
        else:  # for local image
            image_path = os.path.join(self.root, image_path)
        return image_path

    def get_transform(self):
        transform = build_transform(
            is_train=self.is_train,
            input_size=self.image_size,
            pad2square=self.pad2square,
            normalize_type=self.normalize_type,
        )
        return transform

    def process_event_stream(self, data_item):
        event_stream_path = data_item["event"]
        # event
        raw_data = np.fromfile(event_stream_path, dtype=np.uint8)

        raw_data = np.int32(raw_data)
        all_y = raw_data[1::5]
        all_x = raw_data[0::5]
        all_p = (raw_data[2::5] & 128) >> 7  # bit 7
        all_ts = ((raw_data[2::5] & 127) << 16) | (raw_data[3::5] << 8) | (raw_data[4::5])
        events_stream = np.array([all_x, all_y, all_ts, all_p]).transpose()  # nx4,(x,y,t,p)

        real_n, _ = events_stream.shape  # events number
        real_num_frame = int(real_n / self.num_events)  # frame number
        events_stream, pad_flag = self.pad_event_stream(events_stream, median_length=self.median_length)
        N, _ = events_stream.shape  # events number

        num_frame = int(N / self.num_events)  # frame number

        all_frame = []
        for i in range(num_frame):
            if pad_flag and i > real_num_frame and self.pad_frame_255:
                all_frame.append(255 * np.ones((self.image_size, self.image_size, 3), dtype=np.float64))
            else:
                events_tmp = events_stream[
                    i * self.num_events : (i + 1) * self.num_events, :
                ]  # segment the events indo multi frames
                events_image = self.generate_color_event_image_EventCLIP(
                    events_tmp, (self.image_size, self.image_size), self.representation
                )
                all_frame.append(events_image)

        all_frame = np.array(all_frame)
        events_data = all_frame.transpose(0, 3, 1, 2)  # T,H,W,3 -> 3,T,H,W
        return torch.tensor(events_data)

    def pad_event_stream(self, event_stream, median_length=104815):
        """
        pad event stream along n dim with 0
        so that event streams in one batch have the same dimension
        """

        pad_flag = False
        (N, _) = event_stream.shape
        if N < median_length:
            n = median_length - N
            pad = np.ones((n, 4))
            event_stream = np.concatenate((event_stream, pad), axis=0)
            pad_flag = True
        else:
            event_stream = event_stream[:median_length, :]
        return event_stream, pad_flag

    def generate_event_image(self, events, shape, representation="gray_scale"):
        """
        Events: N x 4, where cols are x, y, t, polarity, and polarity is in {0,1}.
        x and y correspond to image coordinates u and v.
        """
        H, W = shape
        x, y, t, p = events.T
        x = x.astype(np.int32)
        y = y.astype(np.int32)

        w_event = x.max() + 1
        h_event = y.max() + 1
        img_pos = np.zeros((h_event * w_event,), dtype="float32")
        img_neg = np.zeros((h_event * w_event,), dtype="float32")
        np.add.at(img_pos, x[p == 1] + w_event * y[p == 1], 1)
        np.add.at(img_neg, x[p == 0] + w_event * y[p == 0], 1)

        if representation == "rgb":
            gray_scale = (
                1
                - (
                    img_pos.reshape((h_event, w_event, 1)) * [0, 255, 255]
                    + img_neg.reshape((h_event, w_event, 1)) * [255, 255, 0]
                )
                / 255
            )
        elif representation == "gray_scale":
            gray_scale = (
                1
                - (img_pos.reshape((h_event, w_event, 1)) + img_neg.reshape((h_event, w_event, 1)))
                * [127, 127, 127]
                / 255
            )

        gray_scale = np.clip(gray_scale, 0, 255)

        # scale
        scale = H * 1.0 / h_event
        scale2 = W * 1.0 / w_event
        gray_scale = cv2.resize(gray_scale, dsize=None, fx=scale2, fy=scale)
        return gray_scale

    def generate_color_event_image_EventCLIP(self, events, shape, representation="gray_scale", thresh=10.0):
        """EventCLIP image2event process"""

        # count the number of positive and negative events per pixel
        H, W = shape
        x, y, t, p = events.T
        w_event = int(x.max() + 1)
        h_event = int(y.max() + 1)

        if representation == "rgb":
            red = np.array([255, 0, 0], dtype=np.uint8)
            blue = np.array([0, 0, 255], dtype=np.uint8)
        else:
            red = np.array([127, 127, 127], dtype=np.uint8)
            blue = np.array([127, 127, 127], dtype=np.uint8)
        pos_x, pos_y = x[p > 0].astype(np.int64), y[p > 0].astype(np.int64)

        pos_count = np.bincount(pos_x + pos_y * w_event, minlength=h_event * w_event).reshape(
            h_event, w_event
        )
        neg_x, neg_y = x[p <= 0].astype(np.int64), y[p <= 0].astype(np.int64)
        neg_count = np.bincount(neg_x + neg_y * w_event, minlength=h_event * w_event).reshape(
            h_event, w_event
        )

        hist = np.stack([pos_count, neg_count], axis=-1)  # [H, W, 2]

        # remove hotpixels, i.e. pixels with event num > thresh * std + mean,
        mean = hist[hist > 0].mean()
        std = hist[hist > 0].std()
        hist[hist > thresh * std + mean] = 0
        # normalize
        hist = hist.astype(np.float64) / max(hist.max(), 1)  # [H, W, 2]

        # colorize
        cmap = np.stack([red, blue], axis=0).astype(np.float64)  # [2, 3]
        img = hist @ cmap  # [H, W, 3]

        weights = np.clip(hist.sum(-1, keepdims=True), a_min=0, a_max=1)
        background = np.ones_like(img) * 255.0
        img = img * weights + background * (1.0 - weights)

        # Change the image size to (H, W) by replacing the smaller part with 0 pixels
        img_resized = 255 * np.ones((H, W, 3), dtype=np.float32)

        current_height, current_width, _ = img.shape
        crop_top = max(current_height - H, 0) // 2
        crop_left = max(current_width - W, 0) // 2

        img_resized[: min(current_height, H), : min(current_width, W), :] = img[
            crop_top : crop_top + H, crop_left : crop_left + W, :
        ]

        return img_resized / 255.0

    def multi_modal_get_item(self, data_item, idx):
        transform = self.get_transform()

        data_item["conversations"][0]["value"] = data_item["conversations"][0]["value"].replace(
            "<video>", "<image>"
        )
        if "<image>" not in data_item["conversations"][0]["value"]:
            data_item["conversations"][0]["value"] = "<image>\n" + data_item["conversations"][0]["value"]

        image_path = self.get_image_path(data_item["image"])

        image = self.load_image(image_path)

        if self.dynamic_image_size:  # If dynamic image size is enabled, preprocess the image dynamically
            images = dynamic_preprocess(
                image,
                min_num=self.min_dynamic_patch,
                max_num=self.max_dynamic_patch,
                image_size=self.image_size,
                use_thumbnail=self.use_thumbnail,
            )
        else:  # Otherwise, use the original image as a single patch
            images = [image]

        # Apply the transformation to each image and stack the results into a tensor
        pixel_values = [transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)

        # Ensure that there is only one patch if dynamic image size is not enabled
        num_patches = pixel_values.size(0)
        if not self.dynamic_image_size:
            assert num_patches == 1, f"The number of patches should be 1, but got {num_patches}."

        preprocess_function = self.get_preprocess_function()

        event_values = self.process_event_stream(data_item)

        event_values = (
            event_values.mean(axis=0)
            .unsqueeze(0)
            .expand(pixel_values.shape[0], 3, self.image_size, self.image_size)
        )

        # sample positive caption
        pos_captions = [deepcopy(data_item["conversations"]) for _ in range(num_patches)]
        prefix = "summarize:"
        data_item["conversations"][1]["value"] = prefix + data_item["conversations"][1]["value"]
        summary_captions = [deepcopy(data_item["conversations"]) for _ in range(num_patches)]
        neg_captions = []
        for _ in range(num_patches):
            # Draw a different example without retrying the positive index.
            j = random.randrange(len(self.raw_data) - 1)
            if j >= idx:
                j += 1
            neg_data = json.loads(self.raw_data[j])
            neg_captions.append(deepcopy(neg_data["conversations"]))
        captions_all = pos_captions + summary_captions + neg_captions
        ret = preprocess_function(
            self.template_name,
            captions_all,
            self.tokenizer,
            [self.num_image_token * num_patches],
            ds_name=self.ds_name,
        )
        pos_captions, summary_captions, neg_captions = ret["input_ids"].chunk(3, dim=0)
        pos_captions_labels, summary_captions_labels, neg_captions_labels = ret["labels"].chunk(3, dim=0)

        image_ids = torch.tensor([data_item["image_id"] for _ in range(num_patches)]).to(pixel_values.device)

        ret = dict(
            input_ids=ret["input_ids"][0],
            labels=ret["labels"][0],
            attention_mask=ret["attention_mask"][0],
            pixel_values=pixel_values,
            event_values=event_values,
            pos_captions=pos_captions,
            pos_captions_labels=pos_captions_labels,
            summary_captions=summary_captions,
            summary_captions_labels=summary_captions_labels,
            neg_captions=neg_captions,
            neg_captions_labels=neg_captions_labels,
            image_flags=torch.tensor([1] * num_patches, dtype=torch.long),
            image_ids=image_ids,
        )
        return ret

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        if len(self.raw_data) < 2:
            raise ValueError("Contrastive training requires at least two examples.")
        i %= len(self.raw_data)
        return self.multi_modal_get_item(json.loads(self.raw_data[i]), i)
