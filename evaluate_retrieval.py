import argparse
import itertools
import json
import os
import random
from contextlib import suppress
from copy import deepcopy
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu
from PIL import Image
from tqdm import tqdm

from internvl.model import load_model_and_tokenizer
from internvl.train.dataset import build_transform, dynamic_preprocess, preprocess_internlm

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
            "data/Caltech/annotation/Caltech101-26b-caption-test.jsonl",
            "data/Caltech/annotation/Caltech101-26b-caption-test-gt.json",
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
}


def collate_fn(inputs):
    pixel_values = torch.cat([_["pixel_values"] for _ in inputs], dim=0)
    event_values = torch.cat([_["event_values"] for _ in inputs], dim=0)
    image_ids = [_["id"] for _ in inputs]
    captions = [_["caption"] for _ in inputs]
    num_patches_list = [_["num_patches"] for _ in inputs]

    return pixel_values, event_values, image_ids, captions, num_patches_list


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
        self.root = root
        self.prompt = prompt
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

        caption = self.images[idx]["caption"]

        return {
            "id": image_id,
            "pixel_values": pixel_values,
            "event_values": pixel_values,
            "caption": caption,
            "num_patches": pixel_values.size(0),
        }


class CaltechCaptionDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        name,
        root,
        annotation,
        prompt="summarize:",
        input_size=224,
        dynamic_image_size=False,
        use_thumbnail=False,
        max_num=6,
        num_events=20000,
        median_length=100000,
        representation="gray_scale",
        pad_frame_255=False,
    ):

        with open(annotation, "r") as f:
            self.raw_data = f.readlines()

        self.name = name
        self.root = root
        self.input_size = input_size
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.max_num = max_num
        self.transform = build_transform(is_train=False, input_size=input_size)

        self.num_events = num_events
        self.median_length = median_length
        self.representation = representation
        self.pad_frame_255 = pad_frame_255

        self.prompt = [
            {"from": "human", "value": "<image>\nProvide a one-sentence caption for the provided image."},
            {"from": "gpt", "value": ""},
        ]

    def __len__(self):
        return len(self.raw_data)

    def __getitem__(self, idx):
        idx = idx % len(self.raw_data)
        data_item = json.loads(self.raw_data[idx])
        image_path = data_item["image"]

        image = Image.open(image_path).convert("RGB")
        if self.dynamic_image_size:
            images = dynamic_preprocess(
                image, image_size=self.input_size, use_thumbnail=self.use_thumbnail, max_num=self.max_num
            )
        else:
            images = [image]
        pixel_values = [self.transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)

        event_values = self.process_event_stream(data_item)

        event_values = (
            event_values.mean(axis=0)
            .unsqueeze(0)
            .expand(pixel_values.shape[0], 3, self.input_size, self.input_size)
        )

        caption_list = []
        caption_temp = data_item["caption"]
        for i in range(len(caption_temp)):
            new_conversation = deepcopy(self.prompt)
            new_conversation[1]["value"] = new_conversation[1]["value"] + caption_temp[i]
            caption_list.append(new_conversation)

        # expand the pixel_values and event_values to the same size as the caption_list
        if len(pixel_values.shape) == 4 and pixel_values.shape[0] == 1:
            pixel_values = pixel_values.expand(
                len(caption_list), pixel_values.shape[1], pixel_values.shape[2], pixel_values.shape[3]
            )
            event_values = event_values.expand(
                len(caption_list), event_values.shape[1], event_values.shape[2], event_values.shape[3]
            )
            num_patches = pixel_values.size(0)
        else:
            raise NotImplementedError("The batch size of the image data should be 1")

        return {
            "id": data_item["image_id"],
            "pixel_values": pixel_values,
            "event_values": event_values,
            "caption": caption_list,
            "num_patches": num_patches,
        }

    def process_event_stream(self, data_item):
        event_stream_path = data_item["event"]
        # event
        raw_data = np.fromfile(open(event_stream_path, "rb"), dtype=np.uint8)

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
                all_frame.append(255 * np.ones((self.input_size, self.input_size, 3), dtype=np.float64))
            else:
                events_tmp = events_stream[
                    i * self.num_events : (i + 1) * self.num_events, :
                ]  # segment the events indo multi frames
                events_image = self.generate_color_event_image_EventCLIP(
                    events_tmp, (self.input_size, self.input_size), self.representation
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
        neg_x, neg_y = x[p < 0].astype(np.int64), y[p < 0].astype(np.int64)
        neg_count = np.bincount(neg_x + neg_y * w_event, minlength=h_event * w_event).reshape(
            h_event, w_event
        )

        hist = np.stack([pos_count, neg_count], axis=-1)  # [H, W, 2]

        # remove hotpixels, i.e. pixels with event num > thresh * std + mean，
        # target for reducing the noise by removing the hot pixels -- utilize the guassian distribution
        mean = hist[hist > 0].mean()
        std = hist[hist > 0].std()
        hist[hist > thresh * std + mean] = 0
        # normalize
        hist = hist.astype(np.float64) / hist.max()  # [H, W, 2]

        # colorize
        cmap = np.stack([red, blue], axis=0).astype(np.float64)  # [2, 3]
        img = hist @ cmap  # [H, W, 3]

        weights = np.clip(hist.sum(-1, keepdims=True), a_min=0, a_max=1)
        background = np.ones_like(img) * 255.0
        img = img * weights + background * (1.0 - weights)

        # Change the image size to (H, W) by replacing the smaller part with 0 pixels
        img_resized = 255 * np.ones((H, W, 3), dtype=np.float32)

        current_height, current_width, _ = img.shape
        crop_top = np.random.randint(0, max(current_height - H + 1, 1))
        crop_left = np.random.randint(0, max(current_width - W + 1, 1))

        img_resized[: min(current_height, H), : min(current_width, W), :] = img[
            crop_top : crop_top + H, crop_left : crop_left + W, :
        ]

        return img_resized / 255.0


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
        max_num_frame=12,  # for video data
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

    def load_video(self, video_path, bound=None, input_size=448, max_num=1, num_segments=32):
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
        num_patches = pixel_values.size(0)

        event_path = data_item["event"]

        event_list = self.load_video(event_path)

        event_values = [self.transform(event) for event in event_list]
        event_values = torch.stack(event_values)

        caption = data_item["conversations"][1]["value"]
        text = self.prompt + caption

        text = [text for i in range(num_patches)]

        return {
            "id": data_item["image_id"],
            "pixel_values": pixel_values,
            "event_values": event_values,
            "caption": text,
            "num_patches": num_patches,
        }


def recall_at_k(scores, positive_pairs, k):
    """
    Compute the recall at k for each sample
    :param scores: compability score between  text and image embeddings (nb texts, nb images)
    :param k: number of images to consider per text, for retrieval
    :param positive_pairs: boolean matrix of positive pairs (nb texts, nb images)
    :return: recall at k averaged over all texts
    """
    nb_texts, nb_images = scores.shape
    # for each text, sort according to image scores in decreasing order
    topk_indices = torch.topk(scores, k, dim=1)[1]
    # compute number of positives for each text
    nb_positive = positive_pairs.sum(dim=1)
    # nb_texts, k, nb_images
    topk_indices_onehot = torch.nn.functional.one_hot(topk_indices, num_classes=nb_images)
    # compute number of true positives
    positive_pairs_reshaped = positive_pairs.view(nb_texts, 1, nb_images)
    # a true positive means a positive among the topk
    nb_true_positive = (topk_indices_onehot * positive_pairs_reshaped).sum(dim=(1, 2))
    # compute recall at k
    recall_at_k = nb_true_positive / nb_positive
    return recall_at_k


def batchify(func, X, Y, batch_size, device, *args, **kwargs):
    results = []
    for start in range(0, len(X), batch_size):
        end = start + batch_size
        x = X[start:end].to(device)
        y = Y[start:end].to(device)
        result = func(x, y, *args, **kwargs).cpu()
        results.append(result)
    return torch.cat(results)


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


def evaluate_chat_model():
    prompt = "summarize:"
    print("prompt:", prompt)
    random.seed(args.seed)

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
            )
        elif ds_name == "DVS-Human":
            dataset = DVSHumanVideoDataset(
                name=ds_name,
                root=ds_collections[ds_name]["root"],
                annotation=annotation,
                prompt=prompt,
                input_size=image_size,
                dynamic_image_size=args.dynamic,
                use_thumbnail=use_thumbnail,
                max_num=args.max_num,
            )
        elif ds_name == "coco":
            dataset = CaptionDataset(
                name=ds_name,
                root=ds_collections[ds_name]["root"],
                annotation=annotation,
                prompt=prompt,
                input_size=image_size,
                dynamic_image_size=args.dynamic,
                use_thumbnail=use_thumbnail,
                max_num=args.max_num,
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
            collate_fn=partial(collate_fn),
        )
        amp = True
        autocast = torch.cuda.amp.autocast if amp else suppress
        captions = []
        length = len(dataloader)

        batch_images_emb_list = []
        # list of batch of events embedding
        batch_events_emb_list = []
        # list of batch of text embedding
        batch_texts_emb_vit_list = []
        batch_texts_emb_event_list = []
        # for each text, we collect the corresponding image index, as each image can have multiple corresponding texts
        texts_image_index = []
        for step, (pixel_values, event_values, ids, captions, num_patches_list) in tqdm(
            enumerate(dataloader), total=length
        ):
            pixel_values = pixel_values.to(torch.bfloat16).cuda()
            event_values = event_values.to(torch.bfloat16).cuda()
            captions_concat = [text for cap in captions for text in cap]
            ret = preprocess_internlm(
                "internlm2-chat",
                captions_concat,
                tokenizer,
                [model.num_image_token],
                group_by_length=False,
                ds_name="caltech",
            )

            # compute the embedding of images and texts
            with torch.no_grad(), autocast():
                batch_images_emb, vit_embeds = model.encode_image(pixel_values)
                batch_images_emb = F.normalize(batch_images_emb, dim=-1)
                batch_events_emb, event_embeds = model.encode_event(event_values)
                batch_events_emb = F.normalize(batch_events_emb, dim=-1)

                batch_texts_emb_vit = F.normalize(model.encode_text(ret, vit_embeds, tokenizer), dim=-1)
                batch_texts_emb_event = F.normalize(model.encode_text(ret, event_embeds, tokenizer), dim=-1)

            batch_images_emb_new = []
            batch_events_emb_new = []
            mark = 0
            for i in num_patches_list:
                batch_images_emb_new.append(batch_images_emb[mark])
                batch_events_emb_new.append(batch_events_emb[mark])
                mark += i

            batch_images_emb_new = torch.stack(batch_images_emb_new)
            batch_events_emb_new = torch.stack(batch_events_emb_new)

            batch_images_emb_list.append(batch_images_emb_new.cpu())
            batch_events_emb_list.append(batch_events_emb_new.cpu())

            batch_texts_emb_vit_list.append(batch_texts_emb_vit.cpu())
            batch_texts_emb_event_list.append(batch_texts_emb_event.cpu())

            texts_image_index.extend(ids[i] for i, cap in enumerate(captions) for _ in range(len(cap)))

        torch.distributed.barrier()

        world_size = torch.distributed.get_world_size()

        merged_images_emb = [None for _ in range(world_size)]
        merged_events_emb = [None for _ in range(world_size)]
        merged_texts_emb_vit = [None for _ in range(world_size)]
        merged_texts_emb_event = [None for _ in range(world_size)]
        merged_texts_image_index = [None for _ in range(world_size)]

        torch.distributed.all_gather_object(merged_images_emb, batch_images_emb_list)
        torch.distributed.all_gather_object(merged_events_emb, batch_events_emb_list)
        torch.distributed.all_gather_object(merged_texts_emb_vit, batch_texts_emb_vit_list)
        torch.distributed.all_gather_object(merged_texts_emb_event, batch_texts_emb_event_list)

        torch.distributed.all_gather_object(merged_texts_image_index, texts_image_index)

        merged_images_emb = [_ for _ in itertools.chain.from_iterable(merged_images_emb)]
        merged_events_emb = [_ for _ in itertools.chain.from_iterable(merged_events_emb)]
        merged_texts_emb_vit = [_ for _ in itertools.chain.from_iterable(merged_texts_emb_vit)]
        merged_texts_emb_event = [_ for _ in itertools.chain.from_iterable(merged_texts_emb_event)]

        merged_texts_image_index = [_ for _ in itertools.chain.from_iterable(merged_texts_image_index)]

        image_index_list = set(merged_texts_image_index)
        new_image_index_list = [i for i in range(len(set(merged_texts_image_index)))]
        map_new_index = dict(zip(image_index_list, new_image_index_list))

        reset_texts_image_index = []
        for i in merged_texts_image_index:
            reset_texts_image_index.append(torch.tensor(map_new_index[i]))

        """
        test code:

        images_emb = torch.cat(batch_images_emb_list)
        events_emb = torch.cat(batch_events_emb_list)
        texts_emb = torch.cat(batch_texts_emb_list)

        image_index_list = set(texts_image_index)
        new_image_index_list = [i for i in range(len(set(texts_image_index)))]
        map_new_index = dict(zip(image_index_list, new_image_index_list))

        reset_texts_image_index = []
        for i in texts_image_index:
            reset_texts_image_index.append(map_new_index[i])

        scores_t_ev = texts_emb @ events_emb.t()
        
        scores_im_ev = images_emb @ events_emb.t()
        
        batch_size = len(batch_images_emb_list[0])

        metrics = {}
        recall_k_list=[5]

        positive_pairs = torch.zeros_like(scores_t_ev, dtype=bool)
        positive_pairs[torch.arange(len(scores_t_ev)), reset_texts_image_index]

        """

        if torch.distributed.get_rank() == 0:
            # concatenate all embeddings
            images_emb = torch.cat(merged_images_emb)
            events_emb = torch.cat(merged_events_emb)

            texts_emb_vit = torch.cat(merged_texts_emb_vit)
            texts_emb_event = torch.cat(merged_texts_emb_event)

            # get the score for each text and image pair
            scores_t_im = texts_emb_vit @ images_emb.t()
            # get the score for each text and event pair
            scores_t_ev = texts_emb_event @ events_emb.t()
            # get the score for each image and event pair
            scores_im_ev = images_emb @ events_emb.t()

            batch_size = len(batch_images_emb_list[0])

            recall_k_list = [1, 5, 10, 20]

            # construct a the positive pair matrix, which tells whether each text-image pair is a positive or not
            positive_pairs = torch.zeros_like(scores_t_im, dtype=bool)
            positive_pairs[torch.arange(len(scores_t_im)), reset_texts_image_index] = True
            metrics = {}
            for recall_k in recall_k_list:
                # Note that recall_at_k computes **actual** recall i.e. nb_true_positive/nb_positives, where the number
                # of true positives, e.g. for text retrieval, is, for each image,  the number of retrieved texts matching that image among the top-k.
                # Also, the number of positives are the total number of texts matching the image in the dataset, as we have a set of captions
                # for each image, that number will be greater than 1 for text retrieval.
                # However, image/text retrieval recall@k, the way it is done in CLIP-like papers, is a bit different.
                # recall@k, in CLIP-like papers, is, for each image, either 1 or 0. It is 1 if atleast one text matches the image among the top-k.
                # so we can easily compute that using the actual recall, by checking whether there is at least one true positive,
                # which would be the case if the recall is greater than 0. One we compute the recal for each image (or text), we average
                # it over the dataset.
                metrics[f"image_retrieval_recall@{recall_k}"] = (
                    (batchify(recall_at_k, scores_t_im, positive_pairs, batch_size, "cuda", k=recall_k) > 0)
                    .float()
                    .mean()
                    .item()
                )
                metrics[f"text_retrieval_recall@{recall_k}"] = (
                    (
                        batchify(recall_at_k, scores_t_im.T, positive_pairs.T, batch_size, "cuda", k=recall_k)
                        > 0
                    )
                    .float()
                    .mean()
                    .item()
                )

            # construct a the positive pair matrix, which tells whether each text-image pair is a positive or not
            positive_pairs = torch.zeros_like(scores_t_ev, dtype=bool)
            positive_pairs[torch.arange(len(scores_t_ev)), reset_texts_image_index] = True

            # Note that recall_at_k computes **actual** recall i.e. nb_true_positive/nb_positives, where the number
            # of true positives, e.g. for text retrieval, is, for each image,  the number of retrieved texts matching that image among the top-k.
            # Also, the number of positives are the total number of texts matching the image in the dataset, as we have a set of captions
            # for each image, that number will be greater than 1 for text retrieval.
            # However, image/text retrieval recall@k, the way it is done in CLIP-like papers, is a bit different.
            # recall@k, in CLIP-like papers, is, for each image, either 1 or 0. It is 1 if atleast one text matches the image among the top-k.
            # so we can easily compute that using the actual recall, by checking whether there is at least one true positive,
            # which would be the case if the recall is greater than 0. One we compute the recal for each image (or text), we average
            # it over the dataset.
            for recall_k in recall_k_list:
                metrics[f"event_retrieval_text_recall@{recall_k}"] = (
                    (batchify(recall_at_k, scores_t_ev, positive_pairs, batch_size, "cuda", k=recall_k) > 0)
                    .float()
                    .mean()
                    .item()
                )
                metrics[f"text_retrieval_event_recall@{recall_k}"] = (
                    (
                        batchify(recall_at_k, scores_t_ev.T, positive_pairs.T, batch_size, "cuda", k=recall_k)
                        > 0
                    )
                    .float()
                    .mean()
                    .item()
                )

            e_im_index = torch.arange(len(images_emb)).cuda()
            positive_pairs = torch.zeros_like(scores_im_ev, dtype=bool)
            positive_pairs[torch.arange(len(scores_im_ev)), e_im_index] = True
            for recall_k in recall_k_list:
                metrics[f"event_retrieval_image_recall@{recall_k}"] = (
                    (batchify(recall_at_k, scores_im_ev, positive_pairs, batch_size, "cuda", k=recall_k) > 0)
                    .float()
                    .mean()
                    .item()
                )
                metrics[f"image_retrieval_event_recall@{recall_k}"] = (
                    (
                        batchify(
                            recall_at_k, scores_im_ev.T, positive_pairs.T, batch_size, "cuda", k=recall_k
                        )
                        > 0
                    )
                    .float()
                    .mean()
                    .item()
                )

            out_path = "_".join(args.checkpoint.split("/")[-2:])
            writer = open(os.path.join(args.out_dir, f"{out_path}.txt"), "a")
            print(f"write results to file {os.path.join(args.out_dir, f'{out_path}.txt')}")
            for item in metrics:
                print(item, metrics[item])
                writer.write(f"{item}: {metrics[item]}\n")
            writer.close()

        torch.distributed.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--datasets", type=str, default="coco,flickr30k,nocaps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out-dir", type=str, default="results_retrieval")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--max-num", type=int, default=6)
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--origin", action="store_true")

    args = parser.parse_args()

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    args.datasets = args.datasets.split(",")
    print("datasets:", args.datasets)
    # assert args.batch_size == 1, 'Only batch size 1 is supported'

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

    evaluate_chat_model()
