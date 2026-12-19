"""Build the datasets and sampling weights selected by a training manifest."""

import json
import logging
import math
import os
import warnings

from PIL import Image, ImageFile, PngImagePlugin

from eventvl.data.dsec import DSECDataset
from eventvl.data.dvs_human import DVSHumanVideoClipDataset, DVSHumanVideoDataset
from eventvl.data.hardvs import HARDVSVideoClipDataset, HARDVSVideoDataset
from eventvl.data.ncaltech101 import NCaltech101ClipDataset, NCaltech101Dataset
from eventvl.data.nimagenet import NImageNetDataset
from internvl.train.dataset import ConcatDataset, WeightedConcatDataset

IGNORE_INDEX = -100
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2**20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

os.environ["TOKENIZERS_PARALLELISM"] = "true"


def build_datasets(
    data_args,
    tokenizer,
    tcs_loader,
    model,
    max_num_frame=14,
    group_by_length=False,
    dynamic_image_size=False,
    use_thumbnail=False,
    min_dynamic_patch=1,
    max_dynamic_patch=6,
    normalize_type="imagenet",
    event_dynamic=False,
    event_pyramid=False,
):
    datasets = []
    weights = []
    ds_collections = json.loads(open(data_args.meta_path).read())
    for ds_idx, ds_name in enumerate(ds_collections.keys()):
        repeat_time = ds_collections[ds_name]["repeat_time"]
        if "weight" in ds_collections[ds_name]:
            weights.append(ds_collections[ds_name]["weight"])
            logger.info(f"weight is set to {ds_collections[ds_name]['weight']} according to the meta file")
        else:
            weights.append(1.0)

        if "max_dynamic_patch" in ds_collections[ds_name]:
            max_num = ds_collections[ds_name]["max_dynamic_patch"]
            logger.info(f"max_dynamic_patch is set to {max_num} according to the meta file")
        else:
            max_num = max_dynamic_patch
        if ds_name == "DVS-Human-video-caption":
            dataset = DVSHumanVideoDataset(
                data_args.conv_style,
                ds_collections[ds_name],
                tokenizer,
                tcs_loader,
                ds_name=ds_name,
                num_image_token=model.num_image_token,
                image_size=data_args.force_image_size,
                is_train=ds_collections[ds_name]["data_augment"],
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=dynamic_image_size,
                use_thumbnail=use_thumbnail,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=max_num,
                repeat_time=repeat_time,
                normalize_type=normalize_type,
                random_seed=ds_idx,
            )
        elif ds_name == "caltech-train-caption":
            dataset = NCaltech101Dataset(
                data_args.conv_style,
                ds_collections[ds_name],
                tokenizer,
                tcs_loader,
                ds_name=ds_name,
                num_image_token=model.num_image_token,
                image_size=data_args.force_image_size,
                is_train=ds_collections[ds_name]["data_augment"],
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=dynamic_image_size,
                use_thumbnail=use_thumbnail,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=max_num,
                repeat_time=repeat_time,
                normalize_type=normalize_type,
                random_seed=ds_idx,
                event_dynamic=event_dynamic,
                event_pyramid=event_pyramid,
            )
        elif ds_name in ("HARDVS-caption", "HARDVS-QA"):
            dataset = HARDVSVideoDataset(
                data_args.conv_style,
                ds_collections[ds_name],
                tokenizer,
                tcs_loader,
                ds_name=ds_name,
                num_image_token=model.num_image_token,
                image_size=data_args.force_image_size,
                is_train=ds_collections[ds_name]["data_augment"],
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=dynamic_image_size,
                use_thumbnail=use_thumbnail,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=max_num,
                repeat_time=repeat_time,
                normalize_type=normalize_type,
                random_seed=ds_idx,
                max_num_frame=max_num_frame,
            )
        elif ds_name in ("dsec", "dsec-QA"):
            dataset = DSECDataset(
                data_args.conv_style,
                ds_collections[ds_name],
                tokenizer,
                tcs_loader,
                ds_name=ds_name,
                num_image_token=model.num_image_token,
                image_size=data_args.force_image_size,
                is_train=ds_collections[ds_name]["data_augment"],
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=dynamic_image_size,
                use_thumbnail=use_thumbnail,
                repeat_time=repeat_time,
                normalize_type=normalize_type,
                random_seed=ds_idx,
                max_num_frame=max_num_frame,
            )
        elif ds_name in ("nimagenet-caption", "nimagenet-QA"):
            dataset = NImageNetDataset(
                data_args.conv_style,
                ds_collections[ds_name],
                tokenizer,
                tcs_loader,
                ds_name=ds_name,
                num_image_token=model.num_image_token,
                image_size=data_args.force_image_size,
                is_train=ds_collections[ds_name]["data_augment"],
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=dynamic_image_size,
                use_thumbnail=use_thumbnail,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=max_num,
                repeat_time=repeat_time,
                normalize_type=normalize_type,
                random_seed=ds_idx,
                event_dynamic=event_dynamic,
                event_pyramid=event_pyramid,
            )
        else:
            assert False, "We can't find the dataset setting - " + ds_name

        logger.info(f"Add dataset: {ds_name} with length: {len(dataset)}")
        datasets.append(dataset)
    if data_args.use_data_resampling:
        train_dataset = WeightedConcatDataset(datasets, weights)
    else:
        train_dataset = ConcatDataset(datasets)
    return train_dataset


def build_datasets_clip(
    data_args,
    tokenizer,
    tcs_loader,
    model,
    group_by_length=False,
    dynamic_image_size=False,
    use_thumbnail=False,
    min_dynamic_patch=1,
    max_dynamic_patch=6,
    normalize_type="imagenet",
):
    datasets = []
    lengths = []
    ds_collections = json.loads(open(data_args.meta_path).read())
    for ds_idx, ds_name in enumerate(ds_collections.keys()):
        repeat_time = ds_collections[ds_name]["repeat_time"]
        if "max_dynamic_patch" in ds_collections[ds_name]:
            max_num = ds_collections[ds_name]["max_dynamic_patch"]
            logger.info(f"max_dynamic_patch is set to {max_num} according to the meta file")
        else:
            max_num = max_dynamic_patch
        if ds_name == "DVS-Human-video-caption":
            dataset = DVSHumanVideoClipDataset(
                data_args.conv_style,
                ds_collections[ds_name],
                tokenizer,
                tcs_loader,
                ds_name=ds_name,
                num_image_token=model.num_image_token,
                image_size=data_args.force_image_size,
                is_train=ds_collections[ds_name]["data_augment"],
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=dynamic_image_size,
                use_thumbnail=use_thumbnail,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=max_num,
                repeat_time=repeat_time,
                normalize_type=normalize_type,
                random_seed=ds_idx,
            )
        elif ds_name == "caltech-train-caption":
            dataset = NCaltech101ClipDataset(
                data_args.conv_style,
                ds_collections[ds_name],
                tokenizer,
                tcs_loader,
                ds_name=ds_name,
                num_image_token=model.num_image_token,
                image_size=data_args.force_image_size,
                is_train=ds_collections[ds_name]["data_augment"],
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=dynamic_image_size,
                use_thumbnail=use_thumbnail,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=max_num,
                repeat_time=repeat_time,
                normalize_type=normalize_type,
                random_seed=ds_idx,
            )
        elif ds_name == "HARDVS-caption":
            dataset = HARDVSVideoClipDataset(
                data_args.conv_style,
                ds_collections[ds_name],
                tokenizer,
                tcs_loader,
                ds_name=ds_name,
                num_image_token=model.num_image_token,
                image_size=data_args.force_image_size,
                is_train=ds_collections[ds_name]["data_augment"],
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=dynamic_image_size,
                use_thumbnail=use_thumbnail,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=max_num,
                repeat_time=repeat_time,
                normalize_type=normalize_type,
                random_seed=ds_idx,
            )
        else:
            assert False, "We can't find the dataset setting - " + ds_name

        logger.info(f"Add dataset: {ds_name} with length: {len(dataset)}")
        datasets.append(dataset)
        if data_args.use_data_resampling:
            lengths.append(math.sqrt(len(dataset)))
        else:
            lengths.append(len(dataset))
    if data_args.use_data_resampling:
        total_length = sum(lengths)
        weights = [1.0 - l / total_length for l in lengths]
        train_dataset = WeightedConcatDataset(datasets, weights)
    else:
        train_dataset = ConcatDataset(datasets)
    return train_dataset
