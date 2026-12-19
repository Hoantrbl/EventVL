"""Shared training setup for EventVL and the optional contrastive baseline."""

import json
import logging
import os
import sys
import warnings
from pathlib import Path

import torch
import torch.distributed as dist
import transformers
from PIL import Image, ImageFile, PngImagePlugin
from transformers import AutoTokenizer, HfArgumentParser, Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils.logging import enable_default_handler, enable_explicit_format, set_verbosity

from eventvl.arguments import DataTrainingArguments, ModelArguments
from eventvl.data.build import build_datasets, build_datasets_clip
from eventvl.fewshot import NAMES, SHOTS, verify_selection
from internvl.dist_utils import init_dist
from internvl.model import validate_encoder_weights
from internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel
from internvl.patch import (
    concat_pad_data_collator,
    replace_llama_rmsnorm_with_fused_rmsnorm,
    replace_train_sampler,
)
from internvl.train.constants import (
    BOX_END_TOKEN,
    BOX_START_TOKEN,
    IMG_CONTEXT_TOKEN,
    IMG_END_TOKEN,
    IMG_START_TOKEN,
    QUAD_END_TOKEN,
    QUAD_START_TOKEN,
    REF_END_TOKEN,
    REF_START_TOKEN,
)
from internvl.train.dataset import Client, TCSLoader
from internvl.train.trainer_monkey_patch import replace_create_optimizer

replace_llama_rmsnorm_with_fused_rmsnorm()
replace_train_sampler()

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2**20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

os.environ["TOKENIZERS_PARALLELISM"] = "true"


def main(*, auxiliary_clip=False):
    """Train EventVL with the configured encoder and decoder freeze policy."""

    launcher = os.environ.get("LAUNCHER", "slurm")
    init_dist(launcher=launcher, backend="nccl")

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if training_args.should_log:
        transformers.utils.logging.set_verbosity_info()

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    set_verbosity(log_level)
    enable_default_handler()
    enable_explicit_format()

    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")

    last_checkpoint = None
    if (
        os.path.isdir(training_args.output_dir)
        and training_args.do_train
        and not training_args.overwrite_output_dir
    ):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )
    set_seed(training_args.seed)

    tokenizer_path = model_args.model_name_or_path or model_args.llm_path
    logger.info(f"Loading Tokenizer: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, add_eos_token=False, trust_remote_code=True, use_fast=False
    )

    tokenizer.tokenizer_path = tokenizer_path
    tokenizer.model_max_length = data_args.max_seq_length
    token_list = [
        IMG_START_TOKEN,
        IMG_END_TOKEN,
        IMG_CONTEXT_TOKEN,
        QUAD_START_TOKEN,
        QUAD_END_TOKEN,
        REF_START_TOKEN,
        REF_END_TOKEN,
        BOX_START_TOKEN,
        BOX_END_TOKEN,
    ]
    num_new_tokens = tokenizer.add_tokens(token_list, special_tokens=True)
    img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    tcs_loader = TCSLoader("~/petreloss.conf") if Client is not None else None

    logger.info("Loading InternVLChatModel...")
    config = InternVLChatConfig.from_pretrained(model_args.model_name_or_path)
    config.vision_config.drop_path_rate = model_args.drop_path_rate
    if config.llm_config.model_type == "internlm2":
        config.llm_config.attn_implementation = "flash_attention_2"  # for InternLM
        logger.info("Using flash_attention_2 for InternLM")
    else:
        config.llm_config._attn_implementation = "flash_attention_2"  # for LLaMA
        logger.info("Using flash_attention_2 for LLaMA")
    if model_args.temporal_encoding not in ("auto", "sinusoidal", "legacy"):
        raise ValueError("Invalid temporal encoding.")
    if model_args.temporal_encoding == "auto":
        config.temporal_encoding = (
            "sinusoidal" if model_args.init_event_encoder else getattr(config, "temporal_encoding", "legacy")
        )
    else:
        config.temporal_encoding = model_args.temporal_encoding
    manifest = Path(data_args.meta_path)
    if manifest.stem in {f"{n}-shot" for n in SHOTS}:
        config.few_shot = int(manifest.stem.split("-")[0])
        config.few_shot_hashes = {}
        declared = json.loads(manifest.read_text())
        for name, key in NAMES.items():
            path, entry = verify_selection(Path("."), config.few_shot, name)
            if Path(declared[key]["annotation"]).resolve() != path.resolve():
                raise ValueError("Few-shot training path differs from the validated split.")
            config.few_shot_hashes[name] = entry["sha256"]
    config.template = data_args.conv_style
    config.select_layer = model_args.vision_select_layer
    config.dynamic_image_size = data_args.dynamic_image_size
    config.use_thumbnail = data_args.use_thumbnail
    config.ps_version = model_args.ps_version
    config.min_dynamic_patch = data_args.min_dynamic_patch
    config.max_dynamic_patch = data_args.max_dynamic_patch
    if not auxiliary_clip:
        config.event_dynamic = data_args.event_dynamic
        config.event_pyramid = model_args.event_pyramid

    config.w_loss_e_t = model_args.w_loss_e_t
    config.w_loss_im_t = model_args.w_loss_im_t
    config.w_loss_e_im = model_args.w_loss_e_im
    config.w_loss_clip_e_t = model_args.w_loss_clip_e_t
    config.w_loss_clip_e_im = model_args.w_loss_clip_e_im
    config.train_clip_proj = model_args.train_clip_proj

    # Retain the InternVL model class for checkpoint compatibility.
    model, loading = InternVLChatModel.from_pretrained(
        model_args.model_name_or_path,
        output_loading_info=True,
        torch_dtype=torch.bfloat16,
        config=config,
        tokenizer=tokenizer,
    )

    validate_encoder_weights(loading, model_args.init_event_encoder)
    if model_args.init_event_encoder:
        model._initialize_event_model()
        logger.info("Initializing the event encoder from the vision encoder.")
    else:
        logger.info("Restoring the event encoder from the checkpoint.")

    model.img_context_token_id = img_context_token_id

    assert model.config.downsample_ratio == data_args.down_sample_ratio

    if model_args.mlp_path is not None:
        logger.info("Loading pretrained MLP projector...")
        state_dict = torch.load(model_args.mlp_path, map_location="cpu")
        message = model.mlp1.load_state_dict(state_dict)
        logger.info(message)
    logger.info("Finished")

    patch_size = model.config.vision_config.patch_size
    logger.info(f"model.config.force_image_size: {model.config.force_image_size}")
    logger.info(f"data_args.force_image_size: {data_args.force_image_size}")
    logger.info(f"model.config.vision_config.image_size: {model.config.vision_config.image_size}")
    logger.info(f"model.config.event_config.event_size: {model.config.event_config.image_size}")

    model.config.force_image_size = data_args.force_image_size
    model.num_image_token = int(
        (data_args.force_image_size // patch_size) ** 2 * (data_args.down_sample_ratio**2)
    )

    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        output_embeddings = model.language_model.get_output_embeddings().weight.data
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings[-num_new_tokens:] = output_embeddings_avg

        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)

    model.language_model.config.use_cache = False
    model.vision_model.gradient_checkpointing = True
    model.vision_model.encoder.gradient_checkpointing = True

    model.event_model.gradient_checkpointing = True
    model.event_model.encoder.gradient_checkpointing = True

    if model_args.grad_checkpoint:
        model.language_model._set_gradient_checkpointing()

    builder = build_datasets_clip if auxiliary_clip else build_datasets
    options = (
        {}
        if auxiliary_clip
        else dict(
            max_num_frame=data_args.max_num_frame,
            event_dynamic=data_args.event_dynamic,
            event_pyramid=model_args.event_pyramid,
        )
    )
    train_dataset = builder(
        data_args,
        tokenizer,
        tcs_loader,
        model,
        group_by_length=training_args.group_by_length,
        dynamic_image_size=data_args.dynamic_image_size,
        use_thumbnail=data_args.use_thumbnail,
        min_dynamic_patch=data_args.min_dynamic_patch,
        max_dynamic_patch=data_args.max_dynamic_patch,
        normalize_type=data_args.normalize_type,
        **options,
    )

    def _freeze_params(module):
        for param in module.parameters():
            param.requires_grad = False

    if model_args.freeze_backbone:
        _freeze_params(model.vision_model)

    if model_args.freeze_event:
        _freeze_params(model.event_model)

    if model_args.freeze_llm:
        model.language_model = model.language_model.eval()
        _freeze_params(model.language_model)

    if model_args.unfreeze_lm_head:
        model.language_model.get_output_embeddings().requires_grad_(True)

    if model_args.use_backbone_lora:
        model.wrap_backbone_lora(r=model_args.use_backbone_lora, lora_alpha=2 * model_args.use_backbone_lora)
        model.config.use_backbone_lora = model_args.use_backbone_lora

    if model_args.use_llm_lora:
        model.wrap_llm_lora(r=model_args.use_llm_lora, lora_alpha=2 * model_args.use_llm_lora)
        model.config.use_llm_lora = model_args.use_llm_lora

    if model_args.use_event_lora:
        model.wrap_event_lora(r=model_args.use_event_lora, lora_alpha=2 * model_args.use_event_lora)
        model.config.use_event_lora = model_args.use_event_lora

    if model_args.freeze_mlp:
        _freeze_params(model.mlp1)

    model._init_weights_clip()
    if not model_args.train_clip_proj:
        _freeze_params(model.clip_proj_im)
        _freeze_params(model.clip_proj_event)
        model.text_projection.requires_grad = False
        model.logit_scale_im2t.requires_grad = False
        model.logit_scale_e2t.requires_grad = False
        model.logit_scale_im2e.requires_grad = False

    if model_args.unfreeze_vit_layers != 0:
        layers = model.vision_model.encoder.layers[model_args.unfreeze_vit_layers :]
        for k, v in layers.named_parameters():
            logger.info(f"Unfreezing image ViT layer: {k}")
            v.requires_grad = True

    if model_args.unfreeze_event_layers != 0:
        layers = model.event_model.encoder.layers[model_args.unfreeze_event_layers :]
        for k, v in layers.named_parameters():
            logger.info(f"Unfreezing event ViT layer: {k}")
            v.requires_grad = True

    if dist.get_rank() == 0:
        for name, param in model.named_parameters():
            if param.requires_grad:
                logger.info(name)

    # set seed for torch dataloaders
    set_seed(training_args.seed)

    if model_args.use_custom_trainer:
        replace_create_optimizer()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=None,
        tokenizer=tokenizer,
        data_collator=concat_pad_data_collator,
    )

    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)

        if model.config.use_backbone_lora:
            model.vision_model.merge_and_unload()
            model.vision_model = model.vision_model.model
            model.config.use_backbone_lora = 0
        if model.config.use_llm_lora:
            model.language_model.merge_and_unload()
            model.language_model = model.language_model.model
            model.config.use_llm_lora = 0
        if model.config.use_event_lora:
            model.event_model.merge_and_unload()
            model.event_model = model.event_model.model
            model.config.use_event_lora = 0

        trainer.save_model()  # Saves the tokenizer too for easy upload

        metrics = train_result.metrics
        try:
            metrics["train_samples"] = len(train_dataset)
        except TypeError:
            metrics["train_samples"] = -1

        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

        if trainer.is_world_process_zero():
            for filename, args in (("model_args.json", model_args), ("data_args.json", data_args)):
                with open(os.path.join(training_args.output_dir, filename), "w") as stream:
                    json.dump(vars(args), stream, indent=4)
