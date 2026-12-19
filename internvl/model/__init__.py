import math

import torch
from transformers import AutoTokenizer

from internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel


def split_model(num_layers, vit_alpha=0.5):
    device_map = {}
    world_size = torch.cuda.device_count()
    # Since the first GPU will be used for ViT, treat it as half a GPU.
    num_layers_per_gpu = math.ceil(num_layers / (world_size - vit_alpha))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * (1 - vit_alpha))
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f"language_model.model.layers.{layer_cnt}"] = i
            layer_cnt += 1
    device_map["vision_model"] = 0
    device_map["event_model"] = 0
    device_map["mlp1"] = 0
    device_map["language_model.model.tok_embeddings"] = 0
    device_map["language_model.model.embed_tokens"] = 0
    device_map["language_model.output"] = 0
    device_map["language_model.model.norm"] = 0
    device_map["language_model.lm_head"] = 0
    device_map[f"language_model.model.layers.{num_layers - 1}"] = 0

    return device_map


def validate_encoder_weights(loading, initialize=False):
    """Prevent an incomplete encoder from silently starting with random weights."""
    prefixes = ("vision_model.",) if initialize else ("vision_model.", "event_model.")
    missing = [key for key in loading["missing_keys"] if key.startswith(prefixes)]
    if missing or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise ValueError(f"Incomplete checkpoint. Missing encoder parameters: {missing[:5]}")


def load_model_and_tokenizer(args):
    if args.auto:
        config = InternVLChatConfig.from_pretrained(args.checkpoint)
        num_hidden_layers = config.llm_config.num_hidden_layers
        device_map = split_model(num_hidden_layers)
    kwargs = {"device_map": device_map} if args.auto else {}

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True, use_fast=False)
    model, loading = InternVLChatModel.from_pretrained(
        args.checkpoint,
        output_loading_info=True,
        torch_dtype=torch.bfloat16,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        low_cpu_mem_usage=False,
        **kwargs,
    )
    validate_encoder_weights(loading, args.origin)
    if args.origin:
        model._initialize_event_model()
    if args.event_pyramid:
        model.config.event_pyramid = True
    else:
        model.config.event_pyramid = False
    if not args.load_in_8bit and not args.load_in_4bit and not args.auto:
        model = model.cuda()
    model.eval()
    return model, tokenizer


def load_model_and_tokenizer_clip(args):
    if args.auto:
        config = InternVLChatConfig.from_pretrained(args.checkpoint)
        num_hidden_layers = config.llm_config.num_hidden_layers
        device_map = split_model(num_hidden_layers)
    kwargs = {"device_map": device_map} if args.auto else {}
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, trust_remote_code=True, use_fast=False, pad_token="<unk>", add_eos_token=True
    )
    model = InternVLChatModel.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.bfloat16,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        low_cpu_mem_usage=False,
        **kwargs,
    )
    if args.origin:
        model._initialize_event_model()
    if not args.load_in_8bit and not args.load_in_4bit and not args.auto:
        model = model.cuda()
    model.eval()
    return model, tokenizer
