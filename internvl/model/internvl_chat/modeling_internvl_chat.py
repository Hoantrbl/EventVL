# InternVL
# Copyright (c) 2024 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
import warnings
from dataclasses import dataclass
from functools import partial
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import torch.distributed as dist
import torch.distributed.nn
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from peft import LoraConfig, get_peft_model
from timm.models.layers import DropPath
from torch import nn
from transformers import GenerationConfig, LlamaForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import ModelOutput, logging

from eventvl.alignment import eventvl_loss
from eventvl.crossentropy import CrossEntropy
from eventvl.esr import TEMPORAL_VIEWS, encode_views
from internvl.conversation import get_conv_template
from internvl.model.internlm2.modeling_internlm2 import InternLM2ForCausalLM

from .configuration_internvl_chat import InternVLChatConfig
from .modeling_intern_vit import InternVisionModel

logger = logging.get_logger(__name__)


def version_cmp(v1, v2, op="eq"):
    import operator

    from packaging import version

    op_func = getattr(operator, op)
    return op_func(version.parse(v1), version.parse(v2))


class GatherLayer(torch.autograd.Function):
    """Gather tensors from all process, supporting backward propagation."""

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        output = [torch.zeros_like(input) for _ in range(dist.get_world_size())]
        dist.all_gather(output, input, async_op=False)
        return torch.stack(output, 0)

    @staticmethod
    def backward(ctx, grads):
        (input,) = ctx.saved_tensors
        dist.all_reduce(grads)
        grad_out = torch.zeros_like(input)
        grad_out[:] = grads[dist.get_rank()]
        return grad_out


@dataclass
class InternVLModelOutput(ModelOutput):
    """
    Class defining the outputs of [`InternVLModelOutput`].
    """

    loss: Optional[torch.FloatTensor] = None
    loss_itc: Optional[torch.FloatTensor] = None
    loss_etc: Optional[torch.FloatTensor] = None
    loss_im_event_match: Optional[torch.FloatTensor] = None

    def to_tuple(self) -> Tuple[Any]:
        return tuple(
            self[k] if k not in ["loss", "loss_im", "loss_event"] else getattr(self, k).to_tuple()
            for k in self.keys()
        )


class InternVLChatModel(PreTrainedModel):
    config_class = InternVLChatConfig
    main_input_name = "pixel_values"
    _no_split_modules = [
        "InternVisionModel",
        "LlamaDecoderLayer",
        "InternLM2DecoderLayer",
        "Phi3DecoderLayer",
        "Qwen2DecoderLayer",
    ]
    _supports_flash_attn_2 = True

    def __init__(
        self,
        config: InternVLChatConfig,
        vision_model=None,
        event_model=None,
        language_model=None,
        tokenizer=None,
        clip_embed_dim=768,
    ):
        super().__init__(config)

        assert version_cmp(transformers.__version__, "4.37.0", "ge")
        image_size = config.force_image_size or config.vision_config.image_size
        patch_size = config.vision_config.patch_size
        self.patch_size = patch_size
        self.select_layer = config.select_layer
        self.template = config.template
        self.num_image_token = int((image_size // patch_size) ** 2 * (config.downsample_ratio**2))
        self.downsample_ratio = config.downsample_ratio
        self.ps_version = config.ps_version
        self.llm_arch_name = config.llm_config.architectures[0]

        logger.info(f"num_image_token: {self.num_image_token}")
        logger.info(f"ps_version: {self.ps_version}")

        # load the vision model
        if vision_model is not None:
            self.vision_model = vision_model
        else:
            self.vision_model = InternVisionModel(config.vision_config)

        if event_model is not None:
            self.event_model = event_model
        else:
            self.event_model = InternVisionModel(
                config.event_config
            )  # utilized torch._load_from_state_dict for loading the checkpoint

        # load the llm model
        if language_model is not None:
            self.language_model = language_model
        else:
            if config.llm_config.architectures[0] == "LlamaForCausalLM":
                self.language_model = LlamaForCausalLM(config.llm_config)
            elif config.llm_config.architectures[0] == "InternLM2ForCausalLM":
                self.language_model = InternLM2ForCausalLM(config.llm_config)
            else:
                raise NotImplementedError(f"{config.llm_config.architectures[0]} is not implemented.")

        vit_hidden_size = config.vision_config.hidden_size
        llm_hidden_size = config.llm_config.hidden_size

        self.tokenizer = tokenizer

        # for image finetune
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size * int(1 / self.downsample_ratio) ** 2),
            nn.Linear(vit_hidden_size * int(1 / self.downsample_ratio) ** 2, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )

        self.text_projection = nn.Parameter(torch.empty(llm_hidden_size, clip_embed_dim))
        self.clip_proj_im = AttentionPoolingBlock(
            dim=llm_hidden_size,
            num_heads=16,
            qkv_bias=True,
            qk_scale=None,
            drop=0.0,
            attn_drop=0.0,
            norm_layer=partial(nn.LayerNorm, eps=1e-5),
            out_dim=clip_embed_dim,
        )
        self.clip_proj_event = AttentionPoolingBlock(
            dim=llm_hidden_size,
            num_heads=16,
            qkv_bias=True,
            qk_scale=None,
            drop=0.0,
            attn_drop=0.0,
            norm_layer=partial(nn.LayerNorm, eps=1e-5),
            out_dim=clip_embed_dim,
        )
        self.logit_scale_im2t = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))  # trainable parameter
        self.logit_scale_e2t = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))  # trainable parameter
        self.logit_scale_im2e = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))  # trainable parameter

        self.img_context_token_id = None
        self.conv_template = get_conv_template(self.template)  # prompt template
        if hasattr(config, "system_message"):
            self.system_message = config.system_message
        else:
            self.system_message = self.conv_template.system_message  # prompt template
        self.num_samples = 0

        if config.use_backbone_lora:
            self.wrap_backbone_lora(r=config.use_backbone_lora, lora_alpha=2 * config.use_backbone_lora)

        if config.use_llm_lora:
            self.wrap_llm_lora(r=config.use_llm_lora, lora_alpha=2 * config.use_llm_lora)

        if config.use_event_lora:  # need to check
            self.wrap_event_lora(r=config.use_event_lora, lora_alpha=2 * config.use_event_lora)

    def _init_weights_clip(self):
        nn.init.xavier_uniform_(self.text_projection)
        # Initialize the weights of the module
        self._initialize_weights_module(self.clip_proj_im)
        self._initialize_weights_module(self.clip_proj_event)

    def _initialize_weights_module(self, layers):
        for m in layers.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def _initialize_event_model(self):

        self.event_model.load_state_dict(self.vision_model.state_dict(), strict=True)

    def wrap_event_lora(self, r=128, lora_alpha=256, lora_dropout=0.05):
        lora_config = LoraConfig(
            r=r,
            target_modules=["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"],
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        self.event_model = get_peft_model(self.event_model, lora_config)  # all things are packed well.
        self.event_model.print_trainable_parameters()

    # It can utilize as the event encoder finetune
    def wrap_backbone_lora(self, r=128, lora_alpha=256, lora_dropout=0.05):
        lora_config = LoraConfig(
            r=r,
            target_modules=["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"],
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        self.vision_model = get_peft_model(self.vision_model, lora_config)  # all things are packed well.
        self.vision_model.print_trainable_parameters()

    def wrap_llm_lora(self, r=128, lora_alpha=256, lora_dropout=0.05):
        # Determine the target modules based on the architecture of the language model
        if self.llm_arch_name == "InternLM2ForCausalLM":  # utilize this module
            target_modules = [
                "attention.wqkv",
                "attention.wo",
                "feed_forward.w1",
                "feed_forward.w2",
                "feed_forward.w3",
            ]
        elif self.llm_arch_name == "Phi3ForCausalLM":
            target_modules = ["mlp.down_proj", "mlp.gate_up_proj", "self_attn.o_proj", "self_attn.qkv_proj"]
        elif self.llm_arch_name in ["Qwen2ForCausalLM", "LlamaForCausalLM"]:
            target_modules = [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.down_proj",
                "mlp.up_proj",
            ]
        else:
            raise NotImplementedError
        lora_config = LoraConfig(
            r=r,  # Rank of the low-rank matrices
            target_modules=target_modules,  # Need to check in the base model to decide which modules need to low-ranked
            lora_alpha=lora_alpha,  # Similar to learning rate
            lora_dropout=lora_dropout,  # Similar to dropout in neural networks
            task_type="CAUSAL_LM",
        )
        self.language_model = get_peft_model(self.language_model, lora_config)
        self.language_model.enable_input_require_grads()
        self.language_model.print_trainable_parameters()

    def forward(
        self,
        pixel_values: torch.FloatTensor,
        event_values: torch.FloatTensor,
        pos_captions: Optional[List[torch.Tensor]] = None,
        summary_captions: Optional[List[torch.Tensor]] = None,
        neg_captions: Optional[List[torch.Tensor]] = None,
        pos_captions_labels: Optional[List[torch.Tensor]] = None,
        summary_captions_labels: Optional[List[torch.Tensor]] = None,
        neg_captions_labels: Optional[List[torch.Tensor]] = None,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_flags: Optional[torch.LongTensor] = None,
        image_ids: Optional[List[torch.LongTensor]] = None,
        dynamic_patch: Optional[torch.Tensor] = None,
        need_select: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        image_flags = image_flags.reshape(-1)

        if self.config.train_clip_proj:
            image_embeds = self.extract_feature(pixel_values)
            image_embeds = image_embeds[image_flags == 1]
            backbone_embeds = self.clip_proj_im(image_embeds)

            event_embeds = self.extract_event_feature(event_values)

            input_ids = torch.cat([neg_captions, pos_captions, summary_captions], dim=0).to(
                image_embeds.device
            )  # [3 * batch_size, seq_len]

            attention_mask = input_ids.ne(self.tokenizer.pad_token_id)
            input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

            B, N, C = input_embeds.shape

            input_embeds = input_embeds.reshape(B * N, C)
            input_ids = input_ids.reshape(B * N)
            selected = input_ids == self.img_context_token_id

            input_embeds_im = input_embeds.clone()
            input_embeds_im[selected] = input_embeds_im[selected] * 0.0 + image_embeds.repeat(
                3, 1, 1
            ).reshape(-1, C)
            input_embeds_im = input_embeds_im.reshape(B, N, C)

            outputs = self.language_model.model(
                inputs_embeds=input_embeds_im,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )[0]

            first_non_negative_100_positions = (labels != -100).int().argmax(dim=1)
            input_ids = input_ids.reshape(B, N)
            first_92544_positions = (input_ids == 92544).int().argmax(dim=1)

            if (
                len(set(first_non_negative_100_positions.cpu().numpy())) != 1
                or len(set(first_92544_positions.cpu().numpy())) != 1
            ):
                raise AssertionError("Embedding split wrong!!")

            text_embeds_padding = outputs[:, first_non_negative_100_positions[0] - 1 :, :]

            _, _, text_itc = text_embeds_padding.chunk(3, dim=0)

            text_itc = text_itc.mean(axis=1)
            text_itc = text_itc @ self.text_projection

            backbone_embeds = backbone_embeds / backbone_embeds.norm(dim=1, keepdim=True)
            text_itc = text_itc / text_itc.norm(dim=1, keepdim=True)
            image_ids = image_ids.view(-1, 1)

            backbone_embeds_all = GatherLayer.apply(backbone_embeds).flatten(0, 1)
            text_itc_all = GatherLayer.apply(text_itc).flatten(0, 1)
            image_ids_all = GatherLayer.apply(image_ids).flatten(0, 1)

            # cosine similarity as logits
            logit_scale_im2t = self.logit_scale_im2t.exp()
            backbone_i2t = logit_scale_im2t * (backbone_embeds @ text_itc_all.t())
            backbone_t2i = logit_scale_im2t * (text_itc @ backbone_embeds_all.t())

            pos_idx = torch.eq(image_ids, image_ids_all.t()).float()
            sim_targets = pos_idx / pos_idx.sum(1, keepdim=True)

            loss_backbone_t2i = -torch.sum(F.log_softmax(backbone_t2i, dim=1) * sim_targets, dim=1).mean()
            loss_backbone_i2t = -torch.sum(F.log_softmax(backbone_i2t, dim=1) * sim_targets, dim=1).mean()
            loss_itc = (loss_backbone_t2i + loss_backbone_i2t) / 2

            backbone_event_embeds = self.clip_proj_event(event_embeds)
            input_embeds_event = input_embeds.clone()
            input_ids = input_ids.reshape(B * N)
            selected = input_ids == self.img_context_token_id
            input_embeds_event[selected] = input_embeds_event[selected] * 0.0 + event_embeds.repeat(
                3, 1, 1
            ).reshape(-1, C)
            input_embeds_event = input_embeds_event.reshape(B, N, C)

            outputs_event = self.language_model.model(
                inputs_embeds=input_embeds_event,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )[0]

            text_embeds_padding = outputs_event[:, first_non_negative_100_positions[0] - 1 :, :]

            _, _, text_etc = text_embeds_padding.chunk(3, dim=0)

            text_etc = text_etc.mean(axis=1)
            text_etc = text_etc @ self.text_projection

            backbone_event_embeds = backbone_event_embeds / backbone_event_embeds.norm(dim=1, keepdim=True)
            text_etc = text_etc / text_etc.norm(dim=1, keepdim=True)

            backbone_event_embeds_all = GatherLayer.apply(backbone_event_embeds).flatten(0, 1)
            text_etc_all = GatherLayer.apply(text_etc).flatten(0, 1)

            logit_scale_e2t = self.logit_scale_e2t.exp()
            backbone_e2t = logit_scale_e2t * (backbone_event_embeds @ text_etc_all.t())
            backbone_t2e = logit_scale_e2t * (text_etc @ backbone_event_embeds_all.t())

            loss_backbone_t2e = -torch.sum(F.log_softmax(backbone_t2e, dim=1) * sim_targets, dim=1).mean()
            loss_backbone_e2t = -torch.sum(F.log_softmax(backbone_e2t, dim=1) * sim_targets, dim=1).mean()
            loss_etc = (loss_backbone_t2e + loss_backbone_e2t) / 2

            logit_scale_im2e = self.logit_scale_im2e.exp()
            logtis_im2event = logit_scale_im2e * (backbone_embeds @ backbone_event_embeds_all.t())
            logits_event2img = logit_scale_im2e * (backbone_event_embeds @ backbone_embeds_all.t())

            loss_iec = -torch.sum(F.log_softmax(logtis_im2event, dim=1) * sim_targets, dim=1).mean()
            loss_eci = -torch.sum(F.log_softmax(logits_event2img, dim=1) * sim_targets, dim=1).mean()
            loss_event_image = (loss_iec + loss_eci) / 2

            loss = loss_itc + loss_etc + loss_event_image

            if dist.get_rank() == 0:
                print(
                    f"loss: {loss.item()}, loss_itc: {loss_itc.item()}, loss_etc: {loss_etc.item()}, "
                    f"loss_im_event_match: {loss_event_image.item()}",
                    "\n",
                )

            return InternVLModelOutput(
                loss=loss,
                loss_itc=loss_itc.detach(),
                loss_etc=loss_etc.detach(),
                loss_im_event_match=loss_event_image.detach(),
            )

        else:
            input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

            vit_embeds = self.extract_feature(pixel_values)
            vit_embeds = vit_embeds[image_flags == 1]
            vit_batch_size = pixel_values.shape[0]

            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)

            if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
                print(
                    f"dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}"
                )

            event_embeds = self.extract_event_feature(
                event_values, patch_counts=dynamic_patch, use_esr=need_select
            )
            if event_embeds.shape != vit_embeds.shape:
                raise ValueError("Event and image spatial tokens must align for DSA.")

            input_ids = input_ids.reshape(B * N)
            selected = input_ids == self.img_context_token_id

            if int(selected.sum()) != event_embeds.numel() // C:
                raise ValueError("Prompt image slots do not match aligned visual tokens.")
            input_embeds_w_im = input_embeds.clone()
            input_embeds_w_im[selected] = (
                ((event_embeds + vit_embeds) / 2).reshape(-1, C).to(input_embeds.dtype)
            )

            input_embeds_w_im = input_embeds_w_im.reshape(B, N, C)
            outputs_w_im = self.language_model(
                inputs_embeds=input_embeds_w_im,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            logits_w_im = outputs_w_im.logits

            # Event-only language objective (Eq. 3).
            input_embeds[selected] = event_embeds.reshape(-1, C).to(input_embeds.dtype)
            input_embeds = input_embeds.reshape(B, N, C)
            outputs = self.language_model(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            logits = outputs.logits

            # alignment for event and text:
            loss = None
            if labels is not None:
                # Shift so that tokens < n predict n
                shift_logits = logits[..., :-1, :].contiguous()
                shift_logits_w_im = logits_w_im[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                # Flatten the tokens
                shift_logits = shift_logits.view(-1, self.language_model.config.vocab_size)
                shift_logits_w_im = shift_logits_w_im.view(-1, self.language_model.config.vocab_size)
                shift_labels = shift_labels.view(-1)
                # Enable model parallelism
                shift_labels = shift_labels.to(shift_logits.device)
                loss_event_text = CrossEntropy(shift_logits, shift_labels)
                loss_event_text_w_im = CrossEntropy(shift_logits_w_im, shift_labels)
                # Equations 1 and 5: cosine alignment plus the two language objectives.
                loss = eventvl_loss(
                    event_embeds,
                    vit_embeds,
                    loss_event_text,
                    loss_event_text_w_im,
                    self.config.w_loss_e_t,
                    self.config.w_loss_e_im,
                )

            if not return_dict:
                output = (logits,) + outputs[1:]
                return (loss,) + output if loss is not None else output

            return CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        # N, W, H, C --> N, W, H * scale, C // scale
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
        x = x.permute(0, 2, 1, 3).contiguous()
        # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
        x = x.view(n, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor * scale_factor)))
        if self.ps_version == "v1":
            warnings.warn(
                "In ps_version 'v1', the height and width have not been swapped back, "
                "which results in a transposed image."
            )
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_event_feature(self, event_data, return_cls_token=False, patch_counts=None, use_esr=None):
        tokens = encode_views(
            self.event_model,
            event_data,
            patch_counts,
            use_esr,
            self.select_layer,
            getattr(self.config, "temporal_encoding", "legacy"),
        )
        event_cls_token = tokens[:, 0, :]
        event_embeds = tokens[:, 1:, :]

        h = w = int(event_embeds.shape[1] ** 0.5)
        event_embeds = event_embeds.reshape(event_embeds.shape[0], h, w, -1)
        event_embeds = self.pixel_shuffle(event_embeds, scale_factor=self.downsample_ratio)
        event_embeds = event_embeds.reshape(event_embeds.shape[0], -1, event_embeds.shape[-1])
        event_embeds = self.mlp1(event_embeds)

        if return_cls_token:
            return event_embeds, event_cls_token
        return event_embeds

    def preprocess_captions(
        self,
        pos_captions,
        summary_captions,
        neg_captions,
        vit_batch_size,
        IMG_START_TOKEN="<img>",
        IMG_END_TOKEN="</img>",
        IMG_CONTEXT_TOKEN="<IMG_CONTEXT>",
    ):

        for cap in (pos_captions, summary_captions, neg_captions):
            for i in range(len(cap)):
                image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token + IMG_END_TOKEN
                cap[i] = cap[i].replace("<image>", image_tokens, 1)

        res = {}

        pos_captions = self.tokenizer_clip(
            pos_captions,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer_clip.model_max_length,
        )
        res["positive_input_ids"] = pos_captions["input_ids"]
        res["positive_attention_mask"] = pos_captions["attention_mask"]

        summary_captions = self.tokenizer_clip(
            summary_captions,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer_clip.model_max_length,
        )
        res["summarize_input_ids"] = summary_captions["input_ids"]
        res["summarize_attention_mask"] = summary_captions["attention_mask"]

        neg_captions = self.tokenizer_clip(
            neg_captions,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer_clip.model_max_length,
        )
        res["negative_input_ids"] = neg_captions["input_ids"]
        res["negative_attention_mask"] = neg_captions["attention_mask"]

        return res

    def extract_feature(self, pixel_values, return_cls_token=False):
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=False, return_dict=True
            ).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=True, return_dict=True
            ).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]
        vit_cls_token = vit_embeds[:, 0, :]
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)  # 1024 -> 1024*4=4096
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)  # training the model [6, 256, 4096]
        if return_cls_token:
            return vit_embeds, vit_cls_token
        return vit_embeds

    def batch_chat(
        self,
        tokenizer,
        pixel_values,
        questions,
        generation_config,
        num_patches_list=None,
        history=None,
        return_history=False,
        IMG_START_TOKEN="<img>",
        IMG_END_TOKEN="</img>",
        IMG_CONTEXT_TOKEN="<IMG_CONTEXT>",
        verbose=False,
        image_counts=None,
    ):
        if history is not None or return_history:
            print("Now multi-turn chat is not supported in batch_chat.")
            raise NotImplementedError

        if image_counts is not None:
            num_patches_list = image_counts
            print("Warning: `image_counts` is deprecated. Please use `num_patches_list` instead.")

        img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        if verbose and pixel_values is not None:
            image_bs = pixel_values.shape[0]
            print(f"dynamic ViT batch size: {image_bs}")

        queries = []
        for idx, num_patches in enumerate(num_patches_list):
            question = questions[idx]
            if pixel_values is not None and "<image>" not in question:
                question = "<image>\n" + question
            template = get_conv_template(self.template)
            template.system_message = self.system_message
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()

            image_tokens = (
                IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
            )
            query = query.replace("<image>", image_tokens, 1)
            queries.append(query)

        tokenizer.padding_side = "left"
        model_inputs = tokenizer(queries, return_tensors="pt", padding=True)
        input_ids = model_inputs["input_ids"].cuda()
        attention_mask = model_inputs["attention_mask"].cuda()
        eos_token_id = tokenizer.convert_tokens_to_ids(template.sep)
        generation_config["eos_token_id"] = eos_token_id
        generation_output = self.generate(
            pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask, **generation_config
        )
        responses = tokenizer.batch_decode(generation_output, skip_special_tokens=True)
        responses = [response.split(template.sep)[0].strip() for response in responses]
        return responses

    def encode_image(self, pixel_values):
        vit_embeds = self.extract_feature(pixel_values)
        clip_embed_im = self.clip_proj_im(vit_embeds)
        return clip_embed_im, vit_embeds

    def encode_event(self, event_values):
        event_embeds = self.extract_event_feature(event_values)
        clip_embed_event = self.clip_proj_event(event_embeds)
        return clip_embed_event, event_embeds

    def encode_text(self, text, vit_embeds, tokenizer, IMG_CONTEXT_TOKEN="<IMG_CONTEXT>"):
        input_ids = text["input_ids"].cuda()
        attention_mask = text["attention_mask"].cuda()
        labels = text["labels"]

        input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()
        B, N, C = input_embeds.shape

        input_embeds = input_embeds.reshape(B * N, C)
        input_ids = input_ids.reshape(B * N)

        img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

        selected = input_ids == img_context_token_id

        vit_embeds = vit_embeds.to(torch.bfloat16)
        input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C)
        input_embeds = input_embeds.reshape(B, N, C)

        outputs = self.language_model.model(inputs_embeds=input_embeds, attention_mask=attention_mask)[0]

        first_non_negative_100_positions = (labels != -100).int().argmax(dim=1)
        input_ids = input_ids.reshape(B, N)

        text_embeds_padding = outputs[:, first_non_negative_100_positions[0] - 1 :, :]
        text_itc = text_embeds_padding.mean(axis=1)
        text_itc = text_itc @ self.text_projection

        return text_itc

    def chat(
        self,
        tokenizer,
        pixel_values,
        event_values,
        question,
        generation_config,
        args=None,
        history=None,
        return_history=False,
        num_patches_list=None,
        IMG_START_TOKEN="<img>",
        IMG_END_TOKEN="</img>",
        IMG_CONTEXT_TOKEN="<IMG_CONTEXT>",
        verbose=False,
    ):

        if pixel_values is None and event_values is not None and num_patches_list is None:
            temporal = (
                TEMPORAL_VIEWS
                if getattr(args, "event_pyramid", getattr(self.config, "event_pyramid", False))
                else 0
            )
            num_patches_list = [len(event_values) - temporal]
            if num_patches_list[0] < 1:
                raise ValueError("Expected spatial views after the ESR temporal windows.")
        if (
            history is None
            and (pixel_values is not None or event_values is not None)
            and "<image>" not in question
        ):
            question = "<image>\n" + question

        if num_patches_list is None:
            num_patches_list = [pixel_values.shape[0]] if pixel_values is not None else []
        assert pixel_values is None or len(pixel_values) == sum(num_patches_list)

        img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        template = get_conv_template(self.template)
        template.system_message = self.system_message
        eos_token_id = tokenizer.convert_tokens_to_ids(template.sep)

        history = [] if history is None else history
        for old_question, old_answer in history:
            template.append_message(template.roles[0], old_question)
            template.append_message(template.roles[1], old_answer)
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()

        if verbose and pixel_values is not None:
            image_bs = pixel_values.shape[0]
            print(f"dynamic ViT batch size: {image_bs}")

        for num_patches in num_patches_list:
            image_tokens = (
                IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
            )
            query = query.replace("<image>", image_tokens, 1)

        model_inputs = tokenizer(query, return_tensors="pt")
        input_ids = model_inputs["input_ids"].cuda()
        attention_mask = model_inputs["attention_mask"].cuda()
        generation_config["eos_token_id"] = eos_token_id
        generation_output = self.generate(
            pixel_values=pixel_values,
            event_values=event_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_patches_list=num_patches_list,
            args=args,
            **generation_config,
        )
        response = tokenizer.batch_decode(generation_output, skip_special_tokens=True)[0]
        response = response.split(template.sep)[0].strip()
        history.append((question, response))
        if return_history:
            return response, history
        else:
            query_to_print = query.replace(IMG_CONTEXT_TOKEN, "")
            query_to_print = query_to_print.replace(f"{IMG_START_TOKEN}{IMG_END_TOKEN}", "<image>")
            if verbose:
                print(response)
            return response

    @torch.no_grad()
    def generate(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        event_values: Optional[torch.FloatTensor] = None,
        input_ids: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        args: Optional[Any] = None,
        num_patches_list: Optional[List[int]] = None,
        visual_features: Optional[torch.FloatTensor] = None,
        generation_config: Optional[GenerationConfig] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **generate_kwargs,
    ) -> torch.LongTensor:

        if getattr(args, "wo_im", False):
            pixel_values = None

        if getattr(args, "wo_e", False):
            event_values = None

        assert self.img_context_token_id is not None
        if event_values is not None:
            n_views = int((input_ids == self.img_context_token_id).sum()) // self.num_image_token
            extra = len(event_values) - n_views
            if extra and (len(input_ids) != 1 or extra != TEMPORAL_VIEWS):
                raise ValueError("ESR generation expects a single example with five temporal views.")
            event_embeds = self.extract_event_feature(
                event_values, patch_counts=[n_views], use_esr=[int(extra > 0)]
            )
        if pixel_values is not None and event_values is not None:
            if visual_features is not None:
                vit_embeds = visual_features
            else:
                vit_embeds = self.extract_feature(pixel_values)

            input_embeds = self.language_model.get_input_embeddings()(input_ids)
            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)

            input_ids = input_ids.reshape(B * N)
            selected = input_ids == self.img_context_token_id
            assert selected.sum() != 0

            input_embeds_image = input_embeds.clone()
            input_embeds_image[selected] = input_embeds_image[selected] * 0.0 + vit_embeds.reshape(-1, C)

            input_embeds_event = input_embeds.clone()
            input_embeds_event[selected] = input_embeds_event[selected] * 0.0 + event_embeds.reshape(-1, C)

            input_embeds_image = input_embeds_image.reshape(B, N, C)
            input_embeds_event = input_embeds_event.reshape(B, N, C)
            input_embeds_all = (input_embeds_image + input_embeds_event) / 2

        elif pixel_values is not None and event_values is None:
            if visual_features is not None:
                vit_embeds = visual_features
            else:
                vit_embeds = self.extract_feature(pixel_values)

            input_embeds_all = self.language_model.get_input_embeddings()(input_ids)
            B, N, C = input_embeds_all.shape
            input_embeds_all = input_embeds_all.reshape(B * N, C)

            input_ids = input_ids.reshape(B * N)
            selected = input_ids == self.img_context_token_id
            assert selected.sum() != 0

            input_embeds_all[selected] = input_embeds_all[selected] * 0.0 + vit_embeds.reshape(-1, C)
            input_embeds_all = input_embeds_all.reshape(B, N, C)

        elif pixel_values is None and event_values is not None:
            input_embeds_all = self.language_model.get_input_embeddings()(input_ids)
            B, N, C = input_embeds_all.shape
            input_embeds_all = input_embeds_all.reshape(B * N, C)

            input_ids = input_ids.reshape(B * N)
            selected = input_ids == self.img_context_token_id
            assert selected.sum() != 0

            input_embeds_all[selected] = input_embeds_all[selected] * 0.0 + event_embeds.reshape(-1, C)

            input_embeds_all = input_embeds_all.reshape(B, N, C)

        else:
            input_embeds_all = self.language_model.get_input_embeddings()(input_ids)

        outputs = self.language_model.generate(
            inputs_embeds=input_embeds_all,
            attention_mask=attention_mask,
            generation_config=generation_config,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            use_cache=True,
            **generate_kwargs,
        )

        return outputs


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        attn_head_dim=None,
        out_dim=None,
    ):
        super().__init__()
        if out_dim is None:
            out_dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        if attn_head_dim is not None:
            head_dim = attn_head_dim
        all_head_dim = head_dim * self.num_heads
        self.scale = qk_scale or head_dim**-0.5
        assert all_head_dim == dim

        self.q = nn.Linear(dim, all_head_dim, bias=False)
        self.v = nn.Linear(dim, all_head_dim, bias=False)
        self.k = nn.Linear(dim, all_head_dim, bias=False)

        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.k_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
        else:
            self.q_bias = None
            self.k_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, out_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def init_weights(self):
        nn.init.xavier_uniform_(self.q.weight)
        nn.init.xavier_uniform_(self.k.weight)
        nn.init.xavier_uniform_(self.v.weight)
        nn.init.xavier_uniform_(self.proj.weight)

    def forward(self, x, k=None, v=None):
        B, N, C = x.shape
        N_k = k.shape[1]
        N_v = v.shape[1]

        q_bias, k_bias, v_bias = None, None, None
        if self.q_bias is not None:
            q_bias = self.q_bias
            k_bias = self.k_bias
            v_bias = self.v_bias

        q = F.linear(input=x, weight=self.q.weight, bias=q_bias)
        q = q.reshape(B, N, 1, self.num_heads, -1).permute(2, 0, 3, 1, 4).squeeze(0)  # (B, N_head, N_q, dim)

        k = F.linear(input=k, weight=self.k.weight, bias=k_bias)
        k = k.reshape(B, N_k, 1, self.num_heads, -1).permute(2, 0, 3, 1, 4).squeeze(0)

        v = F.linear(input=v, weight=self.v.weight, bias=v_bias)
        v = v.reshape(B, N_v, 1, self.num_heads, -1).permute(2, 0, 3, 1, 4).squeeze(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (B, N_head, N_q, N_k)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class AttentiveBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        attn_head_dim=None,
        out_dim=None,
    ):
        super().__init__()

        self.norm1_q = norm_layer(dim)
        self.norm1_k = norm_layer(dim)
        self.norm1_v = norm_layer(dim)
        self.cross_attn = CrossAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            attn_head_dim=attn_head_dim,
            out_dim=out_dim,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x_q, x_kv, pos_q, pos_k, bool_masked_pos, rel_pos_bias=None):
        x_q = self.norm1_q(x_q + pos_q)
        x_k = self.norm1_k(x_kv + pos_k)
        x_v = self.norm1_v(x_kv)
        x = self.cross_attn(x_q, k=x_k, v=x_v)

        return x


class AttentionPoolingBlock(AttentiveBlock):
    def init_weights(self):
        self.cross_attn.init_weights()

    def forward(self, x):
        x_q = x.mean(1, keepdim=True)
        x_kv, pos_q, pos_k = x, 0, 0
        x = super().forward(x_q, x_kv, pos_q, pos_k, bool_masked_pos=None, rel_pos_bias=None)
        x = x.squeeze(1)
        return x
