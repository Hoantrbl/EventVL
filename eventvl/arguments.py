from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:
    """
    Arguments for specifying model, tokenizer, and configurations.
    """

    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"},
    )
    vision_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"},
    )
    llm_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"},
    )
    mlp_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"},
    )
    freeze_llm: bool = field(
        default=False,
        metadata={"help": "Set to True to freeze the LLM decoder."},
    )
    freeze_event: bool = field(
        default=False,
        metadata={"help": "Set to True to freeze the event backbone of the model."},
    )
    freeze_backbone: bool = field(
        default=False,
        metadata={"help": "Set to True to freeze the vision backbone of the model."},
    )
    freeze_mlp: bool = field(
        default=False,
        metadata={"help": "Set to True to freeze the MLP layers of the model."},
    )
    unfreeze_vit_layers: int = field(
        default=0,
        metadata={"help": "Specify the number of ViT layers to unfreeze. Default is 0."},
    )
    unfreeze_event_layers: int = field(
        default=0,
        metadata={"help": "Specify the number of ViT layers to unfreeze. Default is 0."},
    )

    train_clip_proj: bool = field(
        default=False,
        metadata={"help": "Set to True to train the projection head for clip."},
    )

    temporal_encoding: str = field(default="auto", metadata={"help": "auto, sinusoidal or legacy"})
    init_event_encoder: bool = field(
        default=True,
        metadata={"help": "Set to True to initialize the event encoder."},
    )

    vision_select_layer: int = field(
        default=-1,
        metadata={"help": "Specify the layer of ViT feature map to use. Default is last layer."},
    )
    use_backbone_lora: int = field(
        default=0, metadata={"help": "Set the LoRA adapter rank for the backbone model. Default is 0."}
    )
    use_llm_lora: int = field(
        default=0, metadata={"help": "Set the LoRA adapter rank for the LLM. Default is 0."}
    )
    use_event_lora: int = field(
        default=0, metadata={"help": "Set the LoRA adapter rank for the event encoder. Default is 0."}
    )

    w_loss_im_t: float = field(
        default=1.0, metadata={"help": "Set the weight for the loss between image and text."}
    )

    w_loss_e_t: float = field(
        default=1.0, metadata={"help": "Weight for the mean event-only and fused text loss (Eq. 5)."}
    )

    w_loss_e_im: float = field(
        default=1.0, metadata={"help": "Weight for dynamic semantic alignment (Eq. 5)."}
    )

    w_loss_clip_e_t: float = field(
        default=0.0, metadata={"help": "Set the weight for the loss between event and text."}
    )

    w_loss_clip_e_im: float = field(
        default=0.0, metadata={"help": "Set the weight for the loss between event and image."}
    )
    event_pyramid: bool = field(
        default=False,
        metadata={"help": "Set to True to use the event pyramid."},
    )
    unfreeze_lm_head: bool = field(
        default=False,
        metadata={"help": "Set to True to unfreeze the language model's head."},
    )
    use_custom_trainer: bool = field(
        default=False,
        metadata={"help": "Set to True to enable the use of a custom trainer."},
    )
    grad_checkpoint: Optional[bool] = field(
        default=False,
        metadata={"help": "Set to True to use gradient checkpointing."},
    )
    drop_path_rate: float = field(
        default=0.0,
        metadata={"help": "Set the drop path rate for the ViT model. Default is 0."},
    )
    ps_version: str = field(
        default="v2",
        metadata={
            "help": "Specify the version of pixel shuffle implementation. Default is `v1`."
            "Please use `v2` to fix the bug of transposed image."
        },
    )


@dataclass
class DataTrainingArguments:
    """
    Arguments for specifying data input for training and evaluation.
    """

    max_seq_length: Optional[int] = field(
        default=2048,
        metadata={
            "help": (
                "The maximum total input sequence length after tokenization. Sequences longer "
                "than this will be truncated, sequences shorter will be padded."
            )
        },
    )
    force_image_size: Optional[int] = field(
        default=448,
        metadata={"help": "Set the desired size for the image. Default is 224."},
    )
    down_sample_ratio: Optional[float] = field(
        default=0.5,
        metadata={"help": "Set the desired down-sampling ratio for the image. Default is 1.0."},
    )
    pad2square: Optional[bool] = field(
        default=False,
        metadata={"help": "Pad the image to a square shape if set to True."},
    )
    conv_style: Optional[str] = field(
        default="internlm2-chat", metadata={"help": "Prompt style for a conversation."}
    )
    meta_path: Optional[str] = field(
        default=None,
        metadata={"help": "The path of the meta file of datasets."},
    )
    use_data_resampling: Optional[bool] = field(
        default=False,
        metadata={"help": "Set to True to use data resampling."},
    )
    dynamic_image_size: Optional[bool] = field(
        default=False,
        metadata={"help": "Set to True to use dynamic image size."},
    )
    use_thumbnail: Optional[bool] = field(
        default=False,
        metadata={"help": "Set to True to add a thumbnail image."},
    )
    min_dynamic_patch: Optional[int] = field(
        default=1,
        metadata={"help": "The minimum number of dynamic patches. Default is 1."},
    )
    max_dynamic_patch: Optional[int] = field(
        default=6,
        metadata={"help": "The maximum number of dynamic patches. Default is 6."},
    )
    normalize_type: Optional[str] = field(
        default="imagenet",
        metadata={"help": "The normalize type for the image. Default is imagenet."},
    )
    max_num_frame: Optional[int] = field(
        default=14,
        metadata={"help": "The maximum number of frames to use. Default is 14."},
    )
    event_dynamic: Optional[bool] = field(
        default=False,
        metadata={"help": "Set to True to use dynamic event."},
    )
