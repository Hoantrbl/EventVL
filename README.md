<h1 align="center">EventVL</h1>

<p align="center">
  <strong>EventVL: Understand Event Streams via Multimodal Large Language Model</strong><br>
  Accepted by <strong>IEEE Transactions on Multimedia (TMM), 2026</strong>
</p>

<p align="center">
  Pengteng Li<sup>1</sup> · Wuyang Li<sup>2</sup> · Pinhao Song<sup>3</sup> · Huizai Yao<sup>1</sup> · Yunfan Lu<sup>1,*</sup> · Hui Xiong<sup>1,*</sup>
</p>

<p align="center">
  <sup>1</sup> Artificial Intelligence Thrust, The Hong Kong University of Science and Technology (Guangzhou)<br>
  <sup>2</sup> École Polytechnique Fédérale de Lausanne (EPFL) &nbsp; · &nbsp; <sup>3</sup> KU Leuven<br>
  <sup>*</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2501.13707">Paper</a> &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2501.13707">arXiv</a> &nbsp; · &nbsp;
  <a href="https://github.com/Hoantrbl/EventVL/releases/tag/v1.0.0">Annotations</a> &nbsp; · &nbsp;
  <a href="ANNOTATIONS.md">Training guide</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

EventVL describes event streams and answers questions about them. It uses an event encoder initialized from InternViT, a paired image encoder, and an InternLM2 text decoder. The two inference modes use event features alone or the average of corresponding event and image features.

## Method

| Paper section | Implementation |
| --- | --- |
| III-A · Event Spatiotemporal Representation (ESR) | [Temporal windows](eventvl/esr.py) and [adaptive spatial tiling](internvl/train/dataset.py) |
| III-B · Dynamic Semantic Alignment (DSA) | [Cosine alignment](eventvl/alignment.py) between level-3 event tokens and image tokens |
| III-C · Framework optimization | [Two language passes](internvl/model/internvl_chat/modeling_internvl_chat.py) and [Eq. 5](eventvl/alignment.py) |
| III-D · Progressive training | [Launcher](scripts/train.sh), [training code](eventvl/training.py), [dataset builder](eventvl/data/build.py) |

See [implementation notes](IMPLEMENTATION.md) for choices that affect comparisons with the paper.

## Environment

Run commands from the repository root. The reference environment uses Python 3.9, PyTorch 2.1.0 with CUDA 12.1, Transformers 4.37.0 and DeepSpeed 0.13.5. Use a Linux CUDA environment for training.

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.6.3 --no-build-isolation
```

Use a trusted local InternVL2-2B checkpoint at `pretrained/InternVL2-2B`. This code uses the upstream tokenizer and retains the InternVL model class names and state dictionary layout. Datasets, model weights and third-party licenses are managed separately.

## Data

Download the [cleaned annotations](https://github.com/Hoantrbl/EventVL/releases/download/v1.0.0/EventVL-annotations-clean-v1.zip) and [SHA256 checksums](https://github.com/Hoantrbl/EventVL/releases/download/v1.0.0/SHA256SUMS.txt) from the [v1.0.0 release](https://github.com/Hoantrbl/EventVL/releases/tag/v1.0.0). Extract the main archive beside the repository so its `EventVL/` directory merges into a fresh checkout. Read `DATA_CARD.md` before use. Media and model weights are obtained separately.

The cleaned release changes the original training selections and evaluation references. Report results for this version separately. The optional [QA supplement](https://github.com/Hoantrbl/EventVL/releases/download/v1.0.0/EventVL-QA-supplement-v1.zip) contains shorter dialogues. Keep it separate from the fixed 20-pair training inputs.

[Stage 1](configs/data/stage1.json) uses EventVL-Base captions. [Stage 2](configs/data/stage2.json) uses EventVL-QA. Adjust the manifest paths to match local storage. JSONL media paths must resolve from the project root or be absolute. Each training record contains a conversation with alternating human and assistant turns stored as `from` and `value`, using roles `human` and `gpt`.

- N-ImageNet uses an RGB `image` and an `event` NPZ containing structured `event_data` with x, y, t and p fields.
- HARDVS uses two directories in `video` and `event`. DSEC uses ordered lists of paired paths.
- N-Caltech101 uses a paired image and a five-byte event stream for transfer evaluation.

Stage 2 uses 10 question-answer pairs per N-ImageNet record and 20 per HARDVS or DSEC record. The loader removes an optional leading caption pair before tokenization.

The annotation archive includes a reconstructed HARDVS subset and a larger cleaned set. Use the default stage 2 manifest for the subset or `configs/data/stage2-full.json` for all retained dialogues. Prepare reviewed N-ImageNet QA annotations before stage 2 using the annotation guide. Do not substitute caption-only records. Use `--all` to inspect every annotation and `--media` to check media paths.

```bash
python scripts/check_data.py configs/data/stage1.json
python scripts/check_data.py configs/data/stage2.json
```

## Training

See the [annotation and two-stage training guide](ANNOTATIONS.md) for teacher generation, review, category splits, portable export and checkpoint handoff.

```bash
DRY_RUN=1 bash scripts/train_two_stage.sh
bash scripts/train.sh stage1
bash scripts/train.sh stage2
bash scripts/train.sh 5-shot
```

Stage 1 trains the event encoder. Stage 2 loads `work_dirs/EventVL/stage1` and trains the text decoder. The few-shot recipes use 1, 5, 10, 15 or 20 examples per category or DSEC scene for three epochs, reserving at least one example per group for evaluation. Use `MODEL_PATH`, `META_PATH` and `OUTPUT_DIR` for alternative inputs or separate runs. The default launcher uses 8 GPUs, 2 samples per GPU and an effective batch size of 512. Set `GPUS`, `PER_DEVICE_BATCH_SIZE`, `BATCH_SIZE` and `CUDA_VISIBLE_DEVICES` as needed.

## Inference and evaluation

```bash
torchrun --nproc_per_node=1 evaluate_caption.py --checkpoint work_dirs/EventVL/stage1 --datasets imagenet --wo-im
torchrun --nproc_per_node=1 evaluate_caption.py --checkpoint work_dirs/EventVL/stage1 --datasets Hardvs --with-image
torchrun --nproc_per_node=1 evaluate_caption.py --checkpoint work_dirs/EventVL/5-shot --datasets imagenet,Hardvs,dsec
python evaluate_vqa.py --checkpoint work_dirs/EventVL/stage2 --dataset nimagenet --annotation annotations/qa/nimagenet/val.jsonl --output results/qa.jsonl
```

Event-only inference is the default and does not open RGB files. Use `--with-image` to fuse paired views. The caption evaluator uses the paths in [evaluate_caption.py](evaluate_caption.py) and requires COCO evaluation dependencies, including Java for METEOR. For QA, provide a held-out N-ImageNet or HARDVS JSONL with media fields and either question/answer fields or paired conversation turns. The exporter writes predictions and reference answers locally. See [QA scoring](ANNOTATIONS.md#qa-scoring) for the separate 1–5 evaluation step.

## Checks

```bash
python -m unittest discover -s tests -v
```

These CPU tests exercise preprocessing, view isolation, the loss, gradients in a miniature model, and training recipes. No full training run or benchmark scores are implied.

The backbone is adapted from [InternVL](https://github.com/OpenGVLab/InternVL). See [implementation notes](IMPLEMENTATION.md) for retained auxiliary code.

## Citation

```bibtex
@article{li2026eventvl,
  title   = {{EventVL}: Understand Event Streams via Multimodal Large Language Model},
  author  = {Li, Pengteng and Li, Wuyang and Song, Pinhao and Yao, Huizai and Lu, Yunfan and Xiong, Hui},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026},
  note    = {Accepted},
  url     = {https://arxiv.org/abs/2501.13707}
}
```
