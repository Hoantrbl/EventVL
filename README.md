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

EventVL generates captions and answers questions about event streams. At inference time, it can use events alone or combine events with synchronized RGB frames.

| Goal | Start here |
| --- | --- |
| Run a captioning benchmark with an EventVL checkpoint | [Evaluation](#evaluation) |
| Train from InternVL2-2B | [Setup](#setup) · [Data](#data) · [Training](#training) |
| Generate or review annotations | [Annotation guide](ANNOTATIONS.md) |
| Trace the paper equations in code | [Method](#method) · [Implementation notes](IMPLEMENTATION.md) |

## Method

| Paper section | Implementation |
| --- | --- |
| III-A · Event Spatiotemporal Representation (ESR) | [Temporal windows](eventvl/esr.py) and [adaptive spatial tiling](internvl/train/dataset.py) |
| III-B · Dynamic Semantic Alignment (DSA) | [Cosine alignment](eventvl/alignment.py) between level-3 event tokens and image tokens |
| III-C · Framework optimization | [Two language passes](internvl/model/internvl_chat/modeling_internvl_chat.py) and [Eq. 5](eventvl/alignment.py) |
| III-D · Progressive training | [Launcher](scripts/train.sh), [training code](eventvl/training.py), [dataset builder](eventvl/data/build.py) |

See [implementation notes](IMPLEMENTATION.md) for choices that affect comparisons with the paper.

## Setup

Use Linux with Python 3.9 and CUDA 12.1. Run the following commands in a fresh environment.

```bash
git clone https://github.com/Hoantrbl/EventVL.git
cd EventVL

python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.6.3 --no-build-isolation
```

Use a trusted local InternVL2-2B checkpoint at `pretrained/InternVL2-2B`. This code uses the upstream tokenizer and retains the InternVL model class names and state dictionary layout. Datasets, model weights and third-party licenses are managed separately.

## Data

### Release files

| File | Contents |
| --- | --- |
| [Clean annotations](https://github.com/Hoantrbl/EventVL/releases/download/v1.0.0/EventVL-annotations-clean-v1.zip) · 97 MB | Captions, full 20-pair dialogues, evaluation references and few-shot splits |
| [Optional QA supplement](https://github.com/Hoantrbl/EventVL/releases/download/v1.0.0/EventVL-QA-supplement-v1.zip) · 0.96 MB | Shorter dialogues for separate use. Keep them out of the fixed-length training loader. |
| [SHA256SUMS.txt](https://github.com/Hoantrbl/EventVL/releases/download/v1.0.0/SHA256SUMS.txt) | Checksums for both archives |

To install the main archive in a fresh checkout, run these commands from the repository root.

```bash
release=https://github.com/Hoantrbl/EventVL/releases/download/v1.0.0
archive=EventVL-annotations-clean-v1.zip
curl -fLO "$release/$archive"
curl -fLO "$release/SHA256SUMS.txt"
grep -F "  $archive" SHA256SUMS.txt | sha256sum -c -
unzip -n "$archive" -d ..
python scripts/audit_annotations.py .
```

Read the extracted `DATA_CARD.md` before use. Cleaning changed the training selections and evaluation references. Report results for this version separately from the original benchmark.

### Media and supervision

Obtain the underlying media separately. Paths in the JSONL files resolve from the repository root.

| Dataset | Expected media | Role |
| --- | --- | --- |
| N-ImageNet | RGB image and NPZ with structured `event_data` fields `x, y, t, p` | Captions and QA |
| HARDVS | Paired RGB and event frame directories | Captions and QA |
| DSEC | Ordered lists of paired frame paths | Captions and QA |
| N-Caltech101 | Image and five-byte binary event stream | Transfer evaluation |

**Before stage 2**, prepare reviewed [N-ImageNet QA dialogues](ANNOTATIONS.md#generate-and-review) with 10 pairs each. The included input indices are for annotation preparation. HARDVS and DSEC use 20 pairs per dialogue.

## Training

| Stage | Supervision | Trainable module | Starting checkpoint |
| --- | --- | --- | --- |
| [1](configs/data/stage1.json) | EventVL-Base captions | Event encoder | `pretrained/InternVL2-2B` |
| [2](configs/data/stage2.json) | EventVL-QA dialogues | Text decoder | `work_dirs/EventVL/stage1` |

The image encoder and projector stay frozen throughout. The launcher defaults to eight GPUs, two samples per GPU and 32 accumulation steps.

```bash
# Preview both commands without training.
DRY_RUN=1 bash scripts/train_two_stage.sh

# With both datasets ready, run the two stages in sequence.
bash scripts/train_two_stage.sh
```

To run a single stage, use `bash scripts/train.sh stage1` or `bash scripts/train.sh stage2`. The default second stage uses the reconstructed HARDVS subset. See the [training guide](ANNOTATIONS.md#two-stage-training) for alternate manifests and checkpoint paths.

### Few-shot training

Run `bash scripts/train.sh 5-shot` for a three-epoch run. Available settings are 1, 5, 10, 15 and 20 shots. Evaluation checks the training split hashes and uses held-out media. See [split details](ANNOTATIONS.md#few-shot-splits).

## Evaluation

Use a trained EventVL checkpoint and the corresponding media. Caption scoring requires Java for METEOR. Event-only inference is the default. Pass `--with-image` for paired input.

```bash
# Event-only captioning
torchrun --nproc_per_node=1 evaluate_caption.py \
  --checkpoint work_dirs/EventVL/stage1 --datasets imagenet

# Paired captioning
torchrun --nproc_per_node=1 evaluate_caption.py \
  --checkpoint work_dirs/EventVL/stage1 --datasets Hardvs --with-image

# Export held-out QA predictions
python evaluate_vqa.py --checkpoint work_dirs/EventVL/stage2 \
  --dataset hardvs --annotation annotations/table1/hardvs/val.jsonl \
  --output results/qa.jsonl
```

For few-shot captioning, use `--checkpoint work_dirs/EventVL/5-shot --datasets imagenet,Hardvs,dsec`. QA export writes local predictions and references. [QA scoring](ANNOTATIONS.md#qa-scoring) is a separate step.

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
