# EventVL annotation workflow

Run the commands from the project root. The annotation archive contains text and portable paths only. Place its `data/` and `annotations/` directories beside `train.py`, preserving existing media. Obtain the source datasets separately. Inspect the archive before merging into a directory that contains earlier annotations.

## Prepare from local sources

Each JSONL row needs a category or scene in `label` plus the media below. Existing conversations are ignored during generation. Use the same relative media layout for generation and training.

| Dataset | Media | Use |
| --- | --- | --- |
| N-ImageNet | `image` JPEG and `event` NPZ | Base and QA |
| HARDVS | `video` RGB directory and `event` red-blue frame directory | Base and QA |
| DSEC | `video` and `event` arrays of synchronized paths for a driving segment | Base and QA |
| N-Caltech101 | `image` and `event` five-byte binary stream | Caption transfer evaluation only |

For DSEC, supply the existing segment boundaries and aligned RGB and event sequences. HARDVS directories must have matching temporal order. The loader samples up to 14 paired positions. Static event streams use a full-stream rendering for the teacher. These scripts assume paired media and do not calibrate raw event sensors.

From historical files only, review `configs/annotation/splits.json` and `legacy.json` before running the following command in a fresh workspace.

```bash
bash scripts/prepare_qa.sh
```

This samples two N-ImageNet inputs per category, converts HARDVS and DSEC legacy conversations, and removes the initial caption pair. The HARDVS recipe targets two conversations per category and distributes unused slots within the same split to reconstruct Table I. These are reconstructed IDs. The default manifest uses `annotations/table1/hardvs`. To use all retained dialogues, set `QA_META=configs/data/stage2-full.json`. Do not train on the original mixed-category file. Use the N-ImageNet inputs with the QA generator.

## Generate and review

Use a trusted local InternVL2-76B checkpoint with its tokenizer and model code. The loader executes checkpoint-provided Python code. It uses local files and sends no images to external services. Check GPU capacity and device placement before generation. First use a small input and a separate output.

```bash
python -m eventvl.annotate generate nimagenet caption pairs.jsonl drafts/base.jsonl --limit 4
python -m eventvl.annotate generate nimagenet caption pairs.jsonl drafts/base.jsonl --resume
python -m eventvl.annotate review nimagenet caption drafts/base.jsonl review/base.jsonl
python -m eventvl.annotate generate nimagenet caption drafts/base.jsonl drafts/revised.jsonl --feedback feedback.json
python -m eventvl.annotate apply nimagenet caption drafts/revised.jsonl reviewed/base.jsonl --edits edits.jsonl
python -m eventvl.annotate validate nimagenet caption reviewed/base.jsonl
TEACHER=pretrained/InternVL2-76B bash scripts/annotate_qa.sh nimagenet
```

To audit a sanitized export, run `python scripts/audit_annotations.py release`. The example caption input `pairs.jsonl` is a user-supplied media index. The QA wrapper expects `annotations/inputs/<dataset>/{train,val}.jsonl` (train only for DSEC). Use prepared N-ImageNet inputs or supply your own paired records. It writes drafts and one review sample per category or scene. Resume only with unchanged input order, prompts, model and seed. If a write was interrupted, inspect and remove an incomplete last line before resuming.

The caption prompts and question lists in `configs/annotation/` are reconstructed examples. Replace them with the original prompts when available. A question bank can override a dataset default using a category label as the JSON key. The teacher must return the 10 or 20 questions in order. The answers are generated from the paired views. Review factual accuracy, temporal alignment, sensitive details and unsupported claims. A feedback file maps failing labels to revised instructions. Edits are full corrected rows with unchanged media paths. Apply corrections to the entire draft, then validate and move reviewed files into the manifest locations. Keep validation categories separate. No automatic score certifies annotation quality.

## Portable export

```bash
python scripts/export_annotations.py /path/to/paired-workspace release
python -m eventvl.export nimagenet qa reviewed/train.jsonl exported/train.jsonl
```

The full exporter expects the historical layout and the normalized QA paths in `configs/data/stage2.json`. It writes to a new directory. See `counts.json` for the inventory. The default stops on invalid data. With `--skip-invalid`, inspect all excluded counts before publication. Only dataset-relative media references, labels, regenerated IDs and task text are carried over. Use the generated COCO files with their corresponding JSONL. Treat automatic pattern checks as a first pass and review free text and redistribution terms before publishing.

## Two-stage training

```bash
DRY_RUN=1 bash scripts/train_two_stage.sh
python scripts/check_data.py configs/data/stage2.json --stage stage2 --all
bash scripts/train_two_stage.sh
SKIP_STAGE1=1 STAGE1_DIR=work_dirs/EventVL/stage1 bash scripts/train_two_stage.sh
```

Stage 1 updates the event encoder on EventVL-Base. Stage 2 restores that encoder and trains the text decoder on EventVL-QA. Both use the 0.6/0.3/0.1 dataset weights and freeze the image encoder and projector. The combined launcher checks both manifests before training. Stage 1 alone can be run with `bash scripts/train.sh stage1`. For stage 2 alone use `MODEL_PATH=work_dirs/EventVL/stage1 bash scripts/train.sh stage2`. Use `BASE_META`, `QA_META`, `RUN_ROOT`, `BASE_MODEL` and `STAGE1_DIR` to redirect the combined run.

The default second-stage context is 8,192 tokens because 14 frames already use 3,584 visual tokens. The script rejects overlong QA dialogues instead of truncating answers. This length is an implementation choice. Adjust `MAX_SEQ_LENGTH` within the checkpoint context limit and available memory. Full training requires sufficient checkpoint storage.

## Few-shot splits

Run `python -m eventvl.fewshot --root . --seed 42` only when preparing a fresh collection without `annotations/few-shot`. The release archive and the full export script already include the lists. Verify a selection with `python -m eventvl.fewshot --verify 5`.

The builder ranks media deterministically within each label across the Base training and validation files. Smaller selections are nested inside larger ones. DSEC uses the scene label as the group because the paper does not specify its sampling unit. Take at most the group size minus one to keep a held-out example. The index records all capped groups. No scene-level generalization claim follows from this split.

The launcher saves the shot count and training hashes. Caption evaluation verifies them, excludes selected media including individual DSEC frames, and regenerates contiguous IDs and COCO references. Use a shared output directory for distributed evaluation. Rank zero writes temporary files there. Allow space for the full complement. A checkpoint without verifiable split metadata cannot establish a matching few-shot evaluation. N-Caltech101 remains a separate transfer task.

## QA scoring

The judge uses a reconstructed rubric for semantic accuracy and coverage. Pin the GPT model identifier in `JUDGE_MODEL` and retain it with your predictions. The first command prepares a local batch file. Review the text before sending it anywhere. If using the optional direct submission command, install the OpenAI Python client (version 1 or later), configure credentials outside the repository and ensure the text is cleared for external processing. Submission may incur charges.

```bash
python -m eventvl.judge results/qa.jsonl --model "$JUDGE_MODEL" --output results/requests.jsonl
# Optional live submission
python -m eventvl.judge results/qa.jsonl --model "$JUDGE_MODEL" --submit --output results/responses.jsonl
python -m eventvl.judge results/qa.jsonl --model "$JUDGE_MODEL" --responses results/responses.jsonl --output results/scores.json
```

The final command also accepts completed Chat Completions batch results. It validates request IDs, completion status and integer scores from 1 to 5. Each question receives equal weight. Duplicate, missing or unexpected judgments abort aggregation. The question scores follow prediction order.
