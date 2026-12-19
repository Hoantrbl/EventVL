#!/usr/bin/env bash
# Validate both manifests before committing GPU time to the complete pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${RUN_ROOT:-work_dirs/EventVL}
base=${BASE_MODEL:-pretrained/InternVL2-2B}
stage1=${STAGE1_DIR:-$root/stage1}
stage2=${STAGE2_DIR:-$root/stage2}
first=${BASE_META:-configs/data/stage1.json}
second=${QA_META:-configs/data/stage2.json}
if [[ $stage1 == "$stage2" || $base == "$stage1" || $base == "$stage2" ]]; then
  echo "Choose separate base, stage 1 and stage 2 directories." >&2
  exit 2
fi
if [[ ${DRY_RUN:-0} != 1 ]]; then
  python scripts/check_data.py "$first" --stage stage1
  python scripts/check_data.py "$second" --stage stage2 --all
fi
if [[ ${SKIP_STAGE1:-0} != 1 ]]; then
  MODEL_PATH="$base" META_PATH="$first" OUTPUT_DIR="$stage1" bash scripts/train.sh stage1
fi
MODEL_PATH="$stage1" META_PATH="$second" OUTPUT_DIR="$stage2" bash scripts/train.sh stage2
