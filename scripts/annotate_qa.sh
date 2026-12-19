#!/usr/bin/env bash
# Generate new labels separately from already reviewed or historical QA records.
set -euo pipefail
cd "$(dirname "$0")/.."
dataset=${1:-nimagenet}
case "$dataset" in
  nimagenet|hardvs) splits=(train val) ;;
  dsec) splits=(train) ;;
  *) echo "Expected nimagenet, hardvs or dsec" >&2; exit 2 ;;
esac
root=${ANNOTATION_ROOT:-annotations}
for split in "${splits[@]}"; do
  input="$root/inputs/$dataset/$split.jsonl"
  output="$root/drafts/$dataset/$split.jsonl"
  python -m eventvl.annotate generate "$dataset" qa "$input" "$output" --resume --model "${TEACHER:-pretrained/InternVL2-76B}"
  python -m eventvl.annotate review "$dataset" qa "$output" "$root/review/$dataset/$split.jsonl"
done
