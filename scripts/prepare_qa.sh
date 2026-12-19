#!/usr/bin/env bash
# Use the Table I QA pair counts while preserving the existing category partition.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${ANNOTATION_ROOT:-annotations}
python -m eventvl.prepare nimagenet --per-category 2 --out "$root"
python -m eventvl.prepare hardvs --out "$root"
python -m eventvl.prepare hardvs --per-category 2 --out "$root/subset"
mkdir -p "$root/table1"
[[ ! -e "$root/table1/hardvs" ]] || exit 1
mv "$root/subset/qa/hardvs" "$root/table1/hardvs"
python -m eventvl.prepare dsec --out "$root"
