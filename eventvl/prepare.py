"""Build disjoint QA inputs and convert historical annotations without changing source files."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from eventvl.annotations import training_turns

NAMES = {"nimagenet": "nimagenet-QA", "hardvs": "HARDVS-QA", "dsec": "dsec-QA"}


def records(path):
    with open(path, encoding="utf8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                yield row
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc


def group(row):
    label = row.get("label")
    if label is None or not str(label).strip():
        raise ValueError("Each record needs a category or scene label.")
    return str(label)


def media(row):
    return json.dumps([row.get("image", row.get("video")), row["event"]], ensure_ascii=False)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "output"
        count = 0
        with staged.open("w") as stream:
            for count, row in enumerate(rows, 1):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if not count:
            raise ValueError(f"No records for {path}")
        staged.replace(path)
    print(f"{path}: {count} records")


def per_group(rows, limit, seed):
    """Keep a bounded, uniform reservoir per category without loading the full corpus."""
    pools = defaultdict(list)
    counts = defaultdict(int)
    rng = random.Random(seed)
    for row in rows:
        key = group(row)
        counts[key] += 1
        pool = pools[key]
        if len(pool) < limit:
            pool.append(row)
        else:
            slot = rng.randrange(counts[key])
            if slot < limit:
                pool[slot] = row
    if any(len(pool) < limit for pool in pools.values()):
        raise ValueError("A category has too few examples for the requested sample size.")
    return [row for key in sorted(pools) for row in pools[key]]


def balanced_subset(rows, target, seed):
    """Preserve all categories, borrowing spare records for undersized groups."""
    rng = random.Random(seed)
    pools = defaultdict(list)
    for row in rows:
        pools[group(row)].append(row)
    if len(rows) < target or len(pools) > target:
        raise ValueError("Cannot satisfy the requested size with distinct records and all groups.")
    keys = sorted(pools)
    for pool in pools.values():
        rng.shuffle(pool)
    result = []
    while len(result) < target:
        rng.shuffle(keys)
        for key in keys:
            if pools[key]:
                result.append(pools[key].pop())
                if len(result) == target:
                    break
    return result


def split_legacy(rows, dataset, categories):
    """Assign records using the caption split, never by a random row split."""
    owners = {}
    for split, labels in categories.items():
        for label in labels:
            if label in owners:
                raise ValueError(f"Category leakage: {label}")
            owners[label] = split
    output = {key: [] for key in categories}
    seen = set()
    excluded = 0
    for row in rows:
        label = group(row)
        if label not in owners:
            raise ValueError(f"Unknown category: {label}")
        key = media(row)
        if key in seen:
            raise ValueError(f"Duplicate QA input: {key}")
        seen.add(key)
        turns = training_turns(NAMES[dataset], row["conversations"])
        if any(not turn["value"].strip() for turn in turns):
            excluded += 1
            continue
        row.pop("length", None)
        output[owners[label]].append({**row, "conversations": turns})
    if excluded:
        print(f"Excluded {excluded} records with empty questions or answers.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=NAMES)
    parser.add_argument("--splits", type=Path, default=Path("configs/annotation/splits.json"))
    parser.add_argument("--legacy", type=Path, default=Path("configs/annotation/legacy.json"))
    parser.add_argument("--out", type=Path, default=Path("annotations"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-category", type=int)
    args = parser.parse_args()
    name = args.dataset
    paths = json.loads(args.splits.read_text())[name]
    categories = {}
    samples = {}
    limit = args.per_category
    if limit is not None and limit < 1:
        parser.error("--per-category must be positive")
    if name == "nimagenet":
        limit = limit or 2
    for split, path in paths.items():
        if name == "nimagenet":
            samples[split] = per_group(records(path), limit, args.seed)
            categories[split] = {group(row) for row in samples[split]}
        else:
            categories[split] = {group(row) for row in records(path)}
        print(f"{name} {split}: {len(categories[split])} groups")
    if categories["train"] & categories.get("val", set()):
        raise ValueError("Overlapping categories in the supplied splits.")
    if name != "nimagenet":
        legacy = json.loads(args.legacy.read_text())[NAMES[name]]
        samples = split_legacy(records(legacy), name, categories)
        if limit:
            samples = {
                k: balanced_subset(v, limit * len(categories[k]), args.seed) for k, v in samples.items()
            }
    target = args.out / ("inputs" if name == "nimagenet" else "qa") / name
    if any((target / f"{split}.jsonl").exists() for split in samples):
        parser.error("Output exists. Select a new --out directory.")
    for split, rows in samples.items():
        write_rows(target / f"{split}.jsonl", rows)


if __name__ == "__main__":
    main()
