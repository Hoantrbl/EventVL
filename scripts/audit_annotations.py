"""Verify release checksums, normalized media paths, counts and split separation."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eventvl.export import relative, safe_text, sanitize
from eventvl.fewshot import NAMES, SHOTS, training_keys, verify_selection
from eventvl.prepare import records
from scripts.export_annotations import digest


def audit(root):
    checks = {}
    for entry in (root / "SHA256SUMS").read_text().splitlines():
        sha, name = entry.split("  ", 1)
        if Path(name).is_absolute() or ".." in Path(name).parts or digest(root / name) != sha:
            raise ValueError(f"Invalid checksum or filename: {name}")
        checks[name] = sha
    for dataset in NAMES:
        previous = set()
        for n in SHOTS:
            path, info = verify_selection(root, n, dataset)
            selected = training_keys(path)
            if not previous.issubset(selected) or str(path.relative_to(root)) not in checks:
                raise ValueError(f"Invalid nested split: {path}")
            previous = selected
            count = 0
            for index, row in enumerate(records(path)):
                if row != sanitize(row, dataset, "caption", index):
                    raise ValueError(f"Noncanonical training row at {path}:{index + 1}")
                count += 1
            if count != info["train"]:
                raise ValueError(f"Incorrect training count: {path}")
        print(f"{dataset}: verified all five few-shot lists", flush=True)
    for split in ("train", "val"):
        path = f"annotations/inputs/nimagenet/{split}.jsonl"
        if path in checks:
            for index, row in enumerate(records(root / path)):
                expected = dict(
                    image_id=index,
                    image=relative(row["image"], "ImageNet"),
                    event=relative(row["event"], "N-ImageNet"),
                    label=safe_text(row["label"]),
                )
                if row != expected:
                    raise ValueError(f"Invalid input at {path}:{index + 1}")
    splits = {}
    files = json.loads((root / "counts.json").read_text())
    for name, report in files.items():
        if report.get("available") is False:
            print(f"Unavailable: {name}")
            continue
        if name not in checks:
            raise ValueError(f"Missing checksum: {name}")
        dataset = report["dataset"]
        task = report["task"]
        split = report["split"]
        labels = set()
        ids = set()
        count = 0
        for i, row in enumerate(records(root / name)):
            if row != sanitize(row, dataset, task, i):
                raise ValueError(f"Noncanonical annotation at {name}:{i + 1}")
            key = json.dumps([row.get("image", row.get("video")), row["event"]])
            ids.add(hashlib.blake2b(key.encode(), digest_size=16).digest())
            if "label" in row:
                labels.add(str(row["label"]))
            count += 1
        if count != report["records"] or len(labels) != report["groups"]:
            raise ValueError(f"Incorrect counts for {name}")
        print(f"{name}: {count} rows, {len(ids)} distinct media pairs", flush=True)
        if split in ("train", "val", "eval", "transfer"):
            side = "train" if split in ("train", "transfer") else "val"
            by_side = splits.setdefault(dataset, {})
            other = by_side.get("train" if side == "val" else "val")
            if other and (other[0] & labels or other[1] & ids):
                raise ValueError(f"Train/validation overlap in {dataset}")
            current = by_side.setdefault(side, (set(), set()))
            current[0].update(labels)
            current[1].update(ids)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
