"""Build a release directory containing only sanitized JSONL and generated reference metadata."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eventvl.export import export_file, relative, safe_text
from eventvl.fewshot import build
from eventvl.prepare import balanced_subset, records, write_rows

REFERENCES = {
    "nimagenet": "data/ImageNet/annotations/zero-shot-split/ImageNet-caption-test.jsonl",
    "hardvs": "data/HARDVS/annotations/zero-shot-split/Hardvs-caption-test.jsonl",
    "ncaltech101": "data/Caltech/zs-split/Caltech101-zs-caption-test.jsonl",
}


def coco(path):
    """Use the same contiguous IDs in the evaluator input and COCO references."""
    with path.with_name(path.stem + "-gt.json").open("x") as stream:
        stream.write('{"info":{},"licenses":[],"type":"captions","images":[')
        for i, row in enumerate(records(path)):
            if i:
                stream.write(",")
            json.dump({"id": row["image_id"]}, stream)
        stream.write('],"annotations":[')
        number = 0
        for row in records(path):
            for caption in row["caption"]:
                if number:
                    stream.write(",")
                number += 1
                json.dump(
                    {"id": number, "image_id": row["image_id"], "caption": caption},
                    stream,
                    ensure_ascii=False,
                )
        stream.write("]}")


def sources():
    splits = json.loads(Path("configs/annotation/splits.json").read_text())
    for name, items in splits.items():
        for split, path in items.items():
            yield name, "caption", split, path
    yield "ncaltech101", "caption", "transfer", "data/Caltech/zs-split/Caltech101-zs-caption-train.jsonl"
    for name, path in REFERENCES.items():
        yield name, "references", "eval", path
    for name in ("hardvs", "dsec", "nimagenet"):
        for split in ["train"] if name == "dsec" else ["train", "val"]:
            yield name, "qa", split, f"annotations/qa/{name}/{split}.jsonl"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def export_inputs(source, root):
    """Keep only the paired media index for unfinished N-ImageNet QA work."""
    for split in ("train", "val"):
        path = f"annotations/inputs/nimagenet/{split}.jsonl"
        if (source / path).exists():
            write_rows(
                root / path,
                (
                    dict(
                        image_id=i,
                        image=relative(row["image"], "ImageNet"),
                        event=relative(row["event"], "N-ImageNet"),
                        label=safe_text(row["label"]),
                    )
                    for i, row in enumerate(records(source / path))
                ),
            )


def add_subset(root, stats):
    for split, size in (("train", 480), ("val", 120)):
        src = root / f"annotations/qa/hardvs/{split}.jsonl"
        if not src.exists():
            continue
        rows = list(records(src))
        if len(rows) < size:
            continue
        chosen = balanced_subset(rows, size, 42)
        path = f"annotations/table1/hardvs/{split}.jsonl"
        write_rows(root / path, ({**row, "image_id": i} for i, row in enumerate(chosen)))
        stats[path] = dict(
            task="qa",
            dataset="hardvs",
            split=split,
            records=size,
            groups=len({str(row["label"]) for row in chosen}),
            derived_from=f"annotations/qa/hardvs/{split}.jsonl",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--skip-invalid", action="store_true")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    stats = {}
    for name, task, split, path in sources():
        source = args.source / path
        dest = args.destination / path
        if not source.exists() and task == "qa":
            stats[path] = {"available": False}
            continue
        report = export_file(source, dest, name, task, args.skip_invalid)
        if task == "references":
            coco(dest)
        stats[path] = {"task": task, "dataset": name, "split": split, **report}
        print(path, report, flush=True)
    add_subset(args.destination, stats)
    export_inputs(args.source, args.destination)
    build(args.destination, 42)
    (args.destination / "counts.json").write_text(json.dumps(stats, indent=2) + "\n")
    files = sorted(p for p in args.destination.rglob("*") if p.is_file())
    with (args.destination / "SHA256SUMS").open("w") as stream:
        for p in files:
            stream.write(f"{digest(p)}  {p.relative_to(args.destination)}\n")


if __name__ == "__main__":
    main()
