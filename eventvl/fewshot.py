"""Build nested, disjoint few-shot splits from the portable caption collection."""

import argparse
import hashlib
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from eventvl.prepare import group, records, write_rows

SHOTS = (1, 5, 10, 15, 20)
NAMES = {"nimagenet": "nimagenet-caption", "hardvs": "HARDVS-caption", "dsec": "dsec"}
EVAL = {"imagenet": "nimagenet", "Hardvs": "hardvs", "dsec": "dsec"}


def keys(row):
    """Use the underlying files, including individual DSEC frames, as identities."""
    for value in [row.get("image", row.get("video")), row["event"]]:
        for path in value if isinstance(value, list) else [value]:
            if not path:
                raise ValueError("Empty media path.")
            parts = Path(path).parts
            if ".." in parts:
                raise ValueError("Parent paths are not allowed.")
            for i, part in enumerate(parts):
                if part in ("ImageNet", "N-ImageNet", "DSEC", "HARDVS"):
                    parts = parts[i:]
                    break
            yield "/".join(parts)


def candidates(paths, seed, max_shot):
    """Keep the smallest deterministic ranks in each group in bounded memory."""
    pools = defaultdict(list)
    counts = Counter()
    seen = set()
    for path in paths:
        for row in records(path):
            if len(row["conversations"]) != 2 or any(not t["value"].strip() for t in row["conversations"]):
                continue
            label = group(row)
            media = list(keys(row))
            ids = {hashlib.blake2b(key.encode(), digest_size=16).digest() for key in media}
            if not ids or not seen.isdisjoint(ids):
                raise ValueError(f"Repeated media in {path}: {media[0]}")
            seen.update(ids)
            counts[label] += 1
            rank = int.from_bytes(
                hashlib.blake2b(f"{seed}:{media[0]}".encode(), digest_size=16).digest(), "big"
            )
            entry = (-rank, media[0], row)
            if len(pools[label]) < max_shot:
                heapq.heappush(pools[label], entry)
            elif entry > pools[label][0]:
                heapq.heapreplace(pools[label], entry)
    if not counts or min(counts.values()) < 2:
        raise ValueError("Each group needs at least two different examples.")
    return {k: [item[2] for item in sorted(v, reverse=True)] for k, v in pools.items()}, counts


def select(pools, counts, n):
    for label in sorted(pools):
        yield from pools[label][: min(n, counts[label] - 1)]


def training_keys(path):
    selected = set()
    for row in records(path):
        paths = set(keys(row))
        if not selected.isdisjoint(paths):
            raise ValueError("Duplicate training media.")
        selected.update(paths)
    if not selected:
        raise ValueError("Empty training selection.")
    return selected


def held_out(paths, train):
    selected = training_keys(train)
    remaining = selected.copy()
    for path in paths:
        for row in records(path):
            if len(row["conversations"]) != 2 or any(not t["value"].strip() for t in row["conversations"]):
                continue
            identity = set(keys(row))
            if not selected.isdisjoint(identity):
                if not identity.issubset(remaining):
                    raise ValueError("Ambiguous train/evaluation media overlap.")
                remaining.difference_update(identity)
                continue
            yield row
    if remaining:
        raise ValueError("Training selection does not belong to this source collection.")


def sources(root, name):
    splits = json.loads(Path("configs/annotation/splits.json").read_text())
    return [root / p for p in splits[name].values()]


def build(root, seed):
    target = root / "annotations/few-shot"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "few-shot"
        stats = {}
        for name in NAMES:
            pools, counts = candidates(sources(root, name), seed, max(SHOTS))
            for n in SHOTS:
                rows = list(select(pools, counts, n))
                path = stage / f"{n}-shot" / f"{name}.jsonl"
                write_rows(path, ({**row, "image_id": i} for i, row in enumerate(rows)))
                stats[f"{n}-shot/{name}"] = dict(
                    train=len(rows),
                    evaluation=sum(counts.values()) - len(rows),
                    groups=len(counts),
                    limited={k: v - 1 for k, v in counts.items() if v <= n},
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
        (stage / "index.json").write_text(json.dumps(dict(seed=seed, splits=stats), indent=2) + "\n")
        stage.rename(target)


def verify_selection(root, n, name):
    folder = root / "annotations/few-shot"
    entry = json.loads((folder / "index.json").read_text())["splits"][f"{n}-shot/{name}"]
    train = folder / f"{n}-shot/{name}.jsonl"
    if hashlib.sha256(train.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Training file changed: {train}")
    return train, entry


def evaluation(root, n, name, output):
    from scripts.export_annotations import coco

    train, entry = verify_selection(root, n, name)

    def references():
        count = 0
        for row in held_out(sources(root, name), train):
            yield {
                **{k: row[k] for k in ("image", "video", "event") if k in row},
                "image_id": count,
                "caption": [row["conversations"][1]["value"]],
            }
            count += 1
        if count != entry["evaluation"]:
            raise ValueError("Source collection changed. Rebuild the few-shot splits.")

    write_rows(output, references())
    coco(output)
    return [str(output), str(output.with_name(output.stem + "-gt.json"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify", type=int, choices=SHOTS)
    args = parser.parse_args()
    if args.verify:
        for name in NAMES:
            verify_selection(args.root, args.verify, name)
    else:
        build(args.root, args.seed)


if __name__ == "__main__":
    main()
