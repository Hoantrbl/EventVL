"""Export portable annotations from local JSONL files, using a strict field allowlist."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from eventvl.annotations import training_turns
from eventvl.prepare import NAMES, records

ROOTS = {
    "nimagenet": ("ImageNet", "N-ImageNet"),
    "ncaltech101": ("Caltech", "Caltech"),
    "hardvs": ("HARDVS", "HARDVS"),
    "dsec": ("DSEC", "DSEC"),
}
SENSITIVE = re.compile(
    r"(?i)(?:[a-z][a-z0-9+.-]*://|www\.|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"(?<!\w)(?:\d{1,3}\.){3}\d{1,3}(?!\w)|(?:^|\s)(?:[a-z]:[\\/]|~/|/[\w.-]+/)|"
    r"(?:github_pat_|gh[pousr]_|sk-)[\w-]{12,}|(?:\+?\d[ .()-]*){10,}\d|[\x00-\x08\x0b-\x1f])"
)
COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.()+ -]*")


def relative(path, root):
    """Discard everything through the last dataset root, including host-specific prefixes."""
    if not isinstance(path, str) or ".." in path.replace("\\", "/").split("/"):
        raise ValueError("invalid path")
    parts = path.replace("\\", "/").rstrip("/").split("/")
    if root not in parts:
        raise ValueError("unknown dataset root")
    tail = parts[len(parts) - 1 - parts[::-1].index(root) :]
    if len(tail) < 2 or not all(COMPONENT.fullmatch(x) for x in tail):
        raise ValueError("unsafe path component")
    return "data/" + "/".join(tail)


def safe_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("empty text")
    if SENSITIVE.search(value):
        raise ValueError("sensitive text pattern")
    return value.strip()


def sanitize(row, dataset, task, index):
    image_root, event_root = ROOTS[dataset]
    key = "video" if dataset in ("hardvs", "dsec") else "image"
    result = {"image_id": index}
    for field, root in ((key, image_root), ("event", event_root)):
        value = row[field]
        if dataset == "dsec":
            if not isinstance(value, list) or not value:
                raise ValueError("invalid frame list")
            result[field] = [relative(x, root) for x in value]
        else:
            result[field] = relative(value, root)
    if dataset == "dsec" and len(result[key]) != len(result["event"]):
        raise ValueError("unpaired frames")
    if "label" in row:
        result["label"] = safe_text(str(row["label"]))
    if task == "references":
        captions = row["caption"]
        result["caption"] = [safe_text(x) for x in (captions if isinstance(captions, list) else [captions])]
        if not result["caption"]:
            raise ValueError("missing references")
        return result
    turns = row["conversations"]
    if task == "qa":
        turns = training_turns(NAMES[dataset], turns)
    elif len(turns) != 2:
        raise ValueError("unexpected caption length")
    clean = []
    for i, turn in enumerate(turns):
        role = "gpt" if i % 2 else "human"
        if turn["from"] != role:
            raise ValueError("unexpected role")
        value = safe_text(turn["value"])
        if i == 0:
            value = value.removeprefix("<video>").removeprefix("<image>").strip()
            marker = "<video>" if key == "video" else "<image>"
            value = marker + "\n" + safe_text(value)
        clean.append({"from": role, "value": value})
    result["conversations"] = clean
    return result


def export_file(source, dest, dataset, task, skip_invalid=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    skipped = Counter()
    groups = set()
    with dest.open("x", encoding="utf8") as out:
        for line, row in enumerate(records(source), 1):
            try:
                record = sanitize(row, dataset, task, count)
            except (ValueError, KeyError, TypeError) as exc:
                if not skip_invalid:
                    raise ValueError(f"Record {line} failed validation: {exc}") from exc
                skipped[str(exc) if isinstance(exc, ValueError) else "invalid schema"] += 1
                continue
            out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            if "label" in record:
                groups.add(record["label"])
            count += 1
    if not count:
        raise ValueError("No valid records.")
    return {"records": count, "groups": len(groups), "excluded": dict(skipped)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ROOTS)
    parser.add_argument("task", choices=["caption", "qa", "references"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--skip-invalid", action="store_true")
    args = parser.parse_args()
    print(export_file(args.input, args.output, args.dataset, args.task, args.skip_invalid))


if __name__ == "__main__":
    main()
