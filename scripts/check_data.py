"""Fail before distributed initialization on missing or malformed training inputs."""

import argparse
import json
import sys
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eventvl.annotations import training_turns
from eventvl.prepare import NAMES, records


def check_record(name, row, check_media=False):
    turns = row["conversations"]
    if name.endswith("-QA"):
        turns = training_turns(name, turns)
    elif len(turns) != 2 or [t["from"] for t in turns] != ["human", "gpt"]:
        raise ValueError("Expected a single caption pair.")
    if any(not t["value"].strip() for t in turns):
        raise ValueError("Empty question or answer.")
    video = name.startswith(("HARDVS", "dsec", "DVS"))
    paths = [row["video" if video else "image"], row["event"]]
    if name.startswith("dsec"):
        if not all(isinstance(x, list) and x for x in paths) or len(paths[0]) != len(paths[1]):
            raise ValueError("Expected equally sized DSEC frame lists.")
        paths = paths[0] + paths[1]
    for path in paths:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("Invalid media path.")
        if check_media and not Path(path).exists():
            raise ValueError(f"Missing media {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--stage", choices=["stage1", "stage2"])
    parser.add_argument("--all", action="store_true", help="Read every JSONL record.")
    parser.add_argument("--media", action="store_true", help="Check local paths for each inspected record.")
    args = parser.parse_args()
    config = json.loads(args.manifest.read_text())
    if not config:
        parser.error("Empty manifest.")
    if args.stage:
        names = (
            list(NAMES.values())
            if args.stage == "stage2"
            else ["nimagenet-caption", "HARDVS-caption", "dsec"]
        )
        if {k: v.get("weight") for k, v in config.items()} != dict(zip(names, [0.6, 0.3, 0.1])):
            parser.error(f"Expected {args.stage} datasets with paper sampling weights.")
    errors = []
    for name, item in config.items():
        path = Path(item["annotation"])
        count = 0
        try:
            source = records(path)
            for count, row in enumerate(source if args.all else islice(source, 1), 1):
                check_record(name, row, args.media)
            if count == 0:
                raise ValueError("Empty annotation file.")
        except (KeyError, ValueError, TypeError, AttributeError, OSError) as exc:
            errors.append(f"{name} {path} (record {count or 1}): {exc}")
            continue
        print(f"{name}: checked {count} records from {path}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
