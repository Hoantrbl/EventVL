"""Read EventVL-Base captions and EventVL-QA multi-turn annotations."""

import json

QA_COUNTS = {"nimagenet-QA": 10, "HARDVS-QA": 20, "dsec-QA": 20}


def training_turns(name, turns):
    """Remove the caption prefix in legacy QA files before tokenization."""
    expected = QA_COUNTS[name]
    if len(turns) == 2 * (expected + 1):
        turns = turns[2:]
    if len(turns) != 2 * expected:
        raise ValueError(f"{name} requires {expected} question-answer pairs.")
    for index, turn in enumerate(turns):
        role = "human" if index % 2 == 0 else "gpt"
        if turn.get("from") != role or not isinstance(turn.get("value"), str):
            raise ValueError(f"{name} expects a {role} message at turn {index + 1}.")
    return turns


def read_annotations(stream, name):
    if name not in QA_COUNTS:
        return stream.readlines()
    records = []
    for number, line in enumerate(stream, 1):
        try:
            record = json.loads(line)
            record["conversations"] = training_turns(name, record["conversations"])
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{name}, line {number}: {exc}") from exc
        records.append(json.dumps(record, ensure_ascii=False))
    return records
