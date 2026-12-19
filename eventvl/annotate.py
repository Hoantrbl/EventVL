"""Generate, sample for review and revise EventVL-Base and EventVL-QA records."""

import argparse
import json
import random
from itertools import islice
from pathlib import Path

from eventvl.annotations import QA_COUNTS, training_turns
from eventvl.prepare import NAMES, group, media, per_group, records, write_rows

FOCUS = {
    "nimagenet": "object identity, visible parts, texture, color and spatial relations",
    "hardvs": "body pose, action phases, direction, hands, feet and interacting objects",
    "dsec": "road geometry, traffic signs, agents, relative movement and changes in visibility",
}


def clean(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(t in value for t in ("<image>", "<video>", "<IMG_CONTEXT>", "<|im_"))
    ):
        raise ValueError("Expected nonempty plain text without model control tokens.")
    return value.strip()


def parse_reply(text, count):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1][:-3]
    pairs = json.loads(text)
    if not isinstance(pairs, list) or len(pairs) != count:
        raise ValueError(f"Expected exactly {count} QA pairs.")
    turns = []
    seen = set()
    for item in pairs:
        question, answer = clean(item["question"]), clean(item["answer"])
        key = " ".join(question.casefold().split())
        if key in seen:
            raise ValueError("Duplicate question")
        seen.add(key)
        turns.extend([{"from": "human", "value": question}, {"from": "gpt", "value": answer}])
    return turns


def annotate(row, dataset, task, teacher, prompts, seed, feedback="", questions=None):
    rng = random.Random(f"{seed}:{media(row)}")
    instruction = clean(rng.choice(prompts[dataset]))
    context = "Use only visible evidence from the paired views in temporal order. Do not invent details. If evidence is insufficient, say so."
    if task == "caption":
        reply = teacher(dataset, row, f"{context} {instruction} {feedback}", 256)
        turns = [{"from": "human", "value": instruction}, {"from": "gpt", "value": clean(reply)}]
    else:
        count = QA_COUNTS[NAMES[dataset]]
        plan = f"Write {count} distinct, sequential questions and answers covering {FOCUS[dataset]}."
        if questions is not None:
            bank = questions.get(group(row), questions.get(dataset))
            if not isinstance(bank, list) or len(bank) != count:
                raise ValueError(f"Expected {count} questions for {group(row)}")
            plan = "Answer these questions verbatim and in order: " + json.dumps(bank)
        prompt = f'{context} {plan} Return only a JSON array of {count} objects with string keys "question" and "answer". Keep answers concise. {feedback}'
        turns = parse_reply(teacher(dataset, row, prompt, 3072), count)
        if questions is not None and [x["value"] for x in turns[::2]] != bank:
            raise ValueError("Teacher changed the question bank.")
    marker = "<image>" if dataset in ("nimagenet", "ncaltech101") else "<video>"
    turns[0]["value"] = marker + "\n" + turns[0]["value"]
    result = {**row, "conversations": turns}
    result.pop("length", None)
    return result


def generate(args, teacher):
    prompts = json.loads(args.prompts.read_text())
    questions = json.loads(args.questions.read_text()) if args.questions else None
    feedback = json.loads(args.feedback.read_text()) if args.feedback else None
    if feedback is not None and not feedback:
        raise ValueError("Provide at least one group and revised instruction.")
    source = records(args.input)
    if args.limit:
        source = islice(source, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        if not args.resume:
            raise FileExistsError("Use a fresh output or --resume for the same inputs and settings.")
        for done in records(args.output):
            row = next(source, None)
            if row is None or media(row) != media(done) or group(row) != group(done):
                raise ValueError("Output is not a prefix of this input.")
            validate(done, args.dataset, args.task)
    with args.output.open("a", encoding="utf8") as stream:
        for row in source:
            key = group(row)
            if feedback is None or key in feedback:
                for attempt in range(args.retries + 1):
                    try:
                        result = annotate(
                            row,
                            args.dataset,
                            args.task,
                            teacher,
                            prompts,
                            args.seed + attempt,
                            clean(feedback[key]) if feedback else "",
                            questions,
                        )
                        break
                    except (ValueError, KeyError, TypeError) as exc:
                        if attempt == args.retries:
                            raise ValueError(f"Failed to annotate group {key}: {exc}") from exc
            else:
                result = row
            validate(result, args.dataset, args.task)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()


def validate(row, dataset, task):
    turns = row["conversations"]
    if task == "qa":
        turns = training_turns(NAMES[dataset], turns)
    elif len(turns) != 2 or [t["from"] for t in turns] != ["human", "gpt"]:
        raise ValueError("Expected one caption pair.")
    for i, turn in enumerate(turns):
        value = turn["value"]
        if i == 0:
            value = value.removeprefix("<image>").removeprefix("<video>")
        clean(value)


def corrected(rows, edits, dataset, task):
    changes = {}
    for edit in edits:
        key = media(edit)
        if key in changes:
            raise ValueError("Duplicate correction.")
        validate(edit, dataset, task)
        changes[key] = edit["conversations"]
    for row in rows:
        key = media(row)
        if key in changes:
            row["conversations"] = changes.pop(key)
            row.pop("length", None)
        validate(row, dataset, task)
        yield row
    if changes:
        raise ValueError("Some reviewed records are absent from the source.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "review", "apply", "validate"])
    parser.add_argument("dataset", choices=[*NAMES, "ncaltech101"])
    parser.add_argument("task", choices=["caption", "qa"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--model", default="pretrained/InternVL2-76B")
    parser.add_argument("--prompts", type=Path, default=Path("configs/annotation/prompts.json"))
    parser.add_argument("--questions", type=Path, default=Path("configs/annotation/questions.json"))
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--edits", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.dataset == "ncaltech101" and args.task == "qa":
        parser.error("N-Caltech101 is for caption transfer evaluation only.")
    if args.retries < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid retry count or limit.")
    if args.action != "validate" and (not args.output or args.input.resolve() == args.output.resolve()):
        parser.error("Choose a separate output path.")
    if args.action == "generate":
        from eventvl.teacher import Teacher

        generate(args, Teacher(args.model))
        return
    rows = records(args.input)
    if args.action == "validate":
        count = 0
        for count, row in enumerate(rows, 1):
            group(row)
            media(row)
            validate(row, args.dataset, args.task)
        if not count:
            raise ValueError("Empty input.")
        print(f"{count} validated records")
        return
    if args.output.exists():
        parser.error("Choose a fresh output file.")
    if args.action == "review":
        write_rows(args.output, per_group(rows, 1, args.seed))
    elif args.edits:
        write_rows(args.output, corrected(rows, records(args.edits), args.dataset, args.task))
    else:
        parser.error("Supply --edits with the corrected JSONL records.")


if __name__ == "__main__":
    main()
