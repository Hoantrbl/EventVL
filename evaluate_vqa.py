"""Export held-out EventVL-QA answers for review. No requests to external judges."""

import argparse
import json
from pathlib import Path

import torch

from evaluate_caption import HardvsDataset, ImagenetCaptionDataset
from internvl.model import load_model_and_tokenizer


def qa_pairs(record):
    if "question" in record:
        return [(record["question"], record["answer"])]
    turns = record["conversations"]
    if len(turns) % 2 or not turns:
        raise ValueError("Expected alternating question and answer turns.")
    pairs = []
    for q, a in zip(turns[::2], turns[1::2]):
        if q["from"] != "human" or a["from"] != "gpt":
            raise ValueError("Expected human/gpt pairs.")
        pairs.append((q["value"].replace("<video>", "").replace("<image>", "").strip(), a["value"]))
    if len(pairs) in (11, 21):
        pairs = pairs[1:]  # Original annotations include an initial caption pair.
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", choices=["nimagenet", "hardvs"], required=True)
    parser.add_argument("--annotation", type=Path, required=True, help="Held-out QA JSONL")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wo-im", action="store_true")
    mode.add_argument("--with-image", dest="wo_im", action="store_false")
    parser.set_defaults(wo_im=True)
    args = parser.parse_args()
    video = args.dataset == "hardvs"
    args.event_pyramid = not video
    args.origin = args.auto = args.load_in_8bit = args.load_in_4bit = args.wo_e = False
    if "train" in args.annotation.name.lower():
        parser.error("Provide validation or test QA annotations.")
    model, tokenizer = load_model_and_tokenizer(args)
    cls = HardvsDataset if video else ImagenetCaptionDataset
    dataset = cls(
        name=args.dataset,
        root="data",
        annotation=args.annotation,
        prompt="",
        event_only=args.wo_im,
        input_size=model.config.force_image_size or model.config.vision_config.image_size,
        use_thumbnail=model.config.use_thumbnail,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out, torch.inference_mode():
        for index, line in enumerate(dataset.raw_data):
            record = json.loads(line)
            sample = dataset[index]
            pixels = None if args.wo_im else sample["pixel_values"].to("cuda", torch.bfloat16)
            n_views = sample["num_views"]
            events = sample["event_values"].to("cuda", torch.bfloat16)
            prefix = "".join(f"Frame{i + 1}: <image>\n" for i in range(n_views)) if video else "<image>\n"
            for question, reference in qa_pairs(record):
                answer = model.chat(
                    tokenizer,
                    pixels,
                    events,
                    prefix + question,
                    dict(max_new_tokens=128, do_sample=False),
                    args=args,
                    num_patches_list=[1] * n_views if video else [n_views],
                )
                out.write(
                    json.dumps(
                        dict(id=sample["id"], question=question, reference=reference, prediction=answer),
                        ensure_ascii=False,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
