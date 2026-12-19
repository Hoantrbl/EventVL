"""Require a saved event encoder before decoder-only fine-tuning."""

import json
import sys
from pathlib import Path


def verify(directory):
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        path = directory / name
        if path.is_file():
            weights = json.loads(path.read_text())["weight_map"]
            missing = [f for f in set(weights.values()) if not (directory / f).is_file()]
            if missing:
                raise ValueError(f"Missing checkpoint shards: {missing}")
            keys = weights.keys()
            break
    else:
        if (directory / "model.safetensors").is_file():
            from safetensors import safe_open

            with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as f:
                keys = list(f.keys())
        elif (directory / "pytorch_model.bin").is_file():
            import torch

            keys = torch.load(directory / "pytorch_model.bin", map_location="meta", weights_only=True).keys()
        else:
            raise ValueError(f"No saved stage 1 weights in {directory}")
    if not any(k.startswith("event_model.") for k in keys):
        raise ValueError("Expected an EventVL stage 1 checkpoint with event_model parameters.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
