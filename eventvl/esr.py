"""Event Spatiotemporal Representation (Section III-A) and video sampling."""

import os
import re

import numpy as np
import torch

NIMAGENET_EVENTS = 40_000
NCALTECH_EVENTS = 20_000
VIDEO_FRAMES = 14
# Fixed view counts come from the original batching recipe.
LEVELS = ((1, 3), (2, 2))
TEMPORAL_VIEWS = sum(count for _, count in LEVELS)


def temporal_windows(events, base):
    """Slice each scale independently. Empty slots are padded at rendering time."""
    if base <= 0 or len(events) == 0:
        raise ValueError("ESR needs a nonempty stream and a positive event count.")
    for scale, count in LEVELS:
        width = scale * base
        for index in range(count):
            yield events[index * width : (index + 1) * width]
    yield events


def render_window(window, sensor, target, rgb=True, filter_hot=True):
    """Project a fixed sensor plane to the target without per-window crops."""
    import cv2

    w, h = sensor
    if not len(window):
        return np.ones((target[1], target[0], 3), dtype=np.float32)
    x, y = window[:, :2].astype(np.int64).T
    polarity = (window[:, 3] <= 0).astype(np.int64)
    counts = np.bincount(2 * (x + w * y) + polarity, minlength=2 * w * h).reshape(h, w, 2)
    if filter_hot:
        active = counts[counts > 0]
        counts[counts > active.mean() + 10 * active.std()] = 0
    hist = counts.astype(np.float32)
    if filter_hot:
        hist /= max(hist.max(), 1)
    else:
        np.minimum(hist, 1, out=hist)
    colors = np.array([[1, 0, 0], [0, 0, 1]] if rgb else [[0.5] * 3] * 2, dtype=np.float32)
    alpha = hist.sum(axis=-1, keepdims=True).clip(0, 1)
    image = (hist @ colors) * alpha + (1 - alpha)
    return cv2.resize(
        image, target, interpolation=cv2.INTER_AREA if target[0] < w or target[1] < h else cv2.INTER_LINEAR
    )


def render_pyramid(loader, events, width=None, height=None):
    """Share one coordinate system across all views, including the aggregate."""
    if not len(events) or events[:, :2].min() < 0:
        raise ValueError("Expected nonempty events with nonnegative coordinates.")
    extent = tuple(int(x) + 1 for x in events[:, :2].max(axis=0))
    sensor = getattr(loader, "sensor_size", extent)
    if any(x > limit for x, limit in zip(extent, sensor)):
        raise ValueError(f"Event extent {extent} exceeds sensor plane {sensor}")
    target = (width, height) if width and height else sensor
    windows = temporal_windows(events, loader.num_events) if loader.event_pyramid else [events]
    views = [
        render_window(window, sensor, target, loader.representation == "rgb", loader.use_EventCLIP)
        for window in windows
    ]
    return torch.from_numpy(np.stack(views).transpose(0, 3, 1, 2))


def temporal_codes(tokens):
    """Fixed Fourier codes distinguish fine and coarse slots without new weights."""
    import torch

    width = tokens.shape[-1]
    freq = torch.exp(-np.log(10000.0) * torch.arange(0, width, 2, device=tokens.device).float() / width)
    slots = torch.arange(1, TEMPORAL_VIEWS + 1, device=tokens.device).float()
    phase = slots[:, None] * freq
    code = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :width]
    magnitude = tokens[:TEMPORAL_VIEWS].detach().float().square().mean().sqrt()
    early = tokens[:TEMPORAL_VIEWS] + (code[:, None] * magnitude).to(tokens.dtype)
    return torch.cat((early, tokens[TEMPORAL_VIEWS:]))


def frame_paths(source):
    """Use natural filename order for HARDVS and annotation order for DSEC."""
    if isinstance(source, (str, os.PathLike)):

        def order(name):
            return [int(x) if x.isdigit() else x.casefold() for x in re.split(r"(\d+)", name)]

        source = [os.path.join(source, name) for name in sorted(os.listdir(source), key=order)]
    return [x for x in source if str(x).lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif"))]


def frame_indices(size, limit):
    if not size or limit < 1:
        raise ValueError("Expected at least one video frame and a positive limit.")
    return np.linspace(0, size - 1, min(size, limit)).round().astype(int)


def uniform_frames(names, limit=VIDEO_FRAMES):
    frames = frame_paths(names)
    return [frames[i] for i in frame_indices(len(frames), limit)]


def paired_frames(record, limit=VIDEO_FRAMES):
    """Use the same temporal positions for both modalities before DSA."""
    images, events = frame_paths(record["video"]), frame_paths(record["event"])
    if len(images) != len(events):
        raise ValueError(f"Unpaired clip: {len(images)} images and {len(events)} event frames.")

    def frame_id(path):
        stem = os.path.splitext(os.path.basename(path))[0]
        match = re.search(r"(\d+)$", stem)
        return int(match[1]) if match else stem

    if [frame_id(p) for p in images] != [frame_id(p) for p in events]:
        raise ValueError("Paired RGB and event frame IDs must match in order.")
    indices = frame_indices(len(images), limit)
    return [images[i] for i in indices], [events[i] for i in indices]


def encode_views(encoder, frames, patch_counts, use_esr, layer=-1, temporal_encoding="sinusoidal"):
    """Use shared ViT attention across one example's ESR views, then retain level 3.

    Each example has its own attention context. For videos each frame is encoded
    independently. No temporal parameters are added to the checkpoint.
    """

    def encode(**inputs):
        result = encoder(**inputs, output_hidden_states=layer != -1, return_dict=True)
        return result.last_hidden_state if layer == -1 else result.hidden_states[layer]

    if patch_counts is None or use_esr is None:
        return encode(pixel_values=frames)
    counts = [int(x) for x in patch_counts]
    flags = [int(x) for x in use_esr]
    if (
        len(counts) != len(flags)
        or any(n < 1 for n in counts)
        or any(f not in (0, 1) for f in flags)
        or sum(counts) + TEMPORAL_VIEWS * sum(flags) != len(frames)
    ):
        raise ValueError("Inconsistent event views, spatial patches and ESR flags.")
    if not any(flags):
        return encode(pixel_values=frames)
    out = []
    offset = 0
    for count, esr in zip(counts, flags):
        size = count + esr * TEMPORAL_VIEWS
        sample = frames[offset : offset + size]
        offset += size
        if esr:
            tokens = encoder.embeddings(sample)
            if temporal_encoding == "sinusoidal":
                tokens = temporal_codes(tokens)
            elif temporal_encoding != "legacy":
                raise ValueError(f"Unknown temporal encoding: {temporal_encoding}")
            hidden = encode(pixel_embeds=tokens.flatten(0, 1).unsqueeze(0))
            out.append(hidden.reshape_as(tokens)[-count:])
        else:
            out.append(encode(pixel_values=sample))
    return torch.cat(out)
