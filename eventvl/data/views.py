"""Shared spatial split for paired N-ImageNet and N-Caltech101 samples."""

import torch
from torchvision.transforms import ToPILImage

from eventvl.esr import TEMPORAL_VIEWS
from internvl.train.dataset import dynamic_preprocess


def paired_views(image, frames, transform, *, size, minimum, maximum, thumbnail, dynamic, pyramid):
    """Tile only the aggregate event view and RGB image on the same grid."""

    def tile(view):
        if not dynamic:
            return [view]
        return dynamic_preprocess(
            view, min_num=minimum, max_num=maximum, image_size=size, use_thumbnail=thumbnail
        )

    images = tile(image) if image is not None else None
    to_image = ToPILImage()
    if pyramid:
        if len(frames) != TEMPORAL_VIEWS + 1:
            raise ValueError("ESR requires temporal views followed by one aggregate view.")
        aggregate = to_image(frames[-1])
        if image is not None and aggregate.size != image.size:
            raise ValueError(f"Unaligned event and image sizes: {aggregate.size} and {image.size}")
        views = [to_image(frame) for frame in frames[:-1]] + tile(aggregate)
    else:
        mean = to_image(frames.float().mean(0))
        views = tile(mean)
    pixels = torch.stack([transform(x) for x in images]) if images is not None else None
    return pixels, torch.stack([transform(x) for x in views])
