import torch.nn.functional as F


def cosine_alignment_loss(x1, x2, eps=1e-8):
    return 1 - F.cosine_similarity(x1, x2, dim=-1, eps=eps).mean()


def eventvl_loss(events, images, event_ce, fused_ce, lambda1=1.0, lambda2=1.0):
    """Combine event-only and fused language losses with DSA (Eq. 5)."""
    if events.shape != images.shape:
        raise ValueError("DSA requires one image token per event token.")
    return lambda1 * (event_ce + fused_ce) / 2 + lambda2 * cosine_alignment_loss(events, images)
