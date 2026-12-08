"""All inference modes, shared by test.py and evaluate.py. Images are uint8 RGB arrays."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dataset import to_tensor


def to_uint8(t):
    # Truncation (not rounding) is kept so numbers match the submitted paper's protocol.
    return np.clip(t.float().squeeze(0).permute(1, 2, 0).cpu().numpy() * 255, 0, 255).astype(np.uint8)


def _resize(img, w, h):
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def working_size(mode, w, h, size=256):
    """(width, height) the network sees in the two resized modes."""
    if mode == "square":
        return size, size
    s = size / min(w, h)                       # aspect: short side = size, multiples of 8
    return round(w * s / 8) * 8, round(h * s / 8) * 8


def roundtrip(img, mode, size=256):
    h, w = img.shape[:2]
    return _resize(_resize(img, *working_size(mode, w, h, size)), w, h)


def _positions(n, tile, stride):
    pos = list(range(0, max(n - tile, 0) + 1, stride))
    return pos if pos[-1] + tile >= n else pos + [n - tile]


def _blend(tile, overlap, device):
    w = torch.ones(tile, device=device)
    if overlap:
        r = torch.linspace(0.1, 1, overlap, device=device)
        w[:overlap], w[-overlap:] = r, r.flip(0)
    return w[:, None] * w[None]


@torch.inference_mode()
def restore(model, img, mode="native", size=256, tile=256, overlap=32, token=None):
    """mode: square | aspect | native | tiled (descriptor per tile) | tiled_shared (one per image)."""
    device = next(model.parameters()).device
    h, w = img.shape[:2]
    if mode in ("square", "aspect"):
        x = to_tensor(_resize(img, *working_size(mode, w, h, size)))[None].to(device)
        return _resize(to_uint8(model(x, token)[0]), w, h)
    x = to_tensor(img)[None].to(device)
    if mode == "native":
        x = F.pad(x, (0, -w % 8, 0, -h % 8), mode="reflect")
        return to_uint8(model(x, token)[0])[:h, :w]
    if mode not in ("tiled", "tiled_shared"):
        raise ValueError(mode)
    if not 0 <= overlap <= tile // 2:
        raise ValueError("overlap must be between 0 and tile/2")
    pw, ph = max(tile - w, 0), max(tile - h, 0)
    if pw or ph:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect" if pw < w and ph < h else "replicate")
    H, W = x.shape[-2:]
    if mode == "tiled_shared" and token is None and model.deg_encoder is not None:
        token = model.deg_encoder(x)[0]
        if token.dim() == 4:
            raise ValueError("tiled_shared needs a global descriptor; use 'tiled' for the spatial model")
    out, weight, b = torch.zeros_like(x), torch.zeros_like(x[:, :1]), _blend(tile, overlap, device)
    for top in _positions(H, tile, tile - overlap):
        for left in _positions(W, tile, tile - overlap):
            s = (..., slice(top, top + tile), slice(left, left + tile))
            out[s] += model(x[s], token)[0].float() * b
            weight[s] += b
    return to_uint8(out / weight)[:h, :w]
