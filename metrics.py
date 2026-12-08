"""Losses and metrics. One Gaussian SSIM implementation is shared by training and evaluation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gauss(size=11, sigma=1.5, device="cpu", dtype=torch.float32):
    ax = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def _ssim_map(mx, my, xx, yy, xy):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    vx, vy, cov = xx - mx * mx, yy - my * my, xy - mx * my
    return ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def ssim_gaussian(x, y):
    """11x11 Gaussian window (sigma 1.5), valid positions, inputs in [0, 1]. Returns [B]."""
    c = x.shape[1]
    g = _gauss(device=x.device, dtype=x.dtype)
    kv, kh = g.view(1, 1, -1, 1).repeat(c, 1, 1, 1), g.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    f = lambda t: F.conv2d(F.conv2d(t, kv, groups=c), kh, groups=c)
    return _ssim_map(f(x), f(y), f(x * x), f(y * y), f(x * y)).mean((1, 2, 3))


def ssim_uniform(x, y):
    """Padded 11x11 uniform window: the definition the old training loss used. Returns [B]."""
    f = lambda t: F.avg_pool2d(t, 11, 1, 5)
    return _ssim_map(f(x), f(y), f(x * x), f(y * y), f(x * y)).mean((1, 2, 3))


def psnr(x, y):
    """Per-image PSNR, inputs in [0, 1]. Returns [B]."""
    return -10 * torch.log10(((x - y) ** 2).mean((1, 2, 3)).clamp_min(1e-10))


def _sobel(x):
    k = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype)
    c = x.shape[1]
    w = torch.stack([k, k.t()])[:, None].repeat(c, 1, 1, 1)
    return F.conv2d(x, w, groups=c)


def edge_l1(x, y):
    """Edge error: mean absolute difference of RGB Sobel responses (valid positions). Lower is better."""
    return (_sobel(x) - _sobel(y)).abs().mean((1, 2, 3))


class RestorationLoss(nn.Module):
    """Charbonnier + Sobel + FFT magnitude + Gaussian SSIM.

    The FFT is orthonormal, so its weight does not depend on the crop size.
    Call outside autocast (FP32).
    """
    def __init__(self, edge=0.05, fft=0.1, ssim=0.15):
        super().__init__()
        self.w = (edge, fft, ssim)

    def forward(self, x, y):
        x, y = x.float(), y.float()
        e, f, s = self.w
        charb = torch.sqrt((x - y) ** 2 + 1e-6).mean()
        fft = (torch.fft.rfft2(x, norm="ortho").abs() - torch.fft.rfft2(y, norm="ortho").abs()).abs().mean()
        edge = edge_l1(x, y).mean()
        ssim = 1 - ssim_gaussian(x, y).mean()
        return charb + e * edge + f * fft + s * ssim, dict(charb=charb, edge=edge, fft=fft, ssim=ssim)
