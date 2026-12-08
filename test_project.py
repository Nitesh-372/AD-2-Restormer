"""Fast checks: python -m pytest test_project.py"""
import json

import numpy as np
import pytest
import torch

from inference import restore
from metrics import RestorationLoss, psnr, ssim_gaussian
from model import build_model, count_params, load_model
from train import VARIANTS


@pytest.mark.parametrize("v", VARIANTS)
@pytest.mark.parametrize("mode", ["square", "aspect", "native", "tiled"])
def test_identity_at_init_and_shape(v, mode):
    if mode == "tiled" and v not in ("film", "spatial", "none"):
        pytest.skip("same code path")
    m = build_model(v, dim=8, num_blocks=(1, 1, 1))[0].eval()
    img = np.random.default_rng(0).integers(0, 255, (93, 141, 3), dtype=np.uint8)
    out = restore(m, img, mode, size=64, tile=64, overlap=16)
    assert out.shape == img.shape
    if mode in ("native", "tiled"):
        assert np.abs(out.astype(int) - img).max() <= 1      # truncation only


@pytest.mark.parametrize("v", [v for v in VARIANTS if not v.startswith("none")])
def test_conditioning_gets_gradient(v):
    m = build_model(v, dim=8, num_blocks=(1, 1, 1))[0]
    torch.nn.init.normal_(m.residual_conv[-1].weight, std=0.1)
    for f in (m.film1, m.film2, m.film3):
        if hasattr(f, "gamma_bias"):
            torch.nn.init.constant_(f.gamma_bias, 0.1)
        else:
            torch.nn.init.normal_(f.mlp[0].weight, std=0.1)
    x = torch.rand(2, 3, 64, 64)
    RestorationLoss()(m(x)[0], torch.rand_like(x))[0].backward()
    assert m.deg_encoder.conv[0].weight.grad.abs().sum() > 0


def test_capacity_is_matched():
    n = {v: count_params(build_model(v)[0]) for v in ("film", "none_wide", "spatial")}
    assert n["film"] == n["spatial"]
    assert abs(n["none_wide"] / n["film"] - 1) < 0.005


def test_spatial_descriptor_is_local():
    e = build_model("spatial")[0].deg_encoder
    a = torch.rand(1, 3, 128, 128)
    b = a.clone()
    b[..., 64:] = 0                                          # change the right half only
    ta, tb = e(a)[0], e(b)[0]
    assert torch.allclose(ta[..., 0], tb[..., 0]) and not torch.allclose(ta[..., 3], tb[..., 3])


def test_metrics():
    x = torch.rand(2, 3, 40, 40)
    assert torch.allclose(ssim_gaussian(x, x), torch.ones(2))
    assert torch.allclose(psnr(torch.zeros_like(x), torch.ones_like(x)), torch.zeros(2))


def test_paper_checkpoint_loads():
    assert count_params(load_model("model_best.pth")) == 2101431


def test_split_is_disjoint():
    d = json.load(open("splits/scene_disjoint.json"))
    parts = [set(d[k]) for k in ("train", "val", "test", "excluded")]
    assert sum(map(len, parts)) == len(set().union(*parts))
    scene = lambda s: {f.split("_")[1] for f in s if f.startswith("im_")}
    tr, va, te = map(scene, parts[:3])
    assert not (tr & va or tr & te or va & te)
