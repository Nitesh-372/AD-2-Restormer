"""Restore one image. Example:
    python test.py --input photo.png --target clean.png --mode native
"""
import argparse
import time
import warnings

import cv2
import torch

from dataset import read_rgb
from inference import restore
from model import load_model


warnings.filterwarnings("ignore")                  # hide library deprecation notices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--target", help="clean reference, for PSNR/SSIM")
    p.add_argument("--output", default="output.png")
    p.add_argument("--weights", default="model_best.pth")
    p.add_argument("--mode", default="native", choices=["native", "tiled", "tiled_shared", "aspect", "square"])
    p.add_argument("--runs", type=int, default=30, help="timed runs")
    p.add_argument("--fp32", action="store_true", help="full precision, as in the paper's tables (slower)")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.weights, device)          # strict: fails loudly on a bad checkpoint
    fp16 = device == "cuda" and not a.fp32
    if fp16:
        model = model.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True

    def run():
        with torch.amp.autocast(device, enabled=fp16):
            return restore(model, img, a.mode)

    img = read_rgb(a.input)
    for _ in range(10):                            # warm-up
        run()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(a.runs):
        out = run()                                # ends with a copy to CPU, so it is synchronised
    ms = (time.perf_counter() - t) / a.runs * 1000
    cv2.imwrite(a.output, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(f"Image: {a.input}  ({img.shape[1]}x{img.shape[0]}, {a.mode} mode, {'FP16' if fp16 else 'FP32'})")
    print("\nSPEED")
    print(f"Latency      {ms:.1f} ms per image (mean of {a.runs} runs)")
    print(f"Throughput   {1000 / ms:.2f} images per second")
    if device == "cuda":
        print(f"GPU memory   {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB   ({torch.cuda.get_device_name(0)})")
    panels = [img, out]
    if a.target:
        clean = read_rgb(a.target)
        from evaluate import Scorer                # the same metrics as the paper's evaluation
        score = Scorer(device)
        before, after = score(img, clean), score(out, clean)
        print(f"\n{'QUALITY':24s}{'Before':>10s}{'After':>10s}")
        for key, label, better in (("psnr", "PSNR (dB)", 1), ("ssim", "SSIM", 1), ("lpips", "LPIPS", -1),
                                   ("dists", "DISTS", -1), ("edge", "Edge L1", -1)):
            p0, p1 = before[key], after[key]
            verdict = "better" if (p1 - p0) * better > 0 else "worse"
            print(f"{label + (' (higher=better)' if better > 0 else ' (lower=better)'):24s}{p0:10.4f}{p1:10.4f}   {verdict}")
        panels.append(clean)
    cv2.imwrite("comparison.png", cv2.cvtColor(cv2.hconcat(panels), cv2.COLOR_RGB2BGR))
    print(f"\nSaved {a.output} and comparison.png (before | after{' | clean' if a.target else ''})")


if __name__ == "__main__":
    main()
