"""Supplementary checks for the paper revision (about 15 minutes on an RTX 3050 Laptop).

1. Equal-pixel-count aspect-preserving resize, to isolate aspect distortion (R1-5).
2. FP16 quality and latency of the paper checkpoint.
3. Descriptor interventions on the retrained FiLM model.
Writes results/extra.json and results/extra_per_image.csv.
"""
import csv, json, os, time
import cv2, numpy as np, torch
from dataset import DEFAULT_DATA, read_rgb, source_of, to_tensor
from evaluate import Gates, Scorer, ci
from inference import _resize, restore, to_uint8
from metrics import psnr
from model import load_model

D = "cuda"
cv2.setNumThreads(1)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
files = json.load(open("splits/scene_disjoint.json"))["test"]
read = lambda k, f: read_rgb(os.path.join(DEFAULT_DATA, "full", k, f))
old, new, score = load_model("model_best.pth", D), load_model("runs/film_s0/best.pt", D), Scorer(D)


def area_size(w, h, area=256 * 256):
    """Aspect-preserving size, multiples of 8, with about the pixel count of 256x256."""
    s = (area / (w * h)) ** 0.5
    return round(w * s / 8) * 8, round(h * s / 8) * 8


def area(img):
    h, w = img.shape[:2]
    with torch.inference_mode():
        return _resize(to_uint8(old(to_tensor(_resize(img, *area_size(w, h)))[None].to(D))[0]), w, h)


def fp16(mode, img, model=old):
    with torch.autocast(D, dtype=torch.float16):
        return restore(model, img, mode)


gates, rows = Gates(new), []
for i, f in enumerate(files):
    a, t = read("input", f), read("target", f)
    h, w = a.shape[:2]
    sw, sh = area_size(w, h)
    r = dict(filename=f, source=source_of(f), width=w, height=h, work_w=sw, work_h=sh)
    with torch.inference_mode():
        tok = new.deg_encoder(to_tensor(cv2.resize(read("input", files[(i + 250) % 500]), (256, 256)))[None].to(D))[0]
    for n, img in (("area", area(a)), ("rt_target_area", _resize(_resize(t, sw, sh), w, h)),
                   ("fp16_native", fp16("native", a)), ("fp16_square", fp16("square", a)),
                   ("film_s0", restore(new, a, "native")),
                   ("film_s0_off", gates.run(lambda: restore(new, a, "native"), off=(0, 1, 2))),
                   ("film_s0_swapped", restore(new, a, "native", token=tok))):
        r.update({f"{n}:{m}": v for m, v in score(img, t).items()})
    rows.append(r)
    if (i + 1) % 100 == 0:
        print(i + 1, flush=True)
with open("results/extra_per_image.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, list(rows[0])); wr.writeheader(); wr.writerows(rows)
cols = [k for k in rows[0] if ":" in k]
out = {"means": {k: float(np.mean([r[k] for r in rows])) for k in cols}}
leg = {r["filename"]: r for r in csv.DictReader(open("results/legacy/per_image.csv"))}
L = lambda v, m: np.array([float(leg[r["filename"]][f"{v}:{m}"]) for r in rows])
X = lambda v, m: np.array([r[f"{v}:{m}"] for r in rows])
M = ("psnr", "ssim", "lpips", "dists", "edge")
out["area_minus_square"] = {m: ci(X("area", m) - L("square", m)) for m in M}
out["native_minus_area"] = {m: ci(L("native", m) - X("area", m)) for m in M}
out["fp16_minus_fp32_native"] = {m: ci(X("fp16_native", m) - L("native", m)) for m in M}
out["fp16_minus_fp32_square"] = {m: ci(X("fp16_square", m) - L("square", m)) for m in M}
for v in ("off", "swapped"):
    out[f"film_s0_{v}_minus_intact"] = {m: ci(X(f"film_s0_{v}", m) - X("film_s0", m)) for m in M}
del score; torch.cuda.empty_cache()
ref = next(r["filename"] for r in rows if (r["width"], r["height"]) == (720, 480))
img = read("input", ref)
sq = torch.rand(1, 3, 256, 256, device=D)
def fwd():
    with torch.inference_mode(), torch.autocast(D, dtype=torch.float16):
        old(sq)
    torch.cuda.synchronize()
jobs = {"fp16_forward256": fwd, **{f"fp16_{m}": (lambda m=m: fp16(m, img)) for m in ("square", "native", "tiled_shared")},
        "fp32_area": lambda: area(img), **{f"fp32_{m}": (lambda m=m: restore(old, img, m)) for m in ("square", "native")}}
out["timing"] = {"image": ref}
for n, fn in jobs.items():
    for _ in range(10): fn()
    torch.cuda.reset_peak_memory_stats(); ts = []
    for _ in range(100):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    out["timing"][n] = dict(mean=float(np.mean(ts)), p50=float(np.median(ts)), p95=float(np.percentile(ts, 95)),
                            peak_mib=torch.cuda.max_memory_allocated() / 2**20)
json.dump(out, open("results/extra.json", "w"), indent=1)
print(json.dumps(out, indent=1))
