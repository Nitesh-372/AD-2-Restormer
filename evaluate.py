"""Evaluate one checkpoint on the 500 test pairs: every inference mode, every metric, controls,
conditioning interventions, and latency. FP32, batch 1, sorted order.

    python evaluate.py --weights model_best.pth --name legacy
Writes results/<name>/per_image.csv and summary.json. Interrupted runs resume.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import time
from importlib.metadata import version

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

from dataset import DEFAULT_DATA, filename_group, read_rgb, source_of, to_tensor
from inference import restore, roundtrip
from metrics import edge_l1, psnr, ssim_gaussian, ssim_uniform
from model import count_params, load_model

METRICS = ("psnr", "ssim", "ssim_uniform", "lpips", "dists", "edge")


class Scorer:
    def __init__(self, device):
        import lpips
        from DISTS_pytorch import DISTS
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.dists = DISTS().to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, img, target):
        x, y = (to_tensor(t)[None].to(self.device) for t in (img, target))
        xd, yd = x.double(), y.double()
        return dict(psnr=psnr(xd, yd).item(), ssim=ssim_gaussian(xd, yd).item(),
                    ssim_uniform=ssim_uniform(xd, yd).item(), edge=edge_l1(x, y).item(),
                    lpips=self.lpips(x * 2 - 1, y * 2 - 1).item(), dists=self.dists(x, y).item())


class Gates:
    """Temporarily change the FiLM path of a trained model (inference-only interventions)."""
    def __init__(self, model):
        self.films = [model.film1, model.film2, model.film3]
        self.saved = [f.gamma_bias.detach().clone() for f in self.films]

    def run(self, fn, off=(), mode="film"):
        with torch.no_grad():
            for i, f in enumerate(self.films):
                f.mode = mode
                if i in off:
                    f.gamma_bias.zero_()
        try:
            return fn()
        finally:
            with torch.no_grad():
                for f, g in zip(self.films, self.saved):
                    f.mode = "film"
                    f.gamma_bias.copy_(g)


def ci(d):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(42).integers(0, len(d), (2000, len(d)))].mean(1)
    return [float(d.mean()), *map(float, np.percentile(m, [2.5, 97.5]))]


def summarise(rows, variants):
    out = {"n": len(rows)}
    col = lambda v, m: np.array([float(r[f"{v}:{m}"]) for r in rows])
    for v in variants:
        out[v] = {m: float(col(v, m).mean()) for m in METRICS}
        out[v]["delta_vs_input"] = {m: ci(col(v, m) - col("input", m)) for m in METRICS}
        out[v]["psnr_improved"] = int((col(v, "psnr") > col("input", "psnr")).sum())
        if len(rows) > 2:
            out[v]["ssim_definitions_spearman"] = float(spearmanr(col(v, "ssim"), col(v, "ssim_uniform"))[0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--manifest", default="splits/scene_disjoint.json")
    p.add_argument("--quick", action="store_true", help="native mode + input only (for the matched study)")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    sha = hashlib.sha256(open(a.weights, "rb").read()).hexdigest()
    model = load_model(a.weights, device)
    man = json.load(open(a.manifest))
    files = man["test"][:a.limit]
    read = lambda kind, f: read_rgb(os.path.join(a.data, "full", kind, f))

    modes = ["native"] if a.quick else ["square", "aspect", "native", "tiled"]
    cond = model.conditioning
    if not a.quick and cond not in ("none", "spatial"):
        modes.insert(-1, "tiled_shared")
    interventions = not a.quick and cond == "film"
    gates = Gates(model) if interventions else None

    def images(i, inp, tar):
        yield "input", inp
        if not a.quick:
            for m in ("square", "aspect"):
                yield f"rt_input_{m}", roundtrip(inp, m)
                yield f"rt_target_{m}", roundtrip(tar, m)
        for m in modes:
            yield m, restore(model, inp, m)
        if interventions:
            for m in ("square", "native"):
                go = lambda: restore(model, inp, m)
                yield f"{m}_film_off", gates.run(go, off=(0, 1, 2))
                for k in range(3):
                    yield f"{m}_gate{k + 1}_off", gates.run(go, off=(k,))
                yield f"{m}_scale_only", gates.run(go, mode="scale")
                yield f"{m}_shift_only", gates.run(go, mode="shift")
                # descriptor taken from a different image (fixed pairing across the sorted list)
                other = cv2.resize(read("input", files[(i + len(files) // 2) % len(files)]), (256, 256))
                with torch.inference_mode():
                    tok = model.deg_encoder(to_tensor(other)[None].to(device))[0]
                yield f"{m}_swapped", restore(model, inp, m, token=tok)

    out = os.path.join("results", a.name)
    os.makedirs(out, exist_ok=True)
    path, tag = os.path.join(out, "per_image.csv"), os.path.join(out, "weights.sha256")
    done = {}
    if os.path.exists(path) and os.path.exists(tag) and open(tag).read() == sha:
        done = {r["filename"]: r for r in csv.DictReader(open(path, newline=""))
                if None not in r.values() and "" not in r.values()}
    open(tag, "w").write(sha)

    score, rows, t0 = Scorer(device), [], time.time()
    for i, f in enumerate(files):
        if f in done:
            rows.append(done[f])
            continue
        inp, tar = read("input", f), read("target", f)
        if inp.shape != tar.shape:
            raise ValueError(f"Pair dimensions differ: {f}")
        h, w = inp.shape[:2]
        r = dict(filename=f, width=w, height=h, aspect=w / h, group=filename_group(f), source=source_of(f))
        for v, img in images(i, inp, tar):
            r.update({f"{v}:{m}": x for m, x in score(img, tar).items()})
        rows.append(r)
        if (i + 1) % 25 == 0 or i + 1 == len(files):
            with open(path, "w", newline="") as fh:
                wr = csv.DictWriter(fh, list(r))
                wr.writeheader()
                wr.writerows(rows)
            print(f"{i + 1}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    variants = [k[:-5] for k in rows[0] if k.endswith(":psnr")]

    subsets = {"all": rows}
    for key in ("group", "source"):
        for g in sorted({r[key] for r in rows}):
            subsets[f"{key}={g}"] = [r for r in rows if r[key] == g]
    ar = lambda r: abs(np.log(float(r["width"]) / float(r["height"])))
    for lo, hi in ((0, 0.2), (0.2, 0.35), (0.35, 0.45), (0.45, 9)):
        s = [r for r in rows if lo <= ar(r) < hi]
        if s:
            subsets[f"|log(W/H)| {lo}-{hi}"] = s
    clean = set(man["test_clean_for_legacy"])
    subsets["no scene shared with the old training split"] = [r for r in rows if r["filename"] in clean]
    summary = {k: summarise(s, variants) for k, s in subsets.items() if s}

    timing = {}
    if device == "cuda":
        # Timed on the most common size, not the first file.
        ref = next((r["filename"] for r in rows if (int(r["width"]), int(r["height"])) == (720, 480)), files[0])
        img = read("input", ref)
        del score
        torch.cuda.empty_cache()
        for m in modes:
            for _ in range(10):
                restore(model, img, m)
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(100):
                t = time.perf_counter()
                restore(model, img, m)
                ts.append((time.perf_counter() - t) * 1000)
            timing[m] = dict(image=ref, mean_ms=float(np.mean(ts)), p50=float(np.median(ts)),
                             p95=float(np.percentile(ts, 95)), peak_mib=torch.cuda.max_memory_allocated() / 2 ** 20)

    json.dump(dict(
        weights=a.weights, sha256=sha, parameters=count_params(model), conditioning=cond,
        gates=[float(f.gamma_bias) for f in (model.film1, model.film2, model.film3)
               if f is not None and hasattr(f, "gamma_bias")],
        environment=dict(python=platform.python_version(), torch=torch.__version__, opencv=cv2.__version__,
                         lpips=version("lpips") + " (AlexNet)", dists=version("DISTS-pytorch"),
                         gpu=torch.cuda.get_device_name(0) if device == "cuda" else None, precision="FP32"),
        summary=summary, timing=timing), open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"{'variant':20s}" + "".join(f"{m:>14s}" for m in METRICS))
    for v in variants:
        print(f"{v:20s}" + "".join(f"{summary['all'][v][m]:14.4f}" for m in METRICS))
    print(json.dumps(timing, indent=1))


if __name__ == "__main__":
    main()
