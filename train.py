"""Train one variant with a fixed, fully logged protocol. Re-run the same command to resume.

    python train.py --variant film --seed 0 --steps 20000
Writes runs/<variant>_s<seed>/{args.json, log.csv, last.pt, best.pt}. Never touches model*.pth.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import time
from collections import Counter

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from dataset import DEFAULT_DATA, SOURCES, WeatherDataset, source_of
from metrics import RestorationLoss, psnr, ssim_gaussian
from model import build_model, count_params

VARIANTS = ("film", "film_noaux", "none", "none_wide", "spatial", "ungated", "cln", "concat", "scale", "shift")


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, default="film")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--crop", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--aux", type=float, default=0.02, help="weight of the source-classification loss")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--manifest", default="splits/scene_disjoint.json")
    p.add_argument("--out", help="default runs/<variant>_s<seed>")
    return p.parse_args(argv)


def save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


@torch.inference_mode()
def validate(model, loader, device):
    """Per-image PSNR/SSIM on native-scale 256x256 centre crops."""
    model.eval()
    ps, ss, src = [], [], []
    for x, y, s in loader:
        with torch.amp.autocast(device, enabled=device == "cuda"):
            o = model(x.to(device))[0]
        o = o.float().clamp(0, 1)
        y = y.to(device)
        ps += psnr(o, y).tolist()
        ss += ssim_gaussian(o, y).tolist()
        src += s.tolist()
    by = {SOURCES[k]: sum(p for p, s in zip(ps, src) if s == k) / max(src.count(k), 1) for k in range(len(SOURCES))}
    return sum(ps) / len(ps), sum(ss) / len(ss), by


def train(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = a.out or os.path.join("runs", f"{a.variant}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    model, cfg = build_model(a.variant, num_degradations=len(SOURCES))
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    gates = [q for n, q in model.named_parameters() if n.endswith("gamma_bias")]
    gate_ids = set(map(id, gates))
    opt = torch.optim.AdamW([
        {"params": [q for q in model.parameters() if id(q) not in gate_ids], "weight_decay": 1e-4},
        {"params": gates, "weight_decay": 0.0}] if gates else model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    crit = RestorationLoss()
    use_aux = a.variant != "film_noaux" and cfg["conditioning"] != "none"

    # These must not change between sessions of one run.
    settings = {k: v for k, v in vars(a).items() if k not in ("workers", "data", "out")}
    settings["manifest_sha256"] = hashlib.sha256(open(a.manifest, "rb").read()).hexdigest()
    step, best, last = 0, 0.0, os.path.join(out, "last.pt")
    if os.path.exists(last):
        c = torch.load(last, map_location=device, weights_only=True)
        if c["settings"] != settings:
            diff = {k: (c["settings"].get(k), v) for k, v in settings.items() if c["settings"].get(k) != v}
            raise SystemExit(f"{out} was trained with different settings {diff}; use another --out")
        model.load_state_dict(c["model"])
        ema.load_state_dict(c["ema"])
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"])
        step, best = c["step"], c["best"]
        print(f"resuming at step {step}")
    if step >= a.steps:
        print(f"{out}: already complete")
        return out
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(dict(settings, config=cfg, parameters=count_params(model), torch=torch.__version__,
                       device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu"), f, indent=1)

    tr = WeatherDataset(a.manifest, "train", a.data, a.crop, True)
    va = WeatherDataset(a.manifest, "val", a.data, 256, False)
    n = Counter(map(source_of, tr.files))
    weights = [n[source_of(f)] ** -0.5 for f in tr.files]      # softened source balancing
    # Data order and crops depend only on seed and step, so all variants see the same stream.
    gen = torch.Generator().manual_seed(a.seed * 100003 + step)
    loader = DataLoader(tr, a.batch, num_workers=a.workers, pin_memory=device == "cuda", drop_last=True,
                        generator=torch.Generator().manual_seed(a.seed * 100003 + step + 1),
                        sampler=WeightedRandomSampler(weights, (a.steps - step) * a.batch, generator=gen))
    vloader = DataLoader(va, 1, num_workers=min(a.workers, 2))

    log_path = os.path.join(out, "log.csv")
    acc, bad, t0 = Counter(), 0, time.time()
    epochs = a.steps * a.batch / len(tr)        # one epoch = as many crops as there are training images
    bar = tqdm(total=a.steps, initial=step, unit="step", dynamic_ncols=True, smoothing=0.05, mininterval=1,
               desc=f"{a.variant} s{a.seed} epoch {step * a.batch / len(tr):.1f}/{epochs:.1f}")
    for x, y, s in loader:
        model.train()
        cos = max(0.0, step - a.warmup) / max(1, a.steps - a.warmup)
        lr = a.lr * (step + 1) / a.warmup if step < a.warmup else \
            a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * cos))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y, s = (t.to(device, non_blocking=True) for t in (x, y, s))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device, enabled=device == "cuda"):
            pred, logits, _ = model(x)
        loss, parts = crit(pred, y)
        if use_aux:
            parts["aux"] = F.cross_entropy(logits.float(), s)
            loss = loss + a.aux * parts["aux"]
        if not torch.isfinite(loss):
            bad += 1
            if bad > 20:
                raise RuntimeError("loss is repeatedly non-finite")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        d = min(a.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
        acc.update({k: v.detach() for k, v in parts.items()})
        acc["n"] += 1
        bar.update()
        if step % 10 == 0:
            bar.set_description(f"{a.variant} s{a.seed} epoch {step * a.batch / len(tr):.1f}/{epochs:.1f}", refresh=False)
            bar.set_postfix(loss=f"{loss.item():.4f}", best=f"{best:.2f}dB", refresh=False)

        if step % a.val_every == 0 or step == a.steps:
            del pred, logits, loss, parts            # free the 4 GB GPU before validating
            opt.zero_grad(set_to_none=True)
            if device == "cuda":
                torch.cuda.empty_cache()
            bar.set_postfix_str("validating...")
            vp, vs, by = validate(ema, vloader, device)
            if device == "cuda":
                torch.cuda.empty_cache()
            row = dict(step=step, lr=lr, seconds=round(time.time() - t0, 1), val_psnr=vp, val_ssim=vs,
                       **{f"val_{k}": v for k, v in by.items()},
                       **{k: float(v) / acc["n"] for k, v in acc.items() if k != "n"},
                       gates=" ".join(f"{float(g):.4f}" for g in gates))
            new = not os.path.exists(log_path)
            with open(log_path, "a", newline="") as f:
                w = csv.DictWriter(f, list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            bar.write(f"{a.variant} s{a.seed} {step}/{a.steps}  val PSNR {vp:.3f} SSIM {vs:.4f}  "
                  f"({row['seconds']:.0f}s)  gates [{row['gates']}]")
            acc, t0 = Counter(), time.time()
            if vp > best:
                best = vp
                save(dict(ema=ema.state_dict(), config=cfg, step=step, val_psnr=vp, settings=settings),
                     os.path.join(out, "best.pt"))
            save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                      step=step, best=best, settings=settings), last)
    bar.close()
    return out


if __name__ == "__main__":
    train(get_args())
