"""Build figures/qualitative.png. Run from the project folder: python paper/make_qualitative.py"""
import os
import sys

sys.path.insert(0, os.getcwd())
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import DEFAULT_DATA, read_rgb
from inference import restore
from model import load_model

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 9})
d = pd.read_csv("results/legacy/per_image.csv").set_index("filename")
g = d["native:psnr"] - d["input:psnr"]


def med(s):
    x = g[d.source == s]
    return (x - x.median()).abs().idxmin()


rows = [("(a) RainDrop", med("raindrop")), ("(b) Outdoor-Rain", med("outdoor_rain")),
        ("(c) Snow100K", med("snow100k")), ("(d) Worst square", (d["square:psnr"] - d["input:psnr"]).idxmin())]
print(rows)
m = load_model("model_best.pth", "cuda")
fig, ax = plt.subplots(4, 4, figsize=(7.16, 4.15))
for r, (name, f) in enumerate(rows):
    inp, tar = (read_rgb(os.path.join(DEFAULT_DATA, "full", k, f)) for k in ("input", "target"))
    h, w = inp.shape[:2]
    cw, ch = 280, 140
    y, x = (h - ch) // 2, (w - cw) // 2
    for c, (lab, im) in enumerate((("Input", inp), ("Square resized", restore(m, inp, "square")),
                                   ("Native", restore(m, inp, "native")), ("Clean target", tar))):
        a = ax[r, c]
        a.imshow(im[y:y + ch, x:x + cw], interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        if c < 3:
            lab += f", {10 * np.log10(255 ** 2 / np.mean((im.astype(float) - tar) ** 2)):.2f} dB"
        a.set_title(lab, fontsize=8.5, pad=2)
    ax[r, 0].set_ylabel(name, fontsize=8.5, labelpad=3)
fig.subplots_adjust(left=.022, right=.999, top=.965, bottom=.005, wspace=.025, hspace=.17)
fig.savefig("paper/figures/qualitative.png", dpi=400)
