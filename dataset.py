"""Paired data loading driven by a split manifest (see make_split.py)."""
import json
import os
import random
import re

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)
SOURCES = ("raindrop", "outdoor_rain", "snow100k")
DEFAULT_DATA = os.environ.get("AD2_DATA") or next(
    (p for p in ("dataset", r"D:\project\AD2reatformer\dataset") if os.path.isdir(os.path.join(p, "full", "input"))),
    "dataset")


def source_of(name):
    """Source dataset = degradation type, read from its naming scheme."""
    if re.match(r"^\d+_rain\.", name):
        return "raindrop"
    if re.match(r"^im_\d+_s\d+_a\d+\.", name):
        return "outdoor_rain"
    return "snow100k"


def filename_group(name):
    """The four filename groups used in the submitted paper."""
    n = name.lower()
    return next((g for g in ("rain", "snow", "winter") if g in n), "other")


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0


class WeatherDataset(Dataset):
    """Same-location crop pairs. Images smaller than the crop are scaled up, keeping aspect ratio."""
    def __init__(self, manifest, split, data_root=DEFAULT_DATA, crop=128, train=True):
        with open(manifest) as f:
            self.files = json.load(f)[split]
        self.root, self.crop, self.train = os.path.join(data_root, "full"), crop, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        name, c = self.files[i], self.crop
        inp = read_rgb(os.path.join(self.root, "input", name))
        tar = read_rgb(os.path.join(self.root, "target", name))
        if inp.shape != tar.shape:
            raise ValueError(f"Pair dimensions differ: {name}")
        h, w = inp.shape[:2]
        if min(h, w) < c:
            s = c / min(h, w)
            size = (max(c, round(w * s)), max(c, round(h * s)))
            inp, tar = (cv2.resize(t, size, interpolation=cv2.INTER_LINEAR) for t in (inp, tar))
            h, w = inp.shape[:2]
        top, left = ((random.randint(0, h - c), random.randint(0, w - c)) if self.train
                     else ((h - c) // 2, (w - c) // 2))
        inp, tar = (t[top:top + c, left:left + c] for t in (inp, tar))
        if self.train:
            # Horizontal flip only: rain and snow fall downwards.
            if random.random() < 0.5:
                inp, tar = inp[:, ::-1], tar[:, ::-1]
        return to_tensor(inp), to_tensor(tar), SOURCES.index(source_of(name))
