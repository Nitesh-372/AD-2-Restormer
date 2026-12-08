"""Build a scene-disjoint split WITHOUT touching or copying any image.

The test set is the paper's own 500 images (so results stay comparable). Every other
image that shares a scene with a test image is excluded from training and validation.
Scenes are linked by: identical target pixels, near-identical target (perceptual hash),
or the same Outdoor-Rain scene id (im_0123_*).
"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from dataset import DEFAULT_DATA, SOURCES, read_rgb, source_of


def fingerprint(path):
    img = read_rgb(path)
    exact = hashlib.sha256(str(img.shape).encode() + img.tobytes()).hexdigest()
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    return exact, np.packbits(g[:, 1:] > g[:, :-1]), cv2.resize(img, (8, 8), interpolation=cv2.INTER_AREA).astype(np.int16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--out", default="splits/scene_disjoint.json")
    p.add_argument("--val-per-source", type=int, default=100)
    p.add_argument("--hamming", type=int, default=20, help="max differing bits of 256")
    p.add_argument("--color", type=float, default=12, help="max mean 8x8 colour difference")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    files = sorted(os.listdir(os.path.join(a.data, "full", "input")))
    test = sorted(os.listdir(os.path.join(a.data, "test", "input")))
    old_train = set(os.listdir(os.path.join(a.data, "train", "input")))
    with ThreadPoolExecutor(8) as ex:
        fp = list(ex.map(lambda f: fingerprint(os.path.join(a.data, "full", "target", f)), files))
    print("fingerprinted", len(files), flush=True)

    parent = list(range(len(files)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, f in enumerate(files):
        keys = [fp[i][0]]
        if source_of(f) == "outdoor_rain":
            keys.append("_".join(f.split("_")[:2]))
        for k in keys:
            parent[find(i)] = find(first.setdefault(k, i))
    exact_groups = len({find(i) for i in range(len(files))})

    bits = np.array([x[1] for x in fp])
    col = np.array([x[2] for x in fp]).reshape(len(files), -1)
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)
    near = 0
    for i in range(len(files) - 1):
        d = pop[bits[i + 1:] ^ bits[i]].sum(1, dtype=np.int32)
        for j in np.nonzero(d <= a.hamming)[0] + i + 1:
            if find(i) != find(j) and np.abs(col[i] - col[j]).mean() <= a.color:
                parent[find(i)] = find(j)
                near += 1

    groups = defaultdict(list)
    for i, f in enumerate(files):
        groups[find(i)].append(f)
    group_of = {f: g for g, fs in groups.items() for f in fs}
    test_groups = {group_of[f] for f in test}
    excluded = [f for f in files if group_of[f] in test_groups and f not in set(test)]

    rng = random.Random(a.seed)
    rest = sorted((g for g in groups if g not in test_groups), key=lambda g: groups[g][0])
    rng.shuffle(rest)
    val, val_groups, n = [], set(), Counter()
    for g in rest:
        # Outdoor-Rain reuses RainDrop's clean photos, so one scene can span both sources.
        pick = rng.choice([f for s in sorted({source_of(f) for f in groups[g]})
                           for f in [rng.choice([x for x in groups[g] if source_of(x) == s])]])
        s = source_of(pick)
        if n[s] < a.val_per_source:
            val.append(pick)                    # one image per validation scene
            val_groups.add(g)
            n[s] += 1
    train = [f for g in rest if g not in val_groups for f in groups[g]]

    assert not ({group_of[f] for f in train} & (test_groups | val_groups)) and not (val_groups & test_groups)
    info = dict(
        pool=len(files), groups_exact_or_scene_id=exact_groups, near_duplicate_merges=near, groups=len(groups),
        largest_groups=sorted((len(v) for v in groups.values()), reverse=True)[:5],
        excluded_share_scene_with_test=len(excluded), hamming=a.hamming, color=a.color, seed=a.seed,
        sizes={k: dict(total=len(v), **{s: sum(source_of(f) == s for f in v) for s in SOURCES})
               for k, v in (("train", train), ("val", val), ("test", test))})
    old_groups = {group_of[f] for f in old_train if f in group_of}
    clean = [f for f in test if group_of[f] not in old_groups]
    info["old_test_images_sharing_scene_with_old_train"] = len(test) - len(clean)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(info=info, train=sorted(train), val=sorted(val), test=test,
                       test_clean_for_legacy=clean, excluded=excluded), f, indent=0)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
