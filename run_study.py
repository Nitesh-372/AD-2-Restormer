"""Run the matched retraining study. Safe to stop (Ctrl+C) and re-run: it continues where it was.

    python run_study.py core      R2-1 + R2-4: conditioning vs capacity vs spatial descriptor
    python run_study.py film      R2-2: FiLM vs other modulation methods
"""
import argparse
import os
import subprocess
import sys

SETS = {
    "core": ["film", "none_wide", "spatial", "none"],
    "film": ["ungated", "cln", "concat", "scale", "shift", "film_noaux"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("set", choices=SETS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=20000)
    a = p.parse_args()
    for seed in a.seeds:                      # one full seed at a time, so a partial study is still balanced
        for v in SETS[a.set]:
            name = f"{v}_s{seed}"
            print(f"=== {name}", flush=True)
            subprocess.run([sys.executable, "train.py", "--variant", v, "--seed", str(seed),
                            "--steps", str(a.steps)], check=True)
            if not os.path.exists(f"results/{name}/summary.json"):
                subprocess.run([sys.executable, "-W", "ignore", "evaluate.py", "--weights", f"runs/{name}/best.pt",
                                "--name", name, "--quick"], check=True)
    subprocess.run([sys.executable, "report.py"], check=True)


if __name__ == "__main__":
    main()
