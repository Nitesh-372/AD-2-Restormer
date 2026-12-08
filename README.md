# AD²-Restormer

Compact (2.1M-parameter) degradation-aware Restormer for removing rain, raindrops, haze-like veiling and snow from images.

## Setup

    pip install -r requirements.txt

For GPU training, install the CUDA build of PyTorch. The dataset must contain `full/{input,target}`
(`make_split.py` also needs the original `train` and `test` folders). It is looked up in `dataset/`, or wherever the `AD2_DATA` environment variable points.

## Use

| Task | Command |
|---|---|
| Restore one image | `python test.py --input photo.png --mode native` |
| Full evaluation of a checkpoint | `python evaluate.py --weights model_best.pth --name legacy` |
| Rebuild the scene-disjoint split | `python make_split.py` |
| Train one variant | `python train.py --variant film --seed 0 --steps 20000` |
| Matched study: conditioning, capacity, spatial descriptor | `python run_study.py core` |
| Matched study: FiLM and alternatives | `python run_study.py film` |
| Build result tables (Markdown, LaTeX) | `python report.py` |
| Run the tests | `python -m pytest test_project.py` |

Training and evaluation can be stopped and re-run; they resume. On a 4 GB GPU, use `--mode tiled` for large images.

## Data split

`splits/scene_disjoint.json` keeps the paper's 500 test images and removes every image that shares a scene with
them from training and validation. Outdoor-Rain reuses RainDrop's clean photos, so scenes are matched across sources.

## Files

| File | Contents |
|---|---|
| `model.py` | Network, conditioning variants, checkpoint loading |
| `metrics.py` | Losses and metrics; one Gaussian SSIM for both |
| `dataset.py` | Data loading, source labels |
| `inference.py` | Square, aspect-preserving, native and tiled inference |
| `results/` | Measured results |
| `model_best.pth` | Checkpoint evaluated in the submitted paper |

