> **进度看板：** [PROGRESS.md](PROGRESS.md) — 每次工作的状态、结果、修正与下一步都记在这里。

# Where to Crop, and How Much It Is Worth

Measurement code, paper draft and released results for a study of *budget-constrained resolution
allocation for tiny object detection*. The question is not whether to crop a frame before a second
detector pass, but **where the windows should go, and how much that choice is worth** as the
detector, the resolution and the domain change.

Everything here was produced from scratch: the pipeline, the detectors, the scoring and the
statistics. It is an independent re-measurement of a claim, not a reproduction of any single
paper's numbers.

## What is in the box

```
gonogo/                 measurement infrastructure
  produce_preds.py        five arms: uniform / random / density / utility / cross-image
  eval_paired_bootstrap.py  COCO AP by original-extent bucket, paired bootstrap over images
  run_all.py              pre-registered decision rule, one command per matrix
  make_skeleton.py        creates the runs/ tree and the cost ledger
  check_reported.py       (replication/) recompute a paper's headline numbers from its preds
  prepare_visdrone.py, prepare_dota.py, visdrone_to_yolo.py, tile_dataset.py, dota_obb_to_aabb.py
  config_matrix.yaml      the frozen protocol and decision rule (sha256 in the paper appendix)

draft/                  paper source (IEEEtran) + figures
  00_abstract_intro.tex 02_related.tex 03_protocol.tex 05_results.tex
  06_discussion.tex 06_appendix.tex main.tex refs.bib
  make_figs.py            regenerates Figs. 1-3
  figs/                   fig1_curve, fig2_sweep, fig3_ceiling (pdf + png)
  _build/main.pdf         compiled draft (10 pages)

docs/                   评估回执（可行性判断）, 论文骨架, 复现边界说明
runs/                   per-cell ledger.csv + provenance.json + manifest.json (no predictions)
results*/               verdict.json / verdict.md produced by run_all.py
```

## Headline numbers

Placement (density routing on the frozen detector's own predictions) over uniform tiling at equal
budget, sub-8-px AP:

| configuration | ratio |
|---|---|
| VisDrone / D-FINE-N / 640 / 40 ep | 8.25x |
| VisDrone / YOLO11n / 640 / 20 ep | 5.9x |
| VisDrone / YOLO11n weights, inference at 960 | 2.6x |
| VisDrone / YOLO11n weights, inference at 1280 | 1.75x |
| VisDrone / RT-DETR-L / 640 / 20 ep | 1.6x |
| TinyPerson / YOLO11n / 640 / 15 ep (1200-image subset) | 1.38x, CI [0.0141, 0.0312] |
| DOTA-v1 / YOLO11n / 1024, 8-16 px bucket | 0.86x (reversal) |

Two diagnostics explain the spread: an oracle arm with ground-truth crop detections reaches 0.8856
sub-8-px AP against 0.0267 for the real crop detector under the same windows, and scale-aware
training (tiles at native resolution) leaves the full-frame arm unchanged while lifting the crop
arm, widening the ratio from 5.9x to 14.4x.

## Not in the box

Datasets and detector weights are not redistributed (VisDrone, DOTA and TinyPerson carry their own
licences; the checkpoints are 5-66 MB each). The scripts above download or build everything from
public sources:

```bash
# VisDrone DET (val 78 MB, train 1.5 GB)
curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip
# DOTA-v1 (1.9 GB, oriented boxes are converted to axis-aligned hulls)
curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip
# TinyPerson mirror (597 MB, native 640 px tiles)
curl -LO https://huggingface.co/datasets/ShantyCam/tinyperson/resolve/main/tinyperson.zip
```

Per-image predictions for the full matrix (about 1.5 GB of JSON) are likewise excluded; they
regenerate with

```bash
python gonogo/make_skeleton.py --config gonogo/config_matrix.yaml --runs runs
python gonogo/produce_preds.py --cell runs/visdrone_dfine --gt runs/visdrone_dfine/gt.json \
    --images /path/to/VisDrone2019-DET-val/images --detector dfine \
    --dfine-config configs/dfine/custom/dfine_hgnetv2_n_visdrone.yml \
    --dfine-weights /path/to/best_stg1.pth --device 0 --arms all
python gonogo/run_all.py --config gonogo/config_matrix.yaml --runs runs --replicates 1000
```

## Environment

Python 3.13, `pycocotools`, `pyyaml`, `numpy`, `matplotlib`, `pymupdf`; `ultralytics` 8.4 for the
YOLO/RT-DETR adapters; the D-FINE repo plus `calflops`, `faster-coco-eval==1.6.6` for the D-FINE
adapter. The paper compiles with `tectonic` (no system TeX needed).

## Licence and citation

Code: MIT. Text and figures: CC BY 4.0. Derived annotations are not redistributed because the
source datasets are research-only; the conversion scripts are.
