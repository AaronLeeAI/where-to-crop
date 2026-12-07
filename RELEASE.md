# Release assets

Two archives accompany this repository. Both are too large for a normal git history, so they are
published as release assets rather than committed. Their hashes are listed here so that a download
can be verified without trusting the transfer.

| asset | size | sha256 |
|---|---|---|
| `where-to-crop-weights.zip` | 129.9 MB | `422493673eb76b6718e9c791c9629d74696b43b2483848728ec48edb10649562` |
| `where-to-crop-predictions.zip` | 363.8 MB | `3e13c656d572d610a0b80b826a7018de00fd63788ea31d107d6d12a869a89093` |

## `where-to-crop-weights.zip`

Six frozen checkpoints, renamed for clarity. All were trained in this project, none come from the
original paper.

| file | detector | trained on | epochs | imgsz | val AP$_{50:95}$ |
|---|---|---|---|---|---|
| `yolo11n_visdrone_640.pt` | YOLO11n | VisDrone-DET train | 20 | 640 | 0.165 |
| `yolo11n_visdrone_1280.pt` | YOLO11n | VisDrone-DET train | 10 (from the 640 checkpoint) | 1280 | 0.268 |
| `rtdetr_l_visdrone.pt` | RT-DETR-L | VisDrone-DET train | 20 | 640 | 0.275 |
| `dfine_n_visdrone.pth` | D-FINE-N | VisDrone-DET train | 40 | 640 | 0.178 |
| `yolo11n_tinyperson.pt` | YOLO11n | TinyPerson (640 tiles) | 15 | 640 | 0.204 |
| `yolo11n_dota.pt` | YOLO11n | DOTA-v1 (1022 tiles, AABB) | 12 | 1024 | 0.213 |

D-FINE-N needs the upstream repo plus `faster-coco-eval==1.6.6`; the others load directly with
`ultralytics`. Absolute AP values are not comparable with published tables: the schedules are
15-40 epochs against 50-220 in the source benchmarks.

## `where-to-crop-predictions.zip`

Every per-image prediction behind the numbers in the paper, as COCO results JSON, plus the
evaluation annotations used for each cell.

```
runs/visdrone_dfine/arms/{uniform,random,current_rule,learned_topk,cross_image_alloc}/
runs/visdrone_rtdetr/arms/{...}/
runs/visdrone_dfine/gt.json              # VisDrone-val, 548 images, 38 759 boxes
runs/visdrone_rtdetr/gt.json             # same split, same file
runs_diag/_diag640/arms, _diag960/arms   # resolution sweep, YOLO11n-1280 weights
runs_diag/dota11n/                       # DOTA cell (arms + gt)
runs_diag/tp11n/                         # TinyPerson cell (arms + gt, 1200-image subset)
```

Predictions are at `conf = 0.001` with per-class NMS at IoU 0.5 and no score cut-off, i.e. the
same protocol constants as the paper. Reproducing a table means running:

```bash
python gonogo/eval_paired_bootstrap.py --gt <gt.json> \
    --arms uniform=<...>/preds.json --arms current_rule=<...>/preds.json \
    --bucket 0,8 --replicates 1000 --ref uniform
```

Notes on the two diagnostic cells: the DOTA annotations are oriented boxes converted to their
axis-aligned hulls (rotated targets are inflated), and the TinyPerson cell is a 1200-image subset
of a mirrored 640-px-tile release, not the original long-range frames.

## Licence

The checkpoints are trained weights derived from research-only datasets (VisDrone, DOTA,
TinyPerson). They are shared for verification of this paper, not for redistribution or commercial
use. The evaluation annotations in the archive are likewise derived from those datasets and carry
their terms.
