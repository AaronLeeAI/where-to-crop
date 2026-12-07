#!/usr/bin/env python3
"""SAHI auto-slicing baseline under our export format.

Produces COCO results for the standard SAHI pipeline (no full-frame pass, no score cut-off) and
records the realised number of detector forwards per image, so the cost axis stays comparable with
the five-arm matrix.

Usage
-----
  python sahi_baseline.py --gt runs/visdrone_dfine/gt.json \
      --images assets/VisDrone2019-DET-val/images \
      --weights assets/yolo11n_visdrone.pt \
      --slice 512 --overlap 0.2 --device 0 --out runs_diag/sahi/arms/auto/preds.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--slice", type=int, default=512)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    with open(args.gt) as f:
        gt = json.load(f)
    meta = {im["id"]: im for im in gt["images"]}
    ids = [im["id"] for im in gt["images"]]
    if args.limit:
        ids = ids[: args.limit]

    det = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.weights,
        confidence_threshold=args.conf,
        device=f"cuda:{args.device}",
        image_size=args.imgsz,
    )
    names = det.category_names  # model-side names, mapped below

    # map model class names to gt category ids (same rule as produce_preds)
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from produce_preds import build_class_map

    idx2name = {i: n for i, n in enumerate(names)}
    cmap = build_class_map(idx2name, gt["categories"])

    rows, forwards, t_all = [], [], []
    for n, iid in enumerate(ids):
        path = os.path.join(args.images, meta[iid]["file_name"])
        t0 = time.perf_counter()
        res = get_sliced_prediction(
            path, det,
            slice_height=args.slice, slice_width=args.slice,
            overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
            postprocess_type="NMM", postprocess_match_metric="IOU",
            postprocess_match_threshold=0.5, verbose=0,
        )
        W, H = meta[iid]["width"], meta[iid]["height"]
        for p in res.object_prediction_list:
            b = p.bbox  # xyxy in original pixels
            cid = cmap.get(int(p.category.id))
            if cid is None:
                continue
            x0, y0 = max(b.minx, 0), max(b.miny, 0)
            x1, y1 = min(b.maxx, W), min(b.maxy, H)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            rows.append({"image_id": iid, "category_id": cid,
                         "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                         "score": float(p.score.value)})
        n_sl = len(res.sliced_prediction_inputs) if hasattr(res, "sliced_prediction_inputs") else None
        if n_sl is None:
            n_sl = int(np.ceil(H / (args.slice * (1 - args.overlap)))) * \
                   int(np.ceil(W / (args.slice * (1 - args.overlap))))
        forwards.append(n_sl)
        t_all.append(time.perf_counter() - t0)
        if (n + 1) % 50 == 0:
            print(f"{n+1}/{len(ids)} images, {len(rows)} dets, "
                  f"mean forwards {np.mean(forwards):.2f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f)
    side = args.out.replace(".json", "_cost.json")
    with open(side, "w") as f:
        json.dump({"forwards_per_image": [int(v) for v in forwards],
                   "forwards_mean": float(np.mean(forwards)),
                   "e2e_ms_p50": float(np.percentile(t_all, 50) * 1000),
                   "e2e_ms_worst": float(np.max(t_all) * 1000),
                   "slice": args.slice, "overlap": args.overlap, "imgsz": args.imgsz}, f, indent=2)
    print(f"done: {len(ids)} images, {len(rows)} dets, mean forwards {np.mean(forwards):.2f} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
