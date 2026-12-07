#!/usr/bin/env python3
"""Convert VisDrone DET annotations to YOLO txt labels + a data yaml for Ultralytics training.

Usage
-----
  python visdrone_to_yolo.py --root ../assets/VisDrone2019-DET-train --split train
  python visdrone_to_yolo.py --root ../assets/VisDrone2019-DET-val   --split val
"""
from __future__ import annotations

import argparse
import os

NAMES = ["pedestrian", "people", "bicycle", "car", "van",
         "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def convert(root: str, split: str) -> tuple[int, int]:
    img_dir = os.path.join(root, "images")
    ann_dir = os.path.join(root, "annotations")
    lab_dir = os.path.join(root, "labels")
    os.makedirs(lab_dir, exist_ok=True)
    from PIL import Image

    n_img = n_box = 0
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith((".jpg", ".png")):
            continue
        stem = os.path.splitext(fn)[0]
        with Image.open(os.path.join(img_dir, fn)) as im:
            w, h = im.size
        rows = []
        lab = os.path.join(ann_dir, stem + ".txt")
        if os.path.exists(lab):
            with open(lab) as f:
                for line in f:
                    p = line.strip().split(",")
                    if len(p) < 6:
                        continue
                    x, y, bw, bh = (float(v) for v in p[:4])
                    score, cls = int(float(p[4])), int(float(p[5]))
                    if score == 0 or not 1 <= cls <= 10:
                        continue
                    cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
                    if bw <= 1 or bh <= 1:
                        continue
                    rows.append(f"{cls - 1} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
        with open(os.path.join(lab_dir, stem + ".txt"), "w") as f:
            f.write("\n".join(rows))
        n_img += 1
        n_box += len(rows)
    return n_img, n_box


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    args = ap.parse_args(argv)
    out = os.path.join(args.root, "labels")
    if os.path.exists(out) and os.listdir(out):
        print(f"{out} already populated; reusing")
    else:
        n_img, n_box = convert(args.root, args.split)
        print(f"{args.split}: {n_img} images, {n_box} boxes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
