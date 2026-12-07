#!/usr/bin/env python3
"""DOTA ships oriented boxes (8 normalised coords); the cropping pipeline is axis-aligned.

Convert labels_obb -> labels_aabb: take the enclosing axis-aligned rectangle.
This inflates boxes for strongly rotated targets (ships, planes), which is recorded as a
known bias of the DOTA cell rather than hidden.

Usage
-----
  python dota_obb_to_aabb.py --root ../assets/DOTA/DOTAv1 --splits train val
"""
from __future__ import annotations

import argparse
import os

NAMES = ["plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
         "basketball-court", "ground-track-field", "harbor", "bridge",
         "large-vehicle", "small-vehicle", "helicopter", "roundabout",
         "soccer-ball-field", "swimming-pool"]


def convert(in_dir: str, out_dir: str) -> tuple[int, int, int]:
    os.makedirs(out_dir, exist_ok=True)
    n_files = n_boxes = n_bad = 0
    for fn in sorted(os.listdir(in_dir)):
        if not fn.endswith(".txt"):
            continue
        rows = []
        with open(os.path.join(in_dir, fn)) as f:
            for line in f:
                p = line.split()
                if len(p) < 9:
                    n_bad += 1
                    continue
                # DOTA text: <class> x1 y1 x2 y2 x3 y3 x4 y4  (class first, coords after)
                pts = [float(v) for v in p[1:9]]
                xs, ys = pts[0::2], pts[1::2]
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                w, h = x1 - x0, y1 - y0
                if w <= 1e-6 or h <= 1e-6:
                    n_bad += 1
                    continue
                rows.append(f"{int(float(p[0]))} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {w:.6f} {h:.6f}")
        with open(os.path.join(out_dir, fn), "w") as f:
            f.write("\n".join(rows))
        n_files += 1
        n_boxes += len(rows)
    return n_files, n_boxes, n_bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    args = ap.parse_args(argv)
    for split in args.splits:
        src = os.path.join(args.root, "labels", split)
        dst = os.path.join(args.root, "labels_aabb", split)
        nf, nb, nbad = convert(src, dst)
        print(f"{split}: {nf} files, {nb} boxes, {nbad} skipped -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
