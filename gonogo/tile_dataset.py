#!/usr/bin/env python3
"""Tile images into native-resolution crops for scale-aware training.

Why: training at 640 on 1920x1080 frames makes sub-8-px objects 2.7 px, so the detector never
learns them. Tiling first keeps them at 8 px, which is the only way to test whether the placement
ceiling is a training artefact or a hard limit.

Usage
-----
  python tile_dataset.py --images DIR --labels DIR --out DIR --tile 640 --overlap 0.2
"""
from __future__ import annotations

import argparse
import os

from PIL import Image


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--min-boxes", type=int, default=1)
    ap.add_argument("--tiny-only", action="store_true", help="keep tiles with a sub-8px box only")
    args = ap.parse_args(argv)

    img_out = os.path.join(args.out, "images")
    lab_out = os.path.join(args.out, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lab_out, exist_ok=True)

    step = int(args.tile * (1 - args.overlap))
    n_img = n_kept = n_box = 0
    for fn in sorted(os.listdir(args.images)):
        if not fn.lower().endswith((".jpg", ".png")):
            continue
        n_img += 1
        stem = os.path.splitext(fn)[0]
        lab_path = os.path.join(args.labels, stem + ".txt")
        rows = []
        if os.path.exists(lab_path):
            for line in open(lab_path):
                p = line.split()
                if len(p) >= 5:
                    rows.append((int(float(p[0])), *(float(v) for v in p[1:5])))
        with Image.open(os.path.join(args.images, fn)) as im:
            im = im.convert("RGB")
            W, H = im.size
            for y0 in range(0, max(H - args.tile + 1, 1), step):
                for x0 in range(0, max(W - args.tile + 1, 1), step):
                    x1, y1 = min(x0 + args.tile, W), min(y0 + args.tile, H)
                    x0c, y0c = max(x1 - args.tile, 0), max(y1 - args.tile, 0)
                    tw, th = x1 - x0c, y1 - y0c
                    kept = []
                    for c, cx, cy, bw, bh in rows:
                        ax, ay = cx * W, cy * H
                        aw, ah = bw * W, bh * H
                        if not (x0c <= ax < x1 and y0c <= ay < y1):
                            continue
                        nx0, ny0 = max(ax - aw / 2, x0c), max(ay - ah / 2, y0c)
                        nx1, ny1 = min(ax + aw / 2, x1), min(ay + ah / 2, y1)
                        nw, nh = nx1 - nx0, ny1 - ny0
                        if nw < 2 or nh < 2:
                            continue
                        kept.append((c, (nx0 + nw / 2 - x0c) / tw, (ny0 + nh / 2 - y0c) / th,
                                     nw / tw, nh / th, (nw * nh) ** 0.5))
                    if len(kept) < args.min_boxes:
                        continue
                    if args.tiny_only and not any(k[5] < 8 for k in kept):
                        continue
                    name = f"{stem}_{x0c}_{y0c}"
                    im.crop((x0c, y0c, x0c + tw, y0c + th)).save(
                        os.path.join(img_out, name + ".jpg"), quality=92)
                    with open(os.path.join(lab_out, name + ".txt"), "w") as f:
                        for c, cx, cy, bw, bh, _ in kept:
                            f.write(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                    n_kept += 1
                    n_box += len(kept)
        if n_img % 500 == 0:
            print(f"{n_img} images -> {n_kept} tiles", flush=True)
    print(f"done: {n_img} images, {n_kept} tiles, {n_box} boxes -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
