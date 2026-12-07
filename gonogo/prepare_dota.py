#!/usr/bin/env python3
"""Build a COCO json for the DOTA cell from YOLO-format AABB labels.

Usage
-----
  python prepare_dota.py --root ../assets/DOTA/DOTAv1 --split val --out ../assets/dota_val.json
"""
from __future__ import annotations

import argparse
import json
import os

from PIL import Image

NAMES = ["plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
         "basketball-court", "ground-track-field", "harbor", "bridge",
         "large-vehicle", "small-vehicle", "helicopter", "roundabout",
         "soccer-ball-field", "swimming-pool"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--labels", default="labels_aabb")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    img_dir = os.path.join(args.root, "images", args.split)
    lab_dir = os.path.join(args.root, args.labels, args.split)
    images, anns, aid = [], [], 0
    for idx, fn in enumerate(sorted(os.listdir(img_dir))):
        if not fn.lower().endswith((".jpg", ".png")):
            continue
        with Image.open(os.path.join(img_dir, fn)) as im:
            w, h = im.size
        images.append({"id": idx + 1, "file_name": fn, "width": w, "height": h})
        lab = os.path.join(lab_dir, os.path.splitext(fn)[0] + ".txt")
        if not os.path.exists(lab):
            continue
        with open(lab) as f:
            for line in f:
                p = line.split()
                if len(p) < 5:
                    continue
                c, cx, cy, bw, bh = int(float(p[0])), *(float(v) for v in p[1:5])
                x, y = (cx - bw / 2) * w, (cy - bh / 2) * h
                bw, bh = bw * w, bh * h
                if bw < 1 or bh < 1:
                    continue
                aid += 1
                anns.append({"id": aid, "image_id": idx + 1, "category_id": c + 1,
                             "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                             "area": round(bw * bh, 2), "iscrowd": 0})

    coco = {"images": images, "annotations": anns,
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)]}
    with open(args.out, "w") as f:
        json.dump(coco, f)
    tiny = sum(1 for a in anns if (a["bbox"][2] * a["bbox"][3]) ** 0.5 < 8)
    print(f"{len(images)} images, {len(anns)} boxes ({tiny} with extent <8px) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
