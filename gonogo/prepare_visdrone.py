#!/usr/bin/env python3
"""Convert VisDrone DET annotations (x,y,w,h,score,class,...) to COCO instance json.

VisDrone class ids 1..10 -> category_id 1..10 (name preserved). score==0 rows are the
"ignore regions" and are dropped, which is the documented convention.

Usage
-----
  python prepare_visdrone.py --images assets/VisDrone2019-DET-val/images \
      --annotations assets/VisDrone2019-DET-val/annotations --out assets/visdrone_val.json
  python prepare_visdrone.py ... --limit 40 --out assets/visdrone_val40.json
"""
from __future__ import annotations

import argparse
import json
import os
from PIL import Image

CLASSES = {
    1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
    6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="VisDrone DET -> COCO json")
    ap.add_argument("--images", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="keep the first N images only")
    ap.add_argument("--min-side", type=int, default=1, help="drop degenerate boxes below this")
    args = ap.parse_args(argv)

    files = sorted(f for f in os.listdir(args.images) if f.lower().endswith((".jpg", ".png")))
    if args.limit:
        files = files[: args.limit]

    images, anns, aid, dropped = [], [], 0, 0
    for idx, fn in enumerate(files):
        with Image.open(os.path.join(args.images, fn)) as im:
            w, h = im.size
        images.append({"id": idx + 1, "file_name": fn, "width": w, "height": h})
        stem = os.path.splitext(fn)[0]
        lab = os.path.join(args.annotations, stem + ".txt")
        if not os.path.exists(lab):
            continue
        with open(lab) as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                x, y, bw, bh = (float(v) for v in parts[:4])
                score, cls = int(float(parts[4])), int(float(parts[5]))
                if score == 0 or cls not in CLASSES:
                    dropped += 1
                    continue
                x, y = max(0.0, x), max(0.0, y)
                bw = min(bw, w - x)
                bh = min(bh, h - y)
                if bw < args.min_side or bh < args.min_side:
                    dropped += 1
                    continue
                aid += 1
                anns.append({"id": aid, "image_id": idx + 1, "category_id": cls,
                             "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                             "area": round(bw * bh, 2), "iscrowd": 0})

    coco = {"images": images, "annotations": anns,
            "categories": [{"id": k, "name": v} for k, v in CLASSES.items()]}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(coco, f)
    small = sum(1 for a in anns if (a["bbox"][2] * a["bbox"][3]) ** 0.5 < 8)
    print(f"{len(images)} images, {len(anns)} boxes ({small} with extent <8px), "
          f"{dropped} dropped -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
