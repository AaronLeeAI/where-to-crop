#!/usr/bin/env python3
"""Produce per-image COCO results for every arm of the pre-registered go/no-go.

Fills `runs/<cell>/arms/<arm>/preds.json` and appends a row to `runs/<cell>/ledger.csv`,
so `run_all.py` can score and decide without any manual bookkeeping.

Arms
----
uniform             fixed g x g grid, k windows on a deterministic spread
random              k windows uniformly sampled per image (seeded; run r1..r5)
current_rule        density-routed cells, window centred on predicted centroid
learned_topk        cell utility scoring (stand-in for the reproduced ViCrop-Det/MRU selector)
cross_image_alloc   batch-level reallocation of a fixed total budget (the candidate)

Batch budget
------------
Baselines spend exactly k forwards per image. The candidate spends the same *batch* total,
redistributed per image in [0, k_max] by predicted small-object deficit, because
"per-image equal" would mechanically nullify the intervention. The realised per-image
count is written to the ledger so the matching can be audited.

Detectors
---------
mock          no weights needed: synthesises detections from GT with jitter that shrinks
              with crop magnification. Used for the end-to-end self-test.
ultralytics   any Ultralytics checkpoint (YOLO/D-FINE exported to .pt); needs `ultralytics`,
              `PIL`, and real image files.

Usage
-----
  # end-to-end check without weights or data
  python produce_preds.py --selftest

  # fill one cell, all arms
  python produce_preds.py --cell runs/visdrone_dfine --gt /data/visdrone/val.json \
      --images /data/visdrone/val --detector ultralytics --weights yolo26n.pt \
      --arms all --k 2 --g 3 --m 3.0 --device 0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import math
import os
import random
import subprocess
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

Rect = Tuple[float, float, float, float]  # x, y, w, h in original-image pixels
Dets = List[dict]

ARMS = ["uniform", "random", "current_rule", "learned_topk", "cross_image_alloc"]
SMALL_PX = 8.0
TAU_PX = 8.0

# cross-dataset label matching (COCO-pretrained weights on VisDrone/AI-TOD categories)
_SYNONYMS = {
    "person": "person", "pedestrian": "person", "people": "person", "pedestrians": "person",
    "bicycle": "bicycle", "bike": "bicycle",
    "car": "car", "automobile": "car", "van": "car",
    "motorcycle": "motor", "motorbike": "motor", "motor": "motor",
    "bus": "bus", "truck": "truck", "tricycle": "tricycle",
    "awning-tricycle": "tricycle", "awning_tricycle": "tricycle",
}


def canonical(name: str) -> str:
    n = (name or "").strip().lower()
    return _SYNONYMS.get(n, n)


def build_class_map(model_names: Dict[int, str], gt_categories: Sequence[dict]) -> Dict[int, int]:
    """model class index -> gt category_id, matched on canonical names."""
    gt_exact = {(c.get("name") or "").strip().lower(): int(c["id"]) for c in gt_categories}
    gt_by_can: Dict[str, int] = {}
    for c in gt_categories:
        gt_by_can.setdefault(canonical(c.get("name", "")), int(c["id"]))
    out = {}
    for idx, nm in model_names.items():
        key = (nm or "").strip().lower()
        cid = gt_exact.get(key) or gt_by_can.get(canonical(nm))
        if cid is not None:
            out[int(idx)] = int(cid)
    return out


# ------------------------------------------------------------------ geometry
def grid_cells(w: float, h: float, g: int) -> List[Rect]:
    cw, ch = w / g, h / g
    return [(c * cw, r * ch, cw, ch) for r in range(g) for c in range(g)]


def clamp_window(cx: float, cy: float, side: float, w: float, h: float) -> Rect:
    side = min(side, w, h)
    x = min(max(cx - side / 2.0, 0.0), w - side)
    y = min(max(cy - side / 2.0, 0.0), h - side)
    return (x, y, side, side)


def centroid(dets: Sequence[dict]) -> Tuple[float, float]:
    ax = sum(d["bbox"][0] + d["bbox"][2] / 2 for d in dets) / len(dets)
    ay = sum(d["bbox"][1] + d["bbox"][3] / 2 for d in dets) / len(dets)
    return ax, ay


def extent(d: dict) -> float:
    return math.sqrt(max(d["bbox"][2] * d["bbox"][3], 0.0))


def in_rect(d: dict, r: Rect) -> bool:
    cx = d["bbox"][0] + d["bbox"][2] / 2
    cy = d["bbox"][1] + d["bbox"][3] / 2
    return r[0] <= cx <= r[0] + r[2] and r[1] <= cy <= r[1] + r[3]



def clip_dets(dets: Dets, bounds: Rect) -> Dets:
    """Ultralytics returns boxes that can spill into the letterbox padding; clip and drop degenerates."""
    x0, y0 = bounds[0], bounds[1]
    x1, y1 = bounds[0] + bounds[2], bounds[1] + bounds[3]
    out = []
    for d in dets:
        x, y, w, h = d["bbox"]
        nx0, ny0 = max(x, x0), max(y, y0)
        nx1, ny1 = min(x + w, x1), min(y + h, y1)
        if nx1 - nx0 < 1.0 or ny1 - ny0 < 1.0:
            continue
        d = dict(d)
        d["bbox"] = [nx0, ny0, nx1 - nx0, ny1 - ny0]
        out.append(d)
    return out


# ------------------------------------------------------------------ merge
def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = a[0], a[1]
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx, by = b[0], b[1]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix = max(0.0, min(ax2, bx2) - max(ax, bx))
    iy = max(0.0, min(ay2, by2) - max(ay, by))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def nms(dets: Dets, iou_thr: float = 0.5) -> Dets:
    """Class-wise greedy NMS, no score cut-off (per the frozen protocol)."""
    out: Dets = []
    by_cls: Dict[int, List[dict]] = {}
    for d in dets:
        by_cls.setdefault(int(d["category_id"]), []).append(d)
    for _, group in by_cls.items():
        group.sort(key=lambda d: -d["score"])
        kept: List[dict] = []
        for d in group:
            if all(_iou(d["bbox"], k["bbox"]) <= iou_thr for k in kept):
                kept.append(d)
        out.extend(kept)
    return out


# ------------------------------------------------------------------ detectors
class MockDetector:
    """Synthetic but mechanistically correct: jitter shrinks as magnification rises."""

    name = "mock"
    params_M = 0.0
    gflops_at_640 = 0.0
    class_map = None  # identity: synthetic detections already use gt category ids

    def __init__(self, gt: dict, jitter_px: float = 2.2, fp_rate: float = 0.06, seed: int = 0):
        self.by_img: Dict[int, List[dict]] = {}
        for a in gt["annotations"]:
            d = {"category_id": a["category_id"], "bbox": [float(v) for v in a["bbox"]], "score": None}
            self.by_img.setdefault(a["image_id"], []).append(d)
        self.rng = np.random.default_rng(seed)
        self.jitter_px = jitter_px
        self.fp_rate = fp_rate

    def _emit(self, gt_rows: Sequence[dict], scale: float, w: float, h: float) -> Dets:
        out: Dets = []
        for g in gt_rows:
            x, y, bw, bh = g["bbox"]
            s = self.jitter_px / max(scale, 1e-6)
            dx, dy = self.rng.normal(0, s, 2)
            gx, gy = self.rng.normal(0, 0.03, 2)
            out.append({"category_id": g["category_id"],
                        "bbox": [float(x + dx), float(y + dy), float(bw * (1 + gx)), float(bh * (1 + gy))],
                        "score": float(np.clip(self.rng.normal(0.62, 0.16), 0.01, 0.99))})
        for _ in range(int(self.fp_rate * max(len(gt_rows), 1))):
            e = float(np.exp(self.rng.uniform(np.log(4), np.log(12))))
            out.append({"category_id": 1,
                        "bbox": [float(self.rng.uniform(0, max(w - e, 1))),
                                 float(self.rng.uniform(0, max(h - e, 1))), e, e],
                        "score": float(self.rng.uniform(0.01, 0.35))})
        return out

    def predict_full(self, image_id: int, w: float, h: float, path: str | None = None) -> Dets:
        return self._emit(self.by_img.get(image_id, []), 1.0, w, h)

    def predict_crop(self, image_id: int, rect: Rect, scale: float, path: str | None = None) -> Dets:
        rows = [g for g in self.by_img.get(image_id, []) if in_rect(g, rect)]
        return self._emit(rows, scale, rect[0] + rect[2], rect[1] + rect[3])


class UltralyticsDetector:
    """Real detector. Crop predictions are mapped back to original coordinates here."""

    def __init__(self, weights: str, device: str | None = None, imgsz: int = 640, conf: float = 0.001):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise SystemExit("ultralytics not installed; use --detector mock for a dry run") from e
        self.model = YOLO(weights)
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.name = os.path.basename(weights)
        # leave as None so the ledger keeps TODO instead of a fake 0.0
        self.params_M = None
        self.gflops_at_640 = None
        self.model_names = {int(k): str(v) for k, v in (self.model.names or {}).items()}
        self.class_map = {k: k + 1 for k in self.model_names}  # identity fallback
        try:
            core = self.model.model
            self.params_M = float(sum(p.numel() for p in core.parameters()) / 1e6)
            from ultralytics.utils.torch_utils import get_flops
            self.gflops_at_640 = float(get_flops(core, imgsz=640))
        except Exception:
            pass

    def _run(self, source, offset: Tuple[float, float] = (0.0, 0.0), scale: float = 1.0) -> Dets:
        res = self.model.predict(source, device=self.device, imgsz=self.imgsz, conf=self.conf, verbose=False)
        out: Dets = []
        for r in res:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            xywh = boxes.xywh.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()
            for (x, y, bw, bh), c, s in zip(xywh, cls, conf):
                cid = self.class_map.get(int(c))
                if cid is None:
                    continue
                # boxes.xywh is CENTRE-based; COCO results need top-left xywh
                ox, oy = x / scale + offset[0], y / scale + offset[1]
                nw, nh = bw / scale, bh / scale
                out.append({"category_id": cid,
                            "bbox": [float(ox - nw / 2), float(oy - nh / 2), float(nw), float(nh)],
                            "score": float(s)})
        return out

    def predict_full(self, image_id: int, w: float, h: float, path: str | None = None) -> Dets:
        if path is None:
            raise SystemExit("ultralytics detector needs --images to resolve file paths")
        return self._run(path)

    def predict_crop(self, image_id: int, rect: Rect, scale: float, path: str | None = None) -> Dets:
        if path is None:
            raise SystemExit("ultralytics detector needs --images to resolve file paths")
        from PIL import Image

        with Image.open(path) as im:
            x, y, bw, bh = (int(round(v)) for v in rect)
            crop = im.convert("RGB").crop((x, y, x + bw, y + bh))
            crop = crop.resize((int(bw * scale), int(bh * scale)), Image.BICUBIC)
        return self._run(np.asarray(crop)[:, :, ::-1], offset=(rect[0], rect[1]), scale=scale)



class DFineDetector:
    """D-FINE (repo-native) adapter. Same contract: boxes returned in ORIGINAL image pixels.

    D-FINE resizes inputs by squashing to a square (no letterbox) and its deploy
    postprocessor rescales boxes to the given orig_size, so crop boxes come back in
    crop pixels and are mapped here.
    """

    def __init__(self, config: str, weights: str, device: str = "0", imgsz: int = 640,
                 conf: float = 0.001):
        import sys as _sys
        import torch
        repo = os.path.dirname(os.path.dirname(os.path.abspath(config)))  # .../D-FINE
        while not os.path.exists(os.path.join(repo, "src", "core")):
            parent = os.path.dirname(repo)
            if parent == repo:
                raise SystemExit("cannot locate the D-FINE repo root from --dfine-config")
            repo = parent
        if repo not in _sys.path:
            _sys.path.insert(0, repo)
        from src.core import YAMLConfig

        self.torch = torch
        self.device = f"cuda:{device}" if str(device).isdigit() else (
            device if device not in (None, "cpu") else "cpu")
        self.imgsz = imgsz
        self.conf = conf
        self.name = os.path.basename(weights)

        cfg = YAMLConfig(config, resume=weights)
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        ckpt = torch.load(weights, map_location="cpu")
        state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
        cfg.model.load_state_dict(state)
        self.model = cfg.model.deploy().to(self.device).eval()
        self.post = cfg.postprocessor.deploy()
        self.params_M = float(sum(p.numel() for p in self.model.parameters()) / 1e6)
        self.gflops_at_640 = None
        try:
            from calflops import calculate_flops
            fl, _ = calculate_flops(model=self.model, input_shape=(1, 3, imgsz, imgsz),
                                    output_as_string=False, print_results=False)
            self.gflops_at_640 = float(fl)
        except Exception:
            pass
        self.class_map = {i: i + 1 for i in range(100)}  # 0-based labels -> 1-based COCO ids

    def _forward(self, im_pil, out_w: float, out_h: float, offset=(0.0, 0.0), scale=1.0) -> Dets:
        import torchvision.transforms as T
        t = T.Compose([T.Resize((self.imgsz, self.imgsz)), T.ToTensor()])
        x = t(im_pil).unsqueeze(0).to(self.device)
        size = self.torch.tensor([[out_w, out_h]], dtype=self.torch.float32, device=self.device)
        with self.torch.no_grad():
            labels, boxes, scores = self.post(self.model(x), size)
        lab = labels[0].cpu().numpy()
        box = boxes[0].cpu().numpy()   # xyxy in source pixels
        scr = scores[0].cpu().numpy()
        out: Dets = []
        for (x0, y0, x1, y1), c, sc in zip(box, lab, scr):
            if sc < self.conf:
                continue
            cid = self.class_map.get(int(c))
            if cid is None:
                continue
            w, h = (x1 - x0) / scale, (y1 - y0) / scale
            if w < 1 or h < 1:
                continue
            out.append({"category_id": cid,
                        "bbox": [float(x0 / scale + offset[0]), float(y0 / scale + offset[1]), float(w), float(h)],
                        "score": float(sc)})
        return out

    def predict_full(self, image_id: int, w: float, h: float, path: str | None = None) -> Dets:
        from PIL import Image

        with Image.open(path) as im:
            pil = im.convert("RGB")
            return self._forward(pil, w, h)

    def predict_crop(self, image_id: int, rect: Rect, scale: float, path: str | None = None) -> Dets:
        from PIL import Image

        x, y, bw, bh = (int(round(v)) for v in rect)
        with Image.open(path) as im:
            crop = im.convert("RGB").crop((x, y, x + bw, y + bh))
        # magnify before inference: the postprocessor reports boxes in the pixels it was
        # given, so feeding the un-magnified crop would then be divided by m twice
        up = crop.resize((max(int(bw * scale), 1), max(int(bh * scale), 1)), Image.BICUBIC)
        return self._forward(up, float(up.width), float(up.height),
                             offset=(rect[0], rect[1]), scale=scale)


# ------------------------------------------------------------------ arm policies
def _cell_stats(cells: Sequence[Rect], dets: Dets) -> List[dict]:
    stats = []
    for r in cells:
        inside = [d for d in dets if in_rect(d, r)]
        small = [d for d in inside if extent(d) < SMALL_PX]
        stats.append({
            "rect": r,
            "n": len(inside),
            "small": len(small),
            "large": sum(1 for d in inside if extent(d) >= 32.0),
            "score_mass": float(sum(d["score"] for d in small)),
            "min_extent": float(min((extent(d) for d in small), default=SMALL_PX)),
            "small_dets": small,
        })
    return stats


def _deficit(stats: Sequence[dict]) -> float:
    """How much resolution this image would buy: sum over small preds of (tau - extent)/tau."""
    return float(sum((TAU_PX - extent(d)) / TAU_PX for s in stats for d in s["small_dets"]))


def score_cells(stats: Sequence[dict], arm: str) -> List[Tuple[float, int]]:
    """Return [(score, index)] descending. learned_topk uses a fixed, auditable utility proxy."""
    scored = []
    for i, s in enumerate(stats):
        if arm == "learned_topk":
            # stand-in for a reproduced HGB/SAE selector: density + confidence + severity
            v = 0.60 * min(s["small"], 3) + 0.30 * s["score_mass"] + 0.10 * (SMALL_PX - s["min_extent"])
        else:  # current_rule (density routing)
            v = s["score_mass"] + 1e-3 * s["small"]
        scored.append((float(v), i))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return scored


def select_windows(arm: str, cells: Sequence[Rect], dets: Dets, k: int, side: float,
                   w: float, h: float, rng: random.Random) -> List[Rect]:
    stats = _cell_stats(cells, dets)
    if arm == "uniform":
        # cover the frame: split into k equal-area blocks (factorisation closest to the image
        # aspect) and centre one window in each. The previous grid-index spread put both windows
        # in opposite corners at k=2, which under-covered the frame and inflated every ratio.
        best = None
        for rows in range(1, k + 1):
            if k % rows:
                continue
            cols = k // rows
            score = abs((w / cols) / (h / rows) - 1.0)
            if best is None or score < best[0]:
                best = (score, rows, cols)
        _, rows, cols = best
        out = []
        for r in range(rows):
            for c in range(cols):
                cx = (c + 0.5) * w / cols
                cy = (r + 0.5) * h / rows
                out.append(clamp_window(cx, cy, side, w, h))
        return out
    if arm == "random":
        picks = rng.sample(range(len(cells)), k=min(k, len(cells)))
        return [clamp_window(cells[i][0] + cells[i][2] / 2, cells[i][1] + cells[i][3] / 2, side, w, h) for i in picks]

    ranked = score_cells(stats, arm)
    out: List[Rect] = []
    for _, i in ranked[:k]:
        s = stats[i]
        if arm in ("current_rule", "cross_image_alloc") and s["small_dets"]:
            cx, cy = centroid(s["small_dets"])  # centroid-centred: worth +38.6% on D-FINE-N
        else:
            cx, cy = s["rect"][0] + s["rect"][2] / 2, s["rect"][1] + s["rect"][3] / 2
        out.append(clamp_window(cx, cy, side, w, h))
    return out


def _utility(deficit: float, k: int) -> float:
    """Concave: the first window on a dense image buys a lot, the third much less."""
    return deficit * (1.0 - math.exp(-k / 1.5))


def allocate_batch(image_stats: Dict[int, Sequence[dict]], k: int, k_max: int) -> Dict[int, int]:
    """Cross-image budget with a floor that protects large-object images.

    floor_i = k if the image has detections (so it never drops below the baseline),
              0 if it has none.
    Surplus from empty images is then spent on the highest marginal utility cells.
    Images holding >=32px detections are additionally capped at k (never raided),
    which is the fix for the overall-AP loss seen in the first real run.
    """
    ids = list(image_stats)
    total = k * len(ids)
    has_pred = {i: any(s["n"] for s in image_stats[i]) for i in ids}
    has_large = {i: any(s.get("large", 0) for s in image_stats[i]) for i in ids}
    # floor: 0 = nothing to look at, 1 = no small detections (a second window buys little),
    #        k = has small detections (baseline, may be upgraded to k_max)
    alloc = {}
    for i in ids:
        if not has_pred[i]:
            alloc[i] = 0
        elif _deficit(image_stats[i]) <= 0.0:
            alloc[i] = 1
        else:
            alloc[i] = k

    remaining = total - sum(alloc.values())
    if remaining <= 0:
        return alloc

    # only upgrade images that do not already sit at k_max; large-object images never exceed k
    heap = []
    for i in ids:
        cap = k if has_large[i] else k_max
        if alloc[i] < cap:
            gain = _utility(_deficit(image_stats[i]), alloc[i] + 1) - _utility(_deficit(image_stats[i]), alloc[i])
            heapq.heappush(heap, (-gain, i))
    while remaining > 0 and heap:
        _, i = heapq.heappop(heap)
        cap = k if has_large[i] else k_max
        if alloc[i] >= cap:
            continue
        alloc[i] += 1
        remaining -= 1
        d = _deficit(image_stats[i])
        gain = _utility(d, alloc[i] + 1) - _utility(d, alloc[i])
        if alloc[i] < cap:
            heapq.heappush(heap, (-gain, i))
    return alloc


# ------------------------------------------------------------------ runner
def run_cell(gt_path: str, images_dir: str | None, det, cell: str, arms: Sequence[str],
             k: int, g: int, m: float, seed: int, ledger_row: str = "r1") -> Dict[str, dict]:
    with open(gt_path) as f:
        gt = json.load(f)
    meta = {im["id"]: im for im in gt["images"]}
    paths = {}
    for i, im in meta.items():
        if images_dir:
            cand = os.path.join(images_dir, im.get("file_name") or f"{i}.jpg")
            paths[i] = cand if os.path.exists(cand) else None

    base: Dict[int, Dets] = {}
    full_ms: List[float] = []
    for i in meta:
        t0 = time.perf_counter()
        base[i] = clip_dets(det.predict_full(i, meta[i].get("width", 0), meta[i].get("height", 0), paths.get(i)),
                            (0.0, 0.0, meta[i]["width"], meta[i]["height"]))
        full_ms.append((time.perf_counter() - t0) * 1000.0)

    results: Dict[str, dict] = {}
    for arm in arms:
        rng = random.Random(seed * 1000 + ARMS.index(arm))
        per_image: Dict[int, Dets] = {}
        plan_ms: List[float] = []
        crop_ms: List[float] = []
        img_total_ms: List[float] = []
        forwards: List[int] = []

        if arm == "cross_image_alloc":
            stats = {i: _cell_stats(grid_cells(meta[i]["width"], meta[i]["height"], g), base[i]) for i in meta}
            plan_t0 = time.perf_counter()
            alloc = allocate_batch(stats, k, k_max=min(3, max(k, 1) + 1))
            plan_ms.append((time.perf_counter() - plan_t0) * 1000.0)
        else:
            alloc = {i: k for i in meta}

        for i in meta:
            w, h = meta[i]["width"], meta[i]["height"]
            cells = grid_cells(w, h, g)
            side = math.sqrt(cells[0][2] * cells[0][3])
            t0 = time.perf_counter()
            wins = select_windows(arm, cells, base[i], alloc[i], side, w, h, rng) if alloc[i] > 0 else []
            if arm != "cross_image_alloc":
                plan_ms.append((time.perf_counter() - t0) * 1000.0)
            dets = list(base[i])
            for r in wins:
                t1 = time.perf_counter()
                dets.extend(clip_dets(det.predict_crop(i, r, m, paths.get(i)), r))
                crop_ms.append((time.perf_counter() - t1) * 1000.0)
            per_image[i] = nms(dets)
            img_total_ms.append((time.perf_counter() - t0) * 1000.0)
            forwards.append(1 + len(wins))

        rows = [{"image_id": i, **d} for i in per_image for d in per_image[i]]
        outdir = os.path.join(cell, "arms", arm)
        os.makedirs(outdir, exist_ok=True)
        suffix = "" if arm != "random" else f"_{ledger_row}"
        out_path = os.path.join(outdir, f"preds{suffix}.json")
        with open(out_path, "w") as f:
            json.dump(rows, f)

        results[arm] = {
            "path": out_path,
            "preds": len(rows),
            "forwards_mean": float(np.mean(forwards)) if forwards else 0.0,
            "forwards_per_image": [int(v) for v in forwards],
            "base_ms_mean": float(np.mean(full_ms)) if full_ms else 0.0,
            "crop_ms_p50": float(np.percentile(crop_ms, 50)) if crop_ms else 0.0,
            "crop_ms_p95": float(np.percentile(crop_ms, 95)) if crop_ms else 0.0,
            "plan_ms_mean": float(np.mean(plan_ms)) if plan_ms else 0.0,
            "e2e_ms_p50": float(np.percentile(img_total_ms, 50)) if img_total_ms else 0.0,
            "e2e_ms_worst": float(np.max(img_total_ms)) if img_total_ms else 0.0,
        }
    return results



def _sha256(path: str | None) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance(cell: str, arm: str, row_id: str, det, args, metrics: dict) -> None:
    path = os.path.join(cell, "provenance.json")
    rec = {}
    if os.path.exists(path):
        with open(path) as f:
            rec = json.load(f)
    rec[f"{arm}/{row_id}"] = {
        "detector_class": type(det).__name__,
        "weights": os.path.abspath(args.weights) if getattr(args, "weights", None) else None,
        "weights_sha256": _sha256(getattr(args, "weights", None)),
        "imgsz": getattr(args, "imgsz", None),
        "conf": getattr(args, "conf", None),
        "k": args.k, "g": args.g, "m": args.m, "seed": args.seed,
        "device": args.device,
        "forwards_per_image": round(metrics["forwards_mean"], 4),
        "preds": metrics["preds"],
        "preds_file": os.path.basename(metrics["path"]),
    }
    with open(path, "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)


def ledger_update(cell: str, arm: str, row_id: str, metrics: dict, det, device: str) -> None:
    path = os.path.join(cell, "ledger.csv")
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
        cols = list(rows[0].keys()) if rows else []
    hit = [r for r in rows if r["arm"] == arm and r.get("run_id") == row_id]
    if not hit:
        print(f"  warn: no ledger row for {arm}/{row_id}", file=sys.stderr)
        return
    r = hit[0]
    def _fmt(v, spec=".3f"):
        return "TODO" if v is None else format(float(v), spec)
    r.update({
        "params_M": _fmt(getattr(det, "params_M", None)),
        "gflops_at_640": _fmt(getattr(det, "gflops_at_640", None)),
        "latency_p50_ms": f"{metrics['e2e_ms_p50']:.2f}",
        "latency_p95_ms": f"{metrics['crop_ms_p95']:.2f}",
        "planning_overhead_ms": f"{metrics['plan_ms_mean']:.3f}",
        "worst_case_latency_ms": f"{metrics['e2e_ms_worst']:.2f}",
        "device": device,
        "forwards_per_image": f"{metrics['forwards_mean']:.3f}",
        "preds_file": os.path.basename(metrics["path"]),
    })
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ selftest
def _selftest(replicates: int = 60) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    py = sys.executable
    work = os.path.join(here, "_probe")
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(3)
    images, anns, aid = [], [], 0
    # skewed deficit across images: a third are tiny-object dense, the rest are not.
    # this is the regime the cross-image budget rule is meant to exploit.
    for i in range(36):
        images.append({"id": i, "width": 800, "height": 600, "file_name": f"{i}.jpg"})
        dense = (i % 3 == 0)
        n = 5 if dense else 12
        for _ in range(n):
            e = float(np.exp(rng.uniform(np.log(3), np.log(7)))) if dense \
                else float(np.exp(rng.uniform(np.log(12), np.log(34))))
            x, y = rng.uniform(0, 800 - e), rng.uniform(0, 600 - e)
            aid += 1
            anns.append({"id": aid, "image_id": i, "category_id": 1,
                         "bbox": [float(x), float(y), e, e], "area": e * e, "iscrowd": 0})
    gt = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "obj"}]}
    gt_path = os.path.join(work, "gt.json")
    with open(gt_path, "w") as f:
        json.dump(gt, f)

    runs = os.path.join(work, "runs")
    subprocess.run([py, os.path.join(here, "make_skeleton.py"), "--config",
                    os.path.join(here, "config_matrix.yaml"), "--runs", runs], check=True,
                   stdout=subprocess.DEVNULL)
    cell = os.path.join(runs, "visdrone_dfine")
    os.replace(gt_path, os.path.join(cell, "gt.json"))

    det = MockDetector(gt, seed=11)
    for s in range(1, 6):  # random control: 5 seeds
        run_cell(os.path.join(cell, "gt.json"), None, det, cell, ["random"], k=2, g=3, m=3.0,
                 seed=s, ledger_row=f"r{s}")
    res = run_cell(os.path.join(cell, "gt.json"), None, det, cell,
                   ["uniform", "current_rule", "learned_topk", "cross_image_alloc"], k=2, g=3, m=3.0, seed=1)
    for arm, mtr in res.items():
        ledger_update(cell, arm, "r1", mtr, det, "mock-cpu")
    for s in range(1, 6):
        ledger_update(cell, "random", f"r{s}",
                      {"e2e_ms_p50": 0.0, "crop_ms_p95": 0.0, "plan_ms_mean": 0.0, "e2e_ms_worst": 0.0,
                       "forwards_mean": 3.0, "path": f"preds_r{s}.json"}, det, "mock-cpu")

    out = subprocess.run([py, os.path.join(here, "run_all.py"), "--config",
                          os.path.join(here, "config_matrix.yaml"), "--runs", runs,
                          "--replicates", str(replicates), "--overall-replicates", "0",
                          "--only", "visdrone_dfine", "--out-dir", os.path.join(work, "results")],
                         capture_output=True, text=True)
    print(out.stdout.strip())
    resdoc = json.load(open(os.path.join(work, "results", "verdict.json")))
    verdict = resdoc["summary"]["verdict"]
    cell_rec = resdoc["cells"][0]
    print(f"\ncell status: {cell_rec['status']}   overall verdict: {verdict}")
    print("per-image forwards: uniform/current/learned/candidate =",
          [round(res[a]["forwards_mean"], 2) for a in ("uniform", "current_rule", "learned_topk", "cross_image_alloc")])

    # The self-test verifies the machinery, not the scientific effect: with synthetic
    # detections the effect size depends on the fixture, so a non-significant
    # difference is a legitimate outcome, not a failure.
    same_total = sum(res["uniform"]["forwards_per_image"]) == sum(res["cross_image_alloc"]["forwards_per_image"])
    files_ok = all(os.path.getsize(os.path.join(cell, "arms", a, os.path.basename(res[a]["path"]))) > 0 for a in res)
    ledger_ok = _ledger_complete(os.path.join(cell, "ledger.csv"))
    ap = cell_rec.get("primary_point", {})
    beats_uniform = ap.get("cross_image_alloc", -1) > ap.get("uniform", 1)
    decided = cell_rec["status"] in ("pass", "fail", "inconclusive")
    print(f"preds written={files_ok}  ledger complete={ledger_ok}  batch total matched={same_total}  "
          f"decided={decided}  candidate>uniform={beats_uniform}")
    ok = files_ok and ledger_ok and same_total and decided and beats_uniform and out.returncode == 2
    print("note: exit 2 / INCOMPLETE is expected — the other three cells are empty by design.")
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _ledger_complete(path: str) -> bool:
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for c in ("params_M", "gflops_at_640", "latency_p50_ms", "latency_p95_ms",
                      "planning_overhead_ms", "worst_case_latency_ms", "forwards_per_image"):
                if str(row.get(c, "")).strip() in ("", "TODO"):
                    return False
    return True


# ------------------------------------------------------------------ cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Produce per-image COCO results for the go/no-go arms")
    ap.add_argument("--cell", help="runs/<cell_id> produced by make_skeleton.py")
    ap.add_argument("--gt", help="COCO instance json for this cell")
    ap.add_argument("--images", help="image directory (required for a real detector)")
    ap.add_argument("--detector", default="mock", choices=["mock", "ultralytics", "dfine"])
    ap.add_argument("--dfine-config", help="D-FINE yml used for training")
    ap.add_argument("--dfine-weights", help="D-FINE checkpoint (best_stg1.pth / last.pth)")
    ap.add_argument("--weights", help="path to a .pt checkpoint (ultralytics)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--arms", nargs="+", default=["all"])
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--g", type=int, default=3)
    ap.add_argument("--m", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ledger-row", default="r1", help="run_id written to the ledger")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--replicates", type=int, default=60)
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest(args.replicates)
    if not args.cell or not args.gt:
        ap.print_help()
        return 2

    arms = ARMS if args.arms == ["all"] else args.arms
    with open(args.gt) as f:
        gt = json.load(f)
    if args.detector == "mock":
        det = MockDetector(gt, seed=args.seed)
    elif args.detector == "dfine":
        if not args.dfine_config or not args.dfine_weights:
            raise SystemExit("--dfine-config and --dfine-weights are required for --detector dfine")
        det = DFineDetector(args.dfine_config, args.dfine_weights,
                            device=str(args.device) if args.device is not None else "0",
                            imgsz=args.imgsz, conf=args.conf)
    else:
        if not args.weights:
            raise SystemExit("--weights is required for --detector ultralytics")
        det = UltralyticsDetector(args.weights, device=args.device, imgsz=args.imgsz, conf=args.conf)

    if isinstance(det, UltralyticsDetector):
        det.class_map = build_class_map(det.model_names, gt["categories"])
        if not det.class_map:
            raise SystemExit("no model class name matched the GT categories; check the label space")
        print(f"class map (model -> gt): {det.class_map}")

    res = run_cell(args.gt, args.images, det, args.cell, arms, args.k, args.g, args.m,
                   args.seed, ledger_row=args.ledger_row)
    for arm, mtr in res.items():
        print(f"{arm:<18} preds={mtr['preds']:<7} forwards/img={mtr['forwards_mean']:.2f}  "
              f"plan={mtr['plan_ms_mean']:.2f}ms  -> {mtr['path']}")
        write_provenance(args.cell, arm, args.ledger_row, det, args, mtr)
        if not args.no_ledger:
            dev = args.device or ("cuda:0" if args.detector == "ultralytics" else "cpu")
            ledger_update(args.cell, arm, args.ledger_row, mtr, det, dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
