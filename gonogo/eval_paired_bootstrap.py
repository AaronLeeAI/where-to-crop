#!/usr/bin/env python3
"""Paired bootstrap scorer for the cross-image budget go/no-go (COCO AP50:95).

Contract
--------
gt     : COCO instance json (images / annotations / categories, bbox = xywh in ORIGINAL pixels)
preds  : COCO results json (image_id / category_id / bbox / score), one file per arm

Bucket : given as an extent range in original-image pixels, e.g. 0,8 for <8px.
         area range is derived as [lo^2, hi^2] and handed to COCOeval.areaRng,
         so GT outside the bucket is ignored (official COCO semantics), not dropped.

Bootstrap: unit = image, paired (every replicate resamples the same image ids for
all arms), so differences are computed within replicate.

Examples
--------
  python eval_paired_bootstrap.py --selftest
  python eval_paired_bootstrap.py --gt annotations.json \
      --arms random=/preds/random.json --arms current_rule=/preds/density.json \
      --arms learned_topk=/preds/sae.json --arms cross_image_alloc=/preds/xalloc.json \
      --bucket 0,8 --replicates 1000 --ref random --out gonogo_result.json
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------- COCO helpers
_G: Dict[str, object] = {}


def _make_coco(dataset: dict):
    from pycocotools.coco import COCO

    c = COCO()
    c.dataset = dataset
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def _index(gt: dict, preds: Dict[str, List[dict]]) -> dict:
    gt_by_img: Dict[int, List[dict]] = {im["id"]: [] for im in gt["images"]}
    for a in gt["annotations"]:
        gt_by_img.setdefault(a["image_id"], []).append(a)
    # an arm may carry several runs (e.g. the random control's N seeds); AP is the mean across runs
    pred_by_img: Dict[str, List[Dict[int, List[dict]]]] = {}
    for arm, runs in preds.items():
        per_run = []
        for rows in runs:
            m: Dict[int, List[dict]] = {}
            for r in rows:
                m.setdefault(r["image_id"], []).append(r)
            per_run.append(m)
        pred_by_img[arm] = per_run
    return {
        "meta": {im["id"]: im for im in gt["images"]},
        "gt_by_img": gt_by_img,
        "pred_by_img": pred_by_img,
        "categories": gt["categories"],
        "arms": list(preds.keys()),
        "n_runs": {arm: len(v) for arm, v in pred_by_img.items()},
    }


def _materialize(ids: Sequence[int], arm: str | None, run: int):
    """Build (cocoGt, cocoDt) for a resampled image list; ids may contain duplicates."""
    gt_by_img = _G["gt_by_img"]
    meta = _G["meta"]
    images, anns, dts = [], [], []
    for new_id, src in enumerate(ids):
        im = meta[src]
        images.append(
            {
                "id": new_id,
                "width": im.get("width"),
                "height": im.get("height"),
                "file_name": im.get("file_name", ""),
            }
        )
        for a in gt_by_img.get(src, ()):
            a2 = dict(a)
            a2["id"] = len(anns) + 1
            a2["image_id"] = new_id
            anns.append(a2)
        if arm is not None:
            for d in _G["pred_by_img"][arm][run].get(src, ()):
                d2 = dict(d)
                d2["id"] = len(dts) + 1
                d2["image_id"] = new_id
                if "area" not in d2:
                    d2["area"] = float(d2["bbox"][2]) * float(d2["bbox"][3])
                dts.append(d2)
    gt_ds = {"images": images, "annotations": anns, "categories": _G["categories"]}
    dt_ds = {"images": images, "annotations": [], "categories": _G["categories"]}
    if arm is not None:
        dt_ds["annotations"] = dts
    return gt_ds, dt_ds


def _ap_one(ids: Sequence[int], area_rng: Tuple[float, float], arm: str, run: int) -> float:
    gt_ds, dt_ds = _materialize(ids, arm, run)
    in_bucket = [a for a in gt_ds["annotations"]
                 if area_rng[0] <= float(a.get("area", float(a["bbox"][2]) * float(a["bbox"][3]))) <= area_rng[1]]
    if not in_bucket:
        return float("nan")  # no GT in this bucket: AP undefined for this replicate
    if not dt_ds["annotations"]:
        return 0.0
    from pycocotools.cocoeval import COCOeval

    gt_c = _make_coco(gt_ds)
    dt_c = _make_coco(dt_ds)
    e = COCOeval(gt_c, dt_c, "bbox")
    e.params.areaRng = [[area_rng[0], area_rng[1]]]
    e.params.areaRngLbl = ["bucket"]
    e.params.maxDets = [100]
    e.params.imgIds = sorted({im["id"] for im in gt_ds["images"]})
    with contextlib.redirect_stdout(io.StringIO()):
        e.evaluate()
        e.accumulate()
    # precision: (T=10 IoU, R=101 recall, K cats, A=1 bucket, M=1 maxDet)
    prec = e.eval["precision"]
    valid = prec[prec > -1]
    return float(np.mean(valid)) if valid.size else 0.0


def _ap(ids: Sequence[int], area_rng: Tuple[float, float], arm: str | None) -> float:
    if not ids:
        return float("nan")
    if arm is None:
        arm = _G["arms"][0]
    vals = [_ap_one(ids, area_rng, arm, run) for run in range(_G["n_runs"][arm])]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _task(ids: List[int]) -> Dict[str, float]:
    area_rng = _G["area_rng"]
    return {arm: _ap(ids, area_rng, arm) for arm in _G["arms"]}


def _init_worker(gt: dict, preds: Dict[str, List[dict]], area_rng: Tuple[float, float]):
    _G.clear()
    _G.update(_index(gt, preds))
    _G["area_rng"] = area_rng


def _init_main(gt: dict, preds: Dict[str, List[dict]], area_rng: Tuple[float, float]):
    _init_worker(gt, preds, area_rng)


# ---------------------------------------------------------------- statistics
def _stats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_gt0": float("nan")}
    return {
        "mean": float(np.mean(x)),
        "lo": float(np.percentile(x, 2.5)),
        "hi": float(np.percentile(x, 97.5)),
        "p_gt0": float(np.mean(x > 0)),
    }


def run(gt_path: str, arm_paths: Dict[str, object], bucket: Tuple[float, float],
        replicates: int, seed: int, ref: str, jobs: int, make_fig: bool = False) -> dict:
    """arm_paths: {arm: path} or {arm: [path, ...]} — several paths = several runs, AP averaged."""
    with open(gt_path) as f:
        gt = json.load(f)
    preds = {}
    for arm, p in arm_paths.items():
        files = [p] if isinstance(p, str) else list(p)
        if not files:
            raise SystemExit(f"{arm}: no prediction files given")
        preds[arm] = []
        for path in files:
            with open(path) as f:
                rows = json.load(f)
            if not isinstance(rows, list):
                raise SystemExit(f"{path}: predictions must be a COCO results LIST, got {type(rows)}")
            preds[arm].append(rows)

    area_rng = (float(bucket[0]) ** 2, float(bucket[1]) ** 2)
    _init_main(gt, preds, area_rng)

    img_ids = [im["id"] for im in gt["images"]]
    point = {arm: _ap(img_ids, area_rng, arm) for arm in preds}

    rng = random.Random(seed)
    samples = [[rng.choice(img_ids) for _ in range(len(img_ids))] for _ in range(max(0, replicates))]

    rows: List[Dict[str, float]] = []
    if samples:
        jobs = max(1, min(jobs, len(samples)))
        if jobs == 1:
            for s in samples:
                rows.append(_task(s))
        else:
            with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker,
                                     initargs=(gt, preds, area_rng)) as ex:
                for r in ex.map(_task, samples, chunksize=max(1, replicates // (jobs * 4))):
                    rows.append(r)

    per_arm = {arm: np.array([r[arm] for r in rows], dtype=float) for arm in preds}
    if not rows:  # point-estimate-only mode (replicates=0)
        per_arm = {arm: np.array([v], dtype=float) for arm, v in point.items()}
    out = {
        "bucket_extent_px": list(bucket),
        "area_rng_px2": list(area_rng),
        "images": len(img_ids),
        "mode": "bootstrap" if rows else "point",
        "replicates": replicates,
        "seed": seed,
        "ref": ref,
        "n_runs": _G["n_runs"],
        "point": point,
        "bootstrap": {arm: _stats(v) for arm, v in per_arm.items()},
        "paired_vs_ref": {},
    }
    if ref in per_arm:
        for arm, v in per_arm.items():
            if arm == ref:
                continue
            d = v - per_arm[ref]
            st = _stats(d)
            n = int(np.sum(np.isfinite(d)))
            st["excludes_zero"] = bool(np.isfinite(st["lo"]) and (st["lo"] > 0 or st["hi"] < 0))
            st["n"] = n
            out["paired_vs_ref"][arm] = st
    return out


def report(res: dict) -> str:
    lines = []
    lo, hi = res["bucket_extent_px"]
    lines.append(f"bucket: <{hi:g}px (extent)   images: {res['images']}   "
                 f"mode: {res.get('mode', 'bootstrap')}   replicates: {res['replicates']}")
    if res.get("mode") == "point":
        lines.append("WARNING: point-estimate only (replicates=0); CIs below are not intervals.")
    lines.append("")
    lines.append(f"{'arm':<20}{'AP50:95':>10}{'boot mean':>11}{'95% CI':>20}")
    for arm, ap in res["point"].items():
        b = res["bootstrap"][arm]
        lines.append(f"{arm:<20}{ap:>10.4f}{b['mean']:>11.4f}   [{b['lo']:.4f}, {b['hi']:.4f}]")
    if res["paired_vs_ref"]:
        lines.append("")
        lines.append(f"paired vs {res['ref']}:")
        lines.append(f"{'arm':<20}{'delta':>9}{'95% CI':>20}{'P(d>0)':>9}  verdict")
        for arm, s in res["paired_vs_ref"].items():
            v = "PASS (CI>0)" if (s["lo"] > 0) else ("FAIL (CI<0)" if s["hi"] < 0 else "inconclusive")
            lines.append(
                f"{arm:<20}{s['mean']:>+9.4f}   [{s['lo']:+.4f}, {s['hi']:+.4f}]"
                f"{s['p_gt0']:>9.3f}  {v}"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------- selftest
def _selftest(workdir: str, replicates: int) -> int:
    rng = np.random.default_rng(7)
    n_img, per_img = 60, 25
    images, anns, cats = [], [], [{"id": 1, "name": "obj"}]
    aid = 0
    for i in range(n_img):
        images.append({"id": i, "width": 800, "height": 800, "file_name": f"{i}.jpg"})
        ext = np.exp(rng.uniform(np.log(3), np.log(14), per_img))
        for e in ext:
            w = float(e) * rng.uniform(0.8, 1.4)
            h = float(e) ** 2 / w
            x, y = rng.uniform(0, 800 - w), rng.uniform(0, 800 - h)
            aid += 1
            anns.append({"id": aid, "image_id": i, "category_id": 1,
                         "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                         "area": round(w * h, 1), "iscrowd": 0})
    gt = {"images": images, "annotations": anns, "categories": cats}
    gt_path = os.path.join(workdir, "gt.json")
    with open(gt_path, "w") as f:
        json.dump(gt, f)

    def mk(sigma_px: float, fp_rate: float, seed: int):
        r = np.random.default_rng(seed)
        out = []
        for a in anns:
            x, y, w, h = a["bbox"]
            dx, dy = r.normal(0, sigma_px, 2)
            s = 1.0 + r.normal(0, sigma_px / max(w, h), 2)
            out.append({"image_id": a["image_id"], "category_id": 1,
                        "bbox": [float(x + dx), float(y + dy), float(w * s[0]), float(h * s[1])],
                        "score": float(np.clip(r.normal(0.62, 0.18), 0.01, 0.99))})
        for _ in range(int(len(anns) * fp_rate)):
            i = int(r.integers(0, n_img))
            e = float(np.exp(r.uniform(np.log(4), np.log(12))))
            out.append({"image_id": i, "category_id": 1,
                        "bbox": [float(r.uniform(0, 780)), float(r.uniform(0, 780)), e, e],
                        "score": float(r.uniform(0.01, 0.4))})
        return out

    paths = {}
    for name, sigma, fp in [("random", 3.0, 0.30), ("current_rule", 1.6, 0.15),
                            ("learned_topk", 1.2, 0.10), ("cross_image_alloc", 0.9, 0.07)]:
        p = os.path.join(workdir, f"preds_{name}.json")
        with open(p, "w") as f:
            json.dump(mk(sigma, fp, hash(name) % 10000), f)
        paths[name] = p

    res = run(gt_path, paths, (0.0, 8.0), replicates=replicates, seed=1,
              ref="random", jobs=min(8, os.cpu_count() or 1))
    print(report(res))
    ok = (res["point"]["cross_image_alloc"] > res["point"]["learned_topk"] > res["point"]["random"])
    paired = res["paired_vs_ref"].get("cross_image_alloc", {})
    ok = ok and paired.get("lo", -1) > 0
    # sanity: identical arms must give exactly zero delta
    same = run(gt_path, {"a": paths["random"], "b": paths["random"]}, (0.0, 8.0),
               replicates=replicates, seed=1, ref="a", jobs=2)
    ident = same["paired_vs_ref"]["b"]
    ok = ok and abs(ident["mean"]) < 1e-9 and abs(ident["hi"]) < 1e-9
    print("\nidentical-arm check (delta must be 0):", json.dumps(ident, ensure_ascii=False))
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------- cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paired bootstrap scorer (COCO AP50:95 by extent bucket)")
    ap.add_argument("--gt", help="COCO instance json (GT)")
    ap.add_argument("--arms", action="append", default=[], metavar="NAME=PATH",
                    help="arm predictions, COCO results json; repeat per arm")
    ap.add_argument("--bucket", default="0,8", help="extent range in original px, e.g. 0,8 (default)")
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--ref", default="random", help="reference arm for paired deltas")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", help="write result json here")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print plan and exit")
    args = ap.parse_args(argv)

    if args.selftest:
        with tempfile.TemporaryDirectory() as d:
            return _selftest(d, replicates=min(args.replicates, 200))

    if not args.gt or not args.arms:
        ap.print_help()
        return 2

    arm_paths = {}
    for spec in args.arms:
        if "=" not in spec:
            ap.error(f"--arms expects NAME=PATH, got {spec!r}")
        k, v = spec.split("=", 1)
        arm_paths[k] = v

    lo, hi = (float(x) for x in args.bucket.split(","))
    if args.dry_run:
        print(json.dumps({
            "gt": os.path.abspath(args.gt),
            "arms": {k: os.path.abspath(v) for k, v in arm_paths.items()},
            "bucket_extent_px": [lo, hi], "area_rng_px2": [lo ** 2, hi ** 2],
            "replicates": args.replicates, "ref": args.ref, "jobs": args.jobs,
            "missing_files": [v for v in list(arm_paths.values()) + [args.gt] if not os.path.exists(v)],
        }, indent=2, ensure_ascii=False))
        return 0

    missing = [v for v in list(arm_paths.values()) + [args.gt] if not os.path.exists(v)]
    if missing:
        raise SystemExit(f"missing files: {missing}")

    res = run(args.gt, arm_paths, (lo, hi), args.replicates, args.seed, args.ref, args.jobs)
    print(report(res))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
