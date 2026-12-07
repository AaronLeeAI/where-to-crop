#!/usr/bin/env python3
"""Run the pre-registered go/no-go across all cells and emit a verdict.

Two passes per cell, to keep 1000-replicate cost sane:
  1. point-only AP for every arm  -> pick the strongest non-candidate baseline
  2. paired bootstrap candidate vs that strongest baseline (primary bucket, and overall)

Usage
-----
  python run_all.py --config config_matrix.yaml --runs runs --replicates 1000
  python run_all.py --runs runs --replicates 100 --bucket 0,8 --overall-replicates 0

Exit code: 0 = all cells pass, 1 = fail, 2 = incomplete (missing files / cannot decide).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from datetime import datetime, timezone

import yaml

# plain import (not importlib) so that worker processes can pickle epb._task by name
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_paired_bootstrap as epb  # noqa: E402

CANDIDATE = "cross_image_alloc"
COST_COLUMNS = ["params_M", "gflops_at_640", "latency_p50_ms", "latency_p95_ms",
                "planning_overhead_ms", "worst_case_latency_ms"]


def _ledger_ok(path: str) -> dict:
    if not os.path.exists(path):
        return {"present": False, "complete": False, "missing": COST_COLUMNS}
    missing = set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for c in COST_COLUMNS:
                v = (row.get(c) or "").strip()
                if v in ("", "TODO", "NA"):
                    missing.add(f"{row.get('arm')}.{c}")
    return {"present": True, "complete": not missing, "missing": sorted(missing)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the pre-registered go/no-go and emit a verdict")
    ap.add_argument("--config", default="config_matrix.yaml")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--bucket", default="0,8", help="primary bucket, original-pixel extent")
    ap.add_argument("--overall-bucket", default="0,1000000")
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--overall-replicates", type=int, default=200)
    ap.add_argument("--ref", default="random")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--alpha-overall", type=float, default=0.005, help="max tolerated overall AP drop")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--only", nargs="*", help="subset of cell ids")
    args = ap.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(args.runs, "manifest.json")) as f:
        manifest = json.load(f)

    arms = [a["id"] for a in cfg["arms"]]
    if CANDIDATE not in arms:
        raise SystemExit(f"candidate arm {CANDIDATE} not in config arms")
    baselines = [a for a in arms if a != CANDIDATE]
    primary_bucket = tuple(float(x) for x in args.bucket.split(","))
    overall_bucket = tuple(float(x) for x in args.overall_bucket.split(","))

    os.makedirs(args.out_dir, exist_ok=True)
    cells_out = []

    for cell in manifest["cells"]:
        cid = cell["id"]
        if args.only and cid not in args.only:
            continue
        entry = {"cell": cid, "dataset": cell["dataset"], "detector": cell["detector"],
                 "role": cell["role"], "status": "incomplete", "notes": []}
        gt = cell["gt"]
        if not os.path.exists(gt):
            entry["notes"].append(f"missing gt: {gt}")
            cells_out.append(entry)
            continue

        # an arm may hold several runs (random control: N seeds) as preds_r1.json, preds_r2.json, ...
        arm_files = {}
        for a, p in cell["arms"].items():
            found = sorted(glob.glob(os.path.join(os.path.dirname(p), "preds*.json")))
            if found:
                arm_files[a] = found[0] if len(found) == 1 else found
        missing = [a for a in arms if a not in arm_files]
        if missing:
            entry["notes"].append(f"missing preds for: {','.join(missing)}")
        if CANDIDATE not in arm_files:
            cells_out.append(entry)
            continue

        # pass 1: point AP for every available arm
        point = epb.run(gt, arm_files, primary_bucket, replicates=0, seed=1,
                        ref=args.ref, jobs=1)["point"]
        entry["primary_point"] = point
        strongest = max(baselines, key=lambda a: point.get(a, float("-inf")) if a in point else float("-inf"))
        if strongest not in arm_files:
            entry["notes"].append("no baseline available")
            cells_out.append(entry)
            continue

        pair = {CANDIDATE: arm_files[CANDIDATE], strongest: arm_files[strongest]}
        prim = epb.run(gt, pair, primary_bucket, replicates=args.replicates, seed=args.replicates + 7,
                       ref=strongest, jobs=args.jobs)
        d = prim["paired_vs_ref"][CANDIDATE]
        entry.update({
            "strongest_baseline": strongest,
            "n_runs": prim.get("n_runs"),
            "primary": {"candidate": point[CANDIDATE], "baseline": point[strongest],
                        "delta": d["mean"], "ci": [d["lo"], d["hi"]], "p_gt0": d["p_gt0"],
                        "pass": bool(d["lo"] > 0)},
        })

        ov = epb.run(gt, arm_files, overall_bucket, replicates=0, seed=1, ref=args.ref, jobs=1)
        ovp = ov["point"]
        entry["overall_point"] = ovp
        drop = ovp[strongest] - ovp[CANDIDATE]
        entry["overall"] = {"candidate": ovp[CANDIDATE], "baseline": ovp[strongest],
                            "drop": drop, "ok": bool(drop <= args.alpha_overall)}
        if args.overall_replicates > 0:
            ovb = epb.run(gt, pair, overall_bucket, replicates=args.overall_replicates,
                          seed=args.replicates + 11, ref=strongest, jobs=args.jobs)
            od = ovb["paired_vs_ref"][CANDIDATE]
            entry["overall"]["ci"] = [od["lo"], od["hi"]]
            entry["overall"]["ok"] = bool(entry["overall"]["ok"] and od["lo"] > -args.alpha_overall)

        entry["ledger"] = _ledger_ok(cell["ledger"])
        entry["status"] = "pass" if (entry["primary"]["pass"] and entry["overall"]["ok"]) else "fail"
        if not entry["primary"]["pass"] and d["lo"] <= 0 < d["hi"]:
            entry["status"] = "inconclusive"
        cells_out.append(entry)

    done = [c for c in cells_out if c.get("status") in ("pass", "fail", "inconclusive")]
    incomplete = [c for c in cells_out if c.get("status") not in ("pass", "fail", "inconclusive")]
    passes = [c for c in cells_out if c.get("status") == "pass"]
    fails = [c for c in cells_out if c.get("status") == "fail"]
    detectors_passing = {c["detector"] for c in passes}
    overall_ok = all(c.get("overall", {}).get("ok", False) for c in done) if done else False
    cost_ok = all(c.get("ledger", {}).get("complete", False) for c in done) if done else False

    rule = cfg.get("decision_rule", {})
    min_det = 2
    for item in rule.get("pass_all", []):
        if isinstance(item, dict) and "direction_consistent_detectors" in item:
            min_det = int(str(item["direction_consistent_detectors"]).lstrip("<>="))
    min_det = int(rule.get("bootstrap", {}).get("min_detectors", min_det))
    undecided = [c for c in cells_out if c.get("status") != "pass"]
    # 预注册 4 个 cell 必须全部有结论；任一 cell 明确失败即判 FAIL（可提前止损）
    if fails:
        verdict = "FAIL"
    elif undecided:
        verdict = "INCOMPLETE"
    elif len(detectors_passing) >= min_det and overall_ok:
        verdict = "PASS"
    else:
        verdict = "INCOMPLETE"

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_sha256": manifest["config_sha256"],
        "bucket_extent_px": list(primary_bucket),
        "replicates": args.replicates,
        "cells": len(cells_out),
        "decided": len(done),
        "passing_cells": [c["cell"] for c in passes],
        "detectors_passing": sorted(detectors_passing),
        "min_detectors_required": min_det,
        "overall_ap_ok": overall_ok,
        "cost_ledger_complete": cost_ok,
        "verdict": verdict,
    }
    with open(os.path.join(args.out_dir, "verdict.json"), "w") as f:
        json.dump({"summary": summary, "cells": cells_out}, f, indent=2, ensure_ascii=False)

    md = [f"# go/no-go verdict: **{verdict}**", "",
          f"- bucket: <{primary_bucket[1]:g}px extent, paired bootstrap {args.replicates} replicates",
          f"- config sha256: `{manifest['config_sha256'][:16]}`",
          f"- passing detectors: {', '.join(sorted(detectors_passing)) or '-'} (need >= {min_det})",
          f"- overall AP within {args.alpha_overall:g} of baseline: {overall_ok}",
          f"- cost ledger complete: {cost_ok}", "",
          "| cell | detector | strongest baseline | candidate | baseline | delta [95% CI] | overall drop | status |",
          "|---|---|---|---|---|---|---|---|"]
    for c in cells_out:
        if c.get("status") == "incomplete":
            md.append(f"| {c['cell']} | {c['detector']} | - | - | - | - | - | incomplete: {'; '.join(c['notes'])} |")
            continue
        p = c["primary"]
        md.append(f"| {c['cell']} | {c['detector']} | {c['strongest_baseline']} | "
                  f"{p['candidate']:.4f} | {p['baseline']:.4f} | "
                  f"{p['delta']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] | "
                  f"{c['overall']['drop']:+.4f} | {c['status']} |")
    with open(os.path.join(args.out_dir, "verdict.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    print("\n".join(md))
    print(f"\nwritten: {os.path.join(args.out_dir, 'verdict.json')}")
    if verdict == "PASS":
        return 0
    if verdict == "FAIL":
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
