#!/usr/bin/env python3
"""Create the go/no-go run tree from config_matrix.yaml.

Layout produced
---------------
runs/
  _config_snapshot.yaml          frozen copy (do not edit)
  manifest.json                  sha256 + cell/arm map + expected file names
  <cell_id>/
    gt.json                      <- you place the COCO GT here
    ledger.csv                   cost table, one row per arm, pre-filled, metrics empty
    arms/<arm>/preds.json        <- you place COCO results here

Usage
-----
  python make_skeleton.py --config config_matrix.yaml --runs runs
  python make_skeleton.py --config config_matrix.yaml --runs runs --force   # overwrite empty stubs only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone

import yaml

LEDGER_COLUMNS = [
    "arm", "run_id", "params_M", "gflops_at_640", "latency_p50_ms", "latency_p95_ms",
    "planning_overhead_ms", "worst_case_latency_ms", "device",
    "forwards_per_image", "seed", "checkpoint", "preds_file", "notes",
]
# pre-registered replication counts: the random control needs N>=5 seeds, others one run
REPLICATES = {"random": 5}
PLACEHOLDER = "TODO"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Create the go/no-go run tree")
    ap.add_argument("--config", default="config_matrix.yaml")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--preds-name", default="preds.json")
    ap.add_argument("--force", action="store_true", help="rewrite stubs (never deletes preds/gt)")
    args = ap.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    raw = open(args.config, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()

    os.makedirs(args.runs, exist_ok=True)
    snap = os.path.join(args.runs, "_config_snapshot.yaml")
    if os.path.exists(snap) and not args.force:
        old = hashlib.sha256(open(snap, "rb").read()).hexdigest()
        if old != sha:
            raise SystemExit(f"{snap} exists with a different config; rerun with --force only if the "
                             f"change is intentional and recorded as config_matrix.v2.yaml")
    with open(snap, "wb") as f:
        f.write(raw)

    arms = [a["id"] for a in cfg["arms"]]
    cells_meta = []
    for cell in cfg["cells"]:
        cid = cell["id"]
        cdir = os.path.join(args.runs, cid)
        os.makedirs(cdir, exist_ok=True)
        ledger = os.path.join(cdir, "ledger.csv")
        if args.force or not os.path.exists(ledger):
            with open(ledger, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
                w.writeheader()
                for a in arms:
                    for i in range(REPLICATES.get(a, 1)):
                        row = {c: PLACEHOLDER for c in LEDGER_COLUMNS}
                        row.update({"arm": a, "run_id": f"r{i + 1}", "notes": ""})
                        w.writerow(row)
        for a in arms:
            adir = os.path.join(cdir, "arms", a)
            os.makedirs(adir, exist_ok=True)
            keep = os.path.join(adir, ".keep")
            if not os.path.exists(keep):
                open(keep, "w").close()
        cells_meta.append({
            "id": cid,
            "dataset": cell.get("dataset"),
            "detector": cell.get("detector"),
            "role": cell.get("role"),
            "gt": os.path.join(cdir, "gt.json"),
            "ledger": ledger,
            "arms": {a: os.path.join(cdir, "arms", a, args.preds_name) for a in arms},
        })

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": os.path.abspath(args.config),
        "config_sha256": sha,
        "experiment": cfg.get("experiment", {}).get("name"),
        "hypothesis": (cfg.get("experiment", {}).get("hypothesis") or "").strip(),
        "primary_comparison": cfg.get("endpoints", {}).get("primary", {}).get("comparison", ""),
        "primary_subset": cfg.get("endpoints", {}).get("primary", {}).get("subset"),
        "arms_spec": [
            {"id": a["id"], "kind": a.get("kind"), "desc": (a.get("desc") or "").strip(),
             "rows_expected_in_ledger": REPLICATES.get(a["id"], 1)}
            for a in cfg["arms"]
        ],
        "cells": cells_meta,
    }
    with open(os.path.join(args.runs, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"config sha256: {sha}")
    print(f"created {len(cells_meta)} cells x {len(arms)} arms under {os.path.abspath(args.runs)}")
    missing = [c["gt"] for c in cells_meta if not os.path.exists(c["gt"])]
    if missing:
        print("\nstill needs GT (place COCO instance json at):")
        for m in missing:
            print("  " + m)
    print("\nnext: fill arms/*/preds.json, complete ledger.csv, then run_all.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
