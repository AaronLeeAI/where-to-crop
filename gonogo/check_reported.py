#!/usr/bin/env python3
"""Recompute a paper's headline numbers from its released per-image predictions.

Purpose: the day the authors' export-path predictions arrive, this turns "they claim 0.0491"
into "we measured 0.0462 [0.0431, 0.0495] on their own GT", which is the only form of
reproduction that does not depend on re-running their code.

Usage
-----
  python check_reported.py --gt visdrone_val.json \
      --arm clustering-focus=/preds/clustering_focus.json \
      --arm density=/preds/density.json \
      --arm uniform=/preds/uniform.json \
      --reported clustering-focus=0.0491 --reported uniform=0.0391 \
      --bucket 0,8 --replicates 1000 --ref uniform

Output: a table of reported vs measured, with paired bootstrap intervals for every arm against
the reference, plus a PASS/FAIL flag per claim at a stated tolerance.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "gonogo")))
import eval_paired_bootstrap as epb  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--reported", action="append", default=[], metavar="NAME=VALUE",
                    help="number as printed in the paper (AP, or a ratio if NAME:ratio)")
    ap.add_argument("--bucket", default="0,8")
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--ref", help="reference arm for paired ratios")
    ap.add_argument("--tol", type=float, default=0.002, help="absolute tolerance for a claim")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    arms = {}
    for spec in args.arm:
        k, v = spec.split("=", 1)
        arms[k] = v
    if not arms:
        ap.error("at least one --arm NAME=PATH is required")
    missing = [p for p in list(arms.values()) + [args.gt] if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"missing: {missing}")

    lo, hi = (float(x) for x in args.bucket.split(","))
    ref = args.ref or next(iter(arms))
    res = epb.run(args.gt, arms, (lo, hi), args.replicates, args.seed, ref, max(1, os.cpu_count() - 1))

    reported = {}
    for spec in args.reported:
        k, v = spec.split("=", 1)
        reported[k] = float(v)

    print(f"\nbucket <{hi:g}px, {res['images']} images, {res['replicates']} paired replicates\n")
    print(f"{'arm':<22}{'reported':>10}{'measured':>10}{'delta':>9}{'95% CI (paired vs ref)':>28}  claim")
    verdicts = []
    for arm, ap in res["point"].items():
        rep = reported.get(arm)
        if arm == ref:
            ci = "reference"
            ok = (rep is None) or abs(ap - rep) <= args.tol
        else:
            s = res["paired_vs_ref"].get(arm)
            ci = f"[{s['lo']:+.4f}, {s['hi']:+.4f}]" if s else "-"
            ok = (rep is None) or abs(ap - rep) <= args.tol
        verdicts.append(ok)
        print(f"{arm:<22}{(f'{rep:.4f}' if rep is not None else '-'):>10}{ap:>10.4f}"
              f"{(f'{ap-rep:+.4f}' if rep is not None else '-'):>9}{ci:>28}"
              f"  {'within tol' if ok else 'MISMATCH'}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"reported": reported, "measured": res["point"],
                       "paired": res["paired_vs_ref"], "ref": ref,
                       "bucket": [lo, hi], "tolerance": args.tol}, f, indent=2)
    print("\nnote: a MISMATCH at tol "
          f"{args.tol} means either a different protocol constant (k, m, merge, conf) or a different "
          "GT revision; check those before concluding the paper is wrong.")
    return 0 if all(verdicts) else 1


if __name__ == "__main__":
    sys.exit(main())
