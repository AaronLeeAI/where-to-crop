# go/no-go verdict: **INCOMPLETE**

- bucket: <8px extent, paired bootstrap 1000 replicates
- config sha256: `22e87b12fc690f6f`
- passing detectors: - (need >= 2)
- overall AP within 0.005 of baseline: True
- cost ledger complete: True

| cell | detector | strongest baseline | candidate | baseline | delta [95% CI] | overall drop | status |
|---|---|---|---|---|---|---|---|
| visdrone_rtdetr | RT-DETR-L | learned_topk | 0.0643 | 0.0643 | -0.0003 [-0.0141, +0.0130] | -0.0002 | inconclusive |
