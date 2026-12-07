#!/usr/bin/env python3
"""Figures 1-3 for the measurement paper. All numbers are from run_20261203."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})

# ---------------------------------------------------------------- figure 1
# (uniform sub-8px AP, density/uniform ratio, label, filled?)
pts = [
    (0.0057, 7.05, "YOLO11n-640", True),
    (0.0109, 5.12, "D-FINE-N-640", True),
    (0.0141, 2.42, "YOLO11n@960", True),
    (0.0232, 1.75, "YOLO11n@1280", True),
    (0.0400, 1.61, "RT-DETR-L-640", True),
    (0.0640, 1.23, "TinyPerson", True),
    (0.0051, 11.5, "YOLO11n-tiles", True),
    (0.0111, 1.15, "DOTA (8-16 px)", False),
]
x = np.array([p[0] for p in pts])
y = np.array([p[1] for p in pts])

fig, ax = plt.subplots(figsize=(3.4, 2.5))
mask = np.array([p[3] for p in pts])
ax.scatter(x[mask], y[mask], s=22, c="tab:blue", zorder=3, label="sub-8 px endpoint")
ax.scatter(x[~mask], y[~mask], s=26, facecolors="none", edgecolors="tab:red",
           zorder=3, label="8-16 px (reversal)")
for xi, yi, lab, f in pts:
    off = (-6, -11) if "DOTA" in lab else (4, 4)
    ha = "right" if "DOTA" in lab else "left"
    ax.annotate(lab, (xi, yi), textcoords="offset points", xytext=off, fontsize=5.8,
                color="0.25", ha=ha)
b, a = np.polyfit(np.log10(x[mask]), np.log10(y[mask]), 1)
xs = np.linspace(x.min() * 0.85, x.max() * 1.15, 50)
ax.plot(xs, 10 ** (a + b * np.log10(xs)), "--", lw=1, color="0.4",
        label=f"fit: $\\propto$ AP$^{{{b:.2f}}}$")
ax.axhline(1.0, lw=0.8, color="k", ls=":")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(x.min() * 0.75, x.max() * 1.6)
ax.set_xlabel("uniform-tiling sub-8 px AP (base visibility)")
ax.set_ylabel("AP ratio, placement / uniform")
ax.legend(loc="lower left", frameon=False)
ax.grid(alpha=0.25, which="both", lw=0.4)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig1_curve.{ext}"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- figure 2
sz = [640, 960, 1280]
uni = [0.0057, 0.0141, 0.0232]
den = [0.0405, 0.0340, 0.0406]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.3))
ax1.plot(sz, uni, "o-", label="uniform", color="tab:gray")
ax1.plot(sz, den, "s-", label="density routing", color="tab:blue")
ax1.set_xticks(sz); ax1.set_xlabel("inference imgsz")
ax1.set_ylabel("sub-8 px AP$_{50:95}$")
ax1.legend(frameon=False); ax1.grid(alpha=0.25, lw=0.4)
ax1.set_title("same checkpoint, only resolution changes", fontsize=7.5)

ax2.plot(sz, [d / u for d, u in zip(den, uni)], "d-", color="tab:red")
for s, d, u in zip(sz, den, uni):
    ax2.annotate(f"{d/u:.2f}$\\times$", (s, d / u), textcoords="offset points",
                 xytext=(0, 6), ha="center", fontsize=6.5)
ax2.set_xticks(sz); ax2.set_xlabel("inference imgsz")
ax2.set_ylabel("ratio placement / uniform")
ax2.set_ylim(0, 11); ax2.grid(alpha=0.25, lw=0.4)
ax2.set_title("ratio collapses because the baseline catches up", fontsize=7.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig2_sweep.{ext}"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- figure 3
fig, ax = plt.subplots(figsize=(3.2, 2.3))
bars = ax.bar(["real crop\ndetector", "perfect crop\ndetections\n(same windows)"],
              [0.0267, 0.8856], width=0.55, color=["tab:gray", "tab:green"])
for b, v in zip(bars, [0.0267, 0.8856]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=7)
ax.annotate("", xy=(1, 0.8856), xytext=(0, 0.0267),
            arrowprops=dict(arrowstyle="<->", lw=0.8, color="k", ls="--"))
ax.text(0.5, 0.45, "detector acuity\ninside the crop", ha="center", fontsize=6.5)
ax.set_ylim(0, 1.0); ax.set_ylabel("sub-8 px AP$_{50:95}$")
ax.grid(axis="y", alpha=0.25, lw=0.4)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig3_ceiling.{ext}"), dpi=200)
plt.close(fig)

print("figures written to", OUT)
