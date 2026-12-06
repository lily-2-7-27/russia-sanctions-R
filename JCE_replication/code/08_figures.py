"""Publication figures for the JCE revision.

Figure 6: revenue event study across estimators (two panels, shared y-axis)
  A: two-way FE with three control constructions (CEM, PSM, entropy balancing)  [03/06 outputs]
  B: Callaway-Sant'Anna doubly robust, three windows                              [07 output]
Figure 2: propensity-score overlap before / after PSM                            [06 output]
Palette: categorical slots 1-3 (#257de0, #f47230, #00b894), validated (CVD all-pairs dE >= 10.8).
Secondary encoding: marker shape + legend, so identity never rests on colour alone.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402  (paths; override with environment variables)


OUT = str(C.OUT)
FIG = str(C.FIG)
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
})


def es_from_pyfixest(path):
    d = pd.read_csv(path)
    d["year"] = d["Coefficient"].str.extract(r"::(\d{4}):").astype(int)
    d = d.rename(columns={"Estimate": "b", "Std. Error": "se"})[["year", "b", "se"]]
    return pd.concat([d, pd.DataFrame({"year": [2021], "b": [0.0], "se": [0.0]})]).sort_values("year")


def es_from_csdid(spec):
    d = pd.read_csv(os.path.join(OUT, "07_csdid_dynamic.csv"))
    d = d[d.spec == spec].copy()
    d["year"] = 2022 + d.event_time
    d = d.rename(columns={"att": "b"})[["year", "b", "se"]]
    d["se"] = d.se.fillna(0.0)
    return d.sort_values("year")


def panel(ax, series, title):
    offsets = np.linspace(-0.18, 0.18, len(series))
    for (label, d, color, marker), off in zip(series, offsets):
        x = d.year + off
        ax.vlines(x, d.b - 1.96 * d.se, d.b + 1.96 * d.se, color=color, lw=1.0, alpha=0.9, zorder=2)
        ax.plot(x, d.b, color=color, lw=1.4, zorder=3)
        ax.plot(x, d.b, linestyle="none", marker=marker, ms=5, mfc=color, mec="white", mew=0.8,
                color=color, label=label, zorder=4)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    ax.axvline(2021.5, color=INK2, lw=0.7, ls=(0, (3, 3)), zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.2)


# ---------------- Figure 6 ----------------
cem = es_from_pyfixest(os.path.join(OUT, "03_event_study_rebuild.csv"))
psm = es_from_pyfixest(os.path.join(OUT, "06_event_study_psm.csv"))
eb = es_from_pyfixest(os.path.join(OUT, "06_event_study_entropy.csv"))
dr = es_from_csdid("A_2018_2024_dr")
dr16 = es_from_csdid("B_2016_2024_dr")
dr25 = es_from_csdid("C_2018_2025_dr")

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
panel(axes[0], [("CEM (paper design)", cem, BLUE, "o"),
                ("Propensity-score matching", psm, ORANGE, "s"),
                ("Entropy balancing", eb, AQUA, "^")],
      "A. Two-way fixed effects, alternative controls")
panel(axes[1], [("Doubly robust, 2018–2024", dr, BLUE, "o"),
                ("Doubly robust, 2016–2024", dr16, ORANGE, "s"),
                ("Doubly robust, 2018–2025", dr25, AQUA, "^")],
      "B. Callaway–Sant'Anna (2021)")
axes[0].set_ylabel("Effect on log revenue (relative to 2021)")
for ax in axes:
    ax.set_xticks(range(2016, 2026))
    ax.set_xticklabels([str(y) if y % 2 == 0 else "" for y in range(2016, 2026)])
    ax.set_xlim(2015.5, 2025.5)
    ax.text(2021.6, ax.get_ylim()[0] if False else -0.3, "designation", color=INK2, fontsize=7, va="bottom")
axes[0].set_ylim(-0.32, 0.78)
fig.tight_layout(w_pad=1.5)
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(FIG, f"fig6_event_study_estimators.{ext}"), bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 2 ----------------
ps = pd.read_parquet(os.path.join(OUT, "06_propensity_scores.parquet"))
bins = np.linspace(np.floor(ps.lps.min()), np.ceil(ps.lps.max()), 70)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, (title, wcol) in zip(axes, [("A. Before matching", None), ("B. After propensity-score matching", "w_psm")]):
    for tval, color, label, ls in [(0, BLUE, "Not designated", "-"), (1, ORANGE, "Designated", "-")]:
        d = ps[ps.treated == tval]
        w = None if wcol is None else d[wcol]
        if w is not None:
            keep = w > 0
            d, w = d[keep], w[keep]
        dens, edges = np.histogram(d.lps, bins=bins, weights=w, density=True)
        ax.stairs(dens, edges, color=color, lw=1.6, label=label, baseline=None)
        ax.stairs(dens, edges, color=color, alpha=0.12, fill=True)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=6)
    ax.set_xlabel("Logit propensity score (2021 characteristics)")
    ax.legend(loc="upper left", frameon=False, handlelength=1.4)
axes[0].set_ylabel("Density")
fig.tight_layout(w_pad=1.5)
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(FIG, f"fig2_overlap.{ext}"), bbox_inches="tight")
plt.close(fig)
print("Figures written to", FIG)
