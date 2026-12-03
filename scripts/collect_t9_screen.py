"""T9 collection: per-run plateau diagnostics + interim Pareto figure from results/ldm_speed/.

Reads runs.csv, variants.csv and curves/ (written by scripts/ldm_speed.py) and T8's reference curves.
Writes results/collect_t9_screen/runs_diag.csv and figures/ldm_speed/pareto.png (interim; the
finalising session regenerates it with the final variant set).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import ROOT, figures_dir, results_dir  # noqa: E402

SPEED = ROOT / "results" / "ldm_speed"
REF = ROOT / "results" / "fit_ldm"

# colored variants (fixed categorical order); everything else drawn as thin grey context
HIGHLIGHT = {
    "spectral_lr.1decay": "#2a78d6",
    "spectral": "#eb6834",
    "full_analytic": "#1baf7a",
    "effects": "#eda100",
}
REF_COLOR = "#3d3d3a"
CONTEXT = "#b9b8b0"


def val_at(c, t):
    """val LL / AUROC at the last log at or before time t."""
    c = c[c.train_time <= t + 1e-6]
    return (c.val_ll.iloc[-1], c.val_auroc.iloc[-1]) if len(c) else (np.nan, np.nan)


def main():
    summ = json.loads((REF / "reference_summary.json").read_text())
    runs = pd.read_csv(SPEED / "runs.csv")
    rows = []
    for r in runs.itertuples():
        c = pd.read_parquet(SPEED / "curves" / f"{r.run_id}.parquet")
        ll100, au100 = val_at(c, 100)
        ll300, au300 = val_at(c, 300)
        ll400, au400 = c.val_ll.iloc[-1], c.val_auroc.iloc[-1]
        rows.append(dict(run_id=r.run_id, variant=r.variant, seed=r.seed, time_to_band=r.time_to_band,
                         init_time=r.init_time, val_ll_100s=ll100, val_ll_300s=ll300, val_ll_400s=ll400,
                         d_ll_last100s=ll400 - ll300, val_auroc_400s=au400, d_auroc_last100s=au400 - au300,
                         auroc_margin=au400 - summ["band"]["val_auroc_min"],
                         ll_margin=ll400 - summ["band"]["val_ll_min"]))
    diag = pd.DataFrame(rows)
    out = results_dir("collect_t9_screen")
    diag.to_csv(out / "runs_diag.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(diag.drop(columns=["run_id"]).round(5).to_string(index=False))

    # --- interim Pareto figure: mean-over-seeds curves, val LL and val AUROC vs training time ---
    variants = pd.read_csv(SPEED / "variants.csv")
    fig, axes = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True)
    for ax, col, lo in [(axes[0], "val_ll", summ["band"]["val_ll_min"]),
                        (axes[1], "val_auroc", summ["band"]["val_auroc_min"])]:
        top = max(summ[col], 0) if col == "val_ll" else 1.0
        ax.axhspan(lo, top, color="#2a78d6", alpha=0.07, lw=0)
        ax.axhline(summ[col], color=REF_COLOR, lw=0.8, ls=":")
        ref = pd.read_parquet(REF / "curves" / "reference_mean.parquet")
        ax.plot(ref.train_time, ref[col], color=REF_COLOR, lw=2, label="T8 reference (3 seeds)")
        for v in variants.itertuples():
            c = pd.read_parquet(SPEED / "curves" / f"{v.variant}_mean.parquet")
            lab = f"{v.variant} ({v.n_seeds} seed{'s' if v.n_seeds > 1 else ''})"
            if v.variant in HIGHLIGHT:
                ax.plot(c.train_time, c[col], color=HIGHLIGHT[v.variant], lw=2, label=lab)
            else:
                ax.plot(c.train_time, c[col], color=CONTEXT, lw=1, label=lab)
        ax.set_xscale("log")
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylim(-0.93, -0.895)
    axes[1].set_ylim(0.825, 0.836)
    axes[0].set_ylabel("val Poisson LL per dyad")
    axes[1].set_ylabel("val AUROC (k > 0 vs k = 0)")
    axes[1].set_xlabel("training time, s (init included, eval excluded; log scale)")
    axes[0].set_title("T9 screen: mean-over-seeds curves; shaded = T8 band, dotted = T8 target", fontsize=10)
    axes[1].set_xlim(1, 800)  # random init starts at t ~ 1e-5 s; nothing happens before 1 s
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    p = figures_dir("ldm_speed") / "pareto.png"
    fig.savefig(p, dpi=150)
    print("wrote", p)


if __name__ == "__main__":
    main()
