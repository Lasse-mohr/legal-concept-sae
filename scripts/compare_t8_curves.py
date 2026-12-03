"""T8 follow-up: did the reference stop at an optimum or on a plateau?

The reference (chunked exact) and baseline (block frac 1.0 = unchunked exact) runs share seed and init and
optimise the same objective, so their curves should agree step-for-step. The baseline ran for a fixed 814 s
without a convergence stop. Compare, per seed, the val LL at the reference's stopping step with the val LL the
baseline reached at that step and at its end.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import results_dir

curves = results_dir("fit_ldm", "curves")
ref = pd.read_csv(results_dir("fit_ldm") / "reference.csv")
rows = []
for s in range(3):
    r = pd.read_parquet(curves / f"reference_lr0.01_s{s}.parquet")
    b = pd.read_parquet(curves / f"baseline_f1.0_s{s}.parquet")
    stop = int(ref.loc[ref.seed == s, "steps"].iloc[0])
    common = np.linspace(500, min(r.step.max(), b.step.max()), 20)
    gap = np.interp(common, r.step, r.val_ll) - np.interp(common, b.step, b.val_ll)
    rows.append({
        "seed": s,
        "ref_stop_step": stop,
        "ref_val_ll_at_stop": float(ref.loc[ref.seed == s, "val_ll"].iloc[0]),
        "base_val_ll_at_same_step": float(np.interp(stop, b.step, b.val_ll)),
        "max_abs_curve_gap_by_step": float(np.abs(gap).max()),
        "base_final_step": int(b.step.iloc[-1]),
        "base_final_val_ll": float(b.val_ll.iloc[-1]),
        "base_gain_after_ref_stop": float(b.val_ll.iloc[-1] - np.interp(stop, b.step, b.val_ll)),
        "base_val_ll_slope_last_100s_per_100s": float(
            (b.val_ll.iloc[-1] - np.interp(b.train_time.iloc[-1] - 100, b.train_time, b.val_ll))),
    })
out = pd.DataFrame(rows)
out.to_csv(results_dir("compare_t8_curves") / "plateau.csv", index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
