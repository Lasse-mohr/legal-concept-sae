"""Summarise contrast.py outputs for the T2 nightly report (reads only; writes results/report_t2/<tag>/report.md).

Per layer: scored latents, AUROC > 0.9 / > 0.8, permutation null max / 99.9th pct (from summary.json);
number of top-50 latents whose auroc_early is more than 0.1 below auroc; top-10 L19 latents.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import results_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="full")
    p.add_argument("--top", type=int, default=50)
    a = p.parse_args()
    src = results_dir("contrast", a.tag)
    summary = json.loads((src / "summary.json").read_text())

    lines = ["| layer | scored | AUROC > 0.9 | AUROC > 0.8 | null max | null 99.9th pct | top-50 with early drop > 0.1 "
             "| top-50 auroc_early NaN |", "|---|---|---|---|---|---|---|---|"]
    tops = {}
    for L, s in summary["layers"].items():
        res = pd.read_parquet(src / f"latents_L{L}.parquet")
        top = res.dropna(subset=["auroc"]).sort_values("auroc", ascending=False).head(a.top)
        tops[L] = top
        drop = int((top.auroc_early < top.auroc - 0.1).sum())
        lines.append(f"| {L} | {s['n_scored']} | {s['n_auroc_gt_0.9']} | {s['n_auroc_gt_0.8']} "
                     f"| {s['null_max_auroc']:.3f} | {s['null_p999_auroc']:.3f} | {drop} | {int(top.auroc_early.isna().sum())} |")

    lines += ["", "Top 10 L19:", "", "| rank | latent | AUROC | AUROC pos<256 | best category | Neuronpedia |",
              "|---|---|---|---|---|---|"]
    for r, row in enumerate(tops["19"].head(10).itertuples(), 1):
        lines.append(f"| {r} | {row.latent} | {row.auroc:.3f} | {row.auroc_early:.3f} | {row.best_category} "
                     f"| {str(row.neuronpedia or '').replace('|', '/')} |")

    lines += ["", "best_category counts in top-50:", ""]
    for L, top in tops.items():
        lines.append(f"- L{L}: " + ", ".join(f"{k} {v}" for k, v in top.best_category.value_counts().items()))

    out = results_dir("report_t2", a.tag) / "report.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
