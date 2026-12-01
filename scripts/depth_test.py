"""T4: depth test. For each top-50 L19 legal latent (by AUROC), find its best L6 partner by Jaccard index of firing
over all sampled (doc, pos) positions, and check whether that partner is itself legal-specific.

Positions are sampled once per doc and shared across layers, so L6 and L19 codes align on (doc_idx, pos); this is
asserted. Jaccard = |both fire| / |either fires|, top-1 partner (ties broken by lowest latent id; ties are counted).
Partner AUROC comes from results/contrast/<tag>/latents_L6.parquet; unscored partners (NaN) count as 0.5.
concept_candidate = partner L6 AUROC < 0.7.

Output: results/depth_test/partners.csv, figures/depth_test/l19_vs_l6_partner_auroc.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import figures_dir, results_dir

CATEGORIES = ["us_caselaw", "us_statutes", "us_regulation", "contracts", "eu_law", "echr", "lay_legal",
              "web", "wikipedia", "biomed", "science", "qa_forum", "patents"]
N_LATENTS = 16384
POS_MULT = 1 << 16


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="full")
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--cutoff", type=float, default=0.7)
    return p.parse_args()


def load_layer(code_dir, layer, latents=None):
    """Row keys (doc_idx*2^16+pos, in file order) and nonzero (row key, latent) pairs for one layer."""
    rows, nz_key, nz_lat = [], [], []
    for cat in CATEGORIES:
        z = np.load(code_dir / f"L{layer}_{cat}.npz")
        rows.append(z["row_doc_idx"].astype(np.int64) * POS_MULT + z["row_pos"].astype(np.int64))
        lat = z["latent"]
        m = np.ones(len(lat), bool) if latents is None else np.isin(lat, latents)
        nz_key.append(z["doc_idx"][m].astype(np.int64) * POS_MULT + z["pos"][m].astype(np.int64))
        nz_lat.append(lat[m].astype(np.int64))
    return np.concatenate(rows), np.concatenate(nz_key), np.concatenate(nz_lat)


def indicator(row_keys, nz_key, nz_lat, n_cols, col_of=None):
    """Binary CSC matrix positions × latents (duplicates collapsed)."""
    r = np.searchsorted(row_keys, nz_key)
    assert np.all(row_keys[r] == nz_key), "nonzero at a position not in the row index"
    c = nz_lat if col_of is None else col_of[nz_lat]
    M = sp.csc_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(row_keys), n_cols))
    M.data[:] = 1.0
    return M


def main():
    a = parse_args()
    code_dir = results_dir("extract_sae_codes", a.tag) / "codes"
    contrast = results_dir("contrast", a.tag)
    out_dir, fig_dir = results_dir("depth_test"), figures_dir("depth_test")

    l19 = pd.read_parquet(contrast / "latents_L19.parquet")
    l6 = pd.read_parquet(contrast / "latents_L6.parquet").set_index("latent")
    top = l19.dropna(subset=["auroc"]).sort_values("auroc", ascending=False).head(a.top).reset_index(drop=True)
    top_ids = top.latent.values.astype(np.int64)

    rows6, k6, lat6 = load_layer(code_dir, 6)
    rows19, k19, lat19 = load_layer(code_dir, 19, top_ids)
    assert len(np.unique(rows6)) == len(rows6), "duplicate (doc, pos) rows"
    s6, s19 = np.sort(rows6), np.sort(rows19)
    assert np.array_equal(s6, s19), "L6 and L19 sampled positions do not align"
    rows = s6
    print(f"positions: {len(rows)}; L6 nonzeros: {len(k6)}; L19 nonzeros (top {a.top}): {len(k19)}")

    col_of = np.full(N_LATENTS, -1, np.int64)
    col_of[top_ids] = np.arange(len(top_ids))
    A = indicator(rows, k6, lat6, N_LATENTS)            # positions × 16384 (L6)
    B = indicator(rows, k19, lat19, len(top_ids), col_of)  # positions × 50 (L19)
    n6 = np.asarray(A.sum(0)).ravel()
    n19 = np.asarray(B.sum(0)).ravel()
    inter = (A.T @ B).toarray()                         # 16384 × 50
    union = n6[:, None] + n19[None, :] - inter
    jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    labels = pd.read_csv(results_dir("explore_top_latents") / "labels.csv")
    lab19 = labels[labels.layer == 19].set_index("latent")
    out = []
    for j, lat in enumerate(top_ids):
        col = jac[:, j]
        best = int(np.argmax(col))  # argmax = lowest id among ties
        n_ties = int((col == col[best]).sum())
        a6 = l6.auroc.get(best, np.nan)
        a6_eff = 0.5 if pd.isna(a6) else float(a6)
        srt = np.sort(col)[::-1]
        out.append(dict(l19_latent=int(lat), l19_auroc=float(top.auroc[j]), l6_partner=best,
                        jaccard=float(col[best]), l6_auroc=a6_eff, concept_candidate=bool(a6_eff < a.cutoff),
                        t3_label=lab19.label.get(lat, ""),
                        # extra diagnostic columns (not in the spec's column list, appended after it)
                        l6_partner_scored=not pd.isna(a6), jaccard_2nd=float(srt[1]), n_ties=n_ties,
                        n_fire_l19=int(n19[j]), n_fire_l6_partner=int(n6[best]),
                        l6_partner_neuronpedia=l6.neuronpedia.get(best, ""),
                        l19_neuronpedia=top.neuronpedia[j] or ""))
    df = pd.DataFrame(out)
    df.to_csv(out_dir / "partners.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cc = df.concept_candidate
    ax.scatter(df.l19_auroc[~cc], df.l6_auroc[~cc], s=22, c="#4a6fa5", label="L6 partner legal-specific")
    ax.scatter(df.l19_auroc[cc], df.l6_auroc[cc], s=22, c="#d1495b", label="concept candidate")
    ax.axhline(a.cutoff, color="0.4", ls="--", lw=1)
    ax.set_xlabel("L19 latent AUROC (legal vs non-legal)")
    ax.set_ylabel("best L6 partner AUROC (Jaccard top-1)")
    ax.set_title(f"Top {a.top} L19 legal latents: {int(cc.sum())} concept candidates")
    ax.legend(frameon=False, fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(fig_dir / "l19_vs_l6_partner_auroc.png", dpi=150)

    print(f"concept candidates: {int(cc.sum())}/{len(df)}")
    print(f"unscored partners: {int((~df.l6_partner_scored).sum())}; ties: {int((df.n_ties > 1).sum())}")
    print(f"jaccard median {df.jaccard.median():.3f} (min {df.jaccard.min():.3f}, max {df.jaccard.max():.3f})")
    print(df[["l19_latent", "l19_auroc", "l6_partner", "jaccard", "jaccard_2nd", "l6_auroc", "concept_candidate",
              "t3_label"]].to_string())


if __name__ == "__main__":
    main()
