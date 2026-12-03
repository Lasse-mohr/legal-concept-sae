"""T9 report: final figures and map statistics (CPU only; run via `ldm_speed.py --stage figures` or directly).

  figures/ldm_speed/pareto.png         val LL / AUROC vs training time, mean-of-seeds curve per variant, T8 band
  figures/ldm_speed/map_ldm_vs_ca.png  final LDM map (all-dyad refit) next to T6's CA map, T6 colour/shape scheme
  results/report_t9/map_stats.csv      T6's map statistics (`describe_embed_maps.py`) for LDM and CA
The LDM map is rotated/reflected/scaled onto CA by orthogonal Procrustes fitted on the docs, for display only
(distances unchanged up to scale; the statistics are rotation-invariant). Its view is clipped to the 1–99 %
quantiles of all nodes (plus a margin) because a few low-degree latents sit far out; the clipped count is shown.
T6's "CA" map is PaCMAP of the 32-d CA embedding, not the first two CA axes.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from scipy.linalg import orthogonal_procrustes
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from contrast import LEGAL, NONLEGAL  # noqa: E402
from src.ldm.procedures import DEFAULT  # noqa: E402
from src.paths import figures_dir, results_dir  # noqa: E402

SPEED = ROOT / "results" / "ldm_speed"
REF = ROOT / "results" / "fit_ldm"
T6 = ROOT / "results" / "embed_bipartite"
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]  # as T6
HIGHLIGHT = {DEFAULT: "#2a78d6", "spectral": "#eb6834", "full_analytic": "#1baf7a", "effects": "#eda100"}
REF_COLOR, BASE_COLOR, CONTEXT = "#3d3d3a", "#8a5a9e", "#b9b8b0"
KNN = 10


def pareto():
    summ = json.loads((REF / "reference_summary.json").read_text())
    variants = pd.read_csv(SPEED / "variants.csv")
    fig, axes = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True)
    for ax, col in ((axes[0], "val_ll"), (axes[1], "val_auroc")):
        lo = summ["band"][f"{col}_min"]
        ax.axhspan(lo, 0 if col == "val_ll" else 1.0, color="#2a78d6", alpha=0.07, lw=0)
        ax.axhline(summ[col], color=REF_COLOR, lw=0.8, ls=":")
        ref = pd.read_parquet(REF / "curves" / "reference_mean.parquet")
        ax.plot(ref.train_time, ref[col], color=REF_COLOR, lw=2, label="T8 reference (3 seeds)")
        base = pd.read_parquet(REF / "curves" / "baseline_mean.parquet")
        ax.plot(base.train_time, base[col], color=BASE_COLOR, lw=1.5, ls="--", label="T8 baseline (3 seeds)")
        for v in variants.itertuples():
            c = pd.read_parquet(SPEED / "curves" / f"{v.variant}_mean.parquet")
            lab = f"{v.variant} ({v.n_seeds} seed{'s' if v.n_seeds > 1 else ''}{', accepted' if v.accepted else ''})"
            hi = v.variant in HIGHLIGHT
            ax.plot(c.train_time, c[col], color=HIGHLIGHT.get(v.variant, CONTEXT), lw=2 if hi else 1, label=lab,
                    zorder=3 if v.variant == DEFAULT else 2)
        ax.set_xscale("log")
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylim(-0.93, -0.895)
    axes[1].set_ylim(0.825, 0.836)
    axes[0].set_ylabel("val Poisson LL per dyad")
    axes[1].set_ylabel("val AUROC (k > 0 vs k = 0)")
    axes[1].set_xlabel("training time, s (init included, eval excluded; log scale)")
    axes[0].set_title(f"T9: mean-over-seeds curves; shaded = T8 band, dotted = T8 target; winner = {DEFAULT}",
                      fontsize=10)
    axes[1].set_xlim(1, 900)  # random init starts at t ~ 1e-5 s; nothing happens before 1 s
    axes[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    p = figures_dir("ldm_speed") / "pareto.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("wrote", p)


def map_stats(coords, nodes):
    is_doc = (nodes.node_type == "doc").values
    legal = (nodes.group == "legal").values[is_doc]
    cat = nodes.category.to_numpy(dtype=object)[is_doc]
    auc = nodes.auroc.values[~is_doc]
    rows = []
    for m, c in coords.items():
        Y = c[["x", "y"]].values
        Yd, Yl = Y[is_doc], Y[~is_doc]
        _, nn = NearestNeighbors(n_neighbors=KNN + 1).fit(Yd).kneighbors(Yd)
        nn = nn[:, 1:]
        _, nn_all = NearestNeighbors(n_neighbors=KNN + 1).fit(Y).kneighbors(Yl)
        _, nn_ld = NearestNeighbors(n_neighbors=KNN).fit(Yd).kneighbors(Yl[auc > 0.9])
        rows.append(dict(method=m, doc_knn_group_agree=(legal[nn] == legal[:, None]).mean(),
                         doc_knn_category_agree=(cat[nn] == cat[:, None]).mean(),
                         latent_knn_doc_share=is_doc[nn_all[:, 1:]].mean(),
                         n_latents_auroc_gt_0_9=int((auc > 0.9).sum()),
                         hi_auroc_latent_knn_legal_doc_share=legal[nn_ld].mean()))
    df = pd.DataFrame(rows)
    df.to_csv(results_dir("report_t9") / "map_stats.csv", index=False)
    print(df.round(3).to_string(index=False))
    return df


def map_figure():
    nodes = pd.read_parquet(T6 / "nodes.parquet")
    key = ["node_type", "id"]
    ca = nodes[key].merge(pd.read_parquet(T6 / "coords_ca.parquet"), on=key, how="left", validate="1:1")
    ldm = nodes[key].merge(pd.read_parquet(SPEED / "coords_ldm.parquet"), on=key, how="left", validate="1:1")
    assert ca.x.notna().all() and ldm.x.notna().all() and len(ldm) == 21_895
    A, B = ldm[["x", "y"]].values.astype(float), ca[["x", "y"]].values.astype(float)
    d = (nodes.node_type == "doc").values
    mA, mB = A[d].mean(0), B[d].mean(0)
    R, _ = orthogonal_procrustes(A[d] - mA, B[d] - mB)
    A_al = (A - mA) @ R * (np.linalg.norm(B[d] - mB) / np.linalg.norm(A[d] - mA))
    ldm[["x", "y"]] = A_al
    stats = map_stats({"ldm": ldm, "ca": ca}, nodes).set_index("method")

    color = {c: OKABE_ITO[i] for i, c in enumerate(LEGAL)} | {c: OKABE_ITO[i] for i, c in enumerate(NONLEGAL)}
    is_doc = (nodes.node_type == "doc").values
    lat_auc = nodes.auroc.values[~is_doc]
    cmap = LinearSegmentedColormap.from_list("auroc", ["#2b5c8a", "#c8c8c8", "#9e2a2b"])
    norm = Normalize(0.0, 1.0)
    titles = {"ldm": f"LDM ({DEFAULT}, all dyads, seed 0)",
              "ca": "CA (T6: PaCMAP of 32-d CA)"}
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.6))
    for ax, (m, c) in zip(axes, (("ldm", ldm), ("ca", ca))):
        Y = c[["x", "y"]].values
        Yl = Y[~is_doc]
        o = np.argsort(np.abs(lat_auc - 0.5))
        ax.scatter(Yl[o, 0], Yl[o, 1], s=7, marker="D", c=lat_auc[o], cmap=cmap, norm=norm,
                   edgecolors="#888888", linewidths=0.2, zorder=1)
        Yd, dcat = Y[is_doc], nodes.category.values[is_doc]
        for cat in NONLEGAL:
            sel = dcat == cat
            ax.scatter(Yd[sel, 0], Yd[sel, 1], s=9, marker="s", facecolors="none", edgecolors=color[cat],
                       linewidths=0.7, zorder=2)
        for cat in LEGAL:
            sel = dcat == cat
            ax.scatter(Yd[sel, 0], Yd[sel, 1], s=9, marker="o", c=color[cat], edgecolors="none", zorder=3)
        st = stats.loc[m]
        if m == "ldm":
            lo, hi = np.quantile(Y, 0.01, 0), np.quantile(Y, 0.99, 0)
            lo, hi = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            n_out = int((~((Y >= lo) & (Y <= hi)).all(1)).sum())
            titles[m] += f"\nrotated onto CA (Procrustes on docs); {n_out} nodes outside view"
        ax.set_title(f"{titles[m]}\n10-NN doc category agreement {st.doc_knn_category_agree:.3f}, "
                     f"latent-neighbour doc share {st.latent_knn_doc_share:.3f}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_color("#cccccc")
    handles = [Line2D([], [], ls="", marker="o", color=color[c], label=c) for c in LEGAL]
    handles += [Line2D([], [], ls="", marker="s", markerfacecolor="none", markeredgecolor=color[c], label=c)
                for c in NONLEGAL]
    handles += [Line2D([], [], ls="", marker="D", markerfacecolor="#c8c8c8", markeredgecolor="#888888",
                       label="L19 latent")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=9, frameon=False,
               title="docs: filled circle = legal, hollow square = non-legal", title_fontsize=9)
    cax = fig.add_axes([0.92, 0.3, 0.008, 0.5])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("latent T2 AUROC (legal vs non-legal)", fontsize=9)
    fig.suptitle("L19 doc–latent graph: 2D Poisson LDM vs correspondence analysis", fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.9, top=0.83, bottom=0.17, wspace=0.04)
    p = figures_dir("ldm_speed") / "map_ldm_vs_ca.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("wrote", p)


def figures():
    pareto()
    if (SPEED / "coords_ldm.parquet").exists():
        map_figure()
    else:
        print("no coords_ldm.parquet yet: map figure skipped")


if __name__ == "__main__":
    figures()
