"""Which SAE latents are specific to legal text? Document-level contrast of sparse codes.

Per doc d and latent j: f[d, j] = fraction of the doc's sampled positions where j fires.
Primary statistic: AUROC of f (legal vs non-legal), every category weighted equally
(sample weight 1 / (n_docs_in_category * n_categories_in_group)). Latents firing in <1% of legal
docs are not scored. Also: AUROC per legal category vs all non-legal; AUROC with f computed only over
positions < 256 (position-in-context control); a latent x category mean-f matrix; a doc-label
permutation null; top contexts + Neuronpedia labels for the top latents.

Output: results/contrast/<tag>/{latents_L*.parquet, catmeans_L*.parquet, top50_L*.md, summary.json}
        figures/contrast/<tag>/heatmap_top50_L*.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy.sparse as sp

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import CORPUS, GEMMA_DIR, NEURONPEDIA, figures_dir, results_dir

N_LATENTS = 16384
LEGAL = ["us_caselaw", "us_statutes", "us_regulation", "contracts", "eu_law", "echr", "lay_legal"]
NONLEGAL = ["web", "wikipedia", "biomed", "science", "qa_forum", "patents"]
MIN_LEGAL_DOC_FRAC = 0.01
EARLY_POS = 256


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="full")
    p.add_argument("--layers", type=int, nargs="+", default=[6, 12, 19])
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--n-contexts", type=int, default=5)
    p.add_argument("--ctx-tokens", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_codes(code_dir, layer, cats):
    parts = [np.load(code_dir / f"L{layer}_{c}.npz") for c in cats]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def freq_matrix(codes, docs, pos_mask=None):
    """Sparse doc x latent matrix of firing fractions (rows aligned with `docs`)."""
    row_of = pd.Series(np.arange(len(docs)), index=docs.doc_idx.values)
    keep = np.ones(len(codes["doc_idx"]), bool) if pos_mask is None else pos_mask(codes["pos"])
    rows = row_of.loc[codes["doc_idx"][keep]].values
    counts = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, codes["latent"][keep].astype(np.int64))),
                           shape=(len(docs), N_LATENTS))
    rkeep = np.ones(len(codes["row_doc_idx"]), bool) if pos_mask is None else pos_mask(codes["row_pos"])
    n_pos = np.bincount(row_of.loc[codes["row_doc_idx"][rkeep]].values, minlength=len(docs)).astype(np.float32)
    return sp.diags(1 / np.maximum(n_pos, 1)) @ counts, n_pos


def _wauc(s, y, w):
    """Weighted AUROC with ties counted as 1/2 (equals sklearn roc_auc_score with sample_weight)."""
    _, g = np.unique(s, return_inverse=True)
    pos = np.bincount(g, weights=w * y)
    neg = np.bincount(g, weights=w * (1 - y))
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def weighted_auroc(F, y, w, cols, mask=None):
    out = np.full(N_LATENTS, np.nan)
    m = np.ones(len(y), bool) if mask is None else mask
    Fm, ym, wm = F[m].tocsc(), y[m], w[m]
    for j in cols:
        out[j] = _wauc(Fm[:, j].toarray().ravel(), ym, wm)
    return out


def group_weights(docs):
    n_cat = docs.category.map(docs.category.value_counts())
    n_cats_in_group = docs.group.map(docs.groupby("group").category.nunique())
    return (1.0 / (n_cat * n_cats_in_group)).values


def contexts(codes, docs, latent, tok, texts, n, width):
    sel = codes["latent"] == latent
    d, p, v = codes["doc_idx"][sel], codes["pos"][sel], codes["value"][sel].astype(np.float32)
    order = np.argsort(-v)
    seen, out = set(), []
    meta = docs.set_index("doc_idx")
    for i in order:
        if d[i] in seen:
            continue
        seen.add(d[i])
        row = meta.loc[d[i]]
        ids = tok(texts[row.id])["input_ids"][:2048]
        pos = int(p[i])
        left = tok.decode(ids[max(1, pos - width):pos])
        mid = tok.decode(ids[pos:pos + 1])
        right = tok.decode(ids[pos + 1:pos + 1 + width])
        snippet = f"{left}[[{mid}]]{right}".replace("\n", "⏎").replace("|", "\\|")
        out.append(f"`{row.category}` ({v[i]:.1f}): {snippet}")
        if len(out) >= n:
            break
    return out


def heatmap(catmeans, latents, labels, path, title):
    M = catmeans.loc[latents, LEGAL + NONLEGAL].values
    M = M / np.maximum(M.max(1, keepdims=True), 1e-12)
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(latents) + 1.8))
    im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.axvline(len(LEGAL) - 0.5, color="white", lw=4)
    ax.set_xticks(range(len(LEGAL + NONLEGAL)), LEGAL + NONLEGAL, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(latents)), labels, fontsize=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text((len(LEGAL) - 1) / 2, -1.2, "legal", ha="center", fontsize=9, color="#444")
    ax.text(len(LEGAL) + (len(NONLEGAL) - 1) / 2, -1.2, "non-legal", ha="center", fontsize=9, color="#444")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("mean f, row-normalised", fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title(title, fontsize=10, loc="left", pad=22)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    a = parse_args()
    src = results_dir("extract_sae_codes", a.tag)
    out_dir, fig_dir = results_dir("contrast", a.tag), figures_dir("contrast", a.tag)
    docs = pd.read_parquet(src / "docs.parquet").sort_values("doc_idx").reset_index(drop=True)
    cats = [c for c in LEGAL + NONLEGAL if c in set(docs.category)]
    y = (docs.group == "legal").values.astype(int)
    w = group_weights(docs)
    rng = np.random.default_rng(a.seed)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEMMA_DIR)
    texts = {}
    for c in cats:
        ids = set(docs.id[docs.category == c])
        with open(CORPUS / f"{c}.jsonl") as f:
            for line in f:
                d = json.loads(line)
                if d["id"] in ids:
                    texts[d["id"]] = d["text"]

    summary = {"tag": a.tag, "n_docs": docs.category.value_counts().to_dict(), "layers": {}}
    for L in a.layers:
        codes = load_codes(src / "codes", L, cats)
        F, _ = freq_matrix(codes, docs)
        F_early, n_early = freq_matrix(codes, docs, pos_mask=lambda p: p < EARLY_POS)

        fires = (F > 0).astype(np.float32)
        legal_doc_frac = np.asarray(fires[y == 1].mean(0)).ravel()
        cols = np.flatnonzero(legal_doc_frac >= MIN_LEGAL_DOC_FRAC)
        catmeans = pd.DataFrame({c: np.asarray(F[(docs.category == c).values].mean(0)).ravel() for c in cats})
        catmeans.index.name = "latent"

        res = pd.DataFrame({"latent": np.arange(N_LATENTS), "legal_doc_frac": legal_doc_frac,
                            "nonlegal_doc_frac": np.asarray(fires[y == 0].mean(0)).ravel(),
                            "legal_mean_f": catmeans[[c for c in LEGAL if c in cats]].mean(axis=1).values,
                            "nonlegal_mean_f": catmeans[[c for c in NONLEGAL if c in cats]].mean(axis=1).values})
        res["auroc"] = weighted_auroc(F, y, w, cols)
        res["auroc_early"] = weighted_auroc(F_early, y, w, cols, mask=n_early > 0)
        for c in LEGAL:
            if c in cats:
                m = ((docs.category == c) | (docs.group == "nonlegal")).values
                res[f"auroc_{c}"] = weighted_auroc(F, y, w, cols, mask=m)
        res["best_category"] = catmeans.idxmax(axis=1).values
        res["n_legal_cats_above_max_nonlegal"] = (
            catmeans[[c for c in LEGAL if c in cats]].values
            > catmeans[[c for c in NONLEGAL if c in cats]].max(axis=1).values[:, None]).sum(1)

        np_path = NEURONPEDIA / f"{L}-gemmascope-res-16k.parquet"
        if np_path.exists():
            lab = pd.read_parquet(np_path).drop_duplicates("latent").set_index("latent").description
            res["neuronpedia"] = res.latent.map(lab)
        else:
            res["neuronpedia"] = None

        # null: permute legal/non-legal labels across docs, recompute AUROC on the same scored latents
        perm = rng.permutation(len(y))
        null = weighted_auroc(F, y[perm], w[perm], cols)
        res.to_parquet(out_dir / f"latents_L{L}.parquet", index=False)
        catmeans.to_parquet(out_dir / f"catmeans_L{L}.parquet")

        top = res.dropna(subset=["auroc"]).sort_values("auroc", ascending=False).head(a.top)
        lines = [f"# Top {a.top} legal-specific latents, layer {L} (tag `{a.tag}`)\n",
                 f"Scored latents (fire in >= {MIN_LEGAL_DOC_FRAC:.0%} of legal docs): {len(cols)} / {N_LATENTS}. "
                 f"AUROC > 0.9: {int((res.auroc > 0.9).sum())}; > 0.8: {int((res.auroc > 0.8).sum())}. "
                 f"Permutation null: max {np.nanmax(null):.3f}, 99.9th pct {np.nanpercentile(null, 99.9):.3f}.\n",
                 "| rank | latent | AUROC | AUROC pos<256 | legal doc frac | nonlegal doc frac | best category "
                 "| #legal cats > max nonlegal | Neuronpedia |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for r, row in enumerate(top.itertuples(), 1):
            lines.append(f"| {r} | {row.latent} | {row.auroc:.3f} | {row.auroc_early:.3f} | {row.legal_doc_frac:.2f} "
                         f"| {row.nonlegal_doc_frac:.2f} | {row.best_category} | {row.n_legal_cats_above_max_nonlegal} "
                         f"| {str(row.neuronpedia or '').replace('|', '/')} |")
        lines.append("\n## Top contexts (highest activation, one per doc; [[token]] = sampled position)\n")
        for r, row in enumerate(top.itertuples(), 1):
            lines.append(f"### {r}. L{L}/{row.latent} (AUROC {row.auroc:.3f}) — {row.neuronpedia or ''}")
            lines += [f"- {c}" for c in contexts(codes, docs, row.latent, tok, texts, a.n_contexts, a.ctx_tokens)]
            lines.append("")
        (out_dir / f"top50_L{L}.md").write_text("\n".join(lines))

        labels = [f"{l} {str(n or '')[:40]}" for l, n in zip(top.latent, top.neuronpedia)]
        heatmap(catmeans, top.latent.values, labels, fig_dir / f"heatmap_top50_L{L}.png",
                f"Layer {L}: top {len(top)} legal-specific latents (by AUROC)")

        summary["layers"][L] = {"n_scored": int(len(cols)),
                                "n_auroc_gt_0.9": int((res.auroc > 0.9).sum()),
                                "n_auroc_gt_0.8": int((res.auroc > 0.8).sum()),
                                "null_max_auroc": float(np.nanmax(null)),
                                "null_p999_auroc": float(np.nanpercentile(null, 99.9)),
                                "null_mean_auroc": float(np.nanmean(null))}
        print(f"L{L}: {summary['layers'][L]}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
