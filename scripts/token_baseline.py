"""T5: token baseline. How much of a legal latent's firing do the local (preceding) tokens explain?

For each latent in the top 50 by T2 AUROC at L6 / L12 / L19: build an n-gram lookup table (n = 1, 2, 3; the context
always ends at the current token t, never looks past it) of empirical firing frequency k / N on train docs, and
predict firing at test positions. Backoff: if the n-token context was seen < 3 times in train, drop the earliest
token; if even the single token was seen < 3 times, use the latent's overall train firing rate. Score = AUROC of the
predictions vs actual firing at the test positions (NaN if the latent fires < 50 times in the test half).

Split: docs (never positions) 50/50, stratified by category, seed 0. One split over all 6,500 docs; the legal-only
analysis uses its legal docs (250 train / 250 test per legal category). `auroc_n3_all` uses all docs of the same split.

Re-tokenizes every doc (as explore_top_latents.py does) and asserts that the stored row_token_id matches at every
sampled position, at every layer.

Output: results/token_baseline/scores.csv, figures/token_baseline/auroc_n3_by_label.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import CORPUS, GEMMA_DIR, figures_dir, results_dir

LEGAL = ["us_caselaw", "us_statutes", "us_regulation", "contracts", "eu_law", "echr", "lay_legal"]
NONLEGAL = ["web", "wikipedia", "biomed", "science", "qa_forum", "patents"]
CATEGORIES = LEGAL + NONLEGAL
MIN_COUNT = 3        # backoff when a context was seen fewer than this many times in train
MIN_TEST_FIRES = 50  # NaN if the latent fires fewer than this many times in the test half
CUT_AUROC, CUT_DENSITY = 0.80, 0.20
BITS = 18            # gemma vocab 256000 < 2**18, so a trigram key fits in 54 bits


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, nargs="+", default=[6, 12, 19])
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--tag", default="full")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_layer(code_dir, layer, latents):
    """All sampled positions (row_*) and a bool fire matrix (n_rows x len(latents)) for the given latents."""
    rows, hits = [], []
    for cat in CATEGORIES:
        z = np.load(code_dir / f"L{layer}_{cat}.npz")
        rows.append(pd.DataFrame({"doc_idx": z["row_doc_idx"], "pos": z["row_pos"].astype(np.int64),
                                  "token_id": z["row_token_id"]}))
        m = np.isin(z["latent"], latents)
        hits.append(pd.DataFrame({"doc_idx": z["doc_idx"][m], "pos": z["pos"][m].astype(np.int64),
                                  "latent": z["latent"][m], "value": z["value"][m]}))
    rows = pd.concat(rows, ignore_index=True)
    hits = pd.concat(hits, ignore_index=True)
    assert (hits.value > 0).all()
    key = rows.doc_idx.values.astype(np.int64) * 4096 + rows.pos.values
    assert len(np.unique(key)) == len(key), "duplicate (doc, pos) rows"
    order = np.argsort(key)
    hkey = hits.doc_idx.values.astype(np.int64) * 4096 + hits.pos.values
    ridx = order[np.searchsorted(key, hkey, sorter=order)]
    assert (key[ridx] == hkey).all(), "hit at a position that is not a sampled row"
    col = pd.Series(np.arange(len(latents)), index=latents).loc[hits.latent.values].values
    fire = np.zeros((len(rows), len(latents)), bool)
    fire[ridx, col] = True
    return rows, fire


def tokenize_docs(docs, tok):
    need = set(docs.id)
    toks = {}
    for cat in CATEGORIES:
        with open(CORPUS / f"{cat}.jsonl") as f:
            for line in f:
                d = json.loads(line)
                if d["id"] in need:
                    toks[d["id"]] = np.asarray(tok(d["text"], add_special_tokens=True)["input_ids"][:2048], np.int64)
    assert len(toks) == len(need), (len(toks), len(need))
    return toks


def context_keys(rows, toks_by_idx):
    """int64 keys of the 1-, 2-, 3-token context ending at each sampled position (tokens <= t only)."""
    out = np.zeros((len(rows), 3), np.int64)
    for i, (d, p) in enumerate(zip(rows.doc_idx.values, rows.pos.values)):
        ids = toks_by_idx[d]
        t0 = ids[p]
        t1 = ids[p - 1] if p >= 1 else -1
        t2 = ids[p - 2] if p >= 2 else -1
        out[i] = (t0, ((t1 + 1) << BITS) | t0, ((((t2 + 1) << BITS) | (t1 + 1)) << BITS) | t0)
    return out


def table(keys_tr, keys_te, fire_tr):
    """Per test position: train count N of its context and per-latent firing count k (0 where unseen)."""
    uniq, inv = np.unique(keys_tr, return_inverse=True)
    N = np.bincount(inv, minlength=len(uniq))
    K = np.zeros((len(uniq), fire_tr.shape[1]), np.int64)
    np.add.at(K, inv, fire_tr.astype(np.int64))
    j = np.searchsorted(uniq, keys_te).clip(0, len(uniq) - 1)
    seen = uniq[j] == keys_te
    n_te = np.where(seen, N[j], 0)
    k_te = np.where(seen[:, None], K[j], 0)
    return n_te, k_te


def predict(keys_tr, keys_te, fire_tr, n):
    """Backoff n -> n-1 -> ... -> 1 -> overall rate, at < MIN_COUNT train occurrences. Returns (pred, level used)."""
    pred = np.tile(fire_tr.mean(0), (len(keys_te), 1)).astype(np.float64)
    level = np.zeros(len(keys_te), np.int8)
    done = np.zeros(len(keys_te), bool)
    for m in range(n, 0, -1):
        N, K = table(keys_tr[:, m - 1], keys_te[:, m - 1], fire_tr)
        use = (~done) & (N >= MIN_COUNT)
        pred[use] = K[use] / N[use, None]
        level[use] = m
        done |= use
    return pred, level


def score(keys, fire, tr, te, n):
    pred, level = predict(keys[tr], keys[te], fire[tr], n)
    y = fire[te]
    auc = np.full(fire.shape[1], np.nan)
    for c in range(fire.shape[1]):
        if y[:, c].sum() >= MIN_TEST_FIRES and y[:, c].sum() < len(y):
            auc[c] = roc_auc_score(y[:, c], pred[:, c])
    return auc, np.bincount(level, minlength=n + 1) / len(level)


def figure(df, path):
    import matplotlib.pyplot as plt
    labels = ["legal concept", "procedure/structure", "legal vocabulary", "surface/format", "other"]
    l6 = df[df.layer == 6].auroc_n3.dropna()
    lo, med, hi = np.percentile(l6, [10, 50, 90])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, L in zip(axes, [12, 19]):
        ax.axhspan(lo, hi, color="#d9d9d9", alpha=0.6, lw=0, label=f"L6 top-50, 10–90% ({lo:.2f}–{hi:.2f})")
        ax.axhline(med, color="#7f7f7f", lw=1.5, label=f"L6 median ({med:.2f})")
        ax.axhline(CUT_AUROC, color="#444", lw=1, ls=":", label=f"concept cutoff {CUT_AUROC}")
        d = df[df.layer == L]
        ticks = []
        for i, lab in enumerate(labels):
            v = d.loc[d.t3_label == lab, "auroc_n3"].dropna().values
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=28, color="#2f6db5", edgecolor="white", lw=0.8,
                       zorder=3)
            if len(v):
                ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="#1a1a1a", lw=2, zorder=4)
            ticks.append(lab.replace("/", "/\n").replace(" ", "\n", 1) + f"\n(n={len(v)})")
        ax.set_xticks(range(len(labels)), ticks, fontsize=8)
        ax.set_title(f"L{L} top-50 legal latents", fontsize=10)
        ax.grid(axis="y", color="#eee", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("token-baseline AUROC, n = 3 (legal test docs)")
    axes[1].legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.suptitle("How well do the preceding 3 tokens predict firing? (bar = median per T3 label)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    a = parse_args()
    t_start = time.time()
    src = results_dir("extract_sae_codes", a.tag)
    contrast = results_dir("contrast", a.tag)
    out_dir, fig_dir = results_dir("token_baseline"), figures_dir("token_baseline")
    docs = pd.read_parquet(src / "docs.parquet")
    labels = pd.read_csv(results_dir("explore_top_latents") / "labels.csv")

    tr_idx, _ = train_test_split(docs.doc_idx.values, test_size=0.5, stratify=docs.category.values,
                                 random_state=a.seed)
    is_train_doc = docs.doc_idx.isin(tr_idx).set_axis(docs.doc_idx.values)
    print("split per category (train):", docs[docs.doc_idx.isin(tr_idx)].category.value_counts().to_dict(), flush=True)

    tok = AutoTokenizer.from_pretrained(GEMMA_DIR)
    t0 = time.time()
    toks = tokenize_docs(docs, tok)
    toks_by_idx = {r.doc_idx: toks[r.id] for r in docs.itertuples()}
    print(f"tokenized {len(toks)} docs in {time.time() - t0:.0f}s", flush=True)

    out, ref_rows = [], None
    for L in a.layers:
        lat = pd.read_parquet(contrast / f"latents_L{L}.parquet")
        top = lat.dropna(subset=["auroc"]).sort_values("auroc", ascending=False).head(a.top)
        latents = top.latent.values.astype(np.uint16)
        rows, fire = load_layer(src / "codes", L, latents)
        if ref_rows is None:
            ref_rows = rows[["doc_idx", "pos", "token_id"]]
        else:
            assert ref_rows.equals(rows[["doc_idx", "pos", "token_id"]]), f"L{L} rows differ from L{a.layers[0]}"

        stored = rows.token_id.values
        retok = np.array([toks_by_idx[d][p] for d, p in zip(rows.doc_idx.values, rows.pos.values)])
        n_mis = int((stored != retok).sum())
        print(f"L{L} token check: {len(stored)} positions, {n_mis} mismatches", flush=True)
        if n_mis:
            raise SystemExit("stored token_id does not match re-tokenization")

        keys = context_keys(rows, toks_by_idx)
        legal = docs.set_index("doc_idx").loc[rows.doc_idx.values, "group"].values == "legal"
        train = is_train_doc.loc[rows.doc_idx.values].values
        tr_l, te_l = np.flatnonzero(legal & train), np.flatnonzero(legal & ~train)
        tr_a, te_a = np.flatnonzero(train), np.flatnonzero(~train)

        res = {}
        for n in (1, 2, 3):
            res[f"auroc_n{n}"], lev = score(keys, fire, tr_l, te_l, n)
            print(f"L{L} n={n}: backoff level shares (0=overall rate, 1..n) {np.round(lev, 3).tolist()}", flush=True)
        res["auroc_n3_all"], lev = score(keys, fire, tr_a, te_a, 3)
        print(f"L{L} n=3 all docs: backoff level shares {np.round(lev, 3).tolist()}", flush=True)

        lab = labels[labels.layer == L].set_index("latent").label
        n_fire_te = fire[te_l].sum(0)
        df = pd.DataFrame({"layer": L, "latent": latents.astype(int), "legal_auroc": top.auroc.values,
                           "t3_label": [lab.get(int(x), np.nan) for x in latents],
                           "legal_density": fire[legal].mean(0), "n_pos_test": n_fire_te} | res)
        df["concept_candidate"] = (df.auroc_n3 < CUT_AUROC) & (df.legal_density < CUT_DENSITY)
        df["nan_reason"] = np.where(df.auroc_n3.isna(), f"fires < {MIN_TEST_FIRES} times in legal test half", "")
        df["n_pos_test_total"] = len(te_l)
        df["neuronpedia"] = top.neuronpedia.values
        df["best_category"] = top.best_category.values
        out.append(df)

    df = pd.concat(out, ignore_index=True)
    df.to_csv(out_dir / "scores.csv", index=False)
    figure(df, fig_dir / "auroc_n3_by_label.png")

    pd.set_option("display.width", 200)
    print("\nmean AUROC per layer:\n", df.groupby("layer")[["auroc_n1", "auroc_n2", "auroc_n3", "auroc_n3_all",
                                                           "legal_density"]].mean().round(3))
    g = df.dropna(subset=["t3_label"]).groupby(["layer", "t3_label"])
    print("\nmean AUROC per layer x T3 label:\n",
          g[["auroc_n1", "auroc_n2", "auroc_n3"]].mean().round(3).assign(n=g.size()))
    print("\nNaN rows:", int(df.auroc_n3.isna().sum()))
    print(f"\ndone in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
