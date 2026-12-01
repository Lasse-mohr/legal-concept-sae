"""T3: print contexts for the top-50 legal-specific latents (by AUROC) at L12 and L19, for manual labelling.

For each latent: up to --n-ctx contexts (±--width tokens, firing token marked [[like this]]) drawn from the stored
sparse codes, at most one per doc (the doc's highest activation), spread across categories by round-robin
(categories ordered by their highest activation; within a category, high activations first). Also prints the
per-category mean firing fraction (catmeans, from T2) and the most frequent firing tokens.

Re-tokenizes only the docs needed (tokenizer only, offline) and checks that the stored token_id matches.

Output: results/explore_top_latents/contexts_L{layer}.md, top_latents.csv
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import CORPUS, GEMMA_DIR, results_dir

CATEGORIES = ["us_caselaw", "us_statutes", "us_regulation", "contracts", "eu_law", "echr", "lay_legal",
              "web", "wikipedia", "biomed", "science", "qa_forum", "patents"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, nargs="+", default=[12, 19])
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--n-ctx", type=int, default=20)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--tag", default="full")
    return p.parse_args()


def load_hits(code_dir, layer, latents):
    """All nonzero (doc_idx, pos, token_id, latent, value) for the given latents at one layer."""
    parts = []
    for cat in CATEGORIES:
        z = np.load(code_dir / f"L{layer}_{cat}.npz")
        m = np.isin(z["latent"], latents)
        parts.append(pd.DataFrame({k: z[k][m] for k in ("doc_idx", "pos", "token_id", "latent")}
                                  | {"value": z["value"][m].astype(np.float32)}))
    return pd.concat(parts, ignore_index=True)


def pick_contexts(h, n_ctx):
    """One row per doc (its max activation), then round-robin over categories, high activations first."""
    best = h.sort_values("value", ascending=False).drop_duplicates("doc_idx")
    queues = [g for _, g in best.groupby("category", sort=False)]  # order of first appearance = by max value
    queues = [list(g.itertuples()) for g in queues]
    out, i = [], 0
    while len(out) < n_ctx and any(queues):
        for q in queues:
            if i < len(q) and len(out) < n_ctx:
                out.append(q[i])
        i += 1
        if all(i >= len(q) for q in queues):
            break
    return out


def render(tok, ids, pos, width):
    left = tok.decode(ids[max(0, pos - width):pos])
    mid = tok.decode(ids[pos:pos + 1])
    right = tok.decode(ids[pos + 1:pos + 1 + width])
    return f"{left}[[{mid}]]{right}".replace("\n", "⏎").replace("|", "/")


def main():
    a = parse_args()
    out_dir = results_dir("explore_top_latents")
    src = results_dir("extract_sae_codes", a.tag)
    contrast = results_dir("contrast", a.tag)
    docs = pd.read_parquet(src / "docs.parquet").set_index("doc_idx")
    tok = AutoTokenizer.from_pretrained(GEMMA_DIR)

    selected, picks, rows = {}, {}, []
    for L in a.layers:
        lat = pd.read_parquet(contrast / f"latents_L{L}.parquet")
        top = lat.dropna(subset=["auroc"]).sort_values("auroc", ascending=False).head(a.top)
        selected[L] = top
        h = load_hits(src / "codes", L, top.latent.values.astype(np.uint16))
        h["category"] = docs.loc[h.doc_idx, "category"].values
        picks[L] = {}
        for latent, g in h.groupby("latent"):
            picks[L][int(latent)] = (pick_contexts(g, a.n_ctx), Counter(g.token_id.tolist()), len(g))

    need = {r.doc_idx for L in picks for c, _, _ in picks[L].values() for r in c}
    need_ids = set(docs.loc[sorted(need), "id"])
    print(f"tokenizing {len(need_ids)} docs", flush=True)
    toks = {}
    for cat in CATEGORIES:
        with open(CORPUS / f"{cat}.jsonl") as f:
            for line in f:
                d = json.loads(line)
                if d["id"] in need_ids:
                    toks[d["id"]] = tok(d["text"], add_special_tokens=True)["input_ids"][:2048]
    assert len(toks) == len(need_ids), (len(toks), len(need_ids))

    n_checked = n_mismatch = 0
    for L in a.layers:
        catm = pd.read_parquet(contrast / f"catmeans_L{L}.parquet")
        lines = [f"# Contexts for top {a.top} legal-specific latents, L{L} (tag `{a.tag}`)\n",
                 "Per latent: catmeans (mean per-doc firing fraction, x1000) per category; top firing tokens "
                 "(count over all sampled firing positions); then contexts, one per doc, firing token in [[ ]].\n"]
        for r, row in enumerate(selected[L].itertuples(), 1):
            ctxs, tokc, nhits = picks[L][int(row.latent)]
            cm = catm.loc[row.latent]
            cm_str = " ".join(f"{c[:6]}={1000 * cm[c]:.0f}" for c in CATEGORIES)
            top_toks = ", ".join(f"{tok.decode([t])!r}:{n}" for t, n in tokc.most_common(12))
            lines += [f"## {r}. L{L}/{row.latent}  AUROC {row.auroc:.3f} (early {row.auroc_early:.3f})  "
                      f"best={row.best_category}  — NP: {row.neuronpedia}",
                      f"catmeans x1000: {cm_str}", f"hits={nhits}; top tokens: {top_toks}", ""]
            for c in ctxs:
                ids = toks[docs.loc[c.doc_idx, "id"]]
                n_checked += 1
                if ids[c.pos] != c.token_id:
                    n_mismatch += 1
                lines.append(f"- {c.category[:10]:10s} {c.value:6.1f} | {render(tok, ids, int(c.pos), a.width)}")
            lines.append("")
            rows.append({"layer": L, "rank": r, "latent": int(row.latent), "auroc": row.auroc,
                         "best_category": row.best_category, "neuronpedia": row.neuronpedia,
                         "n_contexts": len(ctxs), "n_ctx_categories": len({c.category for c in ctxs})})
        (out_dir / f"contexts_L{L}.md").write_text("\n".join(lines))
    pd.DataFrame(rows).to_csv(out_dir / "top_latents.csv", index=False)
    print(f"token check: {n_checked} contexts, {n_mismatch} mismatches", flush=True)
    if n_mismatch:
        raise SystemExit("stored token_id does not match re-tokenization")


if __name__ == "__main__":
    main()
