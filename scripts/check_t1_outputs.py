"""Integrity check for extract_sae_codes outputs: every L{layer}_{cat}.npz loads, doc counts match docs.parquet,
and mean L0 per layer (over all sampled positions) is recomputed from the stored row_l0."""
import argparse
import json

import numpy as np
import pandas as pd

from src.paths import results_dir

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="full")
ap.add_argument("--layers", type=int, nargs="+", default=[6, 12, 19])
a = ap.parse_args()

out = results_dir("extract_sae_codes", a.tag)
skipped = json.loads((out / "skipped.json").read_text())
docs = pd.read_parquet(out / "docs.parquet")
print(f"docs.parquet rows={len(docs)} unique doc_idx={docs.doc_idx.nunique()} categories={len(skipped)}")

l0 = {L: [] for L in a.layers}
for cat in skipped:
    want = set(docs.loc[docs.category == cat, "doc_idx"])
    for L in a.layers:
        z = np.load(out / "codes" / f"L{L}_{cat}.npz")
        got = set(np.unique(z["row_doc_idx"]).tolist())
        assert got == want, (L, cat, len(got), len(want))
        assert len(z["latent"]) == int(z["row_l0"].sum()), (L, cat)
        l0[L].append(z["row_l0"])
    print(f"{cat}: ok ({len(want)} docs, {len(z['row_l0'])} positions)")
for L in a.layers:
    print(f"L{L}: mean L0 over all positions = {np.concatenate(l0[L]).mean():.2f}")
