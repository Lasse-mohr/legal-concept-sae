"""Doc × latent count graph at L19, node set exactly as in T6 (`embed_bipartite.build_graph`)."""
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from src.paths import ROOT, results_dir

sys.path.insert(0, str(ROOT / "scripts"))
from contrast import LEGAL, NONLEGAL, freq_matrix, load_codes  # noqa: E402

LAYER = 19
N_POS = 128


def load_counts(tag="full"):
    """Return docs, scored latents and the dense uint8 count matrix K = f · n_pos (docs × latents)."""
    src = results_dir("extract_sae_codes", tag)
    docs = pd.read_parquet(src / "docs.parquet").sort_values("doc_idx").reset_index(drop=True)
    codes = load_codes(src / "codes", LAYER, LEGAL + NONLEGAL)
    F, n_pos = freq_matrix(codes, docs)
    del codes
    if not np.all(n_pos == N_POS):
        vals, cnt = np.unique(n_pos, return_counts=True)
        raise AssertionError(f"n_pos != {N_POS} for some docs; distribution: {dict(zip(vals.tolist(), cnt.tolist()))}")
    lat = pd.read_parquet(results_dir("contrast", tag) / f"latents_L{LAYER}.parquet")
    lat = lat[lat.auroc.notna()].sort_values("latent").reset_index(drop=True)
    B = F.tocsc()[:, lat.latent.values].tocsr()
    B.eliminate_zeros()
    kf = B.toarray().astype(np.float64) * N_POS
    K = np.rint(kf)
    assert np.abs(kf - K).max() < 1e-3, f"counts not integer: max dev {np.abs(kf - K).max()}"
    assert K.max() <= 255
    return docs, lat, K.astype(np.uint8)


def stratified_docs(docs, frac, seed=0):
    """Row indices of a per-category random subsample of `frac` of the docs (sorted)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _, g in docs.groupby("category", sort=False):
        n = int(round(frac * len(g)))
        rows.append(rng.choice(g.index.values, n, replace=False))
    return np.sort(np.concatenate(rows))


@dataclass
class Graph:
    """Dense counts K and split labels S on the device. S: 0 train, 1 val, 2 test, 255 = not a dyad."""
    K: torch.Tensor
    S: torch.Tensor
    bipartite: bool = True

    @property
    def shape(self):
        return tuple(self.K.shape)

    def n_split(self, s):
        return int((self.S == s).sum().item())


def to_graph(K, S, device, bipartite=True):
    return Graph(torch.as_tensor(K, dtype=torch.uint8).to(device),
                 torch.as_tensor(S, dtype=torch.uint8).to(device), bipartite)
