"""T8 synthetic check: simulate from the LDM, fit it, and check recovery for the 4 model variants.

Asserts, per {bipartite, unipartite} × {node_effects on, off}: Procrustes-aligned pairwise-distance Pearson ≥ 0.95
with the true positions, and held-out (test-split) LL within 1% of the LL under the true parameters.
Writes results/test_ldm_synthetic/synthetic.csv.
"""
import argparse
import sys
from pathlib import Path

import torch  # before scipy (MPS import-order issue seen in T6)
import numpy as np
import pandas as pd
from scipy.spatial import procrustes
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ldm import samplers
from src.ldm.data import to_graph
from src.ldm.eval import evaluate
from src.ldm.model import LDM
from src.ldm.split import split_labels
from src.ldm.train import fit
from src.paths import results_dir


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--max-time", type=float, default=300.0)
    return p.parse_args()


def simulate(bipartite, node_effects, rng):
    n_r, n_c = (600, 900) if bipartite else (1000, 1000)
    z = rng.normal(0, 1.5, (n_r, 2))
    w = rng.normal(0, 1.5, (n_c, 2)) if bipartite else z
    g = rng.normal(0.5, 0.5, n_r)
    d = rng.normal(0.5, 0.5, n_c) if bipartite else g
    dist = np.sqrt(((z[:, None] - w[None]) ** 2).sum(-1))
    eta = (g[:, None] + d[None] if node_effects else 1.5) - dist
    K = rng.poisson(np.exp(eta)).astype(np.int64)
    assert K.max() <= 255
    S = split_labels(n_r, n_c, seed=0, unipartite=not bipartite)
    true = {"z": z, "w": w if bipartite else None}
    if node_effects:
        true.update(gamma=g, delta=d if bipartite else None)
    else:
        true.update(beta=np.array([1.5]))
    return K.astype(np.uint8), S, true


def set_params(model, true):
    with torch.no_grad():
        for name, v in true.items():
            if v is not None:
                getattr(model, name).copy_(torch.as_tensor(v, dtype=torch.float32))


def main():
    a = parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", dev, flush=True)
    rng = np.random.default_rng(a.seed)
    out = []
    for bipartite in (True, False):
        for node_effects in (True, False):
            name = f"{'bipartite' if bipartite else 'unipartite'}/effects={'on' if node_effects else 'off'}"
            print(f"== {name}", flush=True)
            K, S, true = simulate(bipartite, node_effects, rng)
            graph = to_graph(K, S, dev, bipartite)
            gen = torch.Generator().manual_seed(a.seed)
            model = LDM(*K.shape, bipartite=bipartite, node_effects=node_effects, generator=gen).to(dev)
            curve, info = fit(model, graph, samplers.make("exact", K.shape, dev), a.lr, a.max_time,
                              eval_every=30.0, log=lambda m: print(m, flush=True))
            truth = LDM(*K.shape, bipartite=bipartite, node_effects=node_effects).to(dev)
            set_params(truth, true)
            ll_fit, ll_true = evaluate(model, graph, "test")["ll"], evaluate(truth, graph, "test")["ll"]
            zf, wf = model.positions()
            Xf = np.vstack([zf, wf]) if bipartite else zf
            Xt = np.vstack([true["z"], true["w"]]) if bipartite else true["z"]
            Xt_std, Xf_al, _ = procrustes(Xt, Xf)
            r = np.corrcoef(pdist(Xt_std), pdist(Xf_al))[0, 1]
            rel = abs(ll_fit - ll_true) / abs(ll_true)
            ok = bool(r >= 0.95 and rel <= 0.01)
            out.append({"variant": name, "n_rows": K.shape[0], "n_cols": K.shape[1], "density": float((K[S != 255] > 0).mean()),
                        "steps": info["steps"], "converged": info["converged"], "dist_pearson": r,
                        "test_ll_fit": ll_fit, "test_ll_true": ll_true, "ll_rel_gap": rel, "pass": ok})
            print(out[-1], flush=True)
    df = pd.DataFrame(out)
    df.to_csv(results_dir("test_ldm_synthetic") / "synthetic.csv", index=False)
    print(df.to_string(index=False))
    assert df["pass"].all(), "synthetic check failed"
    print("overall: OK")


if __name__ == "__main__":
    main()
