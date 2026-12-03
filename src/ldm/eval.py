"""Fixed evaluation (T8/T9): mean Poisson log-lik per dyad and AUROC of λ for k > 0 vs k = 0, on one split."""
import numpy as np
import torch

from src.ldm.split import TEST, VAL


def _chunks(n_r, n_c, chunk_dyads):
    step = max(1, chunk_dyads // n_c)
    return [slice(i, min(i + step, n_r)) for i in range(0, n_r, step)]


def auroc_from_sorted(s, y):
    """Exact AUROC (ties count 1/2) from scores sorted ascending and their 0/1 labels."""
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    n_pos_g = np.add.reduceat(y.astype(np.int64), starts)
    n_neg_g = np.diff(np.r_[starts, len(s)]) - n_pos_g
    neg_before = np.r_[0, np.cumsum(n_neg_g)[:-1]]
    P, N = n_pos_g.sum(), n_neg_g.sum()
    return float((n_pos_g * (neg_before + 0.5 * n_neg_g)).sum() / (P * N))


def split_dyads(graph, code):
    """(rows, cols, k, log k!) of all dyads with split label `code`, cached per graph."""
    cache = graph.__dict__.setdefault("_eval_cache", {})
    if code not in cache:
        r, c = torch.nonzero(graph.S == code, as_tuple=True)
        k = graph.K[r, c].float()
        cache[code] = (r, c, k, float(torch.lgamma(k + 1).cpu().numpy().astype(np.float64).sum()))
    return cache[code]


@torch.no_grad()
def evaluate(model, graph, split="val"):
    """Returns dict(ll=mean log-lik per dyad of the split, auroc=AUROC of λ (ranked by log λ), n=#dyads)."""
    r, c, k, lgk = split_dyads(graph, {"val": VAL, "test": TEST}[split])
    eta = model.eta_pairs(r, c)
    ll = (k * eta - eta.exp()).cpu().numpy().astype(np.float64).sum() - lgk
    s, order = torch.sort(eta)
    y = (k[order] > 0)
    return {"ll": float(ll / len(k)), "auroc": auroc_from_sorted(s.cpu().numpy(), y.cpu().numpy()), "n": len(k)}
