"""Co-embed the L19 doc-latent bipartite graph with CA, node2vec and ProNE; compare their 2D PaCMAP maps.

Graph: nodes = all docs + every L19 latent scored by T2 (non-NaN auroc). Edge (d, j) with weight
f[d, j] (per-doc firing fraction, contrast.freq_matrix) wherever f > 0.
Held-out link prediction (seed 0): 10% of edges removed at random (never a node's last edge), plus the
same number of random (doc, latent) pairs with f = 0 as negatives. Each method is fitted on the train
graph -> 32-d vectors for docs and latents in one space -> L2-normalised -> one PaCMAP (n_neighbors=10,
seed 0) over docs + latents -> 2D. Score: AUROC of -Euclidean distance in 2D (primary) and of cosine in 32-d
(secondary). Then every method is refitted on the full graph and its 2D coordinates are saved.

Output: results/embed_bipartite/[smoke/]{scores.csv, coords_<method>.parquet, nodes.parquet, emb_*.npy}
        figures/embed_bipartite/[smoke/]small_multiples.png
"""
import argparse
import faulthandler
faulthandler.enable()

import torch  # imported before numba/sklearn/pacmap: loading it after them segfaults on MPS
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit
from scipy import linalg
from scipy.special import iv
from sklearn import preprocessing
from sklearn.metrics import roc_auc_score
from sklearn.utils.extmath import randomized_svd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contrast import LEGAL, NONLEGAL, freq_matrix, load_codes
from src.paths import figures_dir, results_dir

DIM = 32
LAYER = 19
METHODS = ["ca", "node2vec", "prone"]
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="full", help="T1 extraction tag")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--smoke", type=int, default=0, help="if > 0: only this many docs per category (smoke test)")
    p.add_argument("--methods", nargs="+", default=METHODS)
    return p.parse_args()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- graph + split
def build_graph(a):
    src = results_dir("extract_sae_codes", a.tag)
    docs = pd.read_parquet(src / "docs.parquet").sort_values("doc_idx").reset_index(drop=True)
    codes = load_codes(src / "codes", LAYER, LEGAL + NONLEGAL)
    F, _ = freq_matrix(codes, docs)
    del codes
    lat = pd.read_parquet(results_dir("contrast", a.tag) / f"latents_L{LAYER}.parquet")
    lat = lat[lat.auroc.notna()].sort_values("latent").reset_index(drop=True)
    if a.smoke:
        rows = docs.groupby("category", sort=False).head(a.smoke).index.values
        docs, F = docs.loc[rows].reset_index(drop=True), F[rows]
    B = sp.csr_matrix(F.tocsc()[:, lat.latent.values])
    if a.smoke:  # tiny subsample: drop latents without edges so no node is isolated
        has = np.diff(B.tocsc().indptr) > 0
        lat, B = lat[has].reset_index(drop=True), sp.csr_matrix(B.tocsc()[:, has])
    B.eliminate_zeros()
    B.sort_indices()
    return docs, lat, B


@njit(cache=True)
def _pick_test(perm, r, c, deg_r, deg_c, n_test):
    out = np.empty(n_test, np.int64)
    k = 0
    for e in perm:
        if k == n_test:
            break
        if deg_r[r[e]] > 1 and deg_c[c[e]] > 1:
            deg_r[r[e]] -= 1
            deg_c[c[e]] -= 1
            out[k] = e
            k += 1
    return out[:k]


def split_edges(B, frac, rng):
    coo = B.tocoo()
    r, c, w = coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data
    n_test = int(round(frac * len(w)))
    test = _pick_test(rng.permutation(len(w)), r, c, np.diff(B.indptr).astype(np.int64),
                      np.diff(B.tocsc().indptr).astype(np.int64), n_test)
    assert len(test) == n_test, (len(test), n_test)
    is_test = np.zeros(len(w), bool)
    is_test[test] = True
    B_train = sp.csr_matrix((w[~is_test], (r[~is_test], c[~is_test])), shape=B.shape)
    # negatives: uniform random (doc, latent) pairs with f = 0 in the full graph, no duplicates
    n_r, n_c = B.shape
    full_keys = r * n_c + c  # sorted, because B is canonical CSR
    neg = np.empty(0, np.int64)
    while len(neg) < n_test:
        cand = rng.integers(0, n_r, 2 * n_test) * n_c + rng.integers(0, n_c, 2 * n_test)
        cand = cand[~np.isin(cand, full_keys, assume_unique=False)]
        neg = np.unique(np.concatenate([neg, cand]))
    neg = rng.choice(neg, n_test, replace=False)
    return B_train, (r[test], c[test]), (neg // n_c, neg % n_c)


def sym_adj(B):
    n_r, n_c = B.shape
    return sp.bmat([[None, B], [B.T, None]], format="csr", dtype=np.float64)


# ---------------------------------------------------------------- methods
def embed_ca(B, seed):
    """Correspondence analysis: SVD of D_r^-1/2 P D_c^-1/2, trivial component dropped, principal coords."""
    P = B.astype(np.float64) / B.sum()
    r, c = np.asarray(P.sum(1)).ravel(), np.asarray(P.sum(0)).ravel()
    S = sp.diags(r ** -0.5) @ P @ sp.diags(c ** -0.5)
    U, s, Vt = randomized_svd(S, DIM + 1, random_state=seed)
    log(f"  CA singular values: first {s[0]:.4f} (trivial, dropped), then {s[1]:.4f} .. {s[-1]:.4f}")
    U, s, V = U[:, 1:], s[1:], Vt[1:].T
    rows = (r ** -0.5)[:, None] * U * s
    cols = (c ** -0.5)[:, None] * V * s
    return np.vstack([rows, cols])


def prone_pre_factorization(A, mask, seed):
    """ProNE step 1 (Zhang et al. 2019, reference code): sparse matrix factorisation of the log proximity."""
    l1 = 0.75
    C1 = preprocessing.normalize(A, "l1")
    neg = np.array(C1.sum(axis=0))[0] ** l1
    neg = neg / neg.sum()
    neg = mask.dot(sp.diags(neg, format="csr")).tocsr()
    C1, neg = C1.tocsr(), neg.tocsr()
    C1.data[C1.data <= 0] = 1
    neg.data[neg.data <= 0] = 1
    C1.data = np.log(C1.data)
    neg.data = np.log(neg.data)
    C1 = C1 - neg
    U, Sigma, _ = randomized_svd(sp.csc_matrix(C1), n_components=DIM, n_iter=5, random_state=seed)
    U = U * np.sqrt(Sigma)
    return preprocessing.normalize(U, "l2")


def prone_chebyshev_gaussian(A, a, order=10, mu=0.2, s=0.5):
    """ProNE step 2 (reference code): spectral propagation with a Chebyshev-expanded band-pass filter."""
    n = A.shape[0]
    A = sp.eye(n) + A
    DA = preprocessing.normalize(A, norm="l1")
    L = sp.eye(n) - DA
    M = L - mu * sp.eye(n)
    Lx0 = a
    Lx1 = M.dot(a)
    Lx1 = 0.5 * M.dot(Lx1) - a
    conv = iv(0, s) * Lx0
    conv -= 2 * iv(1, s) * Lx1
    for i in range(2, order):
        Lx2 = M.dot(Lx1)
        Lx2 = (M.dot(Lx2) - 2 * Lx1) - Lx0
        if i % 2 == 0:
            conv += 2 * iv(i, s) * Lx2
        else:
            conv -= 2 * iv(i, s) * Lx2
        Lx0, Lx1 = Lx1, Lx2
    mm = A.dot(a - conv)
    U, sv, _ = linalg.svd(mm, full_matrices=False, check_finite=False)
    U = U[:, :DIM] * np.sqrt(sv[:DIM])
    return preprocessing.normalize(U, "l2")


def embed_prone(B, seed):
    A = sym_adj(B)
    mask = A.copy()
    mask.data[:] = 1.0  # sparsity pattern (the reference code's adjacency is 0/1)
    feats = prone_pre_factorization(A, mask, seed)
    return prone_chebyshev_gaussian(A, feats, order=10, mu=0.2, s=0.5)


def random_walks(A, rng, walks_per_node=10, length=40, p=1.0, q=0.5):
    """Weighted node2vec walks. In a bipartite graph the next node x is either the previous node t
    (d=0, bias 1/p) or at distance 2 from it (bias 1/q); d=1 is impossible. Exact rejection sampling
    from the first-order (weight-proportional) proposal with acceptance bias / max(bias)."""
    n = A.shape[0]
    indptr, indices = A.indptr, A.indices
    cum = np.cumsum(A.data.astype(np.float64))
    start = np.concatenate([[0.0], cum])[indptr[:-1]]
    tot = np.asarray(A.sum(1)).ravel()
    bias_ret, bias_out = 1 / p, 1 / q
    acc_ret, acc_out = bias_ret / max(bias_ret, bias_out), bias_out / max(bias_ret, bias_out)

    def step(v):
        k = np.searchsorted(cum, start[v] + rng.random(len(v)) * tot[v], side="right")
        return indices[np.minimum(k, indptr[v + 1] - 1)]

    walks = np.empty((n * walks_per_node, length), np.int32)
    walks[:, 0] = np.tile(np.arange(n), walks_per_node)
    walks[:, 1] = step(walks[:, 0])
    for t in range(2, length):
        prev, cur = walks[:, t - 2], walks[:, t - 1]
        nxt = np.empty_like(cur)
        todo = np.arange(len(cur))
        while len(todo):
            x = step(cur[todo])
            acc = np.where(x == prev[todo], acc_ret, acc_out)
            ok = rng.random(len(todo)) < acc
            nxt[todo[ok]] = x[ok]
            todo = todo[~ok]
        walks[:, t] = nxt
    return walks


def embed_node2vec(B, seed, window=5, n_neg=5, batch_walks=128, lr=0.01):
    """node2vec: biased walks + skip-gram with negative sampling (unigram^0.75), one epoch, torch on MPS."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"  node2vec device: {dev}")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    A = sym_adj(B)
    n = A.shape[0]
    t0 = time.time()
    walks = random_walks(A, rng)
    log(f"  walks {walks.shape} in {time.time() - t0:.0f}s")
    freq = np.bincount(walks.ravel(), minlength=n).astype(np.float64) ** 0.75
    noise = torch.tensor(freq / freq.sum(), dtype=torch.float32, device=dev)
    L = walks.shape[1]
    offs = [o for o in range(-window, window + 1) if o != 0]
    ci = np.concatenate([np.arange(max(0, -o), min(L, L - o)) for o in offs])
    xi = np.concatenate([np.arange(max(0, -o), min(L, L - o)) + o for o in offs])
    ci_t, xi_t = torch.tensor(ci, device=dev), torch.tensor(xi, device=dev)

    emb_in = torch.nn.Embedding(n, DIM).to(dev)
    emb_out = torch.nn.Embedding(n, DIM).to(dev)
    torch.nn.init.uniform_(emb_in.weight, -0.5 / DIM, 0.5 / DIM)
    torch.nn.init.zeros_(emb_out.weight)
    opt = torch.optim.Adam(list(emb_in.parameters()) + list(emb_out.parameters()), lr=lr)
    order = rng.permutation(len(walks))
    walks_t = torch.tensor(walks, dtype=torch.long)
    n_batches = int(np.ceil(len(order) / batch_walks))
    t0 = time.time()
    for b in range(n_batches):
        W = walks_t[order[b * batch_walks:(b + 1) * batch_walks]].to(dev)
        center, ctx = W[:, ci_t].reshape(-1), W[:, xi_t].reshape(-1)
        neg = torch.multinomial(noise, center.numel() * n_neg, replacement=True).view(-1, n_neg)
        u = emb_in(center)
        pos = (u * emb_out(ctx)).sum(-1)
        ng = torch.bmm(emb_out(neg), u.unsqueeze(-1)).squeeze(-1)
        loss = -(torch.nn.functional.logsigmoid(pos) + torch.nn.functional.logsigmoid(-ng).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if b % 200 == 0 or b == n_batches - 1:
            log(f"  batch {b + 1}/{n_batches} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    return emb_in.weight.detach().cpu().numpy().astype(np.float64)


EMBED = {"ca": embed_ca, "node2vec": embed_node2vec, "prone": embed_prone}


def to_2d(X, seed):
    import pacmap

    return pacmap.PaCMAP(n_components=2, n_neighbors=10, random_state=seed).fit_transform(X.astype(np.float32))


def fit(method, B, seed):
    t0 = time.time()
    X = preprocessing.normalize(EMBED[method](B, seed), "l2")
    t_emb = time.time() - t0
    Y = to_2d(X, seed)
    return X, Y, t_emb, time.time() - t0


# ---------------------------------------------------------------- scoring + figure
def score(X, Y, n_docs, pos, neg):
    def s2d(r, c):
        return -np.linalg.norm(Y[r] - Y[n_docs + c], axis=1)

    def shd(r, c):
        return (X[r] * X[n_docs + c]).sum(1)

    y = np.r_[np.ones(len(pos[0])), np.zeros(len(neg[0]))]
    return (roc_auc_score(y, np.r_[s2d(*pos), s2d(*neg)]), roc_auc_score(y, np.r_[shd(*pos), shd(*neg)]))


def auroc_cmap():
    # diverging: two hues with a neutral grey midpoint at AUROC 0.5
    return LinearSegmentedColormap.from_list("auroc", ["#2b5c8a", "#c8c8c8", "#9e2a2b"])


def plot(coords, nodes, scores, path):
    cats = LEGAL + NONLEGAL
    color = {c: OKABE_ITO[i] for i, c in enumerate(LEGAL)} | {c: OKABE_ITO[i] for i, c in enumerate(NONLEGAL)}
    is_doc = (nodes.node_type == "doc").values
    lat_auc = nodes.auroc.values[~is_doc]
    cmap, norm = auroc_cmap(), Normalize(0.0, 1.0)
    methods = list(coords)
    fig, axes = plt.subplots(1, len(methods), figsize=(6.2 * len(methods), 6.6), squeeze=False)
    for ax, m in zip(axes[0], methods):
        Y = coords[m][["x", "y"]].values
        Yl = Y[~is_doc]
        o = np.argsort(np.abs(lat_auc - 0.5))  # strongest-AUROC latents drawn on top
        ax.scatter(Yl[o, 0], Yl[o, 1], s=7, marker="D", c=lat_auc[o], cmap=cmap, norm=norm,
                   edgecolors="#888888", linewidths=0.2, zorder=1)
        Yd, dcat = Y[is_doc], nodes.category.values[is_doc]
        for c in NONLEGAL:
            sel = dcat == c
            ax.scatter(Yd[sel, 0], Yd[sel, 1], s=9, marker="s", facecolors="none", edgecolors=color[c],
                       linewidths=0.7, zorder=2)
        for c in LEGAL:
            sel = dcat == c
            ax.scatter(Yd[sel, 0], Yd[sel, 1], s=9, marker="o", c=color[c], edgecolors="none", zorder=3)
        sc = scores.set_index("method").loc[m]
        ax.set_title(f"{m}   2D AUROC {sc.auroc_2d:.3f}   32-d AUROC {sc.auroc_hd:.3f}", fontsize=11)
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
    fig.suptitle("L19 doc–latent graph, full-graph fit, PaCMAP of 32-d embeddings", fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.9, top=0.9, bottom=0.17, wspace=0.04)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    a = parse_args()
    sub = ("smoke",) if a.smoke else ()
    out, fig_dir = results_dir("embed_bipartite", *sub), figures_dir("embed_bipartite", *sub)
    rng = np.random.default_rng(a.seed)

    docs, lat, B = build_graph(a)
    n_docs = len(docs)
    log(f"graph: {n_docs} docs + {len(lat)} latents = {n_docs + len(lat)} nodes, {B.nnz} edges")
    nodes = pd.concat([
        pd.DataFrame({"node_type": "doc", "id": docs.id.values, "doc_idx": docs.doc_idx.values,
                      "category": docs.category.values, "group": docs.group.values, "auroc": np.nan,
                      "degree": np.diff(B.indptr)}),
        pd.DataFrame({"node_type": "latent", "id": lat.latent.astype(str).values, "doc_idx": -1,
                      "category": lat.best_category.values, "group": "latent", "auroc": lat.auroc.values,
                      "degree": np.diff(B.tocsc().indptr)}),
    ], ignore_index=True)
    nodes.to_parquet(out / "nodes.parquet")

    B_train, pos, neg = split_edges(B, a.test_frac, rng)
    log(f"split: {B_train.nnz} train edges, {len(pos[0])} held-out edges, {len(neg[0])} negatives; "
        f"min train degree doc {np.diff(B_train.indptr).min()} latent {np.diff(B_train.tocsc().indptr).min()}")

    rows = []
    for m in a.methods:
        log(f"== {m}: train graph")
        try:
            X, Y, t_emb, t_all = fit(m, B_train, a.seed)
        except Exception as e:  # spec: report the error and score the others
            log(f"  {m} FAILED: {type(e).__name__}: {e}")
            rows.append(dict(method=m, auroc_2d=np.nan, auroc_hd=np.nan, n_train_edges=B_train.nnz,
                             n_test_edges=len(pos[0]), seconds=np.nan, error=f"{type(e).__name__}: {e}"))
            continue
        a2, ah = score(X, Y, n_docs, pos, neg)
        log(f"  {m}: auroc_2d {a2:.4f}  auroc_hd {ah:.4f}  ({t_emb:.0f}s embed, {t_all:.0f}s total)")
        rows.append(dict(method=m, auroc_2d=a2, auroc_hd=ah, n_train_edges=B_train.nnz,
                         n_test_edges=len(pos[0]), seconds=round(t_all, 1), seconds_embed=round(t_emb, 1),
                         error=""))
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    scores = pd.DataFrame(rows)
    scores["winner"] = scores.auroc_2d == scores.auroc_2d.max()
    scores.to_csv(out / "scores.csv", index=False)
    print(scores.to_string(index=False))

    coords = {}
    for m in a.methods:
        log(f"== {m}: full graph")
        try:
            X, Y, _, t_all = fit(m, B, a.seed)
        except Exception as e:
            log(f"  {m} FAILED on full graph: {type(e).__name__}: {e}")
            continue
        log(f"  {m}: full fit {t_all:.0f}s")
        np.save(out / f"emb_{m}.npy", X.astype(np.float32))
        c = pd.DataFrame({"node_type": nodes.node_type, "id": nodes.id, "x": Y[:, 0], "y": Y[:, 1]})
        c.to_parquet(out / f"coords_{m}.parquet")
        coords[m] = c
    plot(coords, nodes, scores, fig_dir / "small_multiples.png")
    log(f"figure: {fig_dir / 'small_multiples.png'}")


if __name__ == "__main__":
    main()
