"""Fixed 80/10/10 dyad split by a seeded hash of the dyad index (row * n_cols + col).

label = splitmix64(index + seed * GOLDEN) mod 10: 0–7 train (0), 8 val (1), 9 test (2).
The same definition can be evaluated on any subset of dyads (e.g. a doc subsample) from global indices.
"""
import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
TRAIN, VAL, TEST, NONE = 0, 1, 2, 255


def splitmix64(x):
    x = x.astype(np.uint64, copy=True)
    with np.errstate(over="ignore"):
        x += GOLDEN
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return x


def labels_from_index(idx, seed=0):
    with np.errstate(over="ignore"):
        h = splitmix64(np.asarray(idx, np.uint64) + np.uint64(seed) * GOLDEN)
    b = (h % np.uint64(10)).astype(np.uint8)
    out = np.full(b.shape, TRAIN, np.uint8)
    out[b == 8] = VAL
    out[b == 9] = TEST
    return out


def split_labels(n_rows, n_cols, seed=0, rows=None, cols=None, unipartite=False):
    """Split label matrix for the (rows × cols) block of a n_rows × n_cols graph (global indices).

    unipartite: only i < j are dyads; the rest is labelled NONE.
    """
    rows = np.arange(n_rows) if rows is None else np.asarray(rows)
    cols = np.arange(n_cols) if cols is None else np.asarray(cols)
    idx = rows.astype(np.uint64)[:, None] * np.uint64(n_cols) + cols.astype(np.uint64)[None, :]
    S = labels_from_index(idx, seed)
    if unipartite:
        S[rows[:, None] >= cols[None, :]] = NONE
    return S


def definition(seed=0):
    return {"index": "row * n_cols + col (rows = docs, cols = scored latents, sorted by latent id)",
            "hash": "splitmix64(index + seed * 0x9E3779B97F4A7C15), uint64 arithmetic",
            "label": "hash mod 10: 0-7 train, 8 val, 9 test", "seed": seed,
            "code": "src/ldm/split.py"}
