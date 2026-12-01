"""Describe the T6 full-graph 2D maps with a few numbers (supports the one-line reading in the report).

Per method: 10-NN legal/non-legal agreement among docs, 10-NN category agreement among docs, the share of
docs among each latent's 10 nearest nodes (doc-latent mixing; in the full node set 30% are docs),
and, for latents with T2 AUROC > 0.9, the share of legal docs among their 10 nearest docs.
Output: results/embed_bipartite/map_stats.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import results_dir

K = 10


def main():
    out = results_dir("embed_bipartite")
    nodes = pd.read_parquet(out / "nodes.parquet")
    is_doc = (nodes.node_type == "doc").values
    legal = (nodes.group == "legal").values[is_doc]
    cat = nodes.category.to_numpy(dtype=object)[is_doc]
    auc = nodes.auroc.values[~is_doc]
    rows = []
    for m in ["ca", "node2vec", "prone"]:
        Y = pd.read_parquet(out / f"coords_{m}.parquet")[["x", "y"]].values
        Yd, Yl = Y[is_doc], Y[~is_doc]
        _, nn = NearestNeighbors(n_neighbors=K + 1).fit(Yd).kneighbors(Yd)
        nn = nn[:, 1:]
        _, nn_all = NearestNeighbors(n_neighbors=K + 1).fit(Y).kneighbors(Yl)
        _, nn_ld = NearestNeighbors(n_neighbors=K).fit(Yd).kneighbors(Yl[auc > 0.9])
        rows.append(dict(
            method=m,
            doc_knn_group_agree=(legal[nn] == legal[:, None]).mean(),
            doc_knn_category_agree=(cat[nn] == cat[:, None]).mean(),
            latent_knn_doc_share=is_doc[nn_all[:, 1:]].mean(),
            n_latents_auroc_gt_0_9=int((auc > 0.9).sum()),
            hi_auroc_latent_knn_legal_doc_share=legal[nn_ld].mean(),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(out / "map_stats.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(f"docs share of all nodes: {is_doc.mean():.3f}; legal share of docs: {legal.mean():.3f}")


if __name__ == "__main__":
    main()
