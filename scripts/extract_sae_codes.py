"""Run gemma-2-2b over the corpus and store sparse Gemma Scope SAE codes at sampled token positions.

Per document: tokenize (with BOS), truncate to --window tokens, drop if shorter than --min-len, skip the
first --skip-first positions, sample K = min(--k, available) positions uniformly without replacement.
The first --docs-per-cat eligible docs (corpus file order) per category are used.

Output (results/extract_sae_codes/<tag>/):
  docs.parquet                     one row per kept doc: doc_idx, id, category, group, n_tokens, n_positions
  codes/L{layer}_{category}.npz    sparse codes: doc_idx, pos, token_id, latent (uint16), value (fp16)
                                   + per-position arrays row_doc_idx, row_pos, row_token_id, row_l0
  skipped.json                     per category: docs scanned / too short
Resumable: categories whose codes already exist for all layers are skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import CORPUS, GEMMA_DIR, results_dir
from src.sae import JumpReLUSAE

CATEGORIES = ["us_caselaw", "us_statutes", "us_regulation", "contracts", "eu_law", "echr", "lay_legal",
              "web", "wikipedia", "biomed", "science", "qa_forum", "patents"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--docs-per-cat", type=int, default=500)
    p.add_argument("--window", type=int, default=2048)
    p.add_argument("--min-len", type=int, default=256)
    p.add_argument("--skip-first", type=int, default=8)
    p.add_argument("--k", type=int, default=128)
    p.add_argument("--layers", type=int, nargs="+", default=[6, 12, 19])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="full")
    p.add_argument("--categories", nargs="+", default=CATEGORIES)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    return p.parse_args()


def load_model(device, max_layer):
    tok = AutoTokenizer.from_pretrained(GEMMA_DIR)
    model = AutoModelForCausalLM.from_pretrained(GEMMA_DIR, dtype=torch.float32,
                                                 attn_implementation="eager").to(device).eval()
    model.model.layers = model.model.layers[: max_layer + 1]  # nothing after the last SAE layer is needed
    return tok, model


@torch.no_grad()
def resid_post(model, ids, layers, device):
    """Residual stream after each requested block, via forward hooks. (Not hidden_states: with the
    truncated stack, the last entry of hidden_states has the final RMSNorm applied.)"""
    acts, hooks = {}, []
    for L in layers:
        def hook(_m, _inp, out, L=L):
            acts[L] = (out[0] if isinstance(out, tuple) else out)[0]
        hooks.append(model.model.layers[L].register_forward_hook(hook))
    try:
        model.model(input_ids=torch.tensor([ids], device=device))
    finally:
        for h in hooks:
            h.remove()
    return acts


def main():
    a = parse_args()
    out_dir = results_dir("extract_sae_codes", a.tag)
    (out_dir / "codes").mkdir(exist_ok=True)
    print(f"device={a.device} args={vars(a)}", flush=True)

    tok, model = load_model(a.device, max(a.layers))
    saes = {L: JumpReLUSAE.load(L).to(a.device) for L in a.layers}

    docs_path, skipped_path = out_dir / "docs.parquet", out_dir / "skipped.json"
    docs = pd.read_parquet(docs_path) if docs_path.exists() else pd.DataFrame()
    skipped = json.loads(skipped_path.read_text()) if skipped_path.exists() else {}

    for cat in a.categories:
        if all((out_dir / "codes" / f"L{L}_{cat}.npz").exists() for L in a.layers):
            print(f"{cat}: done, skipping", flush=True)
            continue
        # per-category RNG so a resumed run samples the same positions as an uninterrupted one
        rng = np.random.default_rng([a.seed, CATEGORIES.index(cat)])
        docs = docs[docs.category != cat] if len(docs) else docs
        start_idx = int(docs.doc_idx.max()) + 1 if len(docs) else 0
        acc = {L: {k: [] for k in ("doc_idx", "pos", "token_id", "latent", "value")} for L in a.layers}
        rows_meta = {L: {k: [] for k in ("row_doc_idx", "row_pos", "row_token_id", "row_l0")} for L in a.layers}
        rows, n_scanned, n_short, t0 = [], 0, 0, time.time()

        with open(CORPUS / f"{cat}.jsonl") as f:
            for line in f:
                if len(rows) >= a.docs_per_cat:
                    break
                d = json.loads(line)
                n_scanned += 1
                ids = tok(d["text"], add_special_tokens=True)["input_ids"][: a.window]
                if len(ids) < a.min_len:
                    n_short += 1
                    continue
                avail = np.arange(a.skip_first, len(ids))
                pos = np.sort(rng.choice(avail, size=min(a.k, len(avail)), replace=False))
                doc_idx = start_idx + len(rows)
                h = resid_post(model, ids, a.layers, a.device)
                tid = np.asarray(ids)[pos]
                for L in a.layers:
                    z = saes[L].encode(h[L][torch.from_numpy(pos).to(a.device)]).cpu()
                    r, c = z.nonzero(as_tuple=True)
                    acc[L]["doc_idx"].append(np.full(len(r), doc_idx, np.int32))
                    acc[L]["pos"].append(pos[r.numpy()].astype(np.int16))
                    acc[L]["token_id"].append(tid[r.numpy()].astype(np.int32))
                    acc[L]["latent"].append(c.numpy().astype(np.uint16))
                    acc[L]["value"].append(z[r, c].numpy().astype(np.float16))
                    rows_meta[L]["row_doc_idx"].append(np.full(len(pos), doc_idx, np.int32))
                    rows_meta[L]["row_pos"].append(pos.astype(np.int16))
                    rows_meta[L]["row_token_id"].append(tid.astype(np.int32))
                    rows_meta[L]["row_l0"].append((z > 0).sum(1).numpy().astype(np.int16))
                rows.append({"doc_idx": doc_idx, "id": d["id"], "category": cat, "group": d["group"],
                             "n_tokens": len(ids), "n_positions": len(pos)})
                if len(rows) % 50 == 0:
                    print(f"{cat}: {len(rows)} docs, {time.time() - t0:.0f}s", flush=True)

        for L in a.layers:
            np.savez(out_dir / "codes" / f"L{L}_{cat}.npz",
                     **{k: np.concatenate(v) for k, v in acc[L].items()},
                     **{k: np.concatenate(v) for k, v in rows_meta[L].items()})
        docs = pd.concat([docs, pd.DataFrame(rows)], ignore_index=True)
        docs.to_parquet(docs_path, index=False)
        skipped[cat] = {"scanned": n_scanned, "too_short": n_short, "kept": len(rows)}
        skipped_path.write_text(json.dumps(skipped, indent=2))
        l0 = {L: float(np.concatenate(rows_meta[L]["row_l0"]).mean()) for L in a.layers}
        print(f"{cat}: kept {len(rows)}/{n_scanned} (short {n_short}) in {time.time() - t0:.0f}s, "
              f"mean L0 {l0}", flush=True)
        if len(rows) < a.docs_per_cat:
            print(f"WARNING {cat}: only {len(rows)} eligible docs (< {a.docs_per_cat})", flush=True)


if __name__ == "__main__":
    main()
