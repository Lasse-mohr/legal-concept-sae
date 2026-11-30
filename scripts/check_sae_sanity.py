"""Sanity check that the hook point and SAE weights match: mean L0 near the canonical value and low
reconstruction error (fraction of variance unexplained) on a few corpus docs."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_sae_codes import load_model, resid_post
from src.paths import CORPUS
from src.sae import CANONICAL, JumpReLUSAE

LAYERS = [6, 12, 19]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def main(n_docs=3):
    tok, model = load_model(DEVICE, max(LAYERS))
    saes = {L: JumpReLUSAE.load(L).to(DEVICE) for L in LAYERS}
    texts = [json.loads(l)["text"] for c in ("us_caselaw", "web") for l in open(CORPUS / f"{c}.jsonl")][:n_docs]
    texts += [json.loads(l)["text"] for l in open(CORPUS / "web.jsonl")][:n_docs]
    stats = {L: {"l0": [], "fvu": []} for L in LAYERS}
    for t in texts:
        ids = tok(t)["input_ids"][:1024]
        h = resid_post(model, ids, LAYERS, DEVICE)
        for L in LAYERS:
            x = h[L][8:]  # skip BOS/attention-sink positions
            z = saes[L].encode(x)
            xh = saes[L].decode(z)
            stats[L]["l0"].append((z > 0).float().sum(1).mean().item())
            stats[L]["fvu"].append(((x - xh) ** 2).sum().item() / ((x - x.mean(0)) ** 2).sum().item())
    ok = True
    for L in LAYERS:
        l0 = sum(stats[L]["l0"]) / len(texts)
        fvu = sum(stats[L]["fvu"]) / len(texts)
        canon = int(CANONICAL[L].split("_")[-1])
        good = 0.5 * canon < l0 < 2 * canon and fvu < 0.3
        ok &= good
        print(f"L{L}: mean L0 {l0:.1f} (canonical {canon}), FVU {fvu:.3f} -> {'OK' if good else 'FAIL'}")
    print("device:", DEVICE, "| overall:", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
