"""Stream-sample legal (pile-of-law) and non-legal (pile-uncopyrighted) documents into data/raw/corpus.

Full shards are never written to disk: files are streamed over HfFileSystem and a reservoir sample of
N_CANDIDATES docs per category is kept from the first MAX_SCAN eligible docs (or the whole file if smaller).
Candidates > target (500) so the token-length filter in extract_sae_codes.py still leaves enough docs.
"""
import io
import json
import lzma
import random
import re
import sys
from datetime import date
from pathlib import Path

import zstandard
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import CORPUS

SEED = 0
N_CANDIDATES = 800
MIN_CHARS = 1200  # cheap prefilter (~256 Gemma tokens); the real filter is in tokens, downstream
MAX_SCAN = 20_000  # eligible docs scanned per pile-of-law category
PILE_MAX_SCAN = 400_000  # docs scanned from pile-uncopyrighted train/00 (all categories at once)

POL = "datasets/pile-of-law/pile-of-law/data"
LEGAL = {  # category -> pile-of-law file (train split)
    "us_caselaw": "train.courtlisteneropinions.0.jsonl.xz",
    "us_statutes": "train.uscode.jsonl.xz",
    "us_regulation": "train.cfr.jsonl.xz",
    "contracts": "train.atticus_contracts.0.jsonl.xz",
    "eu_law": "train.eurlex.jsonl.xz",
    "echr": "train.echr.jsonl.xz",
    "lay_legal": "train.r_legaldvice.jsonl.xz",
}
SECTIONED = {"us_statutes", "us_regulation"}  # records are whole titles -> split into § sections
SECTION_RE = re.compile(r"(?m)^(?=§\s*\d)")
MAX_PER_TITLE = 40
PILE = "datasets/monology/pile-uncopyrighted/train/00.jsonl.zst"
NONLEGAL = {  # category -> pile_set_name
    "web": "Pile-CC",
    "wikipedia": "Wikipedia (en)",
    "biomed": "PubMed Abstracts",
    "science": "ArXiv",
    "qa_forum": "StackExchange",
    "patents": "USPTO Backgrounds",
}


class Reservoir:
    def __init__(self, k, seed):
        self.k, self.rng, self.items, self.seen = k, random.Random(seed), [], 0

    def add(self, item):
        self.seen += 1
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.k:
                self.items[j] = item


def write(cat, group, source, res):
    out = CORPUS / f"{cat}.jsonl"
    with open(out, "w") as f:
        for i, (src_idx, text) in enumerate(sorted(res.items)):
            f.write(json.dumps({"id": f"{cat}-{src_idx}", "category": cat, "group": group,
                                "source": source, "text": text}) + "\n")
    print(f"{cat:14s} kept {len(res.items):4d} of {res.seen:6d} eligible scanned", flush=True)
    return {"category": cat, "group": group, "source": source, "n": len(res.items),
            "eligible_scanned": res.seen}


def fetch_sectioned(fs, cat, fname, seed):
    """uscode/cfr records are whole titles (~3 MB, starting with a TOC): split them into § sections,
    drop front matter and short sections, cap sections per title, then sample N_CANDIDATES overall."""
    rng = random.Random(seed)
    pool, n_titles, n_sections = [], 0, 0
    with fs.open(f"{POL}/{fname}", "rb", block_size=2**24) as raw, lzma.open(raw, "rt") as f:
        for t_idx, line in enumerate(f):
            text = "\n".join(l.strip() for l in json.loads(line)["text"].split("\n"))  # cfr is deeply indented
            secs = [s for s in SECTION_RE.split(text)[1:] if len(s) >= MIN_CHARS]  # [0] = front matter/TOC
            n_titles += 1
            n_sections += len(secs)
            picked = rng.sample(range(len(secs)), min(MAX_PER_TITLE, len(secs)))
            pool += [(f"{t_idx}.{s}", secs[s]) for s in sorted(picked)]
    keep = sorted(rng.sample(range(len(pool)), min(N_CANDIDATES, len(pool))))
    out = CORPUS / f"{cat}.jsonl"
    with open(out, "w") as fo:
        for j in keep:
            sid, text = pool[j]
            fo.write(json.dumps({"id": f"{cat}-{sid}", "category": cat, "group": "legal",
                                 "source": f"pile-of-law/{fname}", "text": text}) + "\n")
    print(f"{cat:14s} kept {len(keep):4d} sections from {n_titles} titles "
          f"({n_sections} eligible sections, cap {MAX_PER_TITLE}/title)", flush=True)
    return {"category": cat, "group": "legal", "source": f"pile-of-law/{fname}", "n": len(keep),
            "unit": "section", "titles": n_titles, "eligible_sections": n_sections,
            "max_per_title": MAX_PER_TITLE}


def main():
    CORPUS.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    manifest = {"date": str(date.today()), "seed": SEED, "n_candidates": N_CANDIDATES,
                "min_chars": MIN_CHARS, "max_scan": MAX_SCAN, "pile_max_scan": PILE_MAX_SCAN,
                "note": "reservoir over the first eligible docs of one shard, not the full dataset",
                "categories": []}

    for i, (cat, fname) in enumerate(LEGAL.items()):
        if (CORPUS / f"{cat}.jsonl").exists():
            print(f"{cat}: exists, skipping"); continue
        if cat in SECTIONED:
            manifest["categories"].append(fetch_sectioned(fs, cat, fname, SEED + i))
            continue
        res = Reservoir(N_CANDIDATES, SEED + i)
        with fs.open(f"{POL}/{fname}", "rb", block_size=2**24) as raw, lzma.open(raw, "rt") as f:
            for idx, line in enumerate(f):
                text = json.loads(line)["text"]
                if len(text) >= MIN_CHARS:
                    res.add((idx, text))
                if res.seen >= MAX_SCAN:
                    break
        manifest["categories"].append(write(cat, "legal", f"pile-of-law/{fname}", res))

    todo = {c: s for c, s in NONLEGAL.items() if not (CORPUS / f"{c}.jsonl").exists()}
    if todo:
        by_set = {s: (c, Reservoir(N_CANDIDATES, SEED + 100 + i)) for i, (c, s) in enumerate(todo.items())}
        with fs.open(PILE, "rb", block_size=2**24) as raw:
            f = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
            for idx, line in enumerate(f):
                if idx >= PILE_MAX_SCAN:
                    break
                d = json.loads(line)
                hit = by_set.get(d["meta"]["pile_set_name"])
                if hit and len(d["text"]) >= MIN_CHARS:
                    hit[1].add((idx, d["text"]))
        for s, (cat, res) in by_set.items():
            manifest["categories"].append(write(cat, "nonlegal", f"pile-uncopyrighted/train/00 [{s}]", res))

    mpath = CORPUS / "manifest.json"
    old = json.loads(mpath.read_text())["categories"] if mpath.exists() else []
    done = {c["category"] for c in manifest["categories"]}
    manifest["categories"] = [c for c in old if c["category"] not in done] + manifest["categories"]
    mpath.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
