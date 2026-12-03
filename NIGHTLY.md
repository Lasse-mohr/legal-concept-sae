# Nightly queue

Agents take the first task that is `todo` or `running`, one attempt per session, top to bottom.
You (the human) write specs and reorder tasks; agents only change `status:` and append to `Attempts`.
After 3 failed attempts a task becomes `blocked`. Agents skip a blocked task only to reach a
task marked `independent: yes`.

Fields: `status: todo | running | done | blocked` · `independent: yes | no` (default no) ·
`max_runtime:` per computation, e.g. `30m`, `12h` (default 1h).

Project context: are any Gemma Scope SAE latents (gemma-2-2b, residual, 16k, canonical L0, layers 6/12/19)
specific to legal text, and are they concept-like or surface-like? See `.research-notes.md` (2026-11-30).
The environment is activated by `nightly/env.sh` (conda env `legal-sae`). All scripts take paths from `src/paths.py`.

## T0: Smoke test of the pipeline inside the nightly sandbox
status: done
independent: no
max_runtime: 30m

**Question:** Does the pipeline run inside the nightly sandbox (offline, MPS, writes only in the worktree)?
**Inputs:** `data/raw/models/` (gemma-2-2b, Gemma Scope L6/12/19), `data/raw/corpus/*.jsonl`, `data/raw/neuronpedia/`.
**Do:** run, in this order, from the worktree root:
1. `python scripts/check_sae_sanity.py`
2. `python scripts/extract_sae_codes.py --docs-per-cat 5 --tag smoke`
3. `python scripts/contrast.py --tag smoke`
Time each stage.
**Must not:** change any script, or any argument other than `--tag smoke` / `--docs-per-cat 5` as given. Must not
fall back to CPU without reporting it as a deviation. If something fails because of the sandbox (e.g. no MPS, a
write outside the worktree), report the exact error. Do not work around it by editing scripts.
**Done when:** step 1 prints `overall: OK` with `device: mps`; `results/extract_sae_codes/smoke/skipped.json` lists
all 13 categories with `kept: 5`; `results/contrast/smoke/summary.json` exists with all three layers.
**Report:** the device, the sanity table (L0 / FVU per layer), and wall time per stage.

### Attempts
- 2026-11-30 s1: failed — sandbox has no Metal GPU (`mps available: False`), so the scripts fell back to CPU; all 3 stages otherwise passed (39 s / 172 s / 38 s). Needs the human to enable GPU in the sandbox or accept CPU.
- 2026-11-30 s1 (rerun after requeue): done — ran through `gpu-run --detach` on MPS; sanity OK, 13×kept 5, summary with L6/12/19; wall 12 s / 61 s / 23 s; MPS contrast counts identical to the CPU run.

## T1: Full SAE-code extraction (500 docs × 13 categories)
status: done
independent: no
max_runtime: 6h

**Question:** Produce sparse SAE codes at sampled positions for 500 docs in each of the 13 categories.
**Inputs:** as T0.
**Do:** run `python scripts/extract_sae_codes.py --tag full` **detached** (expected ~2.5 h on MPS), with the defaults:
500 docs/category, window 2048, min-len 256, skip-first 8, K=128, layers 6 12 19, seed 0. The script is resumable
per category: if it was killed, rerunning the same command continues where it stopped.
**Must not:** change any of those arguments, the corpus, or the category list. Do not lower the number of docs to finish faster.
**Done when:** `results/extract_sae_codes/full/codes/L{6,12,19}_{category}.npz` exist for all 13 categories (39 files)
and `results/extract_sae_codes/full/skipped.json` covers all 13 categories.
**Report:** a table per category with kept / scanned / too_short (from `skipped.json`), plus mean L0 per layer
(from the log). Flag any category with fewer than 500 kept docs.

### Attempts
- 2026-12-01 s1: running — launched `extract_sae_codes.py --tag full` detached via `gpu-run --detach` (PID 96247, device=mps, default args); see `nightly/running.json`.
- 2026-12-01 s2: done — job finished cleanly (~65 min on MPS); 39 npz present and verified, all 13 categories kept 500; mean L0 70.6/86.3/77.5 (L6/12/19).

## T2: Document-level contrast (legal vs non-legal)
status: done
independent: no
max_runtime: 1h

**Question:** Which latents fire specifically on legal documents, and in which legal subcategories?
**Inputs:** `results/extract_sae_codes/full/` (from T1).
**Do:** run `python scripts/contrast.py --tag full`.
**Must not:** change the metric (category-balanced AUROC of per-doc firing fraction), the weighting, the 1% legal-doc
filter, or the top-50 setting.
**Done when:** `results/contrast/full/{latents_L*.parquet, catmeans_L*.parquet, top50_L*.md, summary.json}` and
`figures/contrast/full/heatmap_top50_L*.png` exist for all three layers.
**Report:**
- A table per layer: number of scored latents, AUROC > 0.9, AUROC > 0.8, permutation null max / 99.9th percentile.
- Number of top-50 latents per layer whose AUROC on positions < 256 (`auroc_early`) is more than 0.1 lower than `auroc`.
- Path to the L19 heatmap.
- The top 10 L19 latents with AUROC, best category and Neuronpedia label.

### Attempts
- 2026-12-01 s3: done — ran `contrast.py --tag full` unchanged (CPU, 5.5 min); all outputs for L6/12/19; AUROC>0.9: 15/6/19, null max ≈0.52; early-pos drop confounded by fewer positions (median 35/128).

## T3: Exploratory read of the top legal-specific latents
status: done
independent: no
max_runtime: 1h

**Question:** What kinds of latents are the most legal-specific ones? This is exploratory: describe what is there,
with no hypothesis to confirm.
**Inputs:** `results/contrast/full/` (T2) and `results/extract_sae_codes/full/` (T1); corpus texts in `data/raw/corpus/`.
**Do:**
1. Write `scripts/explore_top_latents.py`. For each of the top 50 latents at L12 and the top 50 at L19 (by AUROC), it
   prints up to 20 contexts (±12 tokens, the firing token marked) drawn from the stored codes and spread across
   categories (high-activation examples first, at most one per doc).
2. Read them and label each latent with exactly one of: `surface/format` · `legal vocabulary` · `legal concept` ·
   `procedure/structure` · `other`. Add a one-line justification based on **our** contexts. The Neuronpedia label is
   a second opinion only; note when you disagree with it.
3. Without any prior hypothesis, list up to 10 latents or patterns that surprised you (for example latents shared by
   lay_legal and caselaw but not contracts, patents behaving like legal text, latents specific to one jurisdiction).
Save `results/explore_top_latents/labels.csv` (layer, latent, auroc, label, justification, neuronpedia, agrees_with_neuronpedia).
**Must not:** use a different set of latents or a different label set. Do not drop latents that are hard to label (use `other`).
**Done when:** `labels.csv` has 100 rows, all labelled.
**Report:** label × layer count table, plus the ~10 most interesting latents (layer/latent, label, 1 line each).

### Attempts
- 2026-12-01 s4: done — wrote explore_top_latents.py (20 contexts/latent, round-robin over categories), hand-labelled all 100; concept 38 / procedure 19 / surface 24 / vocabulary 12 / other 7; labels.csv has 100 rows.

## T4: Depth test: is an L19 legal latent already legal-specific at L6?
status: done
independent: no
max_runtime: 1h

**Question:** Which top L19 legal latents have no legal-specific lexical counterpart at L6 (concept candidates)?
**Inputs:** `results/extract_sae_codes/full/codes/` (T1), `results/contrast/full/latents_L{6,19}.parquet` (T2),
`results/explore_top_latents/labels.csv` (T3).
**Do:** write `scripts/depth_test.py`. Positions are sampled once per doc and shared across layers, so codes at
L6 and L19 align on (doc_idx, pos). For each of the top 50 L19 latents (by AUROC):
1. Find its best L6 partner: the L6 latent with the highest Jaccard index of firing over all sampled (doc, pos)
   positions (|both fire| / |either fires|).
2. Look up the partner's AUROC in `latents_L6.parquet` (unscored partners count as AUROC 0.5).
3. Call the L19 latent a **concept candidate** if its partner's AUROC < 0.7.
Save `results/depth_test/partners.csv` (l19_latent, l19_auroc, l6_partner, jaccard, l6_auroc, concept_candidate, t3_label)
and a scatter `figures/depth_test/l19_vs_l6_partner_auroc.png` (x = L19 AUROC, y = partner L6 AUROC, line at y = 0.7).
**Must not:** change the similarity measure (Jaccard, top-1 partner), the 0.7 cutoff, or the set of latents.
**Done when:** `partners.csv` has 50 rows and the figure exists.
**Report:** number of concept candidates; the scatter path; a list of the candidates with their T3 label and Neuronpedia label.

### Attempts
- 2026-12-01 s5: done — wrote depth_test.py (Jaccard top-1 L6 partner over 832k aligned positions, CPU 23 s); 2/50 concept candidates (L19/7936, 1985, both T3 surface/format); weak overlaps (median Jaccard 0.19) suggest partners are shared legal register, not lexical twins.

## T5: Token baseline: how much of a legal latent's firing do the local tokens explain?
status: done
independent: no
max_runtime: 1h

**Question:** Is a legal latent just a word detector, or does it respond to something that the words alone don't
give away?

**Idea:** If a latent were a pure word detector, we could predict where it fires from a lookup table alone: "at the
token *notice*, it fired 90% of the time". We build that table from half of the legal docs and use it to predict
firing in the other half. If the table predicts well, the latent is (close to) lexical. If it predicts poorly, the
latent depends on more than the last few tokens: a concept candidate, or a genre/register latent (the density filter
in step 6 separates the two).

**Worked example**, at the position t of the token *notice* in "… by giving thirty days written notice …":
- n = 1, the context is ("notice")
- n = 2, the context is ("written", "notice")
- n = 3, the context is ("days", "written", "notice")
The window always ends at the current token t and slides along with it. n only sets how far back it reaches. We
never look at tokens after t: the model can't see them either.

**How the table works (n = 3 as an example):** go through every sampled position in the train docs. For each
context (e.g. "days written notice"), count how many times it occurs (N) and how many times the latent fired there
(k). Its predicted firing probability is k / N, a plain empirical frequency. To predict a test position, look up
its context in that table.

**Backoff:** most 3-token contexts are rare, so many test positions have a context that was seen 0–2 times in train,
and k / N is then meaningless. In that case drop the earliest token and use the 2-token context ("written notice"),
then the single token ("notice"). If even the single token has been seen fewer than 3 times, use the latent's overall
firing rate.

**Score:** for each latent, the AUROC of these predictions against whether it actually fired at the test positions.
1.0 means the local tokens fully determine where it fires. 0.5 means they say nothing.

**Inputs:** T1 codes + `docs.parquet`; T2 `latents_L{6,12,19}.parquet`; T3 `labels.csv`; corpus texts in `data/raw/corpus/`;
the gemma-2-2b tokenizer (offline).
**Do:** write `scripts/token_baseline.py`.
1. Latents: the top 50 at L12 and at L19 (the T3 sets), plus the top 50 at L6 as a reference for what "lexical"
   looks like.
2. Re-tokenise the docs as `explore_top_latents.py` does. Assert that the stored `token_id` matches at every sampled
   position.
3. Use legal docs only. Split the docs 50/50 into train and test (seed 0, stratified by category). Never split by
   position, or the same doc's phrasing would leak into the test half.
4. For n = 1, 2, 3, build the table on train as above (backoff at < 3 occurrences) and score the test positions, giving
   `auroc_n1/n2/n3`. Set NaN if the latent fires fewer than 50 times in the test half.
5. Secondary: `auroc_n3_all`, the same procedure over all docs (legal and non-legal).
6. `legal_density` = the share of legal positions where the latent fires.
   `concept_candidate` = `auroc_n3 < 0.80` and `legal_density < 0.20` (the tokens also predict dense register
   latents poorly).
Save `results/token_baseline/scores.csv` (layer, latent, legal_auroc, t3_label, legal_density, n_pos_test,
auroc_n1, auroc_n2, auroc_n3, auroc_n3_all, concept_candidate) and `figures/token_baseline/auroc_n3_by_label.png`
(`auroc_n3` by T3 label, panels for L12/L19, with the L6 median and 10–90% drawn as a band).
**Must not:** use tokens after t; split by position; change n, the backoff count of 3, the 0.80 / 0.20 cutoffs or the
latent sets; drop latents (use NaN with the reason).
**Done when:** `scores.csv` has 150 rows, the token check passed, and the figure exists.
**Report:** the mean `auroc_n1/n2/n3` per layer and per T3 label; the concept candidates with their T3 and
Neuronpedia labels; the 5 most lexical L19 latents; one line on whether the T3 "concept" latents score lower than
the "vocabulary" ones.

### Attempts
- 2026-12-02 s1: done — wrote token_baseline.py (CPU, 159 s; token check 0 mismatches, 150 rows, 0 NaN); mean auroc_n3 L6/12/19 = 0.88/0.81/0.82; candidates 3/23/22; T3 concepts 0.78 vs vocabulary 0.84 at both L12 and L19.

## T6: Co-embed the L19 concept–document graph: CA vs node2vec vs ProNE
status: done
independent: yes
max_runtime: 2h

**Question:** Which network-embedding method best preserves the doc–latent bipartite structure once it is
reduced to a 2D PaCMAP map?
**Inputs:** T1 codes `results/extract_sae_codes/full/codes/L19_*.npz` + `docs.parquet`; T2 `results/contrast/full/latents_L19.parquet`.
**Do:** write `scripts/embed_bipartite.py`.
1. Graph: nodes = all 6,500 docs + every L19 latent that T2 scored (non-NaN `auroc`). Edge (d, j) with weight
   f[d, j] (per-doc firing fraction, built as in `contrast.freq_matrix`) wherever f > 0.
2. Held-out split (seed 0): remove 10% of edges at random, but never a node's last edge. Negatives: the same
   number of random (doc, latent) pairs with f = 0. All embeddings below are fitted on the train graph only.
3. Three methods, each giving 32-d vectors for docs and latents in one shared space:
   - **CA**: correspondence analysis. Truncated SVD (randomized, seed 0) of D_r^-½ A D_c^-½. Drop the trivial
     first component and use row/column principal coordinates.
   - **node2vec**: write it in torch and run it through gpu-run. Walks weighted by f, p = 1, q = 0.5, 10 walks per
     node, length 40, window 5, 5 negatives, 1 epoch, seed 0.
   - **ProNE** (Zhang et al. 2019): sparse-matrix-factorisation step (tSVD of the log-transformed proximity matrix)
     followed by spectral propagation (Chebyshev order 10, μ = 0.2, θ = 0.5), on the symmetric bipartite adjacency.
4. For each method: L2-normalise the rows, then run one PaCMAP (`pacmap` 0.9.1, installed) on docs and latents
   together (n_neighbors = 10, seed 0) → 2D.
5. Score: AUROC of negative Euclidean distance for held-out edges vs negatives, **in 2D** (primary) and in
   32-d (cosine, secondary). The winner is the method with the highest 2D AUROC.
6. Refit every method on the **full** graph (same settings) and save the 2D coordinates for T7.
Save `results/embed_bipartite/{scores.csv, coords_<method>.parquet (node_type, id, x, y), nodes.parquet}`
and `figures/embed_bipartite/small_multiples.png`, which has one panel per method (full graph), drawn as follows:
   - Docs use Okabe-Ito colours: the 7 legal sources are filled circles in orange, sky blue, bluish green,
     yellow, blue, vermillion and reddish purple. The 6 non-legal sources are hollow squares that reuse the
     first 6 of those colours.
   - Latents are small grey-edged diamonds coloured by T2 AUROC on a diverging scale centred on 0.5.
**Must not:** tune any hyperparameter (dims, p/q, walk settings, ProNE μ/θ/order, PaCMAP settings) or use the
held-out edges for anything except scoring. Must not change the node set or the edge definition. If a method
fails, report the error and score the others. Do not swap in a different method.
**Done when:** `scores.csv` has 3 rows (method, auroc_2d, auroc_hd, n_train_edges, n_test_edges, seconds),
3 full-graph coordinate files exist, and the figure exists.
**Report:** the scores table with the winner marked; the figure path; node and edge counts; one line on what the
winner's map shows (legal vs non-legal separation, subcategory islands, where high-AUROC latents sit).

### Attempts
- 2026-12-02 s2: done — wrote embed_bipartite.py (21,895 nodes, 20.4M edges, 2.04M held out; MPS, 4.7 min); 2D AUROC CA 0.631 (winner) / ProNE 0.608 / node2vec 0.543; 32-d ProNE best (0.819); PaCMAP separates docs from latents for node2vec/ProNE.

## T7: Interactive d3 viewer of the concept–document map
status: done
independent: no
max_runtime: 1h

**Question:** Build a zoomable map of T6's winning layout that you can explore: what is each node, and what is
it connected to?
**Inputs:** T6 `coords_<winner>.parquet`, `nodes.parquet`, `scores.csv`; T2 `latents_L19.parquet`; Neuronpedia
`data/raw/neuronpedia/19-gemmascope-res-16k.parquet` (`description`); corpus texts (load as
`explore_top_latents.py` does); `data/raw/vendor/d3.v7.min.js` (d3 v7.9.0).
**Do:** write `scripts/build_network_viewer.py`, which writes one self-contained `figures/build_network_viewer/index.html`:
- d3 inlined from the vendored file, and data inlined as JSON. No external URLs.
- Canvas rendering with d3-zoom (pan and zoom; point size fixed in screen pixels). Same colour and shape scheme
  as T6, with a legend and an AUROC colour bar.
- Click a doc → side panel with id, source, the first 600 characters of text, and its top 10 latents by f
  (with Neuronpedia labels). Click a latent → id, Neuronpedia label, AUROC, best category, and its top 10 docs.
  Either way, draw lines to the node's top 20 neighbours by f and dim everything else. Click empty space to reset.
- Search box: matches latent id or Neuronpedia text, and centres and zooms on the hits.
- Clicking a legend entry hides or shows that source (and all latents, via a "latents" entry).
**Must not:** use a layout other than T6's winner, or load anything from the network. Must not drop nodes to
make the file smaller. If it is over 50 MB, shorten the text excerpts and report it.
**Done when:** `index.html` exists; it contains no `src=`/`href=` pointing to an http(s) URL; the embedded JSON
parses and has the same node count as `nodes.parquet`; and the inline script passes `node --check` (skip this
check if node isn't installed, and say so).
**Report:** the path, the file size, node and edge counts, and anything that was cut or simplified.

### Attempts
- 2026-12-02 s3: done — wrote build_network_viewer.py → figures/build_network_viewer/index.html (11.4 MB, CA layout, 21,895 nodes, top-20 neighbours each); all done-when checks pass (node v26.7.0); driven in a node DOM-stub smoke test (headless Chromium is blocked by the sandbox), so it has not been looked at in a real browser.

## T8: LDM for the doc–latent graph: package, exact reference fit, random-node-sampling baseline
status: done
independent: yes
max_runtime: 4h

**Question:** Can a 2D latent distance model (LDM) be fitted directly to the L19 doc–latent count graph? What are
the exact-likelihood reference score and the cost of reaching it, and how does plain random-node sampling compare?
**Inputs:** T1 codes `results/extract_sae_codes/full/codes/L19_*.npz` + `docs.parquet`; T2 `results/contrast/full/latents_L19.parquet`.
Node set exactly as in T6: 6,500 docs × 15,395 scored latents (build it as `embed_bipartite.build_graph` does).
**Do:**
1. **Package** `src/ldm/` (`model.py`, `data.py`, `split.py`, `samplers.py`, `train.py`) + CLI `scripts/fit_ldm.py`.
   - Model: Poisson on counts, k_ij ~ Poisson(λ_ij), log λ_ij = γ_i + δ_j − ‖z_i − w_j‖₂ (Euclidean, not squared), dim = 2.
   - `bipartite=True` (default): rows and columns have separate embeddings and effects. `bipartite=False`: one
     node set, λ_ij = exp(γ_i + γ_j − ‖z_i − z_j‖) over i < j, no self-loops.
   - `node_effects=True` (default): per-node γ (and δ). With `False`: a single global bias β.
   - Exact log-likelihood Σ [k log λ − λ − log k!] over all unmasked dyads, chunked on MPS.
2. **Data:** counts k = f · n_pos from `contrast.freq_matrix` (assert integer). Assert n_pos == 128 for every doc;
   if it isn't, stop and report the distribution.
3. **Split (fixed for T8 and T9):** all 100,067,500 dyads, both links and non-links, are split 80/10/10 into
   train/val/test, seed 0. Val and test dyads are **masked out** of every training objective, never counted as zeros.
   Make the split reproducible and cheap to apply on GPU (e.g. a seeded hash of the dyad index) and save its
   definition in `results/fit_ldm/split.json`. Assert that every node keeps ≥ 1 train link.
4. **Evaluation (fixed for T8 and T9), in `src/ldm/eval.py`:** mean Poisson log-lik per val dyad (primary) and AUROC
   of λ for k > 0 vs k = 0 on val (secondary). **Test** uses the same code, but is scored only for the final reference
   and (in T9) the final winner.
5. **Synthetic check** `scripts/test_ldm_synthetic.py`. For each of the 4 combinations {bipartite, unipartite} ×
   {node_effects on, off}, simulate from the model (600×900 bipartite, 1,000 unipartite), fit, and assert:
   Procrustes-aligned pairwise-distance Pearson ≥ 0.95 with the true positions, and held-out LL within 1% of the LL
   under the true parameters.
6. **Exact reference:** full-batch (all train dyads per step, chunked), Adam, init N(0, 1) scaled.
   Pick lr from {0.01, 0.03, 0.1} by val LL on seed 0, then run 3 seeds. Convergence: relative change in
   train LL < 1e-6 over 100 consecutive steps. Log (train-time, val LL, val AUROC) every ~10 s of training time.
   Training time is wall clock with `torch.mps.synchronize()` and **excludes** evaluation.
   Reference target = the mean final val LL over 3 seeds (and the same for AUROC). Band = within 0.5% of the target
   LL **and** AUROC ≥ target − 0.002. Time-to-band = the first logged time at which the mean-over-seeds curve enters
   the band and stays in it.
7. **Random-node-sampling baseline:** at each step, sample a uniform random subset of docs and latents and compute
   the likelihood on the induced block (all unmasked dyads in it), rescaled to be unbiased for the full train LL.
   Choose the block size from peak `torch.mps.driver_allocated_memory()` at a cap of 48 GB. Report the
   chosen size. Fit 3 seeds and report time-to-band (or "never" if it doesn't reach the band within 3× the
   reference's time).
8. **Scaling:** on doc subsamples stratified by category (10/25/50/100%, seed 0, latents with ≥ 1 link kept),
   measure the throughput (train dyads/s) and the seconds per epoch-equivalent for exact vs random-node sampling.
Run all GPU work through `gpu-run`. Outputs: `results/fit_ldm/{split.json, reference.csv, curves/*.parquet,
baseline.csv, scaling.csv, coords_reference.parquet (node_type, id, x, y)}`, `figures/fit_ldm/{curves.png, scaling.png}`.
**Must not:** change the likelihood, dim = 2, the distance form, the defaults (bipartite, node_effects on), the node
set or the split. Must not count val/test dyads as zeros, select anything on test, or use T6's coordinates or
embeddings. Must not drop nodes.
**Done when:** the synthetic check passes for all 4 combinations; `reference.csv` has 3 seeds with converged = True
and val + test LL/AUROC; `baseline.csv` has 3 seeds with time-to-band; `scaling.csv` has 4 sizes × 2 methods; both
figures exist.
**Report:** synthetic check results (4 rows); the reference target (val LL, AUROC, seed spread), its time-to-band,
and its test scores; baseline time-to-band and speedup ×; the scaling figure path; the chosen block size and
peak memory.

### Attempts
- 2026-12-03 s1: running — built `src/ldm/` + `scripts/fit_ldm.py`. Synthetic check passed for all 4 variants. Split done; memprobe shows the full graph fits (≈5 GB), so the 48 GB rule gives block = whole graph. The exact reference stage (lr sweep + 3 seeds, 2,100 s cap per run) was launched detached as PID 57653. Baseline, scaling and figures are still to do.
- 2026-12-03 s2: running — collected the reference: all 3 seeds converged at lr 0.01; target val LL −0.9052, AUROC 0.8316; mean-curve time-to-band 271 s; test −0.9057 / 0.8314. The seed spread (0.87 %) is wider than the 0.5 % band. Scaling is done. Baseline (block frac 1.0 = exact unchunked, budget 814 s × 3 seeds) and figures are running detached as PID 63112.
- 2026-12-03 s3: done — collected the baseline (block frac 1.0 = exact unchunked, 5.0 GB peak): time-to-band 241 s on the mean curve against 271 s for the reference, 1.12× (from skipping chunking only). All Done-when checks pass. New: the reference stopped on plateaus; the baseline matches it step for step and then gains another 0.0013–0.0029 val LL by 814 s.

## T9: Fast LDM fitting: best held-out score in the least training time
status: done
independent: no
max_runtime: 2h

**Question:** Which fitting procedure reaches T8's reference band fastest, and does any procedure find a better
2D optimum than the reference?
**Inputs:** everything in `results/fit_ldm/` and `src/ldm/` from T8.
**Do:**
1. Search over fitting procedures. Each run is one config × seed. Free to change: node and subgraph samplers (e.g.
   degree- or stratified sampling, edge-centred blocks, case-control sampling of zero dyads with reweighting),
   block sizes, coarse-to-fine or multiscale fits, block or hierarchical approximations of the zero-dyad term, the
   optimiser and lr schedule, float precision, and the **initial layout** (random, CA/spectral, ProNE+PCA, a fit on a
   coarsened graph, …). Every init is computed **from train dyads only**, and its compute time **counts** toward
   time-to-band.
2. Every run is scored with T8's exact `eval.py` on val, logged at the same cadence, with eval time excluded. You
   may screen with 1 seed. **Acceptance needs 3 seeds**: mean final val LL within 0.5% of the target and mean val
   AUROC ≥ target − 0.002. Speedup = T8 reference time-to-band / variant time-to-band.
3. Rising bar: if an accepted variant beats the target val LL by > 0.5% (mean over 3 seeds), it becomes
   the new target for every later comparison. Earlier speedups are re-stated against it.
4. Keep the code clean: new samplers and procedures go into `src/ldm/` as options, not one-off scripts. Log every
   run to `results/ldm_speed/runs.csv` (run_id, config json, seed, time_to_band, final val LL, AUROC, accepted,
   notes), with curves in `results/ldm_speed/curves/`.
5. This task spans up to 3 sessions. Each session appends one Attempt line, and status stays `running` between
   sessions. Stop early if the last 8 configs tried did not improve the best accepted speedup by ≥ 10%.
6. **Finalise** (last session): make the winner the default of `fit_ldm.py`. Score it once on **test** (3 seeds).
   Then refit it on all dyads (train + val + test, seed 0) and save `results/ldm_speed/coords_ldm.parquet`
   (node_type, id, x, y).
Figures: `figures/ldm_speed/pareto.png` (val LL vs training time, one curve per variant (mean of seeds), with
the band shaded) and `figures/ldm_speed/map_ldm_vs_ca.png` (2 panels: final LDM map vs T6 CA map, with T6's
colour/shape scheme).
**Must not:** change the model (Poisson, 2D, Euclidean, γ/δ on), the data, the split, the eval code, or the
tolerance. Must not count val/test dyads as zeros during training, look at test before finalisation, or use T6's
coordinates/embeddings as an init. Must not exclude init time or count eval time. Must not drop nodes. Must not
call a variant faster from 1 seed.
**Done when:** `runs.csv` has every run; at least one variant has been evaluated on 3 seeds against the band
(accepted or not); the winner is scored on test; `coords_ldm.parquet` covers all 21,895 nodes; both figures exist.
**Report:** the Pareto figure path. A table of the reference, the random-node baseline and the top 5 accepted
variants: time-to-band, speedup ×, val LL, val AUROC, and test LL/AUROC for the winner. One line per idea that
**failed** and why. Whether the bar rose. Then the map figure path, with one line on how the LDM map differs from CA.

### Attempts
- 2026-12-03 s4: running — added spectral/effects init, analytic gradient (1.42× per step, same gradient), lr decay and `scripts/ldm_speed.py`. Smoke: spectral init reaches the LL band in ≈ 20 s (1 seed). Screen of 8 configs (seed 0, 400 s each) + top-2 on seeds 1–2 launched detached as PID 67635.
- 2026-12-03 s5: running — collected the screen (12 runs, job exited normally). Accepted: spectral_lr.1decay at 11.3 s (23.9×) and spectral_lr.03decay at 11.5 s (23.5×). The bar did not rise. Spectral/effects inits plateau at a worse optimum (AUROC ≈ 0.830), while random init (1 seed) is still rising at 400 s (−0.9011 / 0.8341). Next session is the last: confirm full_analytic on seeds 1–2, then finalise.
- 2026-12-03 s6: done — full_analytic on seeds 1–2: mean −0.9049 (+0.03 %), accepted at 1.42×, bar did not rise. Winner spectral_lr.1decay (23.9×, 11.3 s) is now `fit_ldm.py`'s default. Test −0.9071 / 0.8299. All-dyad refit → `coords_ldm.parquet`. Both figures made.
