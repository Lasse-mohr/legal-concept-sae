"""Self-contained interactive d3 viewer of T6's winning 2D doc-latent map (L19).

Nodes, order and coordinates come from results/embed_bipartite/{nodes, coords_<winner>}.parquet. The winner is
the method with the highest 2D AUROC in scores.csv. Edge weights f[d, j] (per-doc firing fraction) come from the
full graph, rebuilt exactly as T6 did it (embed_bipartite.build_graph). Each node stores its top 20 neighbours by f.
The side panel lists the first 10 of them, and selecting a node draws lines to all 20.

Output: figures/build_network_viewer/index.html (d3 v7.9.0 and the data inlined; no external URLs)
        results/build_network_viewer/checks.json (the T7 "done when" checks)
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contrast import LEGAL, NONLEGAL
from embed_bipartite import LAYER, OKABE_ITO, build_graph
from src.paths import CORPUS, DATA_RAW, NEURONPEDIA, figures_dir, results_dir

N_NEIGH = 20
N_LIST = 10
TEXT_CHARS = 600
AUROC_COLORS = ["#2b5c8a", "#c8c8c8", "#9e2a2b"]  # T6's diverging scale, 0 -> 0.5 -> 1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="full", help="T1 extraction tag (as T6)")
    p.add_argument("--text-chars", type=int, default=TEXT_CHARS)
    return p.parse_args()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def top_k(indptr, indices, data, k):
    """Per row of a CSR/CSC structure: the k entries with the largest data, descending (ties: lower index first)."""
    nb, nbf = [], []
    for i in range(len(indptr) - 1):
        lo, hi = indptr[i], indptr[i + 1]
        idx, val = indices[lo:hi], data[lo:hi]
        o = np.lexsort((idx, -val))[:k]
        nb.append(idx[o])
        nbf.append(val[o])
    return nb, nbf


def load_texts(ids, n_chars):
    need, out = set(ids), {}
    for cat in LEGAL + NONLEGAL:
        with open(CORPUS / f"{cat}.jsonl") as f:
            for line in f:
                d = json.loads(line)
                if d["id"] in need:
                    out[d["id"]] = d["text"][:n_chars]
    missing = need - out.keys()
    assert not missing, f"{len(missing)} doc texts not found, e.g. {sorted(missing)[:3]}"
    return [out[i] for i in ids]


def to_json(obj):
    """JSON safe to inline in a <script> block: <, >, & and = are \\u-escaped (only ever inside strings), so a
    doc excerpt can neither close the block nor look like an src=/href= attribute."""
    s = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    for ch, esc in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), ("=", "\\u003d")):
        s = s.replace(ch, esc)
    return s


def build_data(a):
    src = results_dir("embed_bipartite")
    scores = pd.read_csv(src / "scores.csv")
    winner = scores.loc[scores.auroc_2d.idxmax()]
    method = winner["method"]
    nodes = pd.read_parquet(src / "nodes.parquet")
    coords = pd.read_parquet(src / f"coords_{method}.parquet")
    assert (coords.id.values == nodes.id.values).all() and (coords.node_type.values == nodes.node_type.values).all()
    is_doc = (nodes.node_type == "doc").values
    n_docs = int(is_doc.sum())
    assert is_doc[:n_docs].all() and not is_doc[n_docs:].any(), "nodes.parquet: docs must come first"
    log(f"winner = {method} (2D AUROC {winner.auroc_2d:.3f}); {n_docs} docs + {len(nodes) - n_docs} latents")

    log("rebuilding the full L19 graph as T6 did (build_graph)")
    docs, lat, B = build_graph(argparse.Namespace(tag=a.tag, smoke=0))
    assert (docs.id.values == nodes.id.values[:n_docs]).all()
    assert (lat.latent.astype(str).values == nodes.id.values[n_docs:]).all()
    log(f"graph: {B.shape}, {B.nnz:,} edges")

    t2 = pd.read_parquet(results_dir("contrast", a.tag) / f"latents_L{LAYER}.parquet").set_index("latent")
    t2 = t2.loc[lat.latent.values]
    np_desc = pd.read_parquet(NEURONPEDIA / f"{LAYER}-gemmascope-res-16k.parquet").set_index("latent").description
    labels = np_desc.reindex(lat.latent.values).fillna("").astype(str).str.strip().tolist()

    B = B.tocsr()
    B.sort_indices()
    nb_d, nbf_d = top_k(B.indptr, B.indices, B.data, N_NEIGH)  # doc -> latent (column index)
    Bc = B.tocsc()
    Bc.sort_indices()
    nb_l, nbf_l = top_k(Bc.indptr, Bc.indices, Bc.data, N_NEIGH)  # latent -> doc (row index)
    nb = [(n_docs + v).tolist() for v in nb_d] + [v.tolist() for v in nb_l]  # global node indices
    nbf = [np.round(v.astype(np.float64), 4).tolist() for v in nbf_d + nbf_l]

    log("loading doc texts")
    texts = load_texts(docs.id.tolist(), a.text_chars)

    cats = LEGAL + NONLEGAL
    cat_ix = {c: i for i, c in enumerate(cats)}
    data = {
        "meta": {"layer": LAYER, "method": method, "auroc_2d": round(float(winner.auroc_2d), 4),
                 "auroc_hd": round(float(winner.auroc_hd), 4), "n_docs": n_docs,
                 "n_latents": int(len(nodes) - n_docs), "n_edges": int(B.nnz), "n_neigh": N_NEIGH,
                 "n_list": N_LIST, "text_chars": a.text_chars, "legal": LEGAL, "nonlegal": NONLEGAL,
                 "colors": OKABE_ITO, "auroc_colors": AUROC_COLORS},
        "id": nodes.id.tolist(),
        "x": np.round(coords.x.values.astype(np.float64), 3).tolist(),
        "y": np.round(coords.y.values.astype(np.float64), 3).tolist(),
        "cat": [cat_ix[c] for c in docs.category] + [cat_ix[c] for c in t2.best_category],
        "auroc": np.round(t2.auroc.values.astype(np.float64), 4).tolist(),
        "label": labels,
        "text": texts,
        "nb": nb,
        "nbf": nbf,
    }
    stats = {"method": method, "n_nodes": len(nodes), "n_docs": n_docs, "n_latents": int(len(nodes) - n_docs),
             "n_graph_edges": int(B.nnz), "n_neighbour_links": int(sum(len(v) for v in nb)),
             "n_unique_drawable_edges": int(len({(min(i, j), max(i, j)) for i, v in enumerate(nb) for j in v})),
             "n_latents_without_label": int(sum(1 for s in labels if not s))}
    return data, stats


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>L19 concept–document map (__METHOD__)</title>
<style>
  html, body { margin: 0; height: 100%; font: 13px/1.4 -apple-system, "Helvetica Neue", Arial, sans-serif;
               color: #222; overflow: hidden; }
  #wrap { display: flex; height: 100%; }
  #mapbox { position: relative; flex: 1 1 auto; background: #fff; }
  #map { position: absolute; inset: 0; width: 100%; height: 100%; cursor: grab; }
  #side { flex: 0 0 380px; border-left: 1px solid #ddd; display: flex; flex-direction: column; background: #fafafa; }
  #top { padding: 10px 12px; border-bottom: 1px solid #ddd; }
  #top h1 { font-size: 14px; margin: 0 0 4px; }
  #top .sub { color: #666; font-size: 12px; }
  #search { width: 100%; box-sizing: border-box; margin-top: 8px; padding: 5px 7px; font: inherit;
            border: 1px solid #bbb; border-radius: 4px; }
  #hits { font-size: 12px; color: #555; margin-top: 4px; max-height: 160px; overflow-y: auto; }
  #panel { padding: 10px 12px; overflow-y: auto; flex: 1 1 auto; }
  #panel h2 { font-size: 14px; margin: 0 0 6px; word-break: break-all; }
  #panel .kv { color: #444; margin-bottom: 6px; }
  #panel .label { font-style: italic; }
  #panel pre { white-space: pre-wrap; word-wrap: break-word; font: 12px/1.35 Menlo, Consolas, monospace;
               background: #fff; border: 1px solid #e3e3e3; padding: 6px; max-height: 260px; overflow-y: auto; }
  #panel ol { padding-left: 22px; margin: 4px 0; }
  #panel li { margin-bottom: 3px; }
  .lnk { color: #0b5cad; cursor: pointer; }
  .lnk:hover { text-decoration: underline; }
  .f { color: #777; font-variant-numeric: tabular-nums; }
  .hint { color: #888; font-size: 12px; }
  #legend { position: absolute; left: 10px; bottom: 10px; background: rgba(255,255,255,0.92); border: 1px solid #ddd;
            border-radius: 4px; padding: 6px 8px; font-size: 12px; user-select: none; }
  #legend .ttl { color: #666; margin-bottom: 3px; }
  #legend .row { display: flex; align-items: center; gap: 5px; cursor: pointer; padding: 1px 0; }
  #legend .row.off { opacity: 0.3; }
  #legend .cols { display: flex; gap: 14px; }
  #cbar { position: absolute; right: 10px; bottom: 10px; background: rgba(255,255,255,0.92); border: 1px solid #ddd;
          border-radius: 4px; padding: 6px 8px; font-size: 11px; }
  #tip { position: absolute; pointer-events: none; background: rgba(30,30,30,0.85); color: #fff; padding: 3px 6px;
         border-radius: 3px; font-size: 12px; display: none; max-width: 320px; }
</style>
</head>
<body>
<div id="wrap">
  <div id="mapbox">
    <canvas id="map"></canvas>
    <div id="legend"></div>
    <div id="cbar"></div>
    <div id="tip"></div>
  </div>
  <div id="side">
    <div id="top">
      <h1>L19 concept–document map</h1>
      <div class="sub" id="sub"></div>
      <input id="search" type="search" placeholder="Search latents: id (e.g. 7936) or Neuronpedia text">
      <div id="hits"></div>
    </div>
    <div id="panel"></div>
  </div>
</div>
<script>
__D3__
</script>
<script id="data" type="application/json">__DATA__</script>
<script id="app">
"use strict";
(function () {
  const D = JSON.parse(document.getElementById("data").textContent);
  const M = D.meta, N = D.id.length, ND = M.n_docs;
  const CATS = M.legal.concat(M.nonlegal), NLEG = M.legal.length;
  const catColor = c => M.colors[c < NLEG ? c : c - NLEG];
  const isDoc = i => i < ND;
  const aurocOf = i => D.auroc[i - ND];
  const auc = d3.scaleLinear().domain([0, 0.5, 1]).range(M.auroc_colors).clamp(true);
  const fmtF = d3.format(".4f"), fmtA = d3.format(".3f");

  // ---- visibility: one flag per source category + one for latents
  const hidden = new Set();                 // category indices; "lat" for latents
  const visible = i => isDoc(i) ? !hidden.has(D.cat[i]) : !hidden.has("lat");

  // ---- draw order: latents (weakest AUROC first), non-legal docs, legal docs
  const latOrder = d3.range(ND, N).sort((a, b) => Math.abs(aurocOf(a) - 0.5) - Math.abs(aurocOf(b) - 0.5));
  const nonlegDocs = d3.range(ND).filter(i => D.cat[i] >= NLEG), legDocs = d3.range(ND).filter(i => D.cat[i] < NLEG);
  const ORDER = latOrder.concat(nonlegDocs, legDocs);
  const latColor = new Array(N);
  for (let i = ND; i < N; i++) latColor[i] = auc(aurocOf(i));

  document.getElementById("sub").textContent =
    `${M.method.toUpperCase()} layout (T6 winner, 2D AUROC ${M.auroc_2d}) · ${M.n_docs.toLocaleString()} docs · ` +
    `${M.n_latents.toLocaleString()} latents · ${M.n_edges.toLocaleString()} edges in the graph`;

  // ---- canvas + zoom
  const canvas = document.getElementById("map"), ctx = canvas.getContext("2d");
  const box = document.getElementById("mapbox");
  let W = 0, H = 0, dpr = 1, transform = d3.zoomIdentity;
  const xs = d3.scaleLinear(), ys = d3.scaleLinear();
  const xExt = d3.extent(D.x), yExt = d3.extent(D.y);

  function resize() {
    dpr = window.devicePixelRatio || 1;
    W = box.clientWidth; H = box.clientHeight;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    // equal aspect ratio, fit with a margin
    const pad = 30, sx = (W - 2 * pad) / (xExt[1] - xExt[0]), sy = (H - 2 * pad) / (yExt[1] - yExt[0]);
    const s = Math.min(sx, sy), cx = (xExt[0] + xExt[1]) / 2, cy = (yExt[0] + yExt[1]) / 2;
    xs.domain([cx - W / (2 * s), cx + W / (2 * s)]).range([0, W]);
    ys.domain([cy - H / (2 * s), cy + H / (2 * s)]).range([H, 0]);
    draw();
  }
  const px = i => transform.applyX(xs(D.x[i])), py = i => transform.applyY(ys(D.y[i]));

  const zoom = d3.zoom().scaleExtent([0.5, 400]).on("zoom", e => { transform = e.transform; draw(); });
  const sel = d3.select(canvas).call(zoom).on("dblclick.zoom", null);

  // ---- selection / search state
  let selected = -1, hitSet = null;
  const R = 3.2;  // marker radius in screen px (fixed under zoom)

  function shapePath(i, x, y, r) {
    if (!isDoc(i)) { ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); }
    else if (D.cat[i] < NLEG) { ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 2 * Math.PI); }
    else { ctx.rect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7); }
  }
  function drawNode(i, r) {
    const x = px(i), y = py(i);
    if (x < -10 || y < -10 || x > W + 10 || y > H + 10) return;
    ctx.beginPath(); shapePath(i, x, y, r);
    if (!isDoc(i)) { ctx.fillStyle = latColor[i]; ctx.fill(); ctx.strokeStyle = "#888"; ctx.lineWidth = 0.4; ctx.stroke(); }
    else if (D.cat[i] < NLEG) { ctx.fillStyle = catColor(D.cat[i]); ctx.fill(); }
    else { ctx.strokeStyle = catColor(D.cat[i]); ctx.lineWidth = 1.1; ctx.stroke(); }
  }

  function draw() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const focus = selected >= 0 ? new Set([selected].concat(D.nb[selected])) : null;
    const dim = focus || hitSet;
    ctx.globalAlpha = dim ? 0.12 : 1;
    for (const i of ORDER) if (visible(i) && !(dim && dim.has(i))) drawNode(i, R);
    ctx.globalAlpha = 1;
    if (focus) {
      ctx.strokeStyle = "rgba(40,40,40,0.45)"; ctx.lineWidth = 1;
      ctx.beginPath();
      const x0 = px(selected), y0 = py(selected);
      for (const j of D.nb[selected]) if (visible(j)) { ctx.moveTo(x0, y0); ctx.lineTo(px(j), py(j)); }
      ctx.stroke();
      for (const j of D.nb[selected]) if (visible(j)) drawNode(j, R * 1.3);
      drawNode(selected, R * 2);
      ring(selected, R * 2 + 3, "#000");
    }
    if (hitSet) {
      for (const i of hitSet) if (visible(i) && !(focus && focus.has(i))) { drawNode(i, R * 1.6); ring(i, R * 1.6 + 2.5, "#000"); }
    }
  }
  function ring(i, r, col) {
    ctx.beginPath(); ctx.arc(px(i), py(i), r, 0, 2 * Math.PI);
    ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke();
  }

  // ---- hit-testing on visible nodes (quadtree in screen-independent data space)
  let qt = null;
  function rebuildQuadtree() {
    qt = d3.quadtree().x(i => xs(D.x[i])).y(i => ys(D.y[i])).addAll(d3.range(N).filter(visible));
  }
  function nodeAt(mx, my) {
    const [bx, by] = transform.invert([mx, my]);
    const r = (R + 3) / transform.k;
    const i = qt.find(bx, by, r);
    return i === undefined ? -1 : i;
  }

  sel.on("click", e => {
    const [mx, my] = d3.pointer(e, canvas);
    select(nodeAt(mx, my));
  });
  const tip = document.getElementById("tip");
  sel.on("mousemove", e => {
    const [mx, my] = d3.pointer(e, canvas);
    const i = nodeAt(mx, my);
    if (i < 0) { tip.style.display = "none"; canvas.style.cursor = "grab"; return; }
    canvas.style.cursor = "pointer";
    tip.textContent = isDoc(i) ? `${D.id[i]} (${CATS[D.cat[i]]})`
                               : `latent ${D.id[i]} · AUROC ${fmtA(aurocOf(i))} · ${D.label[i - ND]}`;
    tip.style.left = (mx + 12) + "px"; tip.style.top = (my + 12) + "px"; tip.style.display = "block";
  });
  sel.on("mouseleave", () => { tip.style.display = "none"; });

  // ---- side panel
  const panel = d3.select("#panel");
  function nodeLink(parent, j) {
    const li = parent.append("li");
    if (isDoc(j)) {
      li.append("span").attr("class", "lnk").text(D.id[j]).on("click", () => select(j, true));
      li.append("span").text(` (${CATS[D.cat[j]]}) `);
    } else {
      li.append("span").attr("class", "lnk").text(`latent ${D.id[j]}`).on("click", () => select(j, true));
      li.append("span").text(` · AUROC ${fmtA(aurocOf(j))} · `);
      li.append("span").attr("class", "label").text(D.label[j - ND] || "(no Neuronpedia label)");
    }
    return li;
  }
  function showPanel() {
    panel.html("");
    if (selected < 0) {
      panel.append("p").attr("class", "hint").text(
        "Click a doc or latent to see what it is and its strongest connections. Drag to pan and scroll to zoom. " +
        "Click empty space to reset. Click a legend entry to hide or show that source.");
      panel.append("p").attr("class", "hint").text(
        `Edge weight f = per-doc firing fraction of the latent (share of the doc's sampled positions where it fires). ` +
        `Lines go to the node's top ${M.n_neigh} neighbours by f.`);
      return;
    }
    const i = selected, nb = D.nb[i], nbf = D.nbf[i], k = Math.min(M.n_list, nb.length);
    if (isDoc(i)) {
      panel.append("h2").text(D.id[i]);
      panel.append("div").attr("class", "kv").text(`source: ${CATS[D.cat[i]]} (${D.cat[i] < NLEG ? "legal" : "non-legal"})`);
      panel.append("div").attr("class", "kv").text(`first ${M.text_chars} characters:`);
      panel.append("pre").text(D.text[i]);
      panel.append("div").attr("class", "kv").text(`top ${k} latents by f (of ${nb.length} drawn):`);
    } else {
      panel.append("h2").text(`L${M.layer} latent ${D.id[i]}`);
      panel.append("div").attr("class", "kv label").text(D.label[i - ND] || "(no Neuronpedia label)");
      panel.append("div").attr("class", "kv").text(`T2 AUROC (legal vs non-legal): ${fmtA(aurocOf(i))}`);
      panel.append("div").attr("class", "kv").text(`best category: ${CATS[D.cat[i]]}`);
      panel.append("div").attr("class", "kv").text(`top ${k} docs by f (of ${nb.length} drawn):`);
    }
    const ol = panel.append("ol");
    for (let t = 0; t < k; t++) nodeLink(ol, nb[t]).append("span").attr("class", "f").text(`  f=${fmtF(nbf[t])}`);
  }

  function select(i, recentre) {
    selected = i;
    showPanel();
    if (i >= 0 && recentre) {
      sel.transition().duration(500).call(zoom.translateTo, xs(D.x[i]), ys(D.y[i]));
    } else draw();
  }

  // ---- search: latent id (exact) or Neuronpedia text (case-insensitive substring)
  const hitsDiv = d3.select("#hits");
  function search(q) {
    q = q.trim();
    hitsDiv.html("");
    if (!q) { hitSet = null; draw(); return; }
    const ql = q.toLowerCase(), isNum = /^\d+$/.test(q);
    const hits = [];
    for (let i = ND; i < N; i++) {
      if (isNum ? D.id[i] === q : D.label[i - ND].toLowerCase().includes(ql)) hits.push(i);
    }
    hits.sort((a, b) => aurocOf(b) - aurocOf(a));
    hitSet = new Set(hits);
    const vis = hits.filter(visible);
    hitsDiv.append("div").text(`${hits.length} latent${hits.length === 1 ? "" : "s"} match` +
      (vis.length < hits.length ? ` (${hits.length - vis.length} hidden)` : "") + (hits.length > 50 ? "; first 50 by AUROC:" : ""));
    const ol = hitsDiv.append("ol").style("padding-left", "22px").style("margin", "2px 0");
    for (const j of hits.slice(0, 50)) nodeLink(ol, j);
    if (vis.length) zoomToFit(vis); else draw();
  }
  function zoomToFit(idx) {
    const X = idx.map(i => xs(D.x[i])), Y = idx.map(i => ys(D.y[i]));
    const [x0, x1] = d3.extent(X), [y0, y1] = d3.extent(Y), pad = 60;
    const k = Math.min(40, 0.9 / Math.max((x1 - x0 + pad) / W, (y1 - y0 + pad) / H));
    sel.transition().duration(600).call(zoom.transform,
      d3.zoomIdentity.translate(W / 2, H / 2).scale(k).translate(-(x0 + x1) / 2, -(y0 + y1) / 2));
  }
  let timer = null;
  d3.select("#search").on("input", e => { clearTimeout(timer); const v = e.target.value; timer = setTimeout(() => search(v), 250); });

  // ---- legend (click to toggle) and AUROC colour bar
  const legend = d3.select("#legend");
  legend.append("div").attr("class", "ttl").text("docs: filled circle = legal, hollow square = non-legal (click to hide/show)");
  const cols = legend.append("div").attr("class", "cols");
  function legendRow(parent, key, label, symbol) {
    const row = parent.append("div").attr("class", "row").on("click", () => {
      hidden.has(key) ? hidden.delete(key) : hidden.add(key);
      row.classed("off", hidden.has(key));
      rebuildQuadtree(); draw();
      if (hitSet) search(document.getElementById("search").value);
    });
    const svg = row.append("svg").attr("width", 12).attr("height", 12);
    symbol(svg);
    row.append("span").text(label);
  }
  const c1 = cols.append("div"), c2 = cols.append("div");
  M.legal.forEach((name, c) => legendRow(c1, c, name, s => s.append("circle").attr("cx", 6).attr("cy", 6).attr("r", 4.5).attr("fill", catColor(c))));
  M.nonlegal.forEach((name, t) => legendRow(c2, NLEG + t, name, s => s.append("rect").attr("x", 2).attr("y", 2).attr("width", 8).attr("height", 8)
    .attr("fill", "none").attr("stroke", catColor(NLEG + t)).attr("stroke-width", 1.5)));
  legendRow(c2, "lat", `L${M.layer} latents`, s => s.append("path").attr("d", "M6,1L11,6L6,11L1,6Z").attr("fill", "#c8c8c8").attr("stroke", "#888"));

  const cb = d3.select("#cbar"), cw = 160;
  cb.append("div").text("latent colour: T2 AUROC (legal vs non-legal)");
  const csvg = cb.append("svg").attr("width", cw + 16).attr("height", 30);
  const grad = csvg.append("defs").append("linearGradient").attr("id", "aucgrad");
  [0, 0.5, 1].forEach((v, t) => grad.append("stop").attr("offset", `${v * 100}%`).attr("stop-color", M.auroc_colors[t]));
  csvg.append("rect").attr("x", 8).attr("y", 2).attr("width", cw).attr("height", 10).attr("fill", "url(#aucgrad)").attr("stroke", "#999");
  csvg.append("g").attr("transform", "translate(8,12)").call(d3.axisBottom(d3.scaleLinear().domain([0, 1]).range([0, cw])).ticks(5).tickSize(3))
    .call(g => g.select(".domain").remove());

  window.addEventListener("resize", () => { resize(); rebuildQuadtree(); });
  resize();
  rebuildQuadtree();
  showPanel();
  window.__viewer = { N, ND, select, search, hidden, nodeAt, px, py, toggle: key => { hidden.has(key) ? hidden.delete(key) : hidden.add(key); rebuildQuadtree(); draw(); } };
})();
</script>
</body>
</html>
"""


def check(html_path, n_nodes, out_dir):
    html = html_path.read_text()
    url_attrs = re.findall(r"""(?:src|href)\s*=\s*["']?\s*https?:""", html, flags=re.I)
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, flags=re.S)
    data = json.loads(m.group(1))
    app = re.search(r'<script id="app">(.*?)</script>', html, flags=re.S).group(1)
    d3_js = re.search(r"<script>\n(.*?)\n</script>", html, flags=re.S).group(1)
    res = {"size_bytes": html_path.stat().st_size, "url_src_href_matches": len(url_attrs),
           "json_nodes": len(data["id"]), "nodes_parquet": n_nodes,
           "json_node_count_ok": len(data["id"]) == n_nodes and all(
               len(data[k]) == n_nodes for k in ("x", "y", "cat", "nb", "nbf")),
           "n_script_blocks": html.count("<script")}
    node = shutil.which("node")
    if node is None:
        res["node_check"] = "skipped: node not installed"
    else:
        for name, js in (("app", app), ("d3", d3_js)):
            p = out_dir / f"_check_{name}.js"
            p.write_text(js)
            r = subprocess.run([node, "--check", str(p)], capture_output=True, text=True)
            res[f"node_check_{name}"] = "ok" if r.returncode == 0 else r.stderr.strip()[-500:]
            p.unlink()
        res["node_version"] = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
    return res


def main():
    a = parse_args()
    t0 = time.time()
    data, stats = build_data(a)
    d3_src = (DATA_RAW / "vendor" / "d3.v7.min.js").read_text()
    assert "v7.9.0" in d3_src[:200] and "</script" not in d3_src
    html = HTML.replace("__METHOD__", data["meta"]["method"]).replace("__D3__", d3_src).replace("__DATA__", to_json(data))
    out = figures_dir("build_network_viewer") / "index.html"
    out.write_text(html)
    log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    res_dir = results_dir("build_network_viewer")
    checks = check(out, stats["n_nodes"], res_dir) | {"stats": stats, "seconds": round(time.time() - t0, 1)}
    (res_dir / "checks.json").write_text(json.dumps(checks, indent=2))
    log(json.dumps(checks, indent=2))
    assert checks["url_src_href_matches"] == 0 and checks["json_node_count_ok"]
    assert stats["n_unique_drawable_edges"] > 0


if __name__ == "__main__":
    main()
