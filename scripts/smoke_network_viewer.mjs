// Node smoke test of figures/build_network_viewer/index.html with a minimal DOM stub (no browser available in
// the nightly sandbox). It runs the inlined d3 and the app script, then drives the viewer: select a doc and a
// latent, simulate canvas clicks on a node and on empty space, search, and toggle legend entries.
// Canvas drawing calls are counted but not rendered.
// Usage: node scripts/smoke_network_viewer.mjs  ->  results/build_network_viewer/smoke.json
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const html = fs.readFileSync(path.join(ROOT, "figures/build_network_viewer/index.html"), "utf8");
const d3src = html.match(/<script>\n([\s\S]*?)\n<\/script>/)[1];
const dataTxt = html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const appSrc = html.match(/<script id="app">([\s\S]*?)<\/script>/)[1];

// ---------------------------------------------------------------- tiny DOM
let drawCalls = 0;
class El {
  constructor(tag, doc, ns) {
    this.tagName = tag.toUpperCase(); this.localName = tag; this.ownerDocument = doc;
    this.namespaceURI = ns || "http://www.w3.org/1999/xhtml";
    this.childNodes = []; this.parentNode = null; this.attrs = {}; this._text = ""; this.listeners = {};
    this.style = { setProperty(k, v) { this[k] = v; }, removeProperty(k) { delete this[k]; }, getPropertyValue(k) { return this[k] || ""; } }; this.clientWidth = 1100; this.clientHeight = 900; this.clientLeft = 0; this.clientTop = 0;
    const self = this;
    this.classList = {
      add: c => { const s = self._cls(); s.add(c); self.attrs.class = [...s].join(" "); },
      remove: c => { const s = self._cls(); s.delete(c); self.attrs.class = [...s].join(" "); },
      contains: c => self._cls().has(c),
    };
  }
  _cls() { return new Set((this.attrs.class || "").split(/\s+/).filter(Boolean)); }
  get children() { return this.childNodes; }
  get firstChild() { return this.childNodes[0] || null; }
  get id() { return this.attrs.id || ""; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  setAttributeNS(_, k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  appendChild(c) { return this.insertBefore(c, null); }
  insertBefore(c, ref) {
    if (c.parentNode) c.parentNode.removeChild(c);
    const i = ref ? this.childNodes.indexOf(ref) : -1;
    i < 0 ? this.childNodes.push(c) : this.childNodes.splice(i, 0, c);
    c.parentNode = this; return c;
  }
  removeChild(c) { this.childNodes = this.childNodes.filter(x => x !== c); c.parentNode = null; return c; }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  get textContent() { return this._text + this.childNodes.map(c => c.textContent).join(""); }
  set textContent(v) { this.childNodes = []; this._text = String(v); }
  set innerHTML(v) { this.childNodes = []; this._text = ""; }
  get innerHTML() { return ""; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  removeEventListener(t, f) { this.listeners[t] = (this.listeners[t] || []).filter(g => g !== f); }
  dispatch(type, props = {}) {
    const ev = { type, currentTarget: this, target: this, preventDefault() {}, stopImmediatePropagation() {},
                 stopPropagation() {}, ...props };
    for (const f of this.listeners[type] || []) f.call(this, ev);
  }
  getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight }; }
  getContext() {
    return new Proxy({}, { get: (t, k) => (k in t ? t[k] : () => { drawCalls++; }), set: (t, k, v) => { t[k] = v; return true; } });
  }
  _matches(sel) {
    return sel.split(".").reduce((ok, part, i) => {
      if (!ok) return false;
      if (i === 0) {
        if (!part) return true;
        if (part.startsWith("#")) return this.id === part.slice(1);
        return this.localName === part;
      }
      return this._cls().has(part);
    }, true);
  }
  _desc() { return this.childNodes.flatMap(c => [c, ...c._desc()]); }
  querySelectorAll(sel) {
    const parts = sel.trim().split(/\s+/);
    let set = this._desc().filter(e => e._matches(parts[0]));
    for (const p of parts.slice(1)) set = [...new Set(set.flatMap(e => e._desc().filter(x => x._matches(p))))];
    return set;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}
class Doc extends El {
  constructor() { super("#document", null); this.ownerDocument = null; this.documentElement = this; }
  createElement(t) { return new El(t, this); }
  createElementNS(ns, t) { return new El(t, this, ns); }
  getElementById(id) { return this.querySelector("#" + id); }
}
const document = new Doc();
const body = document.appendChild(document.createElement("body"));
const mk = (tag, id, parent) => { const e = parent.appendChild(document.createElement(tag)); e.setAttribute("id", id); return e; };
const mapbox = mk("div", "mapbox", body);
const canvas = mk("canvas", "map", mapbox);
for (const id of ["legend", "cbar", "tip"]) mk("div", id, mapbox);
for (const id of ["sub", "hits", "panel"]) mk("div", id, body);
const search = mk("input", "search", body);
mk("script", "data", body).textContent = dataTxt;

const errors = [];
const window = { document, devicePixelRatio: 2, addEventListener() {}, navigator: { maxTouchPoints: 0 },
                 getComputedStyle: () => ({ getPropertyValue: () => "" }) };
const g = { window, document, navigator: window.navigator, console, setTimeout, clearTimeout, setInterval, clearInterval, performance,
            requestAnimationFrame: f => setTimeout(() => f(performance.now()), 16), SVGElement: function () {} };
g.self = g.globalThis = g;
Object.assign(window, g);
vm.createContext(g);
vm.runInContext(d3src, g);
const out = { errors };
try {
  vm.runInContext(appSrc, g);
  const V = g.window.__viewer, d3 = g.d3, P = document.getElementById("panel");
  const lis = () => P.querySelectorAll("li").length;
  out.draw_calls_initial = drawCalls;
  out.sub = document.getElementById("sub").textContent;
  out.legend_rows = document.querySelectorAll("#legend .row").length;
  out.colourbar_ticks = document.getElementById("cbar").querySelectorAll("text").length;
  out.initial_panel = P.textContent.slice(0, 60);

  V.select(0);
  out.doc = { head: P.querySelector("h2").textContent, n_list: lis(), text_len: P.querySelector("pre").textContent.length,
              first_item: P.querySelector("li").textContent };
  V.select(V.ND);
  out.latent = { head: P.querySelector("h2").textContent, n_list: lis(), panel: P.textContent.slice(0, 220),
                 first_item: P.querySelector("li").textContent };

  // simulated canvas clicks: on a doc's screen position, then far outside the map
  const D = JSON.parse(dataTxt), j = 1234;
  canvas.dispatch("click", { clientX: V.px(j), clientY: V.py(j) });
  const h2 = P.querySelector("h2");
  out.click_on_node = h2 ? h2.textContent : null;
  out.click_on_node_expected = D.id[j];
  canvas.dispatch("click", { clientX: -500, clientY: -500 });
  out.click_empty_resets = P.querySelector("h2") === null;

  // click a list entry in the panel (jump to a neighbour)
  V.select(V.ND + 10);
  P.querySelector(".lnk").dispatch("click");
  out.list_click_selects = P.querySelector("h2").textContent;

  V.search("7936");
  out.search_id = document.getElementById("hits").textContent.slice(0, 80);
  V.search("contract");
  out.search_text = document.getElementById("hits").textContent.slice(0, 80);
  out.search_text_expected = D.label.filter(s => s.toLowerCase().includes("contract")).length;
  V.search("");

  // legend: hide latents via the legend row, check hit-testing skips them, then show again
  const latRow = document.querySelectorAll("#legend .row").at(-1);
  const lat = V.ND + 5;
  latRow.dispatch("click");
  const hit = V.nodeAt(V.px(lat), V.py(lat));
  out.legend_hide_latents = { row_off: latRow.classList.contains("off"), hit_is_doc_or_none: hit < V.ND };
  latRow.dispatch("click");
  out.legend_show_again = V.nodeAt(V.px(lat), V.py(lat)) >= V.ND;
  out.draw_calls_total = drawCalls;
} catch (e) { out.exception = String((e && e.stack) || e); }

setTimeout(() => {  // let zoom transitions run
  const dest = path.join(ROOT, "results/build_network_viewer/smoke.json");
  fs.writeFileSync(dest, JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
  if (out.exception) process.exit(1);
}, 1500);
