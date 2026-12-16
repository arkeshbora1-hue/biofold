// app.js — wiring and state for the BioFold structure explorer.

import { resolveInput, SourceError } from './sources.js';
import {
  StructureViewer,
  SCHEMES,
  REPRESENTATIONS,
  computeResidueValues,
} from './structure.js';
import { RAMPS, THEME, legendSwatches, colorFor } from './palettes.js';
import * as api from './api.js';

const $ = (id) => document.getElementById(id);

const el = {
  form: $('query-form'),
  query: $('query'),
  loadBtn: $('load-btn'),
  apiBanner: $('api-banner'),
  apiBannerText: $('api-banner-text'),
  errBanner: $('error-banner'),
  errBannerText: $('error-banner-text'),
  viewerWrap: document.querySelector('.viewer-wrap'),
  viewer: $('viewer'),
  viewerEmpty: $('viewer-empty'),
  overlay: $('viewer-overlay'),
  spinner: $('spinner'),
  ribbon: $('ribbon'),
  repSeg: $('rep-seg'),
  scheme: $('scheme'),
  legend: $('legend'),
  entryInfo: $('entry-info'),
  predictBtn: $('predict-btn'),
  predictHint: $('predict-hint'),
  predictResults: $('predict-results'),
  tooltip: $('tooltip'),
};

const state = {
  record: null,
  /** @type {Array<{key,chain,resi,resn,one,b}>} */
  residues: [],
  scheme: null,
  representation: 'cartoon',
  values: new Map(),
  domain: [0, 1],
  saliency: [],
  saliencySource: 'none',
  selectedKey: null,
  hoverKey: null,
  pointer: { x: 0, y: 0 },
  /** @type {Map<string, HTMLElement>} */
  cells: new Map(),
};

let viewer = null;
let viewerError = null;

// ---------------------------------------------------------------- banners

function showApiBanner(text) {
  el.apiBannerText.textContent = text;
  el.apiBanner.hidden = false;
}
function showError(text) {
  el.errBannerText.textContent = text;
  el.errBanner.hidden = false;
}
function clearError() {
  el.errBanner.hidden = true;
}
document.addEventListener('click', (e) => {
  const id = e.target.dataset?.close;
  if (id) $(id).hidden = true;
});

// ---------------------------------------------------------------- viewer boot

function bootViewer() {
  try {
    viewer = new StructureViewer(el.viewer);
    viewer.onHoverResidue = (res) => setHover(res ? res.key : null, 'viewer');
    el.viewerWrap.addEventListener('mousemove', (e) => {
      state.pointer = { x: e.clientX, y: e.clientY };
      if (state.hoverKey) positionTooltip();
    });
    el.viewerWrap.addEventListener('mouseleave', () => setHover(null, 'viewer'));
    window.addEventListener('resize', () => viewer && viewer.resize());
  } catch (err) {
    viewerError = err.message;
    showError(
      `3D viewer unavailable: ${err.message} The sequence ribbon and predictions still work.`
    );
  }
}

// ---------------------------------------------------------------- schemes

function applicableSchemes() {
  const rec = state.record;
  const out = [];
  for (const s of Object.values(SCHEMES)) {
    if (!rec) continue;
    if (s.needs === 'bfactor') {
      if (rec.kind === 'sequence') continue;
      if (s.id === 'plddt' && rec.bfactorMeaning !== 'plddt') continue;
      if (s.id === 'bfactor' && rec.bfactorMeaning !== 'bfactor') continue;
    }
    out.push(s);
  }
  return out;
}

function populateSchemeSelect() {
  const schemes = applicableSchemes();
  el.scheme.innerHTML = '';
  for (const s of schemes) {
    const opt = document.createElement('option');
    opt.value = s.id;
    opt.textContent = s.label;
    el.scheme.appendChild(opt);
  }
  el.scheme.disabled = schemes.length === 0;
  if (!schemes.some((s) => s.id === state.scheme)) {
    state.scheme = schemes.length ? schemes[0].id : null;
  }
  if (state.scheme) el.scheme.value = state.scheme;
}

function formatValue(v, schemeId) {
  if (v === null || v === undefined || Number.isNaN(v)) return 'n/a';
  if (schemeId === 'charge') return (v > 0 ? '+' : '') + v.toFixed(2);
  if (schemeId === 'plddt' || schemeId === 'bfactor') return v.toFixed(1);
  return v.toFixed(2);
}

function renderLegend() {
  const s = SCHEMES[state.scheme];
  el.legend.innerHTML = '';
  if (!s) {
    el.legend.innerHTML = '<p class="muted">Load a structure to pick a scheme.</p>';
    return;
  }
  const ramp = RAMPS[s.ramp];
  const [min, max] = state.domain;

  if (ramp && ramp.kind === 'banded') {
    const wrap = document.createElement('div');
    wrap.className = 'legend-bands';
    for (const sw of legendSwatches(s.ramp, min, max)) {
      const row = document.createElement('div');
      row.className = 'legend-band';
      row.innerHTML = `<i style="background:${sw.color}"></i><span></span>`;
      row.querySelector('span').textContent = sw.label;
      wrap.appendChild(row);
    }
    el.legend.appendChild(wrap);
  } else {
    const bar = document.createElement('div');
    bar.className = 'legend-bar';
    for (const sw of legendSwatches(s.ramp, min, max, 28)) {
      const i = document.createElement('i');
      i.style.background = sw.color;
      bar.appendChild(i);
    }
    el.legend.appendChild(bar);

    const scale = document.createElement('div');
    scale.className = 'legend-scale';
    const mid = (min + max) / 2;
    for (const v of [min, mid, max]) {
      const span = document.createElement('span');
      span.textContent = formatValue(v, state.scheme);
      scale.appendChild(span);
    }
    el.legend.appendChild(scale);
  }

  const unit = document.createElement('div');
  unit.className = 'legend-unit';
  unit.textContent = `Units: ${s.unit}`;
  el.legend.appendChild(unit);

  const note = document.createElement('p');
  note.className = 'legend-note';
  note.textContent =
    s.id === 'saliency' ? `${s.note} Current source: ${state.saliencySource}.` : s.note;
  el.legend.appendChild(note);
}

/** Recompute values for the active scheme and repaint 3D + ribbon + legend. */
function applyScheme() {
  if (!state.scheme || !state.residues.length) {
    renderLegend();
    return;
  }
  const { values, domain } = computeResidueValues(
    state.residues,
    state.scheme,
    state.saliency
  );
  state.values = values;
  state.domain = domain;

  if (viewer && viewer.model) {
    viewer.setColors(state.scheme, values, domain);
    viewer.render();
  }
  recolorRibbon();
  renderLegend();
}

// ---------------------------------------------------------------- ribbon

/**
 * Build the ribbon. One non-wrapping row per chain inside a horizontally
 * scrolling container, so a 2000-residue chain scrolls sideways rather than
 * wrapping into hundreds of rows.
 */
function buildRibbon() {
  el.ribbon.innerHTML = '';
  state.cells = new Map();
  if (!state.residues.length) {
    el.ribbon.innerHTML = '<p class="muted" style="padding:4px 0">No sequence loaded.</p>';
    return;
  }

  const byChain = new Map();
  for (const r of state.residues) {
    if (!byChain.has(r.chain)) byChain.set(r.chain, []);
    byChain.get(r.chain).push(r);
  }

  for (const [chain, residues] of byChain) {
    const block = document.createElement('div');
    block.className = 'ribbon-chain';

    const label = document.createElement('div');
    label.className = 'ribbon-chain-label';
    label.textContent = `Chain ${chain} — ${residues.length} residues`;
    block.appendChild(label);

    const row = document.createElement('div');
    row.className = 'ribbon-row';
    row.tabIndex = 0;
    row.setAttribute('role', 'listbox');
    row.setAttribute('aria-label', `Chain ${chain} sequence`);

    const frag = document.createDocumentFragment();
    for (const r of residues) {
      const cell = document.createElement('div');
      cell.className = 'ribbon-cell';
      cell.dataset.key = r.key;
      cell.setAttribute('role', 'option');
      cell.setAttribute('aria-selected', 'false');
      cell.tabIndex = -1;
      cell.textContent = r.one;
      frag.appendChild(cell);
      state.cells.set(r.key, cell);
    }
    row.appendChild(frag);
    block.appendChild(row);

    const ticks = document.createElement('div');
    ticks.className = 'ribbon-ticks';
    residues.forEach((r, i) => {
      const t = document.createElement('div');
      t.className = 'ribbon-tick';
      if (i === 0 || (i + 1) % 10 === 0) t.textContent = String(r.resi);
      ticks.appendChild(t);
    });
    block.appendChild(ticks);

    row.addEventListener('click', (e) => {
      const key = e.target.closest('.ribbon-cell')?.dataset.key;
      if (key) selectResidue(key, { zoom: true });
    });
    row.addEventListener('mouseover', (e) => {
      const key = e.target.closest('.ribbon-cell')?.dataset.key;
      if (key) {
        state.pointer = { x: e.clientX, y: e.clientY };
        setHover(key, 'ribbon');
      }
    });
    row.addEventListener('mouseleave', () => setHover(null, 'ribbon'));
    row.addEventListener('keydown', (e) => onRibbonKey(e, residues));

    el.ribbon.appendChild(block);
  }
  recolorRibbon();
}

function onRibbonKey(e, residues) {
  const keys = ['ArrowLeft', 'ArrowRight', 'Home', 'End', 'Enter', ' '];
  if (!keys.includes(e.key)) return;
  e.preventDefault();
  let idx = residues.findIndex((r) => r.key === state.selectedKey);
  if (e.key === 'Home') idx = 0;
  else if (e.key === 'End') idx = residues.length - 1;
  else if (e.key === 'ArrowLeft') idx = Math.max(0, (idx < 0 ? 0 : idx) - 1);
  else if (e.key === 'ArrowRight') idx = Math.min(residues.length - 1, idx + 1);
  else if (idx < 0) idx = 0;
  selectResidue(residues[idx].key, { zoom: true });
}

function recolorRibbon() {
  const ramp = SCHEMES[state.scheme]?.ramp;
  const [min, max] = state.domain;
  for (const [key, cell] of state.cells) {
    const v = state.values.get(key);
    const hex = ramp ? colorFor(ramp, v, min, max) : THEME.missing;
    cell.style.background = hex;
    cell.style.color = contrastOn(hex);
  }
}

/** Pick black or white text for a background, by relative luminance. */
function contrastOn(hex) {
  const n = parseInt(hex.slice(1), 16);
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return lum > 0.35 ? 'rgba(0,0,0,0.82)' : 'rgba(255,255,255,0.9)';
}

function scrollCellIntoView(key) {
  const cell = state.cells.get(key);
  if (!cell) return;
  const scroller = el.ribbon;
  const cr = cell.getBoundingClientRect();
  const sr = scroller.getBoundingClientRect();
  if (cr.left < sr.left || cr.right > sr.right) {
    scroller.scrollLeft += cr.left - sr.left - sr.width / 2;
  }
}

// ---------------------------------------------------------------- selection & hover

function selectResidue(key, { zoom = false } = {}) {
  if (state.selectedKey && state.cells.has(state.selectedKey)) {
    const old = state.cells.get(state.selectedKey);
    old.classList.remove('is-selected');
    old.setAttribute('aria-selected', 'false');
    old.tabIndex = -1;
  }
  state.selectedKey = key;
  const cell = state.cells.get(key);
  if (cell) {
    cell.classList.add('is-selected');
    cell.setAttribute('aria-selected', 'true');
    cell.tabIndex = 0;
    scrollCellIntoView(key);
  }
  if (viewer && viewer.model) viewer.selectResidue(key, { zoom });
  updateOverlay();
}

function setHover(key, origin) {
  if (state.hoverKey === key) {
    if (key) positionTooltip();
    return;
  }
  if (state.hoverKey) state.cells.get(state.hoverKey)?.classList.remove('is-hover');
  state.hoverKey = key;
  if (!key) {
    el.tooltip.hidden = true;
    return;
  }
  const cell = state.cells.get(key);
  if (cell) {
    cell.classList.add('is-hover');
    if (origin === 'viewer') scrollCellIntoView(key);
  }
  renderTooltip(key);
}

function renderTooltip(key) {
  const r = state.residues.find((x) => x.key === key);
  if (!r) {
    el.tooltip.hidden = true;
    return;
  }
  const s = SCHEMES[state.scheme];
  const v = state.values.get(key);
  el.tooltip.innerHTML = '';
  const line1 = document.createElement('div');
  line1.className = 'tt-res';
  line1.textContent = `${r.resn} ${r.resi} (${r.one}) · chain ${r.chain}`;
  const line2 = document.createElement('div');
  line2.innerHTML = '<span class="tt-val"></span>';
  line2.prepend(document.createTextNode(s ? `${s.unit}: ` : ''));
  line2.querySelector('.tt-val').textContent = formatValue(v, state.scheme);
  el.tooltip.append(line1, line2);
  el.tooltip.hidden = false;
  positionTooltip();
}

function positionTooltip() {
  const pad = 14;
  const { x, y } = state.pointer;
  const rect = el.tooltip.getBoundingClientRect();
  let left = x + pad;
  let top = y + pad;
  if (left + rect.width > window.innerWidth - 4) left = x - rect.width - pad;
  if (top + rect.height > window.innerHeight - 4) top = y - rect.height - pad;
  el.tooltip.style.left = `${Math.max(4, left)}px`;
  el.tooltip.style.top = `${Math.max(4, top)}px`;
}

function updateOverlay() {
  const rec = state.record;
  if (!rec) {
    el.overlay.hidden = true;
    return;
  }
  el.overlay.hidden = false;
  el.overlay.innerHTML = '';
  const strong = document.createElement('strong');
  strong.textContent = rec.title;
  el.overlay.appendChild(strong);
  const sel = state.selectedKey
    ? state.residues.find((r) => r.key === state.selectedKey)
    : null;
  if (sel) {
    const d = document.createElement('div');
    d.textContent = `Selected: ${sel.resn} ${sel.resi} chain ${sel.chain}`;
    el.overlay.appendChild(d);
  }
}

// ---------------------------------------------------------------- entry info

function renderEntryInfo() {
  const rec = state.record;
  el.entryInfo.innerHTML = '';
  if (!rec) {
    el.entryInfo.innerHTML = '<p class="muted">Nothing loaded.</p>';
    return;
  }
  const rows = [['Source', rec.kind === 'alphafold' ? 'AlphaFold DB' : rec.kind === 'pdb' ? 'RCSB PDB' : 'Pasted sequence']];
  rows.push(['Identifier', rec.id]);
  rows.push(['Residues', String(state.residues.length)]);
  const chains = [...new Set(state.residues.map((r) => r.chain))];
  if (chains.length) rows.push(['Chains', chains.join(', ')]);
  if (rec.meta?.latestVersion) rows.push(['Model version', `v${rec.meta.latestVersion}`]);
  if (typeof rec.meta?.globalMetricValue === 'number') {
    rows.push(['Mean pLDDT', rec.meta.globalMetricValue.toFixed(2)]);
  }
  if (rec.meta?.organism) rows.push(['Organism', rec.meta.organism]);
  if (rec.meta?.gene) rows.push(['Gene', rec.meta.gene]);

  for (const [k, v] of rows) {
    const row = document.createElement('div');
    row.className = 'readout';
    const a = document.createElement('span');
    a.className = 'readout-key';
    a.textContent = k;
    const b = document.createElement('span');
    b.className = 'readout-value';
    b.textContent = v;
    row.append(a, b);
    el.entryInfo.appendChild(row);
  }
  if (rec.sourceUrl) {
    const p = document.createElement('p');
    p.className = 'muted';
    p.style.marginTop = '8px';
    p.style.wordBreak = 'break-all';
    p.textContent = rec.sourceUrl;
    el.entryInfo.appendChild(p);
  }
}

// ---------------------------------------------------------------- loading

function currentSequence() {
  if (state.record?.meta?.sequence) return state.record.meta.sequence;
  const first = state.residues.length ? state.residues[0].chain : null;
  return state.residues
    .filter((r) => r.chain === first)
    .map((r) => r.one)
    .join('');
}

async function load(rawInput) {
  clearError();
  el.spinner.hidden = false;
  el.loadBtn.disabled = true;
  try {
    const record = await resolveInput(rawInput);
    state.record = record;
    state.selectedKey = null;
    state.hoverKey = null;
    state.saliency = [];
    state.saliencySource = 'none';
    el.tooltip.hidden = true;

    if (record.kind === 'sequence') {
      state.residues = record.meta.sequence.split('').map((one, i) => ({
        key: `A:${i + 1}`,
        chain: 'A',
        resi: i + 1,
        resn: one,
        one,
        b: null,
      }));
      if (viewer) {
        viewer.viewer.removeAllModels();
        viewer.viewer.removeAllSurfaces();
        viewer.model = null;
        viewer.residues = [];
        viewer.viewer.render();
      }
      el.viewerEmpty.hidden = false;
      el.viewerEmpty.innerHTML =
        '<p><strong>No 3D coordinates for a pasted sequence.</strong></p>' +
        '<p class="muted">The sequence ribbon and the Predict panel below still work. ' +
        'Enter a PDB ID or a UniProt accession for a structure.</p>';
    } else if (viewer) {
      state.residues = viewer.load(record.data);
      el.viewerEmpty.hidden = true;
    } else {
      // 3Dmol failed to load: still drive the ribbon from the PDB text.
      state.residues = residuesFromPdbText(record.data);
      el.viewerEmpty.hidden = false;
    }

    if (!state.residues.length) {
      throw new SourceError(
        `${record.id} loaded but contains no standard amino-acid residues (it may be a nucleic acid or ligand-only entry).`
      );
    }

    populateSchemeSelect();
    buildRibbon();
    applyScheme();
    renderEntryInfo();
    updateOverlay();
    if (viewer && viewer.model) viewer.zoomToFit();

    el.predictBtn.disabled = false;
    el.predictHint.textContent = `Will POST ${currentSequence().length} residues to 127.0.0.1:8000.`;
  } catch (err) {
    const msg = err instanceof SourceError ? err.message : `Unexpected error: ${err.message}`;
    showError(msg);
    // The page is never blanked by a failure: whatever was loaded stays put.
  } finally {
    el.spinner.hidden = true;
    el.loadBtn.disabled = false;
  }
}

/** Minimal PDB residue parse, used only when 3Dmol is unavailable. */
function residuesFromPdbText(text) {
  const out = [];
  const seen = new Set();
  for (const line of text.split('\n')) {
    if (!line.startsWith('ATOM')) continue;
    const resn = line.slice(17, 20).trim().toUpperCase();
    const chain = line.slice(21, 22).trim() || 'A';
    const resi = parseInt(line.slice(22, 26), 10);
    const b = parseFloat(line.slice(60, 66));
    const one = THREE_TO_ONE_LOCAL[resn];
    if (!one || Number.isNaN(resi)) continue;
    const key = `${chain}:${resi}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({ key, chain, resi, resn, one, b: Number.isNaN(b) ? null : b });
  }
  return out;
}
const THREE_TO_ONE_LOCAL = {
  ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C', GLN: 'Q', GLU: 'E',
  GLY: 'G', HIS: 'H', ILE: 'I', LEU: 'L', LYS: 'K', MET: 'M', PHE: 'F',
  PRO: 'P', SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V', MSE: 'M',
};

// ---------------------------------------------------------------- prediction

function renderPredictResults(result) {
  el.predictResults.innerHTML = '';
  const add = (k, v) => {
    const row = document.createElement('div');
    row.className = 'readout';
    const a = document.createElement('span');
    a.className = 'readout-key';
    a.textContent = k;
    const b = document.createElement('span');
    b.className = 'readout-value';
    b.textContent = v;
    row.append(a, b);
    el.predictResults.appendChild(row);
  };

  const blocks = [
    ['Thermostability', result.thermostability],
    ['AMP', result.amp],
  ];
  for (const [name, res] of blocks) {
    const h = document.createElement('h2');
    h.style.marginTop = '14px';
    h.textContent = name;
    el.predictResults.appendChild(h);
    if (!res) {
      const p = document.createElement('p');
      p.className = 'muted';
      p.textContent = 'No result.';
      el.predictResults.appendChild(p);
      continue;
    }
    add('Prediction', res.prediction === null ? 'n/a' : `${res.prediction} ${res.unit}`.trim());
    add('Model', res.model);
    add('Per-residue values', String(res.per_residue.length));
    if (res.caveats.length) {
      const ul = document.createElement('ul');
      ul.className = 'caveats';
      for (const c of res.caveats) {
        const li = document.createElement('li');
        li.textContent = c;
        ul.appendChild(li);
      }
      el.predictResults.appendChild(ul);
    }
  }
}

async function runPrediction() {
  const seq = currentSequence();
  if (!seq) return;
  el.predictBtn.disabled = true;
  el.predictBtn.textContent = 'Running…';
  try {
    const result = await api.predict(seq);
    state.saliency = result.saliency || [];
    state.saliencySource = result.saliencySource;

    if (result.degraded && result.reason) {
      showApiBanner(result.reason);
    } else {
      el.apiBanner.hidden = true;
    }

    const n = state.residues.filter((r) => r.chain === state.residues[0]?.chain).length;
    if (state.saliency.length && state.saliency.length !== n) {
      showApiBanner(
        `${result.reason || 'Prediction returned'} — per-residue array has ${
          state.saliency.length
        } values but chain ${state.residues[0].chain} has ${n} residues; extra positions are left uncolored.`
      );
    }

    renderPredictResults(result);
    if (state.saliency.length) {
      populateSchemeSelect();
      state.scheme = 'saliency';
      el.scheme.value = 'saliency';
      applyScheme();
    }
  } catch (err) {
    // predict() is designed never to reject; this is belt and braces.
    showApiBanner(`Prediction failed: ${err.message}`);
  } finally {
    el.predictBtn.disabled = false;
    el.predictBtn.textContent = 'Run prediction';
  }
}

// ---------------------------------------------------------------- events

el.form.addEventListener('submit', (e) => {
  e.preventDefault();
  const v = el.query.value.trim();
  if (v) load(v);
});

document.querySelectorAll('[data-example]').forEach((btn) => {
  btn.addEventListener('click', () => {
    el.query.value = btn.dataset.example;
    load(btn.dataset.example);
  });
});

el.repSeg.addEventListener('click', (e) => {
  const rep = e.target.dataset?.rep;
  if (!rep || !REPRESENTATIONS.includes(rep)) return;
  state.representation = rep;
  el.repSeg.querySelectorAll('button').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.rep === rep));
  });
  if (viewer && viewer.model) {
    viewer.setRepresentation(rep);
    viewer.render();
  }
});

el.scheme.addEventListener('change', () => {
  state.scheme = el.scheme.value;
  applyScheme();
  if (state.hoverKey) renderTooltip(state.hoverKey);
});

el.predictBtn.addEventListener('click', runPrediction);

// ---------------------------------------------------------------- init

window.__biofoldBooted = true; // read by the file:// fallback check in index.html

bootViewer();
renderLegend();
buildRibbon();

// Tell the user up front if the API is unreachable, without blocking anything.
api.probe().then(({ up, reason }) => {
  if (!up) showApiBanner(reason);
});

// A deep link like index.html?q=1CRN loads straight away.
const q = new URLSearchParams(location.search).get('q');
if (q) {
  el.query.value = q;
  load(q);
}
