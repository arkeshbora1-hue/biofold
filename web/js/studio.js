/* biofold studio — interactive front end.
 *
 * Two classes of number appear in this UI and they are never mixed:
 *
 *   1. Computed here, in the browser, exactly as the Python does. Length, net
 *      charge, GRAVY, hydrophobic fraction, cysteine count and homopolymer run
 *      are closed-form functions of the sequence, so they are live as you type
 *      and need no server.
 *   2. Model output. The thermostability Tm and the AMP probability come from
 *      the trained models over HTTP. With no API running they are shown as "—",
 *      never as a guess.
 *
 * Two of the pipeline's filters cannot honestly be mirrored client-side: the
 * hemolysis proxy (an unvalidated heuristic defined in Python) and novelty vs
 * the training set (needs all 8,516 training peptides). Those are labelled
 * "needs API" rather than approximated.
 *
 * Reuses the explorer's modules rather than duplicating them.
 */

import { predict, probe, isFileProtocol } from './api.js';
import { resolveInput, SourceError, ONE_LETTER, KYTE_DOOLITTLE, CHARGE_PH7 } from './sources.js';
import { StructureViewer, SCHEMES } from './structure.js';
import { colorFor, legendSwatches } from './palettes.js';

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};

/* Mirrors biofold.models.amp_filters.DEFAULTS. Kept in one place so the UI and
   the pipeline cannot drift apart silently. */
const FILTERS = {
  length: [12, 45],
  net_charge: [2.0, 11.0],
  gravy: [-1.2, 1.2],
  frac_hydrophobic: [0.25, 0.65],
  n_cys_max: 2,
  max_homopolymer_run: 3,
};
const HYDROPHOBIC = new Set('AILMFWVY');

const state = {
  sequence: '',
  entry: null,
  viewer: null,
  saliency: [],
  selected: -1,
  apiLive: false,
  cards: null,
};

/* ------------------------------------------------------------ descriptors */

function cleanSeq(raw) {
  return (raw || '').toUpperCase().replace(/[^A-Z]/g, '');
}

function illegalResidues(seq) {
  return [...new Set([...seq].filter((c) => !ONE_LETTER.includes(c)))];
}

function maxRun(seq) {
  let best = 0, run = 0, prev = '';
  for (const c of seq) {
    run = c === prev ? run + 1 : 1;
    prev = c;
    if (run > best) best = run;
  }
  return best;
}

/** Closed-form descriptors. Same definitions as features/descriptors.py. */
function describe(seq) {
  const n = seq.length;
  if (!n) return null;
  let kd = 0, charge = 0, phobic = 0, cys = 0;
  for (const c of seq) {
    kd += KYTE_DOOLITTLE[c] ?? 0;
    charge += CHARGE_PH7[c] ?? 0;
    if (HYDROPHOBIC.has(c)) phobic += 1;
    if (c === 'C') cys += 1;
  }
  return {
    length: n,
    gravy: kd / n,
    net_charge: charge,
    frac_hydrophobic: phobic / n,
    n_cys: cys,
    homopolymer_run: maxRun(seq),
  };
}

function checkFilters(d) {
  const within = ([lo, hi], v) => v >= lo && v <= hi;
  return {
    length: within(FILTERS.length, d.length),
    net_charge: within(FILTERS.net_charge, d.net_charge),
    gravy: within(FILTERS.gravy, d.gravy),
    frac_hydrophobic: within(FILTERS.frac_hydrophobic, d.frac_hydrophobic),
    cysteine_count: d.n_cys <= FILTERS.n_cys_max,
    homopolymer_run: d.homopolymer_run <= FILTERS.max_homopolymer_run,
  };
}

const fmt = (v, p = 2) => (Number.isFinite(v) ? v.toFixed(p) : '—');

/* ----------------------------------------------------------------- ribbon */

function paintRibbon(host, seq, values, rampId) {
  host.replaceChildren();
  if (!seq) {
    host.append(el('span', 'hint', 'Nothing to show yet.'));
    return;
  }
  const vals = values && values.length === seq.length ? values : null;
  const lo = vals ? Math.min(...vals) : 0;
  const hi = vals ? Math.max(...vals) : 1;
  [...seq].forEach((aa, i) => {
    const b = el('button', 'res', aa);
    b.type = 'button';
    const v = vals ? vals[i] : null;
    b.style.background = v === null ? '#223042' : colorFor(rampId, v, lo, hi);
    if (v === null) b.style.color = '#7d8a9b';
    b.title = v === null
      ? `${aa}${i + 1}`
      : `${aa}${i + 1} · ${v.toFixed(3)}`;
    b.setAttribute('aria-label', b.title);
    if (i === state.selected) b.classList.add('sel');
    b.addEventListener('click', () => {
      state.selected = i;
      host.querySelectorAll('.res.sel').forEach((n) => n.classList.remove('sel'));
      b.classList.add('sel');
      // The viewer's method is selectResidue(key) and its keys are
      // "<chain>:<resi>", not a 1-based index: residue numbering in a PDB file
      // need not start at 1 or be contiguous. Only link the two when the
      // ribbon and the loaded structure are the same length, so a peptide
      // typed by hand never drives a selection in an unrelated protein.
      const res = state.viewer?.residues;
      if (res && res.length === seq.length && res[i]) {
        state.viewer.selectResidue(res[i].key);
      }
    });
    host.append(b);
  });
}

function paintScale(host, rampId, lo, hi) {
  host.replaceChildren();
  if (lo === undefined) return;
  host.append(el('span', null, fmt(lo, 2)));
  const bar = el('span', 'bar');
  bar.style.background = `linear-gradient(90deg, ${legendSwatches(rampId, 0, 1, 24).join(',')})`;
  host.append(bar, el('span', null, fmt(hi, 2)));
}

/* --------------------------------------------------------------- predict  */

function renderDescriptors(host, d) {
  host.replaceChildren();
  if (!d) return;
  const pass = checkFilters(d);
  const cells = [
    ['length', d.length, pass.length],
    ['net charge', fmt(d.net_charge, 1), pass.net_charge],
    ['GRAVY', fmt(d.gravy, 3), pass.gravy],
    ['hydrophobic', fmt(d.frac_hydrophobic, 3), pass.frac_hydrophobic],
    ['cysteines', d.n_cys, pass.cysteine_count],
    ['max run', d.homopolymer_run, pass.homopolymer_run],
  ];
  const dl = el('dl', 'stats');
  for (const [k, v, ok] of cells) {
    const s = el('div', 'stat');
    s.append(el('dt', null, k));
    const dd = el('dd', ok ? 'pass' : 'fail', String(v));
    dd.title = ok ? 'within the designer’s accepted range' : 'outside the designer’s accepted range';
    s.append(dd);
    dl.append(s);
  }
  host.append(dl);
}

async function runPrediction() {
  const seq = state.sequence;
  if (!seq) return;
  const btn = $('predict-btn');
  btn.disabled = true;
  $('predict-status').replaceChildren(el('span', 'spin'), el('span', null, ' querying models…'));

  const res = await predict(seq);

  $('predict-status').replaceChildren();
  btn.disabled = false;

  // api.js falls back to a bundled fixture for P69905 when the service is
  // unreachable. Those are real numbers, but for a DIFFERENT sequence -- showing
  // them here would read as a prediction for whatever was typed. So fixture
  // output is never displayed as a prediction; the panel stays blank and says why.
  const fixtureBacked = (res.saliencySource || '').startsWith('bundled fixture');
  const thermo = fixtureBacked ? null : res.thermostability;
  const amp = fixtureBacked ? null : res.amp;

  $('tm-value').textContent = thermo && thermo.prediction !== null ? thermo.prediction.toFixed(2) : '—';
  $('tm-value').classList.toggle('muted', !(thermo && thermo.prediction !== null));
  $('tm-model').textContent = thermo ? thermo.model : (fixtureBacked ? 'no live model' : 'no model');

  $('amp-value').textContent = amp && amp.prediction !== null ? amp.prediction.toFixed(4) : '—';
  $('amp-value').classList.toggle('muted', !(amp && amp.prediction !== null));
  $('amp-model').textContent = amp ? amp.model : (fixtureBacked ? 'no live model' : 'no model');

  // Saliency, when the serving model can produce it.
  const sal = (thermo && thermo.per_residue.length ? thermo.per_residue : null)
           || (amp && amp.per_residue.length ? amp.per_residue : null);
  state.saliency = sal || [];
  if (sal && sal.length === seq.length) {
    paintRibbon($('p-ribbon'), seq, sal, 'saliency');
    paintScale($('p-scale'), 'saliency', Math.min(...sal), Math.max(...sal));
    $('sal-note').textContent = 'Per-residue occlusion saliency: each residue replaced by glycine, change in predicted Tm, normalised.';
  } else {
    paintRibbon($('p-ribbon'), seq, null, 'saliency');
    paintScale($('p-scale'));
    $('sal-note').textContent = sal
      ? 'Saliency length did not match the sequence; not shown.'
      : 'The serving model returns no per-residue saliency (occlusion over an ESM feature vector would need one embedding pass per residue).';
  }

  const caveats = [...(thermo?.caveats || []), ...(amp?.caveats || [])];
  const ul = $('caveats');
  ul.replaceChildren();
  for (const c of [...new Set(caveats)]) ul.append(el('li', null, c));

  const warn = $('predict-warning');
  warn.hidden = !res.degraded;
  if (res.degraded) {
    warn.querySelector('span').textContent = fixtureBacked
      ? `${res.reason}. No prediction is shown: the only data available offline is a `
        + 'bundled example for a different protein (P69905), and showing it here '
        + 'would look like a prediction for your sequence. Descriptors above are '
        + 'still exact — they are computed in the browser.'
      : res.reason;
  }
}

/* ---------------------------------------------------------------- explore */

async function loadStructure(query) {
  const note = $('viewer-note');
  note.hidden = false;
  note.replaceChildren(el('strong', null, 'Loading…'), el('span', null, query));
  try {
    // resolveInput returns a FLAT entry -- {kind, id, format, data,
    // bfactorMeaning, title, sourceUrl, meta} -- not a nested .structure.
    const entry = await resolveInput(query);
    state.entry = entry;

    if (!entry.data) {
      // A pasted sequence resolves with no coordinates. That is not an error:
      // everything except the 3D view still works on it.
      if (entry.meta?.sequence) setSequence(entry.meta.sequence);
      note.replaceChildren(
        el('strong', null, 'No structure for this input'),
        el('span', null, 'Sequence loaded — descriptors and prediction still work.'),
      );
      renderEntry(entry, null);
      return;
    }

    if (!state.viewer) state.viewer = new StructureViewer($('viewer'));
    // load() returns the indexed polymer residues; viewer.residues is a
    // property, not a method.
    const residues = await state.viewer.load(entry.data);

    // Carry the structure's own sequence into Predict, so a chain pulled from
    // RCSB or AlphaFold can be scored without retyping it.
    const seq = entry.meta?.sequence
      || residues.map((r) => r.one).join('');
    if (seq) setSequence(seq);

    applyScheme();
    state.viewer.zoomToFit();
    note.hidden = true;
    renderEntry(entry, residues);
  } catch (err) {
    note.hidden = false;
    note.replaceChildren(
      el('strong', null, err instanceof SourceError ? 'Could not load' : 'Error'),
      el('span', null, err.message),
    );
  }
}

function renderEntry(entry, residues) {
  const host = $('entry-info');
  host.replaceChildren();
  const dl = el('dl', 'stats');
  const chains = residues
    ? [...new Set(residues.map((r) => r.chain))].join(' ')
    : '—';
  const rows = [
    ['source', entry.kind || '—'],
    ['id', entry.id || '—'],
    ['residues', residues ? residues.length : (entry.meta?.sequence?.length ?? '—')],
    ['chains', chains],
    // Says what the colouring actually means: a crystal B-factor and an
    // AlphaFold pLDDT are both "the b column" and mean opposite things.
    ['b-column', entry.bfactorMeaning || 'none'],
  ];
  for (const [k, v] of rows) {
    const s = el('div', 'stat');
    s.append(el('dt', null, k), el('dd', null, String(v)));
    dl.append(s);
  }
  // A PDB or AlphaFold title is a sentence, not a figure. In the auto-fit
  // grid it was squeezed into one narrow column and wrapped to six lines, so
  // it spans the full row and is set in the body face rather than tabular
  // monospace.
  if (entry.title) {
    const s = el('div', 'stat wide');
    s.append(el('dt', null, 'title'), el('dd', 'prose', String(entry.title)));
    dl.append(s);
  }
  host.append(dl);
}

function applyScheme() {
  if (!state.viewer || !state.entry?.data) return;
  const schemeId = $('scheme').value;
  if (!state.viewer.residues?.length) return;

  // The viewer owns this: it knows the residues and the b-column, and it
  // returns the domain it actually used, so the legend cannot disagree with
  // the colours on screen.
  const { values, domain } = state.viewer.computeValues(schemeId, state.saliency);
  state.viewer.setColors(schemeId, values, domain);
  // setColors only builds the colour map. Nothing reaches the screen until the
  // representation is re-applied and the scene is redrawn.
  state.viewer.setRepresentation($('rep')?.value || 'cartoon');
  state.viewer.render();

  const scheme = SCHEMES[schemeId];
  if (domain) paintScale($('e-scale'), scheme?.ramp || 'viridis', domain[0], domain[1]);

  const cap = $('e-scale-caption');
  if (cap) {
    // pLDDT and a crystallographic B-factor both arrive in the b column and
    // mean opposite things -- high pLDDT is confident, high B is mobile.
    const meaning = state.entry?.bfactorMeaning;
    cap.textContent = schemeId === 'bfactor' && meaning === 'plddt'
      ? 'AlphaFold pLDDT — higher is more confident.'
      : schemeId === 'bfactor' && meaning === 'bfactor'
        ? 'Crystallographic B-factor — higher is more mobile or less certain.'
        : (scheme?.caption || '');
  }
}

/* --------------------------------------------------------- helical wheel */

/* Why a helical wheel and not a predicted 3D structure.
 *
 * Designed peptides exist in no structure database, so RCSB and AlphaFold have
 * nothing to show for them. Folding them would need a prediction service, and
 * there is no keyless public one: the ESM Atlas endpoint this would have used,
 * https://api.esmatlas.com/foldSequence/v1/pdb, now answers 410 Gone (checked;
 * esmatlas.com itself still returns 200, so the API was retired rather than
 * being unreachable). Everything else needs an API key, which this page will
 * not carry.
 *
 * A helical wheel needs no service and invents nothing. An alpha helix advances
 * 100 degrees per residue, so projecting down its axis is exact geometry, and
 * it shows the property that actually matters for a membrane-active peptide:
 * whether the hydrophobic residues gather on one face. The arrow is the
 * hydrophobic moment, the vector sum of residue hydrophobicity around that
 * circle -- long arrow, strongly amphipathic.
 *
 * It is a projection, not a structure prediction, and the page says so.
 */
const HELIX_DEG = 100;

function helicalWheel(seq, size = 272) {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${size} ${size}`);
  svg.setAttribute('width', '100%');
  svg.style.maxWidth = size + 'px';
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', `Helical wheel projection of ${seq}`);

  const cx = size / 2, cy = size / 2, R = size / 2 - 26;

  const circle = document.createElementNS(NS, 'circle');
  circle.setAttribute('cx', cx); circle.setAttribute('cy', cy);
  circle.setAttribute('r', R);
  circle.setAttribute('fill', 'none');
  circle.setAttribute('stroke', '#1e2733');
  svg.append(circle);

  // Hydrophobic moment: vector sum of KD values at 100 deg per residue.
  let mx = 0, my = 0;
  [...seq].forEach((aa, i) => {
    const th = (i * HELIX_DEG * Math.PI) / 180;
    const h = KYTE_DOOLITTLE[aa] ?? 0;
    mx += h * Math.cos(th);
    my += h * Math.sin(th);
  });
  const muH = Math.hypot(mx, my) / seq.length;

  // Arrow first, so residues draw over it.
  if (muH > 0.01) {
    const ang = Math.atan2(my, mx);
    const len = Math.min(R - 6, muH * R * 1.6);
    const line = document.createElementNS(NS, 'line');
    line.setAttribute('x1', cx); line.setAttribute('y1', cy);
    line.setAttribute('x2', cx + len * Math.cos(ang));
    line.setAttribute('y2', cy + len * Math.sin(ang));
    line.setAttribute('stroke', '#4ddbc4');
    line.setAttribute('stroke-width', '2');
    svg.append(line);
    const head = document.createElementNS(NS, 'circle');
    head.setAttribute('cx', cx + len * Math.cos(ang));
    head.setAttribute('cy', cy + len * Math.sin(ang));
    head.setAttribute('r', '3.5');
    head.setAttribute('fill', '#4ddbc4');
    svg.append(head);
  }

  [...seq].forEach((aa, i) => {
    const th = (i * HELIX_DEG * Math.PI) / 180;
    const x = cx + R * Math.cos(th);
    const y = cy + R * Math.sin(th);
    const h = KYTE_DOOLITTLE[aa] ?? 0;

    const g = document.createElementNS(NS, 'g');
    g.setAttribute('tabindex', '0');
    const c = document.createElementNS(NS, 'circle');
    c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('r', 12);
    // Hydrophobic warm, hydrophilic cool -- the standard reading.
    c.setAttribute('fill', h > 0 ? '#e8b457' : (h < -2 ? '#4a7fd4' : '#2a3645'));
    c.setAttribute('stroke', '#0a0e14');
    g.append(c);

    const t = document.createElementNS(NS, 'text');
    t.setAttribute('x', x); t.setAttribute('y', y + 4);
    t.setAttribute('text-anchor', 'middle');
    t.setAttribute('font-size', '11');
    t.setAttribute('font-family', 'ui-monospace, monospace');
    t.setAttribute('font-weight', '600');
    t.setAttribute('fill', h > 0 ? '#0a0e14' : '#e4e9f0');
    t.textContent = aa;
    g.append(t);

    const title = document.createElementNS(NS, 'title');
    title.textContent = `${aa}${i + 1} · Kyte-Doolittle ${h.toFixed(1)}`;
    g.append(title);
    svg.append(g);
  });

  return { svg, muH };
}

/* ---------------------------------------------------------------- design */

const design = { all: [], filter: 'all', sort: 'rank' };

async function loadCandidates() {
  let data;
  try {
    const r = await fetch('./fixtures/candidates.json');
    if (!r.ok) throw new Error(String(r.status));
    data = await r.json();
  } catch {
    $('design-caveat').querySelector('span').innerHTML =
      '<b>Candidates unavailable.</b> web/fixtures/candidates.json is missing — '
      + 'run <code>python scripts/make_model_cards.py</code> after an AMP run.';
    return;
  }

  design.all = data.candidates;
  $('design-count').textContent = `  ·  ${data.count} from ${data.run_id}`;

  // The CSV's caveat block travels with the data; show it rather than a
  // paraphrase, so the page cannot present sequences without the warning.
  const keep = data.caveat.filter((c) => !/^biofold generated/i.test(c));
  $('design-caveat').querySelector('span').innerHTML =
    '<b>Computational hypotheses, not validated antimicrobials.</b> '
    + keep.join(' ');

  renderGenStats();
  renderCandidates();
}

function renderGenStats() {
  const host = $('gen-stats');
  host.replaceChildren();
  const bySource = {};
  for (const c of design.all) {
    const s = c.source || 'unknown';
    (bySource[s] = bySource[s] || []).push(c);
  }
  const dl = el('dl', 'stats');
  for (const [src, list] of Object.entries(bySource)) {
    const mean = (f) => list.reduce((a, c) => a + (c[f] ?? 0), 0) / list.length;
    const s = el('div', 'stat');
    s.append(el('dt', null, `${src} · in top ${design.all.length}`));
    s.append(el('dd', null, String(list.length)));
    dl.append(s);
    const s2 = el('div', 'stat');
    s2.append(el('dt', null, `${src} mean identity`));
    s2.append(el('dd', null, mean('max_identity_to_training').toFixed(3)));
    dl.append(s2);
  }
  host.append(dl);
}

function renderCandidates() {
  const tb = $('cand-rows');
  tb.replaceChildren();
  let rows = design.all.filter(
    (c) => design.filter === 'all' || c.source === design.filter);

  const key = design.sort;
  rows = rows.slice().sort((a, b) => {
    if (key === 'rank') return (a.rank ?? 0) - (b.rank ?? 0);
    // identity sorts ascending (most novel first); everything else descending.
    if (key === 'max_identity_to_training') return (a[key] ?? 1) - (b[key] ?? 1);
    return (b[key] ?? 0) - (a[key] ?? 0);
  });

  for (const c of rows) {
    const tr = el('tr');
    tr.append(el('td', null, String(c.rank ?? '')));
    tr.append(el('td', 'seq', c.sequence));
    tr.append(el('td', null, c.source === 'evolutionary' ? 'evo' : c.source));
    tr.append(el('td', 'num', fmt(c.classifier_score, 3)));
    tr.append(el('td', 'num', fmt(c.net_charge, 1)));
    tr.append(el('td', 'num', fmt(c.gravy, 2)));
    tr.append(el('td', 'num', String(c.length ?? '')));
    tr.append(el('td', 'num', fmt(c.max_identity_to_training, 3)));
    tr.append(el('td', 'num', fmt(c.hemolysis_proxy_UNVALIDATED, 3)));
    tr.style.cursor = 'pointer';
    tr.title = `Show ${c.sequence}`;
    tr.addEventListener('click', () => {
      for (const o of tb.querySelectorAll('tr')) o.classList.remove('best');
      tr.classList.add('best');
      showCandidate(c);
    });
    tb.append(tr);
  }
  if (!rows.length) {
    const tr = el('tr');
    const td = el('td', null, 'No candidates from this generator.');
    td.colSpan = 9;
    tr.append(td);
    tb.append(tr);
  } else {
    showCandidate(rows[0]);
    tb.querySelector('tr')?.classList.add('best');
  }
}

function showCandidate(c) {
  const host = $('wheel');
  host.replaceChildren();
  const { svg, muH } = helicalWheel(c.sequence);
  host.append(svg);

  $('wheel-seq').textContent = c.sequence;
  const dl = el('dl', 'stats');
  // These two are different quantities and are labelled as such. The wheel sums
  // the whole peptide, because that is what it draws; descriptors.py reports the
  // maximum over sliding 11-residue windows, which is the Eisenberg convention
  // and is almost always the larger number. Calling both "muH" would look like
  // one of them was wrong.
  const stats = [
    ['μH · whole peptide', muH.toFixed(3)],
    ['μH · best 11-window', fmt(c.hydrophobic_moment, 3)],
    ['net charge', fmt(c.net_charge, 1)],
    ['pI', fmt(c.isoelectric_point, 2)],
    ['identity → train', fmt(c.max_identity_to_training, 3)],
    ['generator', c.source === 'evolutionary' ? 'evolutionary' : c.source],
  ];
  for (const [k, v] of stats) {
    const s = el('div', 'stat');
    s.append(el('dt', null, k), el('dd', null, String(v)));
    dl.append(s);
  }
  $('wheel-stats').replaceChildren(dl);

  $('wheel-nearest').textContent = c.nearest_training_amp || '—';

  const btn = $('wheel-predict');
  btn.onclick = () => {
    setSequence(c.sequence);
    selectTab('predict');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };
}

/* ----------------------------------------------------------- model cards */

async function loadCards() {
  try {
    const r = await fetch('./fixtures/model_cards.json');
    if (!r.ok) return;
    state.cards = await r.json();
  } catch { /* offline: the cards section simply stays hidden */ }
  if (!state.cards) return;

  const host = $('cards');
  host.replaceChildren();
  for (const card of state.cards.tasks) {
    const c = el('section', 'card');
    const h = el('h2', null, card.task);
    h.append(el('span', 'q', `  ·  ${card.run_id}`));
    c.append(h);

    const t = el('table');
    const thead = el('thead');
    const hr = el('tr');
    for (const th of ['features', 'model', card.metric_label, 'random split', 'gap']) hr.append(el('th', null, th));
    thead.append(hr);
    const tb = el('tbody');
    for (const row of card.rows) {
      const tr = el('tr', row.best ? 'best' : null);
      tr.append(el('td', null, row.features));
      tr.append(el('td', null, row.model));
      tr.append(el('td', 'num', row.cluster.toFixed(4)));
      tr.append(el('td', 'num', row.random.toFixed(4)));
      tr.append(el('td', 'num', (row.random - row.cluster >= 0 ? '+' : '') + (row.random - row.cluster).toFixed(4)));
      tb.append(tr);
    }
    t.append(thead, tb);
    c.append(t);
    c.append(el('p', 'hint', card.note));
    host.append(c);
  }
  $('cards-intro').textContent = state.cards.intro;
}

/* -------------------------------------------------------------- plumbing */

function setSequence(raw) {
  const seq = cleanSeq(raw);
  state.sequence = seq;
  state.selected = -1;
  const ta = $('seq');
  if (ta.value !== raw) ta.value = raw;

  const bad = illegalResidues(seq);
  ta.classList.toggle('bad', bad.length > 0);
  $('seq-note').textContent = !seq
    ? 'Paste or type a sequence. Descriptors update as you type.'
    : bad.length
      ? `Non-standard residues: ${bad.join(', ')}. The API rejects these with HTTP 422.`
      : `${seq.length} residues.`;

  renderDescriptors($('descriptors'), describe(seq));
  $('predict-btn').disabled = !seq || bad.length > 0;
  if (!state.saliency.length) paintRibbon($('p-ribbon'), seq, null, 'saliency');
}

const TABS = ['predict', 'design', 'explore', 'models'];

function selectTab(name, { updateHash = true } = {}) {
  if (!TABS.includes(name)) name = 'predict';
  for (const b of document.querySelectorAll('.tabs button')) {
    b.setAttribute('aria-selected', String(b.dataset.tab === name));
  }
  for (const p of document.querySelectorAll('.pane')) {
    p.classList.toggle('on', p.dataset.pane === name);
  }
  // 3Dmol sizes its canvas to the container, and a container that was
  // display:none measured zero, so the viewer must be told to re-measure
  // whenever this pane becomes visible.
  if (name === 'explore' && state.viewer) state.viewer.resize();
  if (updateHash && currentRoute().tab !== name) {
    history.replaceState(null, '', '#' + name);
  }
}

/* Deep links: #design, #explore/1CRN, #predict/GIGKFLHSAKKFGKAFVGEIMNS.
 *
 * Worth having for its own sake -- a structure or a sequence someone is
 * looking at should be a link they can send -- and it is also what lets the
 * README screenshots be captured from the real site by a headless browser,
 * which can open a URL but cannot click a tab. */
function currentRoute() {
  const raw = decodeURIComponent((location.hash || '').replace(/^#/, ''));
  const [tab, ...rest] = raw.split('/');
  return { tab: TABS.includes(tab) ? tab : null, arg: rest.join('/') || null };
}

function applyRoute() {
  const { tab, arg } = currentRoute();
  selectTab(tab || 'predict', { updateHash: false });
  if (!arg) return;
  if (tab === 'explore') {
    const field = $('query');
    if (field) field.value = arg;
    loadStructure(arg);
  } else if (tab === 'predict') {
    setSequence(arg);
  }
}

async function refreshStatus() {
  const dot = $('api-dot');
  const text = $('api-text');
  if (isFileProtocol()) {
    dot.className = 'dot off';
    text.textContent = 'file:// — serve over http';
    return;
  }
  // probe() returns {up, reason}, not a boolean. Destructure it: an object is
  // always truthy, so `if (await probe())` reported "API connected" even while
  // the console was logging ERR_CONNECTION_REFUSED.
  const { up, reason } = await probe();
  state.apiLive = up;
  dot.className = 'dot ' + (up ? 'live' : 'off');
  text.textContent = up ? 'API connected' : 'API offline — descriptors only';
  text.title = up ? '' : (reason || '');
}

function boot() {
  window.__biofoldBooted = true;

  for (const b of document.querySelectorAll('.tabs button')) {
    b.addEventListener('click', () => selectTab(b.dataset.tab));
  }
  $('seq').addEventListener('input', (e) => setSequence(e.target.value));
  for (const b of document.querySelectorAll('[data-seq]')) {
    b.addEventListener('click', () => setSequence(b.dataset.seq));
  }
  $('predict-btn').addEventListener('click', runPrediction);

  const sel = $('scheme');
  for (const [id, s] of Object.entries(SCHEMES)) {
    const o = el('option', null, s.label || id);
    o.value = id;
    sel.append(o);
  }
  sel.addEventListener('change', applyScheme);

  $('explore-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const q = $('query').value.trim();
    if (q) loadStructure(q);
  });
  for (const b of document.querySelectorAll('[data-example]')) {
    b.addEventListener('click', () => {
      $('query').value = b.dataset.example;
      loadStructure(b.dataset.example);
    });
  }

  for (const b of document.querySelectorAll('[data-filter]')) {
    b.addEventListener('click', () => {
      design.filter = b.dataset.filter;
      for (const o of document.querySelectorAll('[data-filter]')) {
        o.setAttribute('aria-pressed', String(o === b));
        o.style.color = o === b ? 'var(--accent)' : '';
        o.style.borderColor = o === b ? 'var(--accent-dim)' : '';
      }
      renderCandidates();
    });
  }
  $('sort-by').addEventListener('change', (e) => {
    design.sort = e.target.value;
    renderCandidates();
  });

  setSequence('GIGKFLHSAKKFGKAFVGEIMNS');
  refreshStatus();
  loadCards();
  loadCandidates();
  applyRoute();
  window.addEventListener('hashchange', applyRoute);
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
