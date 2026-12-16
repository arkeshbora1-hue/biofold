// structure.js — thin wrapper over 3Dmol.js: loading, representation, per-residue coloring.
//
// 3Dmol is loaded as a classic script in index.html (it is a UMD bundle, not an ES
// module) and reached here through the global `$3Dmol`.
// Verified CDN: https://cdn.jsdelivr.net/npm/3dmol@2/build/3Dmol-min.js (HTTP 200,
// application/javascript, 537792 bytes).

import { THREE_TO_ONE, KYTE_DOOLITTLE, CHARGE_PH7 } from './sources.js';
import { THEME, colorFor } from './palettes.js';

/** Scheme definitions: how to get a value per residue, its ramp, domain and units. */
export const SCHEMES = {
  plddt: {
    id: 'plddt',
    label: 'pLDDT (AlphaFold confidence)',
    ramp: 'plddtBands',
    domain: [0, 100],
    unit: 'pLDDT',
    needs: 'bfactor',
    note: 'Read from the B-factor column of AlphaFold model files.',
  },
  bfactor: {
    id: 'bfactor',
    label: 'B-factor (crystallographic)',
    ramp: 'cividis',
    domain: null, // computed from the model
    unit: 'Å²',
    needs: 'bfactor',
    note: 'Temperature factor as deposited. Domain is auto-scaled to this entry.',
  },
  hydrophobicity: {
    id: 'hydrophobicity',
    label: 'Hydrophobicity (Kyte-Doolittle)',
    ramp: 'viridis',
    domain: [-4.5, 4.5],
    unit: 'KD index (dimensionless)',
    needs: 'sequence',
    note: 'Kyte & Doolittle 1982 hydropathy index, per residue, computed in-browser.',
  },
  charge: {
    id: 'charge',
    label: 'Net charge at pH 7',
    ramp: 'blueOrange',
    domain: [-1, 1],
    unit: 'e (elementary charge)',
    needs: 'sequence',
    note: 'Side-chain charge at pH 7.0. His counted as +0.1 (pKa ≈ 6.0).',
  },
  saliency: {
    id: 'saliency',
    label: 'Model stability saliency',
    ramp: 'viridis',
    domain: null,
    unit: 'saliency (arbitrary units)',
    needs: 'api',
    note: 'Per-residue values from the prediction API, or the bundled fixture.',
  },
};

export const REPRESENTATIONS = ['cartoon', 'surface', 'stick', 'sphere'];

/**
 * Compute the value of a scheme for every residue in a list. Works with or
 * without a 3D model, so a pasted sequence can drive the ribbon on its own.
 *
 * @param {Array<{key:string, chain:string, resi:number, one:string, b:number|null}>} residues
 * @param {string} schemeId
 * @param {number[]} saliency per-residue values, aligned to the first chain
 * @returns {{values: Map<string, number|null>, domain: [number, number]}}
 */
export function computeResidueValues(residues, schemeId, saliency = []) {
  const scheme = SCHEMES[schemeId];
  const values = new Map();
  if (!scheme) return { values, domain: [0, 1] };

  // Saliency arrays are 1:1 with the sequence of the first chain.
  const firstChain = residues.length ? residues[0].chain : null;
  const indexInChain = new Map();
  let i = 0;
  for (const r of residues) {
    if (r.chain === firstChain) indexInChain.set(r.key, i++);
  }

  for (const r of residues) {
    let v = null;
    switch (schemeId) {
      case 'plddt':
      case 'bfactor':
        v = r.b;
        break;
      case 'hydrophobicity':
        v = KYTE_DOOLITTLE[r.one] ?? null;
        break;
      case 'charge':
        v = CHARGE_PH7[r.one] ?? null;
        break;
      case 'saliency': {
        const idx = indexInChain.get(r.key);
        v = idx === undefined ? null : saliency[idx] ?? null;
        break;
      }
    }
    values.set(r.key, v);
  }

  let domain = scheme.domain;
  if (!domain) {
    const nums = Array.from(values.values()).filter(
      (v) => typeof v === 'number' && isFinite(v)
    );
    domain = nums.length ? [Math.min(...nums), Math.max(...nums)] : [0, 1];
    if (domain[0] === domain[1]) domain = [domain[0], domain[0] + 1];
  }
  return { values, domain };
}

export class StructureViewer {
  /**
   * @param {HTMLElement} el container
   */
  constructor(el) {
    if (typeof window.$3Dmol === 'undefined') {
      throw new Error(
        '3Dmol.js did not load. Check the network tab for ' +
          'https://cdn.jsdelivr.net/npm/3dmol@2/build/3Dmol-min.js'
      );
    }
    this.el = el;
    this.viewer = window.$3Dmol.createViewer(el, {
      backgroundColor: THEME.bg,
      antialias: true,
    });
    this.model = null;
    /** @type {Array<{key:string, chain:string, resi:number, resn:string, one:string, b:number}>} */
    this.residues = [];
    this.representation = 'cartoon';
    this.colorMap = new Map(); // "chain:resi" -> hex
    this.selectedKey = null;
    this.onHoverResidue = null;
    this._surfaceIds = [];
  }

  /** Load PDB text, rebuild the residue index. Returns the residue list. */
  load(pdbText) {
    this.viewer.removeAllModels();
    this.viewer.removeAllSurfaces();
    this.viewer.removeAllLabels();
    this._surfaceIds = [];
    this.selectedKey = null;

    this.model = this.viewer.addModel(pdbText, 'pdb');
    this.residues = this._indexResidues();
    this._installHover();
    return this.residues;
  }

  _indexResidues() {
    const atoms = this.model.selectedAtoms({});
    const seen = new Map();
    for (const a of atoms) {
      // Only polymer residues go in the ribbon; waters/ligands are rendered but
      // are not sequence positions.
      const one = THREE_TO_ONE[(a.resn || '').toUpperCase()];
      if (!one) continue;
      const chain = a.chain || 'A';
      const key = `${chain}:${a.resi}`;
      if (seen.has(key)) continue;
      seen.set(key, {
        key,
        chain,
        resi: a.resi,
        resn: (a.resn || '').toUpperCase(),
        one,
        b: typeof a.b === 'number' ? a.b : null,
      });
    }
    return Array.from(seen.values());
  }

  /** Residues of one chain in sequence order. */
  chains() {
    const out = [];
    for (const r of this.residues) if (!out.includes(r.chain)) out.push(r.chain);
    return out;
  }

  /**
   * Compute the value of a scheme for every residue.
   * @param {string} schemeId
   * @param {number[]} saliency per-residue values aligned to the first chain
   * @returns {{values: Map<string, number|null>, domain: [number, number]}}
   */
  computeValues(schemeId, saliency = []) {
    return computeResidueValues(this.residues, schemeId, saliency);
  }

  /** Install the color map used by the render callbacks. */
  setColors(schemeId, values, domain) {
    const ramp = SCHEMES[schemeId]?.ramp || 'viridis';
    this.colorMap = new Map();
    for (const [key, v] of values) {
      this.colorMap.set(key, colorFor(ramp, v, domain[0], domain[1]));
    }
  }

  _colorFunc = (atom) => {
    const hex = this.colorMap.get(`${atom.chain || 'A'}:${atom.resi}`);
    return hex || THEME.missing;
  };

  setRepresentation(rep) {
    if (REPRESENTATIONS.includes(rep)) this.representation = rep;
  }

  /** Apply representation + colors and render. Surfaces are rebuilt only here. */
  render() {
    if (!this.model) return;
    const cf = this._colorFunc;
    this.viewer.setStyle({}, {});
    this.viewer.removeAllSurfaces();
    this._surfaceIds = [];

    switch (this.representation) {
      case 'cartoon':
        this.viewer.setStyle({}, { cartoon: { colorfunc: cf } });
        // Ligands and ions have no cartoon trace; show them as sticks so they
        // are not silently invisible.
        this.viewer.setStyle({ hetflag: true }, { stick: { colorfunc: cf, radius: 0.15 } });
        break;
      case 'stick':
        this.viewer.setStyle({}, { stick: { colorfunc: cf, radius: 0.18 } });
        break;
      case 'sphere':
        this.viewer.setStyle({}, { sphere: { colorfunc: cf, scale: 0.3 } });
        break;
      case 'surface':
        this.viewer.setStyle({}, { cartoon: { colorfunc: cf, opacity: 0.6 } });
        this.viewer.addSurface(window.$3Dmol.SurfaceType.VDW, {
          opacity: 0.85,
          colorfunc: cf,
        });
        break;
    }

    if (this.selectedKey) this._styleSelection();
    this.viewer.render();
  }

  _styleSelection() {
    const [chain, resi] = this.selectedKey.split(':');
    this.viewer.addStyle(
      { chain, resi: parseInt(resi, 10) },
      { stick: { color: THEME.text, radius: 0.35 } }
    );
  }

  zoomToFit() {
    this.viewer.zoomTo();
    this.viewer.render();
  }

  /** Select a residue, restyle it and fly the camera to it. */
  selectResidue(key, { zoom = true } = {}) {
    this.selectedKey = key;
    this.render();
    if (zoom && key) {
      const [chain, resi] = key.split(':');
      this.viewer.zoomTo({ chain, resi: parseInt(resi, 10) }, 600);
    }
  }

  clearSelection() {
    this.selectedKey = null;
    this.render();
  }

  _installHover() {
    const viewer = this.viewer;
    viewer.setHoverDuration(60);
    viewer.setHoverable(
      {},
      true,
      (atom) => {
        if (!atom) return;
        const key = `${atom.chain || 'A'}:${atom.resi}`;
        const res = this.residues.find((r) => r.key === key);
        if (this.onHoverResidue) this.onHoverResidue(res || null, atom);
      },
      () => {
        if (this.onHoverResidue) this.onHoverResidue(null, null);
      }
    );
  }

  resize() {
    if (this.viewer) this.viewer.resize();
  }
}
