// palettes.js — colorblind-safe color ramps, defined as data.
// No red-green ramps anywhere. Sequential: viridis / cividis.
// Divergent: blue-orange (safe for deuteranopia/protanopia/tritanopia).

/** Ramp stop lists. Each is an ordered array of [r,g,b] 0-255, evenly spaced over [0,1]. */
export const RAMPS = {
  viridis: {
    id: 'viridis',
    label: 'Viridis',
    kind: 'sequential',
    stops: [
      [68, 1, 84], [71, 24, 106], [71, 45, 123], [66, 64, 134],
      [59, 82, 139], [50, 100, 142], [44, 114, 142], [38, 130, 142],
      [33, 145, 140], [31, 159, 136], [40, 174, 128], [63, 188, 115],
      [94, 201, 98], [132, 212, 75], [173, 220, 48], [216, 226, 25],
      [253, 231, 37],
    ],
  },
  cividis: {
    id: 'cividis',
    label: 'Cividis',
    kind: 'sequential',
    stops: [
      [0, 32, 76], [0, 42, 102], [0, 52, 110], [39, 63, 108],
      [60, 74, 107], [76, 85, 107], [91, 95, 109], [104, 106, 112],
      [117, 117, 117], [131, 129, 120], [146, 140, 120], [161, 152, 118],
      [176, 165, 114], [192, 177, 107], [209, 191, 98], [225, 204, 85],
      [253, 231, 55],
    ],
  },
  blueOrange: {
    id: 'blueOrange',
    label: 'Blue-Orange divergent',
    kind: 'divergent',
    stops: [
      [5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222],
      [209, 229, 240], [247, 247, 247], [253, 224, 190], [253, 184, 99],
      [224, 130, 20], [179, 88, 6], [127, 59, 8],
    ],
  },
  // Discrete, categorical-but-ordered ramp used for the AlphaFold pLDDT
  // confidence bands. Deliberately the official AF band colors' hues remapped
  // onto a blue->yellow progression (no red/green pair).
  plddtBands: {
    id: 'plddtBands',
    label: 'pLDDT confidence bands',
    kind: 'banded',
    bands: [
      { min: 0, max: 50, color: [237, 139, 38], label: 'Very low (<50)' },
      { min: 50, max: 70, color: [240, 210, 95], label: 'Low (50-70)' },
      { min: 70, max: 90, color: [101, 203, 243], label: 'Confident (70-90)' },
      { min: 90, max: 100, color: [0, 83, 214], label: 'Very high (>90)' },
    ],
  },
};

/** UI chrome colors, kept here so the CSS and the canvas/legend agree. */
export const THEME = {
  bg: '#0d1117',
  bgRaised: '#161b22',
  bgInset: '#010409',
  border: '#30363d',
  text: '#e6edf3',
  textDim: '#8b949e',
  accent: '#58a6ff',
  warn: '#d29922',
  warnBg: '#2b2111',
  missing: '#484f58',
};

function clamp01(t) {
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

/** Sample a stop array at t in [0,1], linearly interpolated. Returns [r,g,b]. */
export function sampleStops(stops, t) {
  t = clamp01(t);
  const n = stops.length - 1;
  const x = t * n;
  const i = Math.min(Math.floor(x), n - 1);
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

export function rgbToHex(rgb) {
  return '#' + rgb.map((c) => c.toString(16).padStart(2, '0')).join('');
}

/**
 * Resolve a value to a hex color for a named ramp.
 * @param {string} rampId key of RAMPS
 * @param {number} value raw value
 * @param {number} min domain minimum
 * @param {number} max domain maximum
 */
export function colorFor(rampId, value, min, max) {
  const ramp = RAMPS[rampId];
  if (!ramp) return THEME.missing;
  if (value === null || value === undefined || Number.isNaN(value)) return THEME.missing;

  if (ramp.kind === 'banded') {
    for (const band of ramp.bands) {
      if (value >= band.min && (value < band.max || band.max === 100)) {
        return rgbToHex(band.color);
      }
    }
    return THEME.missing;
  }

  const span = max - min;
  const t = span === 0 ? 0.5 : (value - min) / span;
  return rgbToHex(sampleStops(ramp.stops, t));
}

/**
 * Build the N swatches a legend needs.
 * @returns {Array<{color: string, label: string|null}>}
 */
export function legendSwatches(rampId, min, max, steps = 24) {
  const ramp = RAMPS[rampId];
  if (!ramp) return [];
  if (ramp.kind === 'banded') {
    return ramp.bands.map((b) => ({ color: rgbToHex(b.color), label: b.label }));
  }
  const out = [];
  for (let i = 0; i < steps; i++) {
    const t = steps === 1 ? 0.5 : i / (steps - 1);
    out.push({ color: rgbToHex(sampleStops(ramp.stops, t)), label: null });
  }
  return out;
}
