// api.js — client for the local FastAPI prediction service, with graceful degradation.
//
// NOTE (honesty): the live service was NOT running when this file was written, so the
// response shape below is taken from the specification, not from an observed response.
// Anything unexpected is tolerated: missing fields degrade, they do not throw.

const API_BASE = 'http://127.0.0.1:8000';

export const ENDPOINTS = {
  thermostability: `${API_BASE}/predict/thermostability`,
  amp: `${API_BASE}/predict/amp`,
};

const FIXTURE_URL = './fixtures/predictions_P69905.json';

export const isFileProtocol = () => location.protocol === 'file:';

/** Normalise whatever came back into the documented shape, filling gaps. */
function normalise(raw, fallbackModel) {
  const obj = raw && typeof raw === 'object' ? raw : {};
  const perResidue = Array.isArray(obj.per_residue)
    ? obj.per_residue.map((v) => (typeof v === 'number' && isFinite(v) ? v : null))
    : [];
  return {
    prediction: typeof obj.prediction === 'number' ? obj.prediction : null,
    unit: typeof obj.unit === 'string' ? obj.unit : '',
    per_residue: perResidue,
    model: typeof obj.model === 'string' ? obj.model : fallbackModel,
    caveats: Array.isArray(obj.caveats) ? obj.caveats.filter((c) => typeof c === 'string') : [],
  };
}

async function postJSON(url, body, timeoutMs = 20000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    });
    if (!res.ok) {
      const err = new Error(`HTTP ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Why the API could not be used — phrased for the banner.
 * Distinguishes the file:// case, because a browser on file:// has a null origin
 * and most CORS setups reject it outright; that looks identical to "server down"
 * from inside fetch(), so we say both possibilities.
 */
function describeFailure(err) {
  if (err && err.name === 'AbortError') {
    return 'Prediction API timed out — showing bundled fixture data';
  }
  if (err && typeof err.status === 'number') {
    return `Prediction API returned HTTP ${err.status} — showing bundled fixture data`;
  }
  if (isFileProtocol()) {
    return (
      'Page opened from file:// — the browser blocks requests to 127.0.0.1 from a ' +
      'null origin (CORS). Showing bundled fixture data. Serve with ' +
      '"python -m http.server" to reach the API.'
    );
  }
  return 'Prediction API not running — showing bundled fixture data';
}

let fixtureCache = null;

/**
 * Load the bundled fixture. Over file:// even this fetch can be blocked by
 * Chrome's local-file policy; that is reported rather than swallowed.
 */
export async function loadFixture() {
  if (fixtureCache) return fixtureCache;
  try {
    const res = await fetch(FIXTURE_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    fixtureCache = await res.json();
    return fixtureCache;
  } catch (err) {
    const extra = isFileProtocol()
      ? ' Chrome blocks fetching bundled JSON over file:// — use "python -m http.server", or open this in Firefox.'
      : '';
    throw new Error(`Could not load bundled fixture data.${extra}`);
  }
}

/**
 * Call both prediction endpoints. NEVER rejects for a network reason: on failure
 * it returns fixture-backed results plus a `degraded` reason for the banner.
 *
 * @param {string} sequence one-letter amino-acid sequence
 * @returns {Promise<{degraded: boolean, reason: string|null, thermostability: object|null,
 *                    amp: object|null, saliency: number[], saliencySource: string}>}
 */
export async function predict(sequence) {
  const body = { sequence };

  if (isFileProtocol()) {
    return withFixture(describeFailure(null));
  }

  const [thermo, amp] = await Promise.allSettled([
    postJSON(ENDPOINTS.thermostability, body),
    postJSON(ENDPOINTS.amp, body),
  ]);

  if (thermo.status === 'rejected' && amp.status === 'rejected') {
    return withFixture(describeFailure(thermo.reason));
  }

  const thermoVal = thermo.status === 'fulfilled' ? normalise(thermo.value, 'thermostability') : null;
  const ampVal = amp.status === 'fulfilled' ? normalise(amp.value, 'amp') : null;

  // Saliency is painted from whichever endpoint supplied per-residue values.
  const perRes =
    (thermoVal && thermoVal.per_residue.length ? thermoVal.per_residue : null) ||
    (ampVal && ampVal.per_residue.length ? ampVal.per_residue : null) ||
    [];

  const partial = thermo.status === 'rejected' || amp.status === 'rejected';
  return {
    degraded: partial,
    reason: partial
      ? `One prediction endpoint failed (${
          thermo.status === 'rejected' ? 'thermostability' : 'amp'
        }) — the other returned normally`
      : null,
    thermostability: thermoVal,
    amp: ampVal,
    saliency: perRes,
    saliencySource: perRes.length ? 'live API' : 'none',
  };
}

async function withFixture(reason) {
  try {
    const fx = await loadFixture();
    const thermo = normalise(fx.thermostability, 'fixture/thermostability');
    const amp = normalise(fx.amp, 'fixture/amp');
    return {
      degraded: true,
      reason,
      thermostability: thermo,
      amp,
      saliency: thermo.per_residue.length ? thermo.per_residue : amp.per_residue,
      saliencySource: `bundled fixture (${fx.accession || 'unknown'})`,
    };
  } catch (err) {
    return {
      degraded: true,
      reason: `${reason} — ${err.message}`,
      thermostability: null,
      amp: null,
      saliency: [],
      saliencySource: 'none',
    };
  }
}

/** Cheap liveness probe used to decide whether to show the banner up front. */
export async function probe() {
  if (isFileProtocol()) return { up: false, reason: describeFailure(null) };
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 2500);
    await fetch(ENDPOINTS.thermostability, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sequence: 'AAAAAAAAAA' }),
      signal: ctrl.signal,
    });
    clearTimeout(t);
    return { up: true, reason: null };
  } catch (err) {
    return { up: false, reason: describeFailure(err) };
  }
}
