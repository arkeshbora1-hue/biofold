// sources.js — resolve user input to a structure, fetching from RCSB / AlphaFold / UniProt.
//
// Verified endpoints (fetched 2026-12-15, see web/README.md):
//   https://files.rcsb.org/download/{PDBID}.pdb            -> 200 text/plain
//   https://alphafold.ebi.ac.uk/api/prediction/{ACC}       -> 200 application/json (array)
//   https://rest.uniprot.org/uniprotkb/{ACC}.fasta         -> 200 text/plain

const RCSB_PDB = (id) => `https://files.rcsb.org/download/${id}.pdb`;
const AF_API = (acc) => `https://alphafold.ebi.ac.uk/api/prediction/${acc}`;
const UNIPROT_FASTA = (acc) => `https://rest.uniprot.org/uniprotkb/${acc}.fasta`;

/** Three-letter -> one-letter codes for the standard 20 plus common variants. */
export const THREE_TO_ONE = {
  ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C', GLN: 'Q', GLU: 'E',
  GLY: 'G', HIS: 'H', ILE: 'I', LEU: 'L', LYS: 'K', MET: 'M', PHE: 'F',
  PRO: 'P', SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V',
  MSE: 'M', SEC: 'U', PYL: 'O', HSD: 'H', HSE: 'H', HSP: 'H',
};

export const ONE_LETTER = 'ACDEFGHIKLMNPQRSTVWY';

/**
 * Kyte-Doolittle hydropathy index. Source values, dimensionless, range -4.5..4.5.
 * Kyte J, Doolittle RF (1982) J Mol Biol 157:105-132.
 */
export const KYTE_DOOLITTLE = {
  A: 1.8, R: -4.5, N: -3.5, D: -3.5, C: 2.5, Q: -3.5, E: -3.5, G: -0.4,
  H: -3.2, I: 4.5, L: 3.8, K: -3.9, M: 1.9, F: 2.8, P: -1.6, S: -0.8,
  T: -0.7, W: -0.9, Y: -1.3, V: 4.2,
};

/**
 * Net side-chain charge at pH 7.0, in elementary charge units.
 * His is partially protonated at pH 7 (pKa ~6.0), approximated as +0.1.
 */
export const CHARGE_PH7 = {
  A: 0, R: 1, N: 0, D: -1, C: 0, Q: 0, E: -1, G: 0, H: 0.1, I: 0,
  L: 0, K: 1, M: 0, F: 0, P: 0, S: 0, T: 0, W: 0, Y: 0, V: 0,
};

export class SourceError extends Error {}

const PDB_ID_RE = /^[0-9][A-Za-z0-9]{3}$/;
// UniProtKB accession pattern (official regex from UniProt).
const UNIPROT_RE =
  /^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$/;

/**
 * Decide what the user typed.
 * @returns {{kind: 'pdb'|'uniprot'|'sequence'|'unknown', value: string, reason?: string}}
 */
export function detectInput(rawInput) {
  const raw = (rawInput || '').trim();
  if (!raw) return { kind: 'unknown', value: '', reason: 'Nothing entered.' };

  // A FASTA block or anything with whitespace/newlines is treated as a sequence.
  const looksMultiline = /[\s>]/.test(raw);
  const compact = raw.replace(/^>[^\n]*\n?/, '').replace(/[\s\d]/g, '').toUpperCase();

  if (!looksMultiline) {
    const up = raw.toUpperCase();
    if (PDB_ID_RE.test(raw)) return { kind: 'pdb', value: up };
    if (UNIPROT_RE.test(up)) return { kind: 'uniprot', value: up };
  }

  if (compact.length >= 10 && isProteinSequence(compact)) {
    return { kind: 'sequence', value: compact };
  }

  return {
    kind: 'unknown',
    value: raw,
    reason:
      'Not a 4-character PDB ID (e.g. 1CRN), a UniProt accession (e.g. P69905), ' +
      'or an amino-acid sequence of 10+ residues.',
  };
}

function isProteinSequence(s) {
  if (!s.length) return false;
  let known = 0;
  for (const ch of s) {
    if (ONE_LETTER.includes(ch)) known++;
    else if (!'BXZUO*-'.includes(ch)) return false;
  }
  return known / s.length >= 0.9;
}

async function fetchText(url, what) {
  let res;
  try {
    res = await fetch(url);
  } catch (err) {
    throw new SourceError(
      `Could not reach ${what}. ${
        location.protocol === 'file:'
          ? 'The page is open over file:// — the browser may be blocking cross-origin requests. Serve it with "python -m http.server" instead.'
          : 'Network request failed: ' + err.message
      }`
    );
  }
  if (!res.ok) {
    throw new SourceError(`${what} returned HTTP ${res.status} for ${url}`);
  }
  return res.text();
}

/** Fetch an experimental structure from RCSB. */
export async function fetchRCSB(pdbId) {
  const id = pdbId.toUpperCase();
  const text = await fetchText(RCSB_PDB(id), `RCSB entry ${id}`);
  if (!/^(HEADER|ATOM|HETATM|REMARK|TITLE)/m.test(text)) {
    throw new SourceError(`RCSB returned something that is not a PDB file for ${id}.`);
  }
  return {
    kind: 'pdb',
    id,
    format: 'pdb',
    data: text,
    bfactorMeaning: 'bfactor',
    title: `RCSB PDB ${id}`,
    sourceUrl: RCSB_PDB(id),
    meta: {},
  };
}

/**
 * Fetch an AlphaFold model. Never hardcodes a model version: it asks the
 * prediction API and prefers the `pdbUrl` field it returns, falling back to
 * composing the filename from `latestVersion`.
 */
export async function fetchAlphaFold(accession) {
  const acc = accession.toUpperCase();
  const raw = await fetchText(AF_API(acc), `AlphaFold API for ${acc}`);
  let entries;
  try {
    entries = JSON.parse(raw);
  } catch {
    throw new SourceError(`AlphaFold API returned non-JSON for ${acc}.`);
  }
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new SourceError(`AlphaFold has no prediction for ${acc}.`);
  }
  const entry = entries[0];
  const version = entry.latestVersion;
  const url =
    entry.pdbUrl ||
    (version
      ? `https://alphafold.ebi.ac.uk/files/AF-${acc}-F1-model_v${version}.pdb`
      : null);
  if (!url) {
    throw new SourceError(
      `AlphaFold prediction for ${acc} carried neither pdbUrl nor latestVersion.`
    );
  }
  const text = await fetchText(url, `AlphaFold model file for ${acc}`);
  return {
    kind: 'alphafold',
    id: acc,
    format: 'pdb',
    data: text,
    bfactorMeaning: 'plddt',
    title: `${entry.uniprotDescription || acc} — AlphaFold model v${version ?? '?'}`,
    sourceUrl: url,
    meta: {
      latestVersion: version,
      globalMetricValue: entry.globalMetricValue,
      sequence: entry.sequence || entry.uniprotSequence || '',
      organism: entry.organismScientificName,
      gene: entry.gene,
      uniprotId: entry.uniprotId,
    },
  };
}

/** Fetch a UniProt FASTA sequence (used when no structure is wanted/available). */
export async function fetchUniProtSequence(accession) {
  const acc = accession.toUpperCase();
  const fasta = await fetchText(UNIPROT_FASTA(acc), `UniProt FASTA for ${acc}`);
  const seq = fasta
    .split('\n')
    .filter((l) => l && !l.startsWith('>'))
    .join('')
    .replace(/\s/g, '')
    .toUpperCase();
  if (!seq) throw new SourceError(`UniProt returned an empty sequence for ${acc}.`);
  return seq;
}

/**
 * Resolve any accepted input to a loadable record.
 * A bare sequence has no 3D coordinates — it is returned as kind 'sequence'
 * and the app shows the ribbon and prediction panel only.
 */
export async function resolveInput(rawInput) {
  const det = detectInput(rawInput);
  switch (det.kind) {
    case 'pdb':
      return fetchRCSB(det.value);
    case 'uniprot':
      return fetchAlphaFold(det.value);
    case 'sequence':
      return {
        kind: 'sequence',
        id: 'pasted sequence',
        format: null,
        data: null,
        bfactorMeaning: null,
        title: `Pasted sequence (${det.value.length} residues)`,
        sourceUrl: null,
        meta: { sequence: det.value },
      };
    default:
      throw new SourceError(det.reason || 'Unrecognised input.');
  }
}
