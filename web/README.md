# BioFold web — protein structure explorer

A static, no-build browser app: plain HTML, CSS and ES modules. No bundler, no npm,
no install step.

## How to open it

```
cd web
python -m http.server 8000
# then open http://localhost:8000/
```

**`file://` does not work, and this is not a bug in the app.** Browsers refuse to load
`<script type="module">` over `file://` — the module fetch has a null origin and fails
the CORS check. Chrome, Edge and Firefox all block it. The page detects this case and
shows a red banner telling you to use `python -m http.server` instead of sitting there
silently dead. Everything else about the app is dependency-free; it just needs an
HTTP origin.

Deep link: `http://localhost:8000/?q=1CRN` loads an entry on page load.

## What you can enter

| Input | Example | Resolves to |
| --- | --- | --- |
| 4-character PDB ID | `1CRN`, `4HHB` | experimental structure from RCSB |
| UniProt accession | `P69905` | latest AlphaFold model |
| Amino-acid sequence (10+ residues, FASTA header optional) | `MVLSPADK…` | ribbon + predictions only, no 3D coordinates |

Anything else produces an explicit error banner naming the three accepted forms. A failed
load never blanks the page — whatever was loaded before stays on screen.

## What works offline / without the API

- **3D rendering requires network** for the 3Dmol.js CDN script, and structure loading
  requires network for RCSB / AlphaFold. There is no bundled copy of either.
- **The prediction API is optional.** The Predict panel POSTs
  `{"sequence": "..."}` to `http://127.0.0.1:8000/predict/thermostability` and
  `/predict/amp`. If the service is down, times out, returns an error status, or the page
  is on `file://`, the app shows a non-blocking amber banner and falls back to
  `fixtures/predictions_P69905.json`. The failure is never allowed to reject into the UI.
- The fixture is **synthetic mock data**, generated deterministically from the P69905
  sequence. It is labelled as such in the file and in the caveats shown in the panel. It
  is not model output.
- If the fixture array length does not match the chain length (e.g. the 142-value fixture
  against 4HHB's 141-residue chain A), the banner says so and the extra positions are left
  uncolored rather than being silently misaligned.

## Coloring schemes

| Scheme | Ramp | Domain | Units |
| --- | --- | --- | --- |
| pLDDT (AlphaFold only) | discrete confidence bands, blue→yellow→orange | 0–100 | pLDDT |
| B-factor (crystal structures only) | cividis | auto-scaled per entry | Å² |
| Hydrophobicity | viridis | −4.5 … 4.5 | Kyte-Doolittle index |
| Net charge at pH 7 | blue–orange divergent | −1 … +1 | e |
| Model stability saliency | viridis | auto-scaled | arbitrary units |

All ramps are colorblind-safe; there is no red-green ramp anywhere. Ramp definitions live
as data in `js/palettes.js`, not as scattered hex literals. pLDDT is offered only for
AlphaFold models and B-factor only for RCSB entries, since the B-factor column means
different things in the two.

## Verified endpoints

Every URL below was actually fetched on 2026-12-15 before the code was written against it.

| URL | Result |
| --- | --- |
| `https://cdn.jsdelivr.net/npm/3dmol@2/build/3Dmol-min.js` | **200**, `application/javascript`, 537,792 bytes. `$3Dmol` is defined after load; this is the one the app uses. |
| `https://unpkg.com/3dmol@2/build/3Dmol-min.js` | 200, `text/javascript`, same 537,792 bytes. Checked as a backup; not used. |
| `https://alphafold.ebi.ac.uk/api/prediction/P69905` | 200, JSON array of 1. Fields relied on: `pdbUrl`, `latestVersion` (**6**), `globalMetricValue` (98.06), `sequence`, `uniprotDescription`, `organismScientificName`, `gene`, `uniprotId`. The app prefers `pdbUrl` verbatim and only composes a URL from `latestVersion` as a fallback. No model version is hardcoded. |
| `https://alphafold.ebi.ac.uk/files/AF-P69905-F1-model_v6.pdb` | 200, fetched via the `pdbUrl` field; 142 residues parsed, pLDDT in the B-factor column. |
| `https://files.rcsb.org/download/1CRN.pdb` | 200, `text/plain`, 49,491 bytes. 4HHB also loads (4 chains). |
| `https://rest.uniprot.org/uniprotkb/P69905.fasta` | 200, `text/plain;format=fasta`, 142-residue sequence (used to generate the fixture). |
| `http://127.0.0.1:8000/predict/thermostability` | **Connection refused — the service was not running.** The request/response shape in `js/api.js` comes from the written specification, not from an observed response. The client tolerates missing or wrongly typed fields rather than throwing. |

## Files

```
index.html
css/app.css
js/app.js          wiring, state, ribbon, tooltip, legend
js/structure.js    3Dmol wrapper: loading, representation, per-residue coloring
js/sources.js      input detection, RCSB / AlphaFold / UniProt fetching, AA property tables
js/palettes.js     colorblind-safe ramps as data
js/api.js          FastAPI client, fixture fallback, file:// detection
fixtures/predictions_P69905.json   mock per-residue scores, 142 residues
```

## Privacy

No API keys, no secrets, no analytics, no cookies, no external fonts (system font stack
only). The only third-party requests are the 3Dmol CDN script and the structure/sequence
data sources listed above.
