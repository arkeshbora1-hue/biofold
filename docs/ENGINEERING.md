# Engineering record

The decisions, the measurements behind them, and the bugs — including the ones
that changed published numbers. This is kept out of the README so the front
page stays readable, not to bury it: everything here is the evidence for
claims the README makes briefly.

Each run referenced lives in [`../reports/`](../reports/), indexed in
[`../reports/README.md`](../reports/README.md).

---

## Six bugs this pipeline had, and what they cost

These are recorded because each one silently produced plausible, wrong numbers.

**1. Cluster splits were nondeterministic across processes.** `_kmers` returns a
`frozenset`, and CPython randomises string hashing per process, so set iteration
order — and therefore greedy tie-breaking in clustering — changed between runs.
Two runs at seed 0 gave *identical* feature and label hashes but different
cluster memberships, moving cluster-split PR-AUC from 0.9485 to 0.9216. A
same-process test cannot catch this. `tests/test_determinism.py` now runs the
clustering in child processes with different `PYTHONHASHSEED` values and requires
identical output. Fixed by sorting k-mer iteration and breaking ties on cluster id.

**2. The novelty filter was applied after the search instead of inside it.** The
first design seeded the evolutionary search with real training AMPs and filtered
for novelty afterwards. Result: **300 of 300 candidates failed novelty** (mean
identity to training 0.554 against a 0.40 threshold) and zero candidates were
reported. A filter can reject but cannot steer. Novelty is now a term in the
fitness function with a hard floor, and the search is no longer seeded from
training peptides; pass rate went from 0% to 43%.

**3. Sequence identity used strict global alignment.** Under end-gap-penalised
Needleman-Wunsch, a 14-residue exact substring of a 23-residue training AMP
scores *zero* identity — so the novelty filter would have waved through verbatim
fragments of known AMPs as novel. Alignment is now semi-global (free end gaps).
`tests/test_align.py::test_exact_substring_of_a_training_peptide_is_caught`
guards it.

**4. The ESM feature extractor reloaded 650M parameters onto the GPU on every
call.** `embed()` constructed a fresh `EsmModel` and moved it to CUDA each time
it was invoked. The AMP generation loop calls it once per generation, so a
40-generation search allocated the model forty times without freeing the earlier
copies. The run died with `torch.AcceleratorError: CUDA error: out of memory`
*during generation, after the classifier had already trained* — the most
expensive possible place to fail. The `OutOfMemoryError` retry inside `embed()`
did not help, because it guards the forward pass, not model construction. Fixed
with a module-level cache keyed on (model, device); measured GPU allocation is
now flat at 2.676 GB across repeated calls instead of growing ~2.6 GB each time.
`tests/test_esm_cache.py` asserts allocation growth stays under 50 MB over four
calls. The same fix dropped the randomly-initialised pooler
(`add_pooling_layer=False`) and froze the parameters explicitly.

**5. The cluster split itself was not reproducible, so three different "held-out"
scores came out of one dataset and one seed.** `cluster_split()` packs clusters
largest-first; with 11,503 singletons out of 14,794 clusters, nearly every
comparison is a size tie, and the tie-break decided the whole partition. It broke
ties on the backend's integer cluster *numbering*. MMseqs2 is multithreaded and
numbers clusters differently on each run, so the same config and seed produced
cluster-split Spearman **0.4948, then 0.4579, then 0.4727** — while the random
split reproduced to the digit (0.4628 twice), which is what localised the bug to
the split rather than to the models. The first of those three had already been
written into this README as the headline result; it was simply the luckiest
draw. Fixed by keying the tie-break to cluster *content* (the lexicographically
smallest member sequence) so the partition cannot depend on labelling or
emission order. Verified: two fresh runs now agree exactly (0.4499 / 0.4628), and
the ESM run's descriptor arm independently reproduces 0.4499 in a separate
process. `tests/test_split_determinism.py` asserts that relabelling clusters, or
reordering the input rows, moves no sequence between splits.

**6. The reported winner was chosen on the test split.** `thermostability.py`
printed `best=` by maximising *test* Spearman while the module docstring promised
selection on validation only — quietly turning the held-out split into a
model-selection set. The serving bundle was always picked correctly on
validation; only the reported headline was wrong. On the first 650M run it
promoted `mlp_esm` (test 0.5967) over `ridge_esm`, which validation preferred.
Now selection uses validation and each run records `_selection`, including what
a test-picked winner would have been and the resulting optimism, so the bias is
measured instead of hidden.

A seventh, smaller one: the negative set was originally cropped from a single
500-record UniProt page — about 17 fragments per protein. It now pages to 20,000
distinct proteins.

---

---

## The clustering problem — now resolved, and what it cost

**MMseqs2 is installed, so the headline numbers above use a true 30% identity,
80% coverage clustering.** This section is kept because the fallback is still
what runs on a machine without MMseqs2, and because the difference between the
two is large enough to change conclusions.

### What the fallback cost, measured

Same data, same seed, same model — only the clustering backend differs:

| | k-mer Jaccard (J≥0.20) | **MMseqs2 (30% id, 80% cov)** |
|---|---|---|
| Clusters from 20,970 sequences | 20,598 | **14,794** |
| Singletons | 20,317 | 11,503 |
| Largest cluster | 17 | **44** |
| Clusters the random split shatters | 107 | **1,399** |
| Cluster-split ρ | 0.4717 | **0.4948** |
| Leakage gap | −0.009 | −0.032 |

The fallback found 107 near-duplicate routes between train and test. MMseqs2
found **1,399** — thirteen times as many. The fallback was not merging real
homologues, exactly as the calibration below predicted.

The interesting part: even with 1,399 genuine leakage routes in the random
split, the random split still does **not** score higher. For this descriptor
model, memorising near-duplicates is not how it wins — the features are too
coarse to exploit them. That conclusion was only available once the clustering
was trustworthy.

### Why the fallback cannot be fixed by tuning

`python -m biofold.data.calibrate_kmer` measures what Jaccard threshold actually
corresponds to a given identity, by mutating real dataset sequences to known
identity levels. On Meltome (median length 369):

| True identity | 3-mer Jaccard (5th pct) | |
|---|---|---|
| 0.90 | 0.557 | |
| 0.80 | 0.329 | |
| 0.70 | 0.198 | |
| 0.60 | 0.113 | |
| 0.50 | 0.060 | ← at the noise floor |
| 0.30 | **0.017** | ← **below** the noise floor |

Unrelated pairs background: mean 0.034, **p95 0.060**, max 0.092.

At 30% identity the signal sits *below* the background for unrelated pairs. No
threshold separates them. The same holds for the AMP peptides, where 30%
identity gives a median Jaccard of exactly 0.0.

So on a machine without MMseqs2 the configs fall back to `kmer_threshold: 0.20`,
which the table puts at an effective cut near **70% identity, not 30%**. Runs in
that mode carry `effective_identity_estimate: 0.7` and `understates_leakage:
true` in their metadata, and their cluster-split metrics are optimistic. Runs
with MMseqs2 carry `identity_is_approximate: false` and no warning.

`tests/test_mmseqs_backend.py` asserts that distinction: the fallback must flag
itself as approximate and MMseqs2 must not. Those tests skip when MMseqs2 is
absent, so a bare checkout still passes.

---

---

## Verified end to end

API started on 127.0.0.1:8000 against the trained models:

- `GET /health` → both models available
- `POST /predict/thermostability`, human haemoglobin alpha (P69905, 142 aa) →
  **52.43 °C**, 142 per-residue occlusion-saliency values, caveats attached
- `POST /predict/amp`, magainin-2 (`GIGKFLHSAKKFGKAFVGEIMNS`) → **0.9993** from
  the ESM model, passes all filters (a true positive, and it is in the training
  distribution)
- Non-standard residues (`ACDEFXXZZ`) → **HTTP 422**
- `GET /models` → 200. It previously returned **500** (`Unable to serialize
  unknown type: <class 'numpy.bool'>`); caught by `tests/test_api_contract.py`,
  not by hand-testing, because the earlier manual pass never called it.

**Serving latency, measured:** the first AMP request costs **39.3 s** because it
loads ESM-2 650M; every later one costs **0.06 s**. Before the model cache that
39 s was paid *per request*. Per-residue saliency is empty for the AMP model —
occlusion over an ESM feature vector would mean one full embedding pass per
residue — and the response says so in its caveats rather than returning zeros.
Thermostability still serves descriptors, so the explorer's structure colouring
is unaffected.

Live endpoints confirmed before any code was written against them:

| Endpoint | Result |
|---|---|
| `huggingface.co/.../hazemessam/meltome/.../mixed_split.csv` | 200, 15,922,739 bytes, AFL-3.0 |
| DRAMP 3.0 `general_amps.fasta` (via `download.php?filename=...`) | 200, 477,245 bytes |
| `rest.uniprot.org/uniprotkb/search` | 200, CC BY 4.0 |
| `files.rcsb.org/download/1CRN.pdb` | 200 |
| `alphafold.ebi.ac.uk/api/prediction/P69905` | 200, `latestVersion: 6` |
| `cdn.jsdelivr.net/npm/3dmol@2/build/3Dmol-min.js` | 200, 537,792 bytes |

Two URLs **in the original spec were wrong** and were corrected against the live
services: AlphaFold `model_v4` now 404s (current is `model_v6`, and the app reads
`pdbUrl`/`latestVersion` from the API rather than hardcoding), and
`3dmol.org/build/3Dmol-min.js` returns a 308 redirect. `dbaasp.org/api/v1` returns
403/empty and is not used.

---

---

## Not done, or not verified

- **10 of the 20,970 proteins were truncated at 1,022 residues** before
  embedding, the ESM-2 position limit. Their descriptors use the full sequence;
  their embeddings do not. The count is recorded in every run's provenance.
- **The attention-pooling head (`models/attn_head.py`) has never been executed.**
  No training entrypoint invokes it — the thermostability script trains only the
  mean-pooled feature models, so the saliency path in the API is the occlusion
  method, not attention. Treat `attn_head.py` as unreviewed code.
- **Nothing here has been synthesised or assayed.** Every AMP number is a
  classifier's opinion, and the hemolysis filter is an unvalidated heuristic.
- **The Boman index is deliberately not implemented** rather than approximated;
  `amp_filters.evaluate()` returns `"not_implemented"` for it.
- **The browser explorer's Predict panel was never clicked in a live browser
  against the live API.** The built-in browser in this environment cannot open a
  localhost server, so the round trip was verified from the other side instead:
  `tests/test_api_contract.py` asserts the API returns exactly the fields
  `web/js/api.js` reads, at the paths it posts to, for the body shape it sends.
  That is a contract test, not a click-through.
- **Checkpoint load warning is expected and benign** (verified, not assumed):
  loading ESM-2 reports `lm_head.* UNEXPECTED` and `pooler.dense.* MISSING`. The
  first is the masked-LM head being correctly discarded; the second was a
  randomly-initialised pooler this code never read. It is now suppressed with
  `add_pooling_layer=False`, so no random weights are created.
- **The `web/` explorer does not work from `file://`** — browsers block ES modules
  at a null origin. It shows a red banner telling you to use `python -m http.server`.
  That mitigation was reasoned, not observed in a real Chrome.
- **The web app's API client was written against the spec, not an observed
  response.** The happy path was never exercised against the live server; it is
  defensive about missing fields but untested end to end from the browser.
- **`hemolysis_proxy` is an unvalidated hand-weighted heuristic**, not a trained
  toxicity model. No hemolysis data is downloaded anywhere in this project.
- **The Boman index is deliberately not implemented.** It needs the 20-value
  Radzicka–Wolfenden table, which was not transcribed from memory rather than
  risk silently wrong numbers in a filter that decides what gets reported. The
  column reads `not_implemented`.
- **Per-residue saliency is occlusion-based and descriptor-model only.** For the
  ESM model it would need one embedding pass per window, too slow interactively;
  that case returns an empty array and says so.
- **Negatives are an absence of evidence.** No curated non-AMP set exists, so
  real-world precision is unknowable from this data.
- `biopython` is used only for ProtParam. Its compiled `Bio.Align` fails to load
  on long Windows paths (`DLL load failed while importing _aligncore`), so
  alignment is implemented in `models/align.py` instead.

---

---

## Reproducibility

`deterministic: true` in every config pins math to one thread. Each run writes
`reports/<run_id>/metrics.json` with a config snapshot, package versions, GPU
info, a SHA-1 fingerprint of the exact feature matrix, labels and split
assignment, and every filtering decision with the row count it removed.

Two consecutive runs at seed 0 produce identical fingerprints and identical
metrics — verified, after the hash-seed bug above was fixed.
