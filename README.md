<h1 align="center">biofold</h1>

<p align="center">
  <b>Protein thermostability prediction · antimicrobial peptide design · structure explorer</b><br>
  <sub>Three deliverables over one pipeline, evaluated without sequence-identity leakage.</sub>
</p>

<p align="center">
  <a href="https://arkeshbora1-hue.github.io/biofold/"><img alt="Live demo" src="https://img.shields.io/badge/live_demo-open-7c9cff?style=for-the-badge"></a>
  <img alt="Tests" src="https://img.shields.io/badge/tests-93_passing-49c98a?style=for-the-badge">
  <img alt="Python" src="https://img.shields.io/badge/python-3.14-3dd9b0?style=for-the-badge">
  <img alt="Licence" src="https://img.shields.io/badge/licence-MIT-97a3b6?style=for-the-badge">
</p>

<p align="center">
  <a href="https://arkeshbora1-hue.github.io/biofold/">
    <img src="docs/screens/predict.png" alt="The Predict tab: a sequence, six descriptors computed live in the browser, and the model readouts" width="100%">
  </a>
</p>

> **Every number in this repository came from a run on one machine.** Nothing is
> quoted from a paper, estimated, or rounded in our favour. Where something was
> not run, or could not be verified, it says so.

---

## The result worth reading

The same frozen **ESM-2 650M** embeddings were given to both tasks. They helped
one and hurt the other:

| Task | Hand-computed descriptors | ESM-2 650M | Difference |
|:--|--:|--:|--:|
| Thermostability (Spearman ρ) | 0.4499 | **0.6169** | **+0.167** |
| Antimicrobial peptide (PR-AUC) | **0.9550** | 0.9497 | **−0.005** |

Antimicrobial activity is mostly net charge and amphipathicity — quantities
about thirty hand-written descriptors compute *exactly*, in closed form. There
is nothing left for a language model to add. Thermostability depends on the
fold, which composition cannot express and which a model trained on
evolutionary context has partly learned.

**A protein language model is not a general upgrade.** Reach for one when the
property is structural.

![Thermostability results](docs/thermostability.svg)
![Antimicrobial peptide results](docs/amp.svg)

---

## Try it

**→ [arkeshbora1-hue.github.io/biofold](https://arkeshbora1-hue.github.io/biofold/)** — no install, no sign-up, no API keys.

The site is static. The 3D viewer, the descriptors, the filter ranges and the
candidate tables all work with no server at all. Only the two *model*
predictions need the local API; without it the page says **"API offline —
descriptors only"** instead of showing a number it cannot compute.

Every tab is a link: [`#design`](https://arkeshbora1-hue.github.io/biofold/#design),
[`#explore/1CRN`](https://arkeshbora1-hue.github.io/biofold/#explore/1CRN),
[`#models`](https://arkeshbora1-hue.github.io/biofold/#models).

<table>
<tr>
<td width="50%"><a href="https://arkeshbora1-hue.github.io/biofold/#design"><img src="docs/screens/design.png" alt="Design tab"></a></td>
<td width="50%"><a href="https://arkeshbora1-hue.github.io/biofold/#explore/P69905"><img src="docs/screens/explore.png" alt="Explore tab"></a></td>
</tr>
<tr>
<td><b>Design</b> — all 50 generated peptides with their real scores, sortable and filterable by generator, each with an interactive <b>helical wheel</b> and hydrophobic-moment vector.</td>
<td><b>Explore</b> — any PDB ID, UniProt accession or pasted sequence, turned in 3D and coloured by B-factor, AlphaFold pLDDT, hydrophobicity or charge. Live from RCSB, AlphaFold DB and UniProt.</td>
</tr>
<tr>
<td colspan="2"><a href="https://arkeshbora1-hue.github.io/biofold/#models"><img src="docs/screens/models.png" alt="Models tab"></a></td>
</tr>
<tr>
<td colspan="2"><b>Models</b> — the held-out scores, read from <code>reports/&lt;run_id&gt;/metrics.json</code> rather than typed into the page.</td>
</tr>
</table>

---

## Why the splits matter

Protein datasets are full of near-duplicates. Split them randomly and a test
sequence usually has a close homologue in training, so the score measures
memorisation. Here, whole **MMseqs2 clusters at 30% identity** are held out,
and the random split is reported alongside purely to expose the gap.

On thermostability that moves clusters from 20,598 to 14,794 and raises the
number of clusters a random split would shatter from 107 to **1,399**.

This is also where the worst bug lived. The cluster split was **irreproducible**:
one dataset and one seed gave ρ of 0.4948, 0.4579 and 0.4727 on separate runs,
because ties in the cluster-packing order were broken by MMseqs2's
thread-dependent cluster *numbering*, and 11,503 of 14,794 clusters are
singletons. The first of those draws had already been written into this README.
Ties are now broken on cluster *content*; two fresh runs agree at **0.4499**.

→ Full account, with the other five bugs, in **[docs/ENGINEERING.md](docs/ENGINEERING.md)**.

---

## Quick start

```bash
git clone https://github.com/arkeshbora1-hue/biofold
cd biofold
python -m venv .venv && .venv/Scripts/activate   # Windows
pip install -e .
```

Descriptor-only runs need nothing further:

```bash
python -m biofold.train.thermostability --config configs/thermo_descriptors.yaml
python -m biofold.train.amp --config configs/amp_descriptors.yaml
```

Serve the API and open the site against it:

```bash
python -m uvicorn biofold.serve.api:app --port 8000
python -m http.server 8080 --directory web
```

The ESM-2 arm, MMseqs2, and the Windows `MAX_PATH` workaround are covered in
[docs/ENGINEERING.md](docs/ENGINEERING.md) and in the Install section below.

---

## Generated peptides

Both generators ran against the same classifier and the same eight filters.

![Generator comparison](docs/generators.svg)

| | Evolutionary | Sequence VAE |
|:--|--:|--:|
| Generated | 400 | 400 |
| Passed all filters | **321** (80.3%) | 69 (17.3%) |
| Mean classifier score | 0.9996 | 0.9506 |
| Mean identity to training | **0.295** | 0.446 |
| In reported top 50 | 22 | **28** |

The generator with the better-looking score is the one to trust least: the
evolutionary search reaches 0.9996 because it is *optimising that exact
classifier*. The VAE never sees it, scores lower — and still supplies 28 of the
50 reported candidates.

> **Not for clinical, diagnostic or therapeutic use.** These are computational
> hypotheses. Nothing here has been synthesised or assayed, negatives were
> assembled from proteins merely *lacking* an antimicrobial annotation, and the
> hemolysis column is an unvalidated hand-weighted heuristic, not a trained
> toxicity model.

---

## Model cards

These are the same cards the site shows under **Models**, generated from the
run artefacts by `scripts/make_model_cards.py` — not retyped. The **cluster**
column is the honest one: it holds out whole sequence-identity clusters, so no
test sequence has a near-duplicate in training. The **random** column is shown
only to expose the gap.

Generated by `scripts/make_model_cards.py`, which also feeds the site's
Models tab and the figures above — so page, figures and tables cannot drift
apart.

### Thermostability — Spearman ρ on held-out melting temperature
Run `thermo_esm650_20261216T004955Z` · 20,970 proteins · 16,776/2,097/2,097 ·
14,794 clusters · 278 s on an RTX 5050

| Features | Model | Cluster ρ | Random ρ | |
|---|---|---|---|---|
| ESM-2 650M | Ridge | **0.6169** | 0.5931 | ← serving |
| ESM-2 650M | MLP | 0.5911 | 0.6081 | |
| descriptors | HistGradientBoosting | 0.4499 | 0.4628 | |
| — | predict train mean | 0.0000 | 0.0000 | baseline |

Selected on **validation**, never on test. RMSE 6.43 °C, MAE 4.89 °C, R² 0.660,
Pearson r 0.813 for the serving model; the train-mean baseline sits at RMSE
11.03 °C.

### Antimicrobial peptide — PR-AUC on held-out peptides
Run `amp_esm_20261216T005443Z` · 17,032 peptides · 12,205 clusters · 311 s

| Features | Model | Cluster PR-AUC | Random PR-AUC | |
|---|---|---|---|---|
| descriptors | MLP | **0.9550** | 0.9662 | ← best |
| descriptors | HistGradientBoosting | 0.9530 | 0.9685 | |
| ESM-2 650M | MLP | 0.9497 | 0.9622 | ← scores the designer |
| ESM-2 650M | Logistic | 0.9378 | 0.9518 | |
| descriptors | Logistic | 0.9081 | 0.9323 | |

Class balance is 50/50 by construction, so accuracy is uninformative. Best
model: ROC-AUC 0.9439, MCC 0.763.

### What the pair says

| Task | descriptors | ESM-2 650M | ESM delta |
|---|---|---|---|
| Thermostability (ρ) | 0.4499 | **0.6169** | **+0.167** |
| AMP (PR-AUC) | **0.9550** | 0.9497 | −0.005 |

**Intended use:** ranking candidate sequences during design, and teaching how
identity-aware evaluation changes a number. **Out of scope:** anything clinical,
diagnostic or therapeutic. Negatives for the AMP task are proteins merely
*lacking* an antimicrobial annotation, so real-world precision is unknown, and
the hemolysis column is an unvalidated hand-weighted heuristic, not a trained
toxicity model.

Test suite: **93 passed, 0 failed** in 71 s (includes 6 MMseqs2 backend tests,
3 cross-process determinism tests, 5 split-determinism tests, 6 ESM cache
tests, 8 API contract tests and a check that no committed `metrics.json`
contains an absolute path).


---

---

<details>
<summary><b>Full results, metric by metric</b></summary>

## Results

### Thermostability — melting temperature from sequence

20,970 proteins, MMseqs2 at 30% identity / 80% coverage, deterministic.
Run `reports/thermo_esm650_20261216T004955Z/`, 278 s (embeddings cached; the
first pass cost 2,371 s on the GPU). **Model selected on validation, never on
test.**

| Features | Model | Cluster ρ | Pearson r | RMSE (°C) | MAE (°C) | R² | Random ρ |
|---|---|---|---|---|---|---|---|
| **ESM-2 650M** | **Ridge** | **0.6169** | 0.8128 | **6.43** | 4.89 | 0.660 | 0.5931 |
| ESM-2 650M | MLP | 0.5911 | 0.8104 | 6.64 | 5.07 | 0.638 | 0.6081 |
| descriptors | HistGradientBoosting | 0.4499 | 0.7115 | 7.76 | 5.71 | 0.506 | 0.4628 |
| — | predict train mean | 0.0 | 0.0 | 11.03 | 7.73 | −0.000 | 0.0 |

Splits: 16,776 train / 2,097 val / 2,097 test. 14,794 clusters, largest 44,
11,503 singletons. Zero clusters span the cluster split (asserted, not assumed);
the random split shatters 1,399 of them.

**ESM-2 is worth +0.167 Spearman here, and 1.3 °C of RMSE** — 0.4499 → 0.6169,
with error falling from 7.76 °C to 6.43 °C against a target spread of 11.03 °C.
Note that plain Ridge on the embeddings beats the MLP on them: the signal is
largely linear once the language model has encoded the sequence.

Contrast this with the AMP task below, where the same embeddings bought
**+0.002**. That is the most useful comparison in this repository. Thermostability
depends on the fold — on packing, salt bridges, loop stability — which a
language model trained on evolutionary context has partly learned and which
amino-acid composition cannot express. Antimicrobial activity is largely charge
and amphipathicity, which the cheap descriptors already encode exactly. A
protein language model is not a general upgrade; it pays where the property is
structural.

The leakage gap is small either way (ridge_esm −0.024, descriptors +0.013), so
near-duplicate contamination is not what limits either model.

Honest reading of ρ = 0.62: the model explains about two thirds of the variance
in melting temperature and beats predicting the mean by 4.6 °C RMSE against a
target spread of 11.0 °C. It is a useful ranking signal and not a measurement. The Meltome
targets are bulk-proteome melting temperatures, so for any single purified
protein expect a systematic offset on top of the error above.

### AMP classifier

8,516 DRAMP positives against 8,516 length-matched negatives (50/50), deterministic.

17,032 peptides (8,516 AMP / 8,516 non-AMP, balanced by construction).
MMseqs2 clustering at 30% identity: 12,205 clusters, largest 100, 11,152
singletons. Zero clusters span the cluster split; the random split shatters 583.
Run `reports/amp_esm_20261215T233405Z/`, 522 s, deterministic.

Every model is trained on both feature sets and both splits, so the comparison is
paired. Cluster-split PR-AUC is the honest number.

| Features | Model | Cluster PR-AUC | Random PR-AUC | Gap |
|---|---|---|---|---|
| **descriptors** | **MLP** | **0.9550** | 0.9662 | +0.011 |
| descriptors | HistGradientBoosting | 0.9530 | 0.9685 | +0.016 |
| ESM-2 650M | MLP | 0.9497 | 0.9622 | +0.013 |
| ESM-2 650M | Logistic | 0.9378 | 0.9518 | +0.014 |
| descriptors | Logistic | 0.9081 | 0.9323 | +0.024 |

Best cluster-split model: MLP on **descriptors**, PR-AUC 0.9550, ROC-AUC 0.9439,
MCC 0.763.

**ESM-2 650M does not win here. It loses, by 0.005 PR-AUC, to ~30 hand-computed
numbers.** Both descriptor models beat both ESM models. That is the opposite of
the thermostability result above, where the same embeddings from the same
checkpoint were worth +0.167 Spearman, and the pair is the most useful thing in
this repository:

| Task | descriptors | ESM-2 650M | ESM delta |
|---|---|---|---|
| Thermostability (ρ) | 0.4499 | **0.6169** | **+0.167** |
| AMP (PR-AUC) | **0.9550** | 0.9497 | −0.005 |

Antimicrobial activity is mostly net charge and amphipathicity — quantities the
descriptors compute exactly, in closed form. There is nothing left for a
language model to add, and the 1280-dimensional embedding costs the classifier
some variance. Thermostability depends on the fold, which composition cannot
express and which a model trained on evolutionary context has partly learned.
Use a protein language model where the property is structural; do not reach for
one by default.

No model shows material leakage (gaps +0.011 to +0.024).

Class balance is 50/50 by construction, so accuracy is uninformative and is
reported only next to the majority-class rate. 17,032 peptides, 12,205 clusters,
largest 100, 11,152 singletons; zero clusters span the cluster split, the random
split shatters 583.

### AMP designer

50 candidates in `reports/amp_candidates.csv`, selected from 800 scored. Scoring
model: MLP on ESM-2 (chosen on cluster validation PR-AUC). Both generators ran.

| | Evolutionary | VAE |
|---|---|---|
| Generated | 400 | 400 |
| Passed all filters | 321 (**80.3%**) | 69 (**17.3%**) |
| Mean classifier score | 0.9996 | 0.9506 |
| Mean identity to training | **0.295** | 0.446 |
| In reported top 50 | 22 | **28** |

The two generators fail differently, and the table is worth reading twice. The
evolutionary search passes filters nearly five times as often and saturates the
classifier (mean score 0.9996), but **that 0.9996 is Goodhart's law, not
evidence of activity** — the search is maximising the very classifier being
quoted, so the number measures how thoroughly it found the model's blind spots,
not how antimicrobial the peptides are. The VAE never sees the classifier during
training. It scores lower (0.9506) and is rejected nearly five times as often,
yet still supplies **28 of the 50** reported candidates: when it produces
something legal, it ranks well. It is also **less novel** (0.446 vs 0.295 mean
identity to training), the expected behaviour of a model trained to reconstruct
its training distribution.

Read together: the generator with the better-looking score is the one whose
score means least. If you only compared mean classifier output you would discard
the VAE, and lose more than half the reported candidates.

Filter rejections across 800 candidates: novelty 224, hemolysis proxy 118, net
charge 100, GRAVY 90, cysteine count 65, hydrophobic fraction 46, length 31,
homopolymer runs 12. Novelty is still the largest single cause even with novelty
inside the fitness function.

Top candidates are short, cationic and Trp/Arg-rich — genuinely characteristic
of natural AMPs such as indolicidin, and also exactly what a classifier trained
on DRAMP would be expected to favour. **Do not read it as validation.** Nothing
here has been synthesised or assayed; see the caveat header written into the CSV
itself.

---

</details>

---

<details>
<summary><b>Install: GPU arm, MMseqs2, Windows MAX_PATH</b></summary>

## Install

Python 3.11+. This machine ran 3.14.4 with an RTX 5050 Laptop GPU (8.55 GB,
Blackwell, compute 12.0).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

### GPU / protein-language-model arm

The default PyPI torch wheel is CPU-only on Windows, and a Blackwell card needs
a CUDA 12.8+ build:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install transformers safetensors
```

Installed and verified here: torch 2.11.0+cu128, transformers 5.27.1,
`sm_120` present in `torch.cuda.get_arch_list()`, 4.7 TFLOP/s on a 4096² fp32
matmul.

### Windows MAX_PATH — read this if torch fails to import

On a deep project path, torch's CUDA DLLs exceed Windows' 260-character limit:

```
FileNotFoundError: [WinError 206] The filename or extension is too long.
Error loading "...\.venv\Lib\site-packages\torch\lib\cudnn_engines_precompiled64_9.dll"
```

Map a short drive and work from it. This creates no files and is undone by
`subst X: /D`:

```powershell
subst X: <absolute-path-to-this-project>
X:
.\.venv\Scripts\python.exe -m biofold.train.thermostability --config configs/thermo_esm.yaml
```

The same limit breaks Biopython's compiled `Bio.Align`, which is why alignment
lives in `models/align.py` instead.

### MMseqs2 — needed for real identity clustering

Not pip-installable on Windows. Unpack the release zip into `tools/`; the
clustering backend finds it there automatically, or set `BIOFOLD_MMSEQS`.

```powershell
# tools/mmseqs2/mmseqs/bin/mmseqs.exe  (release 20-ae60e, 26,225,571 bytes)
```

Two things to know about the Windows build, both hit here: `mmseqs.exe` cannot
run its own workflow scripts (`easy-cluster` dies with "Failed to execute
easycluster.sh with error 2" because the bundled busybox shell is not on PATH),
and even via the `mmseqs.bat` wrapper `easy-cluster` **segfaults in
result2flat**. So `_cluster_mmseqs` drives `createdb` → `cluster` → `createtsv`
directly, which are plain binaries with no shell step.

---

</details>

---

## Run

```powershell
.\.venv\Scripts\python.exe -m biofold.train.thermostability --config configs/thermo_descriptors.yaml
.\.venv\Scripts\python.exe -m biofold.train.amp --config configs/amp_descriptors.yaml
.\.venv\Scripts\python.exe -m uvicorn biofold.serve.api:app --port 8000
cd web; python -m http.server 8080    # then open http://localhost:8080
```

---

---

## Layout

```
src/biofold/
  data/      meltome, amp, clustering, splits, k-mer calibration
  features/  physicochemical descriptors, ESM-2 embedding cache
  models/    sklearn heads, attention head, generators, filters, alignment
  train/     entrypoints, run logging, artifact persistence
  eval/      metrics and calibration
  serve/     FastAPI service
web/         structure explorer (no build step)
configs/     experiment configs
reports/     run outputs, candidate CSV, k-mer calibration
```

---

## Data licences

| Source | Licence |
|---|---|
| Meltome via `hazemessam/meltome` | AFL-3.0 |
| FLIP / Meltome Atlas (upstream) | Jarzab et al. 2020; Dallago et al. 2021 |
| DRAMP 3.0 | Academic/non-commercial use; no SPDX licence — confirm before commercial use |
| UniProtKB | CC BY 4.0 |
| RCSB PDB | Public domain |
| AlphaFold DB | CC BY 4.0 |

---

## Documentation

| Document | What is in it |
|:--|:--|
| [docs/ENGINEERING.md](docs/ENGINEERING.md) | Every bug that changed a number, the clustering measurements, the end-to-end verification log, and what was never run |
| [reports/README.md](reports/README.md) | An index of all 24 runs, including the aborted ones and why they failed |
| [web/README.md](web/README.md) | How the front end is wired and which parts need the API |

## Licence

MIT for the code — see [LICENSE](LICENSE), which also lists the licence of
every dataset and dependency. No dataset is redistributed here; loaders fetch
from the original sources.
