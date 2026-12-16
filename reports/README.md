# Run index

Every run this project produced is kept here, including the ones that went
wrong. Deleting the failures would make the record look tidier than the work
actually was, and two of them are the evidence behind bugs the README
describes.

Each directory is `<task>_<features>_<UTC timestamp>`. A run with a
`metrics.json` completed; one without it was aborted or crashed. Metrics files
record paths repo-relative (see `src/biofold/paths.py`), so they resolve in a
clone and carry no one's home directory.

## The two runs the README cites

| Run | What it is |
|---|---|
| `thermo_esm650_20261216T004955Z` | **Published thermostability numbers.** ESM-2 650M, cluster ρ 0.6169 (Ridge), selected on validation. 278 s. |
| `amp_esm_20261216T005443Z` | **Published AMP numbers.** Cluster PR-AUC 0.9550 (MLP on descriptors). 311 s. |

## Completed runs

| Run | Wall (s) | Note |
|---|---|---|
| `thermo_desc_20261215T191558Z` | 25.2 | first end-to-end descriptor run |
| `thermo_desc_20261215T191923Z` | 184.1 | |
| `thermo_desc_20261215T194723Z` | 130.1 | |
| `thermo_desc_20261215T195924Z` | 175.8 | |
| `thermo_desc_20261216T004318Z` | 81.8 | **split-reproducibility check** — see below |
| `thermo_desc_20261216T004616Z` | 87.0 | **split-reproducibility check** — see below |
| `thermo_desc_20261216T004758Z` | 88.3 | confirms 0.4499/0.4628 after the fix |
| `thermo_esm650_20261215T235424Z` | 2660.4 | first 650M run; **superseded** (winner was picked on test) |
| `thermo_esm650_20261216T004955Z` | 277.9 | **published** |
| `amp_desc_20261215T192309Z` | 72.3 | |
| `amp_desc_20261215T193205Z` | 76.3 | |
| `amp_desc_20261215T193419Z` | 55.2 | |
| `amp_desc_20261215T193520Z` | 50.2 | |
| `amp_desc_20261215T193748Z` | 101.1 | |
| `amp_desc_20261215T193936Z` | 103.1 | |
| `amp_desc_20261215T194236Z` | 94.3 | |
| `amp_desc_20261215T194419Z` | 128.3 | generator work |
| `amp_esm_20261215T233405Z` | 522.1 | **superseded** — predates the split fix |
| `amp_esm_20261216T005443Z` | 310.6 | **published** |

## Aborted runs (no `metrics.json`)

`amp_desc_20261215T192625Z`, `...192801Z`, `...192850Z`, `...193025Z`,
`amp_esm_20261215T200311Z`.

The four `amp_desc` ones are the AMP generator returning **zero** candidates:
all 300 proposals failed the novelty filter, because the evolutionary search
was being seeded with training peptides. Fixed by adding a k-mer novelty index
and putting novelty into the fitness function.

`amp_esm_20261215T200311Z` is the CUDA out-of-memory crash: `embed()` rebuilt
and re-uploaded the 650M model on every call, so 40 generations leaked 40
copies. Fixed with a module-level model cache in
`src/biofold/features/esm_embed.py`.

## Why three thermo_desc runs sit minutes apart on 2026-12-16

They are the evidence for the worst bug in this project. The same config and
the same seed produced cluster-split ρ of **0.4948, 0.4579 and 0.4727** on
separate runs, while the random split reproduced exactly. The cause was that
`cluster_split()` broke size ties on MMseqs2's integer cluster *numbering*,
which is thread-dependent, and 11,503 of 14,794 clusters are singletons, so
nearly every comparison was a tie. The originally published 0.4948 was the
luckiest of three draws.

After switching to a content-keyed tie-break, two fresh runs both give
**0.4499 / 0.4628**, and `tests/test_split_determinism.py` holds it there.
