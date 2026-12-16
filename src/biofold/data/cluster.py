"""Sequence clustering for leakage-free splitting.

Three backends, tried in this order. The one actually used is recorded in the
returned metadata and printed, so a report can never imply MMseqs2 ran when it
did not.

  1. mmseqs2   -- `mmseqs easy-cluster`, --min-seq-id = identity threshold.
                  True sequence identity. Preferred.
  2. cd-hit    -- `cd-hit -c <identity>`. True sequence identity, but CD-HIT
                  refuses thresholds below 0.4 without a matching word size, so
                  for 0.3 we pass -n 2 and note that CD-HIT's own documentation
                  calls this range unreliable.
  3. kmer-jaccard -- pure-Python fallback, ALWAYS available.

READ THIS BEFORE QUOTING ANY NUMBER FROM THE FALLBACK
  The k-mer Jaccard backend does NOT measure sequence identity, and on
  full-length proteins it CANNOT reproduce a 30% identity cut at any threshold.
  That is a measured result, not a caution: see
  `python -m biofold.data.calibrate_kmer --dataset meltome`, whose output is
  committed at reports/kmer_calibration_meltome_k3.json. On Meltome sequences
  (median length 369) the measurement reads:

      identity    3-mer Jaccard (5th pct)      unrelated-pair background
        0.90            0.557                     mean 0.034
        0.80            0.329                     p95  0.060
        0.70            0.198                     max  0.092
        0.60            0.113
        0.50            0.060   <- at/below background
        0.30            0.017   <- far below background

  At 30% identity the signal is BELOW the noise floor for unrelated pairs. No
  threshold separates them. The lowest identity this backend can express on
  proteins of this length is roughly 0.60-0.70.

  So: KMER_DEFAULT_THRESHOLD is 0.20, which the table puts at an effective cut
  near 70% identity. Clustering at 70% instead of 30% leaves genuine remote
  homologues split across train and test. Metrics from a fallback split are
  therefore OPTIMISTIC relative to a true 30% identity split, and the metadata
  says so in `effective_identity_estimate` and `understates_leakage`. For a real
  30% cut, install MMseqs2.

  (An earlier version of this file claimed the fallback "deliberately
  over-merges" and so could not leak. The calibration above shows the opposite:
  it under-merges. The claim was wrong and is recorded here rather than quietly
  deleted.)
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np


# Measured, not guessed. See the module docstring and reports/kmer_calibration_*.
KMER_DEFAULT_THRESHOLD = 0.20
KMER_EFFECTIVE_IDENTITY = {0.40: 0.90, 0.33: 0.80, 0.20: 0.70, 0.11: 0.60}


def effective_identity_for(threshold: float) -> float:
    """Approximate identity cut a given 3-mer Jaccard threshold actually enforces."""
    best = min(KMER_EFFECTIVE_IDENTITY, key=lambda t: abs(t - threshold))
    return KMER_EFFECTIVE_IDENTITY[best]


def _which(*names: str) -> str | None:
    """Find a clustering binary on PATH, via an env override, or in tools/.

    MMseqs2 ships as a zip on Windows rather than something installable, so it
    is unpacked into tools/ inside the project and will not be on PATH. Set
    BIOFOLD_MMSEQS to point at a binary elsewhere.
    """
    import os
    from ..paths import ROOT

    for n in names:
        env = os.environ.get(f"BIOFOLD_{n.replace('-', '').upper()}")
        if env and Path(env).exists():
            return env
        p = shutil.which(n)
        if p:
            return p
    candidates = [
        ROOT / "tools" / "mmseqs2" / "mmseqs" / "bin" / "mmseqs.exe",
        ROOT / "tools" / "mmseqs2" / "mmseqs" / "bin" / "mmseqs",
        ROOT / "tools" / "mmseqs" / "bin" / "mmseqs.exe",
    ]
    for n in names:
        if n.startswith("mmseqs"):
            for c in candidates:
                if c.exists():
                    return str(c)
    return None


def available_backend(prefer: str = "auto") -> str:
    if prefer != "auto":
        return prefer
    if _which("mmseqs"):
        return "mmseqs"
    if _which("cd-hit", "cdhit"):
        return "cd-hit"
    return "kmer-jaccard"


def _write_fasta(seqs: list[str], path: Path) -> None:
    with open(path, "w") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">s{i}\n{s}\n")


def _mmseqs_launcher(exe: str) -> list[str]:
    """Return the command prefix for invoking MMseqs2.

    On Windows the distributed mmseqs.exe cannot run its own workflow scripts:
    `easy-cluster` shells out to easycluster.sh and dies with "Failed to execute
    ... with error 2" because the bundled busybox shell is not on PATH. The
    sibling mmseqs.bat sets that up, so prefer it when present. Even through the
    .bat, `easy-cluster` segfaults in result2flat on this build -- which is why
    _cluster_mmseqs drives the individual modules instead of the workflow.
    """
    p = Path(exe)
    bat = p.parent.parent / "mmseqs.bat"
    if p.suffix.lower() == ".exe" and bat.exists():
        return [str(bat)]
    return [exe]


def _cluster_mmseqs(seqs: list[str], identity: float, coverage: float) -> np.ndarray:
    """createdb -> cluster -> createtsv.

    Deliberately NOT `easy-cluster`: that workflow segfaults in result2flat on
    the Windows build used here. The three modules below are plain binaries with
    no shell step and produce the same clustering.
    """
    exe = _which("mmseqs")
    assert exe
    launch = _mmseqs_launcher(exe)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        fa = td_p / "in.fasta"
        _write_fasta(seqs, fa)
        db, clu, tsv = td_p / "DB", td_p / "clu", td_p / "clu.tsv"

        def _run(args: list[str]) -> None:
            r = subprocess.run(launch + args, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(
                    f"mmseqs {args[0]} failed (exit {r.returncode}).\n"
                    f"stdout tail: {r.stdout[-800:]}\nstderr tail: {r.stderr[-800:]}"
                )

        _run(["createdb", str(fa), str(db), "-v", "1"])
        _run(["cluster", str(db), str(clu), str(td_p / "tmpd"),
              "--min-seq-id", str(identity), "-c", str(coverage),
              "--cov-mode", "0", "-v", "1"])
        _run(["createtsv", str(db), str(db), str(clu), str(tsv), "-v", "1"])

        if not tsv.exists():
            raise RuntimeError(f"mmseqs produced no cluster TSV at {tsv}")

        rep_of: dict[int, int] = {}
        reps: dict[str, int] = {}
        for line in tsv.read_text().splitlines():
            if not line.strip():
                continue
            rep, member = line.split("\t")[:2]
            cid = reps.setdefault(rep, len(reps))
            rep_of[int(member[1:])] = cid

    missing = [i for i in range(len(seqs)) if i not in rep_of]
    if missing:
        raise RuntimeError(
            f"mmseqs did not assign {len(missing)} of {len(seqs)} sequences "
            f"(first few: {missing[:5]}). Refusing to guess their clusters."
        )
    return np.array([rep_of[i] for i in range(len(seqs))], dtype=np.int32)


def _cluster_cdhit(seqs: list[str], identity: float) -> np.ndarray:
    exe = _which("cd-hit", "cdhit")
    assert exe
    word = 5 if identity >= 0.7 else 4 if identity >= 0.6 else 3 if identity >= 0.5 else 2
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        fa = td_p / "in.fasta"
        _write_fasta(seqs, fa)
        out = td_p / "out"
        subprocess.run([exe, "-i", str(fa), "-o", str(out), "-c", str(identity),
                        "-n", str(word), "-M", "2000", "-d", "0"],
                       check=True, capture_output=True)
        labels = np.full(len(seqs), -1, dtype=np.int32)
        cid = -1
        for line in (td_p / "out.clstr").read_text().splitlines():
            if line.startswith(">Cluster"):
                cid += 1
            elif ">s" in line:
                idx = int(line.split(">s")[1].split("...")[0])
                labels[idx] = cid
    if (labels < 0).any():
        raise RuntimeError("cd-hit did not assign every sequence; refusing to guess.")
    return labels


def _kmers(seq: str, k: int) -> frozenset[str]:
    if len(seq) < k:
        return frozenset({seq})
    return frozenset(seq[i:i + k] for i in range(len(seq) - k + 1))


def _cluster_kmer_jaccard(
    seqs: list[str], threshold: float, k: int, max_candidates: int
) -> np.ndarray:
    """Greedy single-pass clustering, longest sequence first.

    An inverted k-mer index supplies candidate neighbours so this stays near
    linear instead of comparing all pairs. Only existing cluster representatives
    are ever compared against, which is what makes it greedy: the result depends
    on the length ordering, which is fixed and deterministic.

    DETERMINISM NOTE -- do not replace the sorted() calls below with plain set
    iteration. `_kmers` returns a frozenset of strings, and CPython randomises
    string hashing per process unless PYTHONHASHSEED is fixed, so set iteration
    order differs between runs. That order decides tie-breaking in this greedy
    assignment and which entries survive the max_candidates truncation, so with
    unsorted iteration the same seed produced DIFFERENT cluster memberships in
    different processes. Measured: two runs at seed 0 gave identical feature and
    label hashes but split_cluster hashes f1c43037 vs d975a258, and cluster-split
    PR-AUC of 0.9485 vs 0.9216. Sorting makes it exact.
    """
    sets = [_kmers(s, k) for s in seqs]
    sorted_sets = [sorted(s) for s in sets]
    order = sorted(range(len(seqs)), key=lambda i: (-len(seqs[i]), seqs[i]))

    labels = np.full(len(seqs), -1, dtype=np.int32)
    rep_sets: list[frozenset[str]] = []
    index: dict[str, list[int]] = defaultdict(list)  # kmer -> cluster ids

    for i in order:
        ks = sets[i]
        counts: dict[int, int] = defaultdict(int)
        for km in sorted_sets[i]:
            bucket = index.get(km)
            if bucket is None:
                continue
            if len(bucket) > max_candidates:
                bucket = bucket[:max_candidates]
            for cid in bucket:
                counts[cid] += 1

        best_cid, best_j = -1, 0.0
        # Ties broken by cluster id, so the winner never depends on dict order.
        for cid, inter in sorted(counts.items(),
                                 key=lambda kv: (-kv[1], kv[0]))[:max_candidates]:
            union = len(ks) + len(rep_sets[cid]) - inter
            j = inter / union if union else 0.0
            if j > best_j:
                best_cid, best_j = cid, j

        if best_j >= threshold:
            labels[i] = best_cid
        else:
            cid = len(rep_sets)
            rep_sets.append(ks)
            labels[i] = cid
            for km in sorted_sets[i]:
                index[km].append(cid)
    return labels


def cluster_sequences(
    seqs: list[str],
    *,
    identity: float = 0.3,
    coverage: float = 0.8,
    backend: str = "auto",
    kmer_k: int = 3,
    kmer_threshold: float = KMER_DEFAULT_THRESHOLD,
    max_candidates: int = 200,
) -> tuple[np.ndarray, dict]:
    chosen = available_backend(backend)
    meta: dict = {
        "backend_requested": backend,
        "backend_used": chosen,
        "identity_threshold": identity,
        "coverage": coverage,
        "n_sequences": len(seqs),
        "identity_is_approximate": False,
    }

    if chosen == "mmseqs":
        labels = _cluster_mmseqs(seqs, identity, coverage)
    elif chosen == "cd-hit":
        labels = _cluster_cdhit(seqs, identity)
        if identity < 0.4:
            meta["warning"] = (
                "CD-HIT's own documentation calls identity thresholds below 0.4 "
                "unreliable; treat these clusters as approximate."
            )
            meta["identity_is_approximate"] = True
    elif chosen == "kmer-jaccard":
        labels = _cluster_kmer_jaccard(seqs, kmer_threshold, kmer_k, max_candidates)
        eff = effective_identity_for(kmer_threshold)
        meta.update(
            kmer_k=kmer_k,
            kmer_jaccard_threshold=kmer_threshold,
            identity_is_approximate=True,
            effective_identity_estimate=eff,
            understates_leakage=eff > identity,
            warning=(
                f"k-mer Jaccard clustering (k={kmer_k}, J>={kmer_threshold}) is NOT "
                f"sequence identity. Measured calibration puts this threshold at an "
                f"effective cut near {eff:.0%} identity, not the requested "
                f"{identity:.0%}. A 30% cut is NOT achievable with k-mers on "
                f"full-length proteins -- at that identity the signal falls below "
                f"the unrelated-pair background (see "
                f"reports/kmer_calibration_meltome_k3.json). Remote homologues "
                f"therefore remain split across train and test, so metrics from "
                f"this split are OPTIMISTIC. Install MMseqs2 for a true "
                f"{identity:.0%} identity split."
            ),
        )
    else:
        raise ValueError(f"unknown clustering backend: {chosen!r}")

    sizes = np.bincount(labels)
    meta.update(
        n_clusters=int(labels.max()) + 1,
        largest_cluster=int(sizes.max()),
        singleton_clusters=int((sizes == 1).sum()),
        mean_cluster_size=round(float(sizes.mean()), 3),
    )
    return labels, meta
