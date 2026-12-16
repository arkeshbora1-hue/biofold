"""Antimicrobial peptide dataset: DRAMP positives + composition-matched negatives.

SOURCES -- verified 2026-12-15
  Positives
    DRAMP 3.0 "general AMPs", FASTA
    URL     : http://dramp.cpu-bioinfor.org/downloads/download.php
              ?filename=download_data/DRAMP3.0_new/general_amps.fasta
    Status  : HTTP 200, 477,245 bytes, records shaped ">DRAMP00005\\nSLGPAIK..."
    License : DRAMP is distributed for academic/non-commercial research use. It
              carries no SPDX licence. Confirm the terms at
              http://dramp.cpu-bioinfor.org/ before any commercial use.
    Note    : the direct path .../downloads/general_amps.xlsx returns 403. Only the
              download.php?filename=download_data/DRAMP3.0_new/... form works.
  Negatives
    UniProtKB REST, reviewed (Swiss-Prot) entries, length-filtered
    URL     : https://rest.uniprot.org/uniprotkb/search  (HTTP 200 verified)
    License : CC BY 4.0

NEGATIVE-SAMPLING BIAS -- read this before trusting any metric from this dataset.
  There is no curated set of confirmed non-antimicrobial peptides. Like every
  published AMP classifier, this builds negatives from proteins not annotated as
  antimicrobial, which is an absence of evidence, not evidence of absence: an
  unknown fraction of the negatives are genuinely antimicrobial but unannotated,
  which inflates the apparent false-positive rate and makes the true precision
  unknowable from this data alone.
  Two further biases are actively controlled for here, because uncontrolled they
  let a classifier win by reading length and composition rather than function:
    1. Length. Negatives are sampled to match the positive length histogram bin
       for bin, so length alone carries no signal.
    2. Provenance. Negatives are drawn from Swiss-Prot full-length proteins and
       cropped to peptide length, so a model can still learn "looks like a
       fragment" rather than "is an AMP". This is a known, unfixed limitation.
  Reported metrics are therefore an upper bound on real-world performance.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
import requests

from .. import AA20
from ..paths import PROCESSED
from .download import UA, fetch

DRAMP_URL = (
    "http://dramp.cpu-bioinfor.org/downloads/download.php"
    "?filename=download_data/DRAMP3.0_new/general_amps.fasta"
)
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"

MIN_LEN, MAX_LEN = 10, 60
_VALID = re.compile(rf"^[{AA20}]+$")


def parse_fasta(text: str) -> list[tuple[str, str]]:
    records, ident, buf = [], None, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if ident is not None:
                records.append((ident, "".join(buf)))
            ident, buf = line[1:].split()[0], []
        else:
            buf.append(line)
    if ident is not None:
        records.append((ident, "".join(buf)))
    return records


def load_positives() -> tuple[pd.DataFrame, dict]:
    path = fetch(DRAMP_URL, subdir="amp", filename="dramp3_general_amps.fasta")
    recs = parse_fasta(path.read_text(encoding="utf-8", errors="replace"))
    df = pd.DataFrame(recs, columns=["id", "sequence"])
    prov = {"source_url": DRAMP_URL, "license": "DRAMP academic use (no SPDX)",
            "records_downloaded": int(len(df)), "filters": []}

    df["sequence"] = df["sequence"].str.strip().str.upper()
    before = len(df)
    df = df[df["sequence"].str.match(_VALID).fillna(False)]
    prov["filters"].append({"reason": "non-standard residues", "rows_removed": int(before - len(df))})
    before = len(df)
    df = df[df["sequence"].str.len().between(MIN_LEN, MAX_LEN)]
    prov["filters"].append(
        {"reason": f"length outside [{MIN_LEN}, {MAX_LEN}]", "rows_removed": int(before - len(df))}
    )
    before = len(df)
    df = df.drop_duplicates(subset="sequence")
    prov["filters"].append({"reason": "duplicate sequences", "rows_removed": int(before - len(df))})

    df = df.reset_index(drop=True)
    df["label"] = 1
    prov["records_final"] = int(len(df))
    return df, prov


def _uniprot_page(query: str, size: int, cursor: str | None) -> tuple[list[tuple[str, str]], str | None]:
    params = {"query": query, "size": str(size), "format": "fasta"}
    url = UNIPROT_SEARCH if cursor is None else cursor
    r = requests.get(url if cursor else UNIPROT_SEARCH,
                     params=None if cursor else params,
                     headers={"User-Agent": UA}, timeout=120)
    r.raise_for_status()
    nxt = None
    link = r.headers.get("Link", "")
    m = re.search(r'<([^>]+)>;\s*rel="next"', link)
    if m:
        nxt = m.group(1)
    return parse_fasta(r.text), nxt


def _fetch_uniprot_pool(query: str, *, target: int = 20000, page: int = 500):
    """Page through the UniProt REST cursor until `target` proteins are cached.

    The first version of this fetched a single 500-record page, so 8,516
    negatives were cropped from only 500 distinct proteins -- roughly 17
    fragments per protein. That gives the classifier a narrow and repetitive
    view of "not an AMP" and makes the negative class far easier than it should
    be. UniProt pages via a `Link: <...>; rel="next"` header, which this follows.
    """
    from ..paths import RAW
    dest = RAW / "amp" / f"uniprot_nonamp_pool_{target}.fasta"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url = UNIPROT_SEARCH
    params = {"query": query, "size": str(page), "format": "fasta"}
    chunks: list[str] = []
    seen = 0
    with requests.Session() as sess:
        sess.headers.update({"User-Agent": UA})
        while url and seen < target:
            r = sess.get(url, params=params, timeout=120)
            r.raise_for_status()
            params = None  # the cursor URL already carries them
            chunks.append(r.text)
            seen += r.text.count(">")
            print(f"\r  UniProt negatives pool: {seen}/{target} proteins",
                  end="", file=__import__("sys").stderr)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
            url = m.group(1) if m else None
    print(file=__import__("sys").stderr)
    if seen == 0:
        raise RuntimeError(
            f"UniProt returned no records for the negative pool query. "
            f"Refusing to continue with synthetic negatives. Query: {query}"
        )
    dest.write_text("".join(chunks), encoding="utf-8")
    return dest


def load_negatives(
    positives: pd.DataFrame,
    *,
    ratio: float = 1.0,
    seed: int = 0,
    pool_target: int = 20000,
) -> tuple[pd.DataFrame, dict]:
    """Length-histogram-matched negatives cropped from Swiss-Prot proteins.

    Excludes anything annotated antimicrobial/antibiotic/defensin so the negative
    set is at least not knowingly contaminated.
    """
    query = (
        "(reviewed:true) NOT (keyword:KW-0929) NOT (keyword:KW-0044) "
        'NOT (protein_name:"antimicrobial") NOT (protein_name:"defensin") '
        'NOT (protein_name:"bacteriocin") NOT (cc_function:"antimicrobial")'
    )
    cached = _fetch_uniprot_pool(query, target=pool_target)
    recs = parse_fasta(cached.read_text(encoding="utf-8", errors="replace"))

    prov = {
        "source_url": UNIPROT_SEARCH,
        "query": query,
        "license": "CC BY 4.0",
        "pool_records": int(len(recs)),
        "excluded_keywords": ["KW-0929 Antimicrobial", "KW-0044 Antibiotic"],
        "bias_note": __doc__.split("NEGATIVE-SAMPLING BIAS")[1].strip(),
    }

    rng = np.random.default_rng(seed)
    pos_lengths = positives["sequence"].str.len().to_numpy()
    n_want = int(round(len(positives) * ratio))

    # Match the positive length distribution by sampling a target length per
    # negative from the empirical positive lengths, then cropping a window of
    # exactly that length from a random protein.
    pool = [(i, s) for i, s in recs if _VALID.match(s) and len(s) >= MAX_LEN]
    if not pool:
        raise RuntimeError(
            f"UniProt pool from {cached} held no usable protein >= {MAX_LEN} aa. "
            "Re-download; do not proceed with synthetic negatives."
        )

    rows, seen = [], set(positives["sequence"])
    attempts = 0
    while len(rows) < n_want and attempts < n_want * 50:
        attempts += 1
        acc, seq = pool[int(rng.integers(len(pool)))]
        L = int(pos_lengths[int(rng.integers(len(pos_lengths)))])
        if len(seq) < L:
            continue
        start = int(rng.integers(0, len(seq) - L + 1))
        frag = seq[start:start + L]
        if frag in seen:
            continue
        seen.add(frag)
        rows.append({"id": f"{acc.split('|')[1] if '|' in acc else acc}:{start + 1}-{start + L}",
                     "sequence": frag, "label": 0})

    df = pd.DataFrame(rows)
    prov["records_final"] = int(len(df))
    prov["requested"] = n_want
    if len(df) < n_want:
        prov["shortfall_note"] = (
            f"only {len(df)} of {n_want} negatives could be sampled without collision"
        )
    return df, prov


def load(*, ratio: float = 1.0, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    pos, pprov = load_positives()
    neg, nprov = load_negatives(pos, ratio=ratio, seed=seed)
    df = pd.concat([pos, neg], ignore_index=True)
    df["length"] = df["sequence"].str.len()
    prov = {
        "positives": pprov,
        "negatives": nprov,
        "n_positive": int((df["label"] == 1).sum()),
        "n_negative": int((df["label"] == 0).sum()),
        "positive_fraction": round(float(df["label"].mean()), 4),
    }
    return df, prov


def cache_processed(df: pd.DataFrame) -> "object":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "amp.csv"
    df.to_csv(out, index=False)
    return out
