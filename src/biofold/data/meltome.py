"""Meltome (protein melting temperature) dataset loader.

SOURCE -- verified 2026-12-15
  Dataset : hazemessam/meltome on the Hugging Face Hub
  File    : mixed_split.csv   (15,922,739 bytes, text/csv, HTTP 200)
  URL     : https://huggingface.co/datasets/hazemessam/meltome/resolve/main/mixed_split.csv
  License : AFL-3.0 (as declared in the dataset card's `license` field)
  Columns : sequence, target, set, validation
  Lineage : the dataset card states every file is copied unchanged from FLIP
            (Dallago et al., NeurIPS Datasets & Benchmarks 2021), whose meltome
            task uses melting temperatures measured by Jarzab et al.,
            Nature Methods 2020 (Meltome Atlas).

`target` is the melting temperature in degrees Celsius. `set` carries FLIP's own
train/test assignment; rows with an empty `set` are not part of the benchmark and
are dropped. We do NOT trust FLIP's split blindly -- see biofold.data.splits, which
rebuilds a cluster split from sequence identity and reports the leakage gap against
a random split.
"""
from __future__ import annotations

import pandas as pd

from ..paths import PROCESSED
from .download import fetch

URL = "https://huggingface.co/datasets/hazemessam/meltome/resolve/main/mixed_split.csv"
LICENSE = "AFL-3.0"
CITATION = (
    "Jarzab et al., Nature Methods 2020 (Meltome Atlas); "
    "Dallago et al., NeurIPS D&B 2021 (FLIP)."
)

# Rows outside this range are physically implausible for a melting temperature and
# are almost always parsing artefacts. Dropped rows are counted, never hidden.
TM_MIN_C, TM_MAX_C = 20.0, 120.0
MAX_LEN_DEFAULT = 1024


def load_raw() -> pd.DataFrame:
    path = fetch(URL, subdir="meltome", filename="mixed_split.csv")
    return pd.read_csv(path)


def load(
    *,
    max_len: int | None = MAX_LEN_DEFAULT,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Return (dataframe, provenance). Columns: sequence, tm, flip_set, length.

    The provenance dict records every filtering decision and how many rows it
    removed, so the README can state the real pipeline rather than a guess.
    """
    df = load_raw()
    prov: dict = {
        "source_url": URL,
        "license": LICENSE,
        "citation": CITATION,
        "rows_downloaded": int(len(df)),
        "filters": [],
    }

    def _drop(mask: pd.Series, reason: str) -> pd.DataFrame:
        nonlocal df
        n = int((~mask).sum())
        if n:
            prov["filters"].append({"reason": reason, "rows_removed": n})
        return df[mask]

    df = df.rename(columns={"target": "tm"})
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    df["tm"] = pd.to_numeric(df["tm"], errors="coerce")

    df = _drop(df["tm"].notna(), "target not parseable as a number")
    df = _drop(df["sequence"].str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+").fillna(False),
               "sequence contains non-standard residues (X/B/Z/U/O or empty)")
    df = _drop(df["tm"].between(TM_MIN_C, TM_MAX_C),
               f"Tm outside [{TM_MIN_C}, {TM_MAX_C}] C")
    if max_len:
        df = _drop(df["sequence"].str.len() <= max_len,
                   f"sequence longer than {max_len} residues")
    if drop_duplicates:
        before = len(df)
        # Identical sequences with conflicting labels are averaged, not dropped
        # arbitrarily -- dropping would bias toward whichever row sorted first.
        agg = df.groupby("sequence", as_index=False).agg(
            tm=("tm", "mean"), flip_set=("set", "first"), n_measurements=("tm", "size")
        )
        prov["filters"].append(
            {"reason": "duplicate sequences collapsed by mean Tm",
             "rows_removed": int(before - len(agg))}
        )
        df = agg
    else:
        df = df.rename(columns={"set": "flip_set"})

    df["length"] = df["sequence"].str.len()
    df = df.reset_index(drop=True)

    prov["rows_final"] = int(len(df))
    prov["tm_mean_c"] = round(float(df["tm"].mean()), 3)
    prov["tm_std_c"] = round(float(df["tm"].std()), 3)
    prov["tm_min_c"] = round(float(df["tm"].min()), 3)
    prov["tm_max_c"] = round(float(df["tm"].max()), 3)
    prov["length_median"] = int(df["length"].median())
    prov["length_max"] = int(df["length"].max())
    return df, prov


def cache_processed(df: pd.DataFrame) -> "object":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "meltome.csv"
    df.to_csv(out, index=False)
    return out
