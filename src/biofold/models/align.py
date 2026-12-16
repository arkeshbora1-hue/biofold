"""Global alignment with an affine-ish gap penalty, in NumPy.

Why this exists instead of Bio.Align: Biopython's aligner is a compiled
extension, and on Windows its DLL fails to load when the install path is long
(`ImportError: DLL load failed while importing _aligncore: The filename or
extension is too long`), which is exactly what happened on the machine this was
built on. Sequence identity decides which generated peptides get reported, so
that check must not depend on whether a DLL happens to load. Biopython is still
used for ProtParam, which is pure Python and loads fine.

This is Needleman-Wunsch with a linear gap penalty, one row at a time. For the
10-60 residue peptides this project aligns it is fast enough, and it is exact --
no heuristic banding.

END GAPS ARE FREE, and that is deliberate. Under strict global alignment a
20-residue peptide that is an exact substring of a 45-residue training AMP
scores 6 matches minus 25 end gaps, i.e. zero identity -- so the novelty filter
would wave through a verbatim fragment of a known AMP as "novel". That is the
single worst failure this filter can have. Free end gaps (semi-global / overlap
alignment) make that case score 1.0 and get rejected. Internal gaps are still
penalised.
"""
from __future__ import annotations

import numpy as np

MATCH = 1.0
MISMATCH = 0.0
GAP = -1.0


def nw_score(a: str, b: str, *, match: float = MATCH, mismatch: float = MISMATCH,
             gap: float = GAP, free_end_gaps: bool = True) -> float:
    """Alignment score. With free_end_gaps=True this is semi-global (overlap)
    alignment: leading and trailing gaps in either sequence cost nothing, so the
    score reports the best shared stretch. With free_end_gaps=False it is strict
    Needleman-Wunsch."""
    if not a or not b:
        return 0.0 if free_end_gaps else gap * max(len(a), len(b))
    n, m = len(a), len(b)
    b_arr = np.frombuffer(b.encode("ascii"), dtype=np.uint8)

    if free_end_gaps:
        prev = np.zeros(m + 1, dtype=np.float64)
    else:
        prev = np.arange(m + 1, dtype=np.float64) * gap
    cur = np.empty(m + 1, dtype=np.float64)
    best_last_col = -np.inf

    for i in range(1, n + 1):
        cur[0] = 0.0 if free_end_gaps else i * gap
        sub = np.where(b_arr == ord(a[i - 1]), match, mismatch)
        diag = prev[:-1] + sub          # [m]
        up = prev[1:] + gap             # [m]
        # The left-dependency makes the row inherently sequential; this inner
        # loop is the cost of an exact result. Peptides are short, so it is fine.
        for j in range(1, m + 1):
            best = diag[j - 1]
            if up[j - 1] > best:
                best = up[j - 1]
            left = cur[j - 1] + gap
            cur[j] = left if left > best else best
        if free_end_gaps:
            best_last_col = max(best_last_col, cur[m])
        prev, cur = cur, prev

    if free_end_gaps:
        # Free trailing gaps: the alignment may end anywhere in the last row
        # (gap out of `a`) or the last column (gap out of `b`).
        return float(max(best_last_col, prev[1:].max(), 0.0))
    return float(prev[m])


def identity(a: str, b: str) -> float:
    """Identity = aligned match count / length of the shorter sequence.

    With match=1, mismatch=0, gap=-1 and free end gaps, the score equals matches
    minus internal gaps, so this is a conservative lower bound on the true match
    count -- it can understate identity but never overstate it. Understating is
    the wrong direction for a novelty filter, so the gap penalty is kept mild.
    The shorter sequence as denominator means a candidate cannot dilute its
    identity by padding itself with extra residues.
    """
    if not a or not b:
        return 0.0
    s = nw_score(a, b)
    return max(0.0, min(1.0, s / max(min(len(a), len(b)), 1)))


class KmerNoveltyIndex:
    """Fast approximate novelty score, for use INSIDE a generation loop.

    Exact alignment against every training peptide is far too slow to call once
    per candidate per generation. This indexes training k-mers once, then scores
    a candidate by the fraction of its k-mers already seen in training. That is
    a cheap upper bound on similarity: a candidate sharing few k-mers with
    training cannot be a close homologue of anything in it.

    It is a SEARCH SIGNAL, not the reported number. The committed
    max_identity_to_training column still comes from exact alignment.
    """

    def __init__(self, references: list[str], k: int = 4):
        self.k = k
        self.seen: set[str] = set()
        for r in references:
            for i in range(max(len(r) - k + 1, 1)):
                self.seen.add(r[i:i + k])

    def shared_fraction(self, seq: str) -> float:
        if len(seq) < self.k:
            return 1.0
        ks = [seq[i:i + self.k] for i in range(len(seq) - self.k + 1)]
        return sum(1 for x in ks if x in self.seen) / len(ks)

    def novelty(self, seq: str) -> float:
        """1.0 = no k-mer appears in training, 0.0 = every k-mer does."""
        return 1.0 - self.shared_fraction(seq)


def best_identity(query: str, refs: list[str], ref_kmers: list[set[str]] | None = None,
                  *, k: int = 3, prefilter_floor: float = 0.15,
                  skip_once_above: float = 0.25) -> tuple[float, str | None]:
    """Highest identity between `query` and any of `refs`, with a k-mer prefilter."""
    qk = {query[i:i + k] for i in range(max(len(query) - k + 1, 1))}
    best, best_ref = 0.0, None
    for idx, ref in enumerate(refs):
        if ref_kmers is not None:
            shared = len(qk & ref_kmers[idx])
            if shared / max(len(qk), 1) < prefilter_floor and best > skip_once_above:
                continue
        ident = identity(query, ref)
        if ident > best:
            best, best_ref = ident, ref
            if best >= 1.0:
                break
    return best, best_ref
