"""Frozen ESM-2 embeddings, cached to disk.

Model sizes, smallest first. Download sizes are what the Hub reports for the
safetensors weights; verify before assuming, they change with repo revisions.
  facebook/esm2_t6_8M_UR50D      ~  31 MB   dim  320
  facebook/esm2_t12_35M_UR50D    ~ 136 MB   dim  480
  facebook/esm2_t30_150M_UR50D   ~ 598 MB   dim  640
  facebook/esm2_t33_650M_UR50D   ~ 2.6 GB   dim 1280

The 650M model is the one the literature uses and the default in configs/*_esm.yaml.
On an 8 GB GPU it fits for inference at modest batch sizes but not for full
fine-tuning; this module only ever runs it under no_grad.

Caching: embeddings are keyed by (model, pooling, max_len, sha1 of the sequence
list) and stored as a single .npy plus a .json manifest. A cache hit is reported,
so a run can never quietly reuse embeddings from a different model.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from ..paths import CACHE

DIMS = {
    "facebook/esm2_t6_8M_UR50D": 320,
    "facebook/esm2_t12_35M_UR50D": 480,
    "facebook/esm2_t30_150M_UR50D": 640,
    "facebook/esm2_t33_650M_UR50D": 1280,
}


def pick_device(requested: str = "auto") -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def device_report() -> dict:
    try:
        import torch
    except ImportError:
        return {"torch": None, "cuda": False,
                "note": "torch not installed; ESM features unavailable"}
    except Exception as exc:
        # torch can be installed and still fail to import. On Windows its CUDA
        # DLLs hit MAX_PATH and raise FileNotFoundError [WinError 206] "The
        # filename or extension is too long" when the venv sits on a deep path.
        # Catching only ImportError would turn that into a crash mid-run.
        return {"torch": None, "cuda": False,
                "note": f"torch present but failed to import: {type(exc).__name__}: {exc}",
                "hint": ("on Windows this is usually MAX_PATH: map a short drive "
                         "with `subst X: <project>` and run from there")}
    info = {"torch": torch.__version__, "cuda": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_gb"] = round(props.total_memory / 1e9, 2)
        info["compute_capability"] = f"{props.major}.{props.minor}"
    return info


_MODELS: dict[tuple[str, str], tuple] = {}


def load_model(model_name: str, dev: str):
    """Load (tokenizer, encoder) once per (model, device) and reuse it.

    This cache is load-bearing, not an optimisation. Without it, every call to
    embed() built a fresh EsmModel and moved it to the GPU. The AMP generation
    loop calls embed() once per generation, so a 40-generation search allocated
    650M parameters forty times and never freed the earlier copies -- the run
    died with `torch.AcceleratorError: CUDA error: out of memory` partway
    through generation, after the classifier had trained fine. Note that the
    OutOfMemoryError retry inside embed() cannot help there: it guards the
    forward pass, not model construction.

    add_pooling_layer=False: EsmModel otherwise attaches a pooler whose weights
    are NOT in the checkpoint and are randomly initialised ("pooler.dense.weight
    MISSING" in the load report). This code pools last_hidden_state itself and
    never reads pooler_output, so those weights were unused -- but carrying
    random weights in a frozen feature extractor is an accident waiting to
    happen, so they are not created at all. The "lm_head.* UNEXPECTED" entries
    are the masked-LM head being correctly discarded; we want the encoder.
    """
    key = (model_name, dev)
    if key not in _MODELS:
        from transformers import AutoTokenizer, EsmModel
        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = EsmModel.from_pretrained(
            model_name, add_pooling_layer=False).to(dev).eval()
        for p in mdl.parameters():      # frozen: no autograd state, no grads
            p.requires_grad_(False)
        _MODELS[key] = (tok, mdl)
    return _MODELS[key]


def unload_models() -> None:
    """Drop cached models and free GPU memory. For tests and long pipelines."""
    _MODELS.clear()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _cache_key(seqs: list[str], model: str, pooling: str, max_len: int) -> str:
    h = hashlib.sha1()
    h.update(f"{model}|{pooling}|{max_len}|{len(seqs)}".encode())
    for s in seqs:
        h.update(s.encode())
        h.update(b"\0")
    return h.hexdigest()[:20]


def embed(
    seqs: list[str],
    *,
    model_name: str = "facebook/esm2_t33_650M_UR50D",
    pooling: str = "mean",
    max_len: int = 1022,
    batch_size: int = 8,
    device: str = "auto",
    use_cache: bool = True,
    progress: bool = True,
) -> tuple[np.ndarray, dict]:
    """Return (embeddings [n, dim], metadata). Requires torch + transformers."""
    key = _cache_key(seqs, model_name, pooling, max_len)
    npy = CACHE / f"esm_{key}.npy"
    man = CACHE / f"esm_{key}.json"

    if use_cache and npy.exists() and man.exists():
        meta = json.loads(man.read_text())
        meta["cache"] = "hit"
        arr = np.load(npy)
        if progress:
            print(f"  ESM cache hit: {npy.name}  shape={arr.shape}  model={meta['model']}")
        return arr, meta

    import torch

    dev = pick_device(device)
    t0 = time.time()
    tok, mdl = load_model(model_name, dev)
    load_s = time.time() - t0

    # Longest-first batching keeps padding waste down without reordering the output.
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    dim = mdl.config.hidden_size
    out = np.zeros((len(seqs), dim), dtype=np.float32)

    def _encode(idxs: list[int]) -> np.ndarray:
        batch = [seqs[i][:max_len] for i in idxs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len + 2)
        enc = {k: v.to(dev) for k, v in enc.items()}
        hidden = mdl(**enc).last_hidden_state  # [B, L, D]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        # Drop BOS/EOS before pooling: they carry no residue identity and
        # including them shifts short-sequence embeddings noticeably.
        mask[:, 0, :] = 0
        lens = enc["attention_mask"].sum(1)
        for r in range(mask.shape[0]):
            mask[r, int(lens[r]) - 1, :] = 0

        if pooling == "mean":
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        elif pooling == "max":
            pooled = (hidden.masked_fill(mask == 0, -1e9)).max(1).values
        elif pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            raise ValueError(f"unknown pooling: {pooling!r}")
        return pooled.float().cpu().numpy()

    t0 = time.time()
    oom_splits = 0
    with torch.no_grad():
        b = 0
        cur_bs = batch_size
        while b < len(order):
            idxs = order[b:b + cur_bs]
            try:
                out[idxs] = _encode(idxs)
            except torch.cuda.OutOfMemoryError:
                # Sequences are processed longest-first, so OOM shows up at the
                # start on a small card. Halve and retry rather than losing the
                # whole run; a batch of 1 that still OOMs is a real failure.
                torch.cuda.empty_cache()
                if cur_bs == 1:
                    raise RuntimeError(
                        f"CUDA OOM on a single sequence of length "
                        f"{len(seqs[idxs[0]])}. Lower max_len or use a smaller "
                        f"ESM checkpoint."
                    ) from None
                cur_bs = max(1, cur_bs // 2)
                oom_splits += 1
                if progress:
                    print(f"\n  CUDA OOM -> batch_size {cur_bs}")
                continue
            b += len(idxs)
            if progress:
                print(f"\r  ESM {model_name.split('/')[-1]}: {b}/{len(order)} "
                      f"(bs={cur_bs})", end="")
    if progress:
        print()
    embed_s = time.time() - t0

    meta = {
        "model": model_name,
        "dim": int(dim),
        "pooling": pooling,
        "max_len": max_len,
        "device": dev,
        "n_sequences": len(seqs),
        "truncated_sequences": int(sum(1 for s in seqs if len(s) > max_len)),
        "load_seconds": round(load_s, 1),
        "embed_seconds": round(embed_s, 1),
        "cache": "miss",
        "oom_batch_splits": oom_splits,
        "final_batch_size": cur_bs,
        "frozen": True,
    }
    if use_cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(npy, out)
        man.write_text(json.dumps(meta, indent=2))
    return out, meta


def per_residue(
    seq: str,
    *,
    model_name: str = "facebook/esm2_t33_650M_UR50D",
    max_len: int = 1022,
    device: str = "auto",
) -> np.ndarray:
    """Per-residue hidden states for one sequence, [L, D]. Used by the API."""
    import torch

    dev = pick_device(device)
    tok, mdl = load_model(model_name, dev)
    with torch.no_grad():
        enc = tok([seq[:max_len]], return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        h = mdl(**enc).last_hidden_state[0, 1:-1, :]
    return h.float().cpu().numpy()
