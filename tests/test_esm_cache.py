"""Regression tests for the ESM model cache.

Background: embed() used to construct a fresh EsmModel and move it to the GPU on
every call. The AMP generation loop calls embed() once per generation, so a
40-generation search allocated 650M parameters forty times without freeing the
earlier copies and died with `torch.AcceleratorError: CUDA error: out of memory`
partway through generation -- after the classifier had already trained, which is
the worst place to fail. The OutOfMemoryError retry inside embed() does not
catch this: it guards the forward pass, not model construction.

These tests use the smallest ESM-2 checkpoint (~31 MB) so they stay cheap. The
memory test needs CUDA; the identity test does not.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("transformers", reason="transformers not installed")

from biofold.features import esm_embed  # noqa: E402

TINY = "facebook/esm2_t6_8M_UR50D"
PEPTIDES = ["GIGKFLHSAKKFGKAFVGEIMNS", "ILPWKWPWWPWRR", "FLPIIAKIQSGLF"] * 4


def test_load_model_returns_the_same_object_on_repeat():
    """The cache must hand back one instance, not an equal-looking new one."""
    esm_embed.unload_models()
    dev = esm_embed.pick_device("cpu")
    tok_a, mdl_a = esm_embed.load_model(TINY, dev)
    tok_b, mdl_b = esm_embed.load_model(TINY, dev)
    assert mdl_a is mdl_b, "a second load_model built a new model -- cache broken"
    assert tok_a is tok_b


def test_encoder_is_frozen():
    esm_embed.unload_models()
    _, mdl = esm_embed.load_model(TINY, esm_embed.pick_device("cpu"))
    assert not any(p.requires_grad for p in mdl.parameters()), \
        "ESM parameters are trainable; this is meant to be a frozen extractor"
    assert not mdl.training, "model left in train mode -- dropout would be active"


def test_no_random_pooler_is_created():
    """pooler.dense.* is absent from the checkpoint and would be random."""
    esm_embed.unload_models()
    _, mdl = esm_embed.load_model(TINY, esm_embed.pick_device("cpu"))
    assert getattr(mdl, "pooler", None) is None, \
        "a randomly initialised pooler exists on a frozen feature extractor"


def test_repeated_embed_is_deterministic():
    esm_embed.unload_models()
    import numpy as np
    a, _ = esm_embed.embed(PEPTIDES, model_name=TINY, batch_size=4,
                           device="cpu", progress=False, use_cache=False)
    b, _ = esm_embed.embed(PEPTIDES, model_name=TINY, batch_size=4,
                           device="cpu", progress=False, use_cache=False)
    assert np.allclose(a, b, atol=1e-5)


def test_pooling_excludes_bos_and_eos():
    """Mean pooling over BOS/EOS would make short peptides drift toward the
    special-token embedding, so the mask must drop them."""
    esm_embed.unload_models()
    import numpy as np
    one, _ = esm_embed.embed(["GIGKFLHSAKKFGKAFVGEIMNS"], model_name=TINY,
                             device="cpu", progress=False, use_cache=False)
    # Same sequence batched with a much longer one: padding plus special tokens
    # must not change its embedding.
    pair, _ = esm_embed.embed(["GIGKFLHSAKKFGKAFVGEIMNS", "A" * 120],
                              model_name=TINY, device="cpu", batch_size=2,
                              progress=False, use_cache=False)
    assert np.allclose(one[0], pair[0], atol=1e-4), \
        "embedding changed when batched with a longer sequence -- masking is wrong"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_memory_does_not_grow_across_calls():
    esm_embed.unload_models()
    torch.cuda.empty_cache()
    base = None
    for i in range(4):
        esm_embed.embed(PEPTIDES, model_name=TINY, batch_size=4,
                        device="cuda", progress=False, use_cache=False)
        alloc = torch.cuda.memory_allocated()
        if base is None:
            base = alloc
    growth_mb = (alloc - base) / 1e6
    assert growth_mb < 50, (
        f"GPU allocation grew {growth_mb:.1f} MB over 4 embed() calls -- the "
        f"model is being reloaded per call again"
    )
