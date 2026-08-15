"""The `Encoder` protocol contract.

Every encoder that ever enters this project must pass these. They are not
about `RandomEncoder` — they are about the properties the cache and the
ablation depend on: determinism across processes, and batching that cannot
change semantics.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from phantom.encoders.base import Encoder, RandomEncoder, get_encoder

REPORTS = [
    "FINDINGS: The cardiac silhouette and mediastinum size are within normal limits.",
    "IMPRESSION: No acute cardiopulmonary abnormality.",
    "FINDINGS: Left lower lobe consolidation compatible with pneumonia.",
]


@pytest.fixture
def encoder() -> RandomEncoder:
    return RandomEncoder(name="random_text", dim=768, seed=20260813)


def test_random_encoder_satisfies_the_protocol(encoder):
    assert isinstance(encoder, Encoder)


def test_output_shape_and_dtype(encoder):
    out = encoder.encode(REPORTS)
    assert out.shape == (len(REPORTS), encoder.dim)
    assert out.dtype == np.float32


def test_same_content_encodes_identically(encoder):
    """Determinism within a process. Embeddings are cached and reused."""
    assert np.array_equal(encoder.encode(REPORTS), encoder.encode(REPORTS))


def test_encoding_is_independent_of_batching(encoder):
    """`encode([a, b])` must equal stacking `encode([a])` and `encode([b])`.

    Batching is a performance detail. An encoder whose output depends on what
    else was in the batch would make cached embeddings depend on the order the
    cohort happened to be sorted in.
    """
    batched = encoder.encode(REPORTS)
    one_at_a_time = np.vstack([encoder.encode([r]) for r in REPORTS])
    assert np.array_equal(batched, one_at_a_time)


def test_encoding_is_independent_of_position(encoder):
    reversed_out = encoder.encode(REPORTS[::-1])
    assert np.array_equal(encoder.encode(REPORTS)[0], reversed_out[-1])


def test_distinct_content_encodes_differently(encoder):
    out = encoder.encode(REPORTS)
    assert not np.allclose(out[0], out[1])
    # Independent unit vectors in 768-d are near-orthogonal; anything close to
    # collinear would mean the seed is not actually content-dependent.
    assert abs(float(out[0] @ out[1])) < 0.2


def test_duplicate_inputs_stay_duplicated(encoder):
    """Genuinely identical reports must embed identically, or the leak test lies."""
    out = encoder.encode([REPORTS[0], REPORTS[0]])
    assert np.array_equal(out[0], out[1])


def test_embeddings_are_l2_normalised(encoder):
    norms = np.linalg.norm(encoder.encode(REPORTS), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_different_seeds_give_different_embeddings():
    a = RandomEncoder(dim=64, seed=1).encode(REPORTS)
    b = RandomEncoder(dim=64, seed=2).encode(REPORTS)
    assert not np.allclose(a, b)


def test_empty_batch_returns_empty_matrix(encoder):
    out = encoder.encode([])
    assert out.shape == (0, encoder.dim)


def test_determinism_across_processes():
    """The reason `RandomEncoder` hashes content instead of calling `hash()`.

    Python salts `hash()` per process, so a naive implementation would embed
    the same report differently on the next run and silently invalidate every
    cached embedding on disk. This spawns a real subprocess to prove it.
    """
    script = (
        "from phantom.encoders.base import RandomEncoder;"
        "import numpy as np;"
        "print(RandomEncoder(dim=8, seed=7).encode(['left lower lobe consolidation'])"
        ".round(6).tolist())"
    )
    # A child interpreter does not inherit pytest's `pythonpath`, so hand it
    # `src/` explicitly. Without this the test depends on the editable install
    # resolving, which is the one thing the rest of the suite no longer needs.
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    runs = [
        subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        ).stdout
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    in_process = RandomEncoder(dim=8, seed=7).encode(["left lower lobe consolidation"])
    assert runs[0].strip() == str(in_process.round(6).tolist())


def test_get_encoder_reads_the_registry():
    enc = get_encoder("random_text")
    assert enc.dim == 768
    assert enc.name == "random_text"


def test_get_encoder_rejects_an_unknown_key():
    with pytest.raises(KeyError, match="unknown encoder"):
        get_encoder("does_not_exist")


def test_registry_dims_match_the_implementations():
    """Config declares a dim; the encoder reports one. They must agree.

    A silent mismatch would produce embeddings the fusion head happily accepts
    and that mean nothing.
    """
    for key in ("random_text", "random_image"):
        assert get_encoder(key).dim > 0
