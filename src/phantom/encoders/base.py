"""The `Encoder` protocol and its null implementation.

This is the design decision the rest of the project rests on (roadmap §1). The
protocol is defined *before* any encoder, so the whole pipeline — cohort ->
features -> embeddings -> fusion -> evaluation -> ablation table — can be
built, tested and debugged before a real model or credentialed data exists.

`RandomEncoder` is not a placeholder to be deleted. It is a permanent
regression test: under the null hypothesis, embeddings of noise add *nothing*
over structured features. If an arm built on `RandomEncoder` beats the
structured baseline, the pipeline has a leak. Keep it in the ablation table.
"""

from __future__ import annotations

import hashlib
from importlib import import_module
from typing import Any, Protocol, runtime_checkable

import numpy as np

from phantom.config import encoder_config


@runtime_checkable
class Encoder(Protocol):
    """Maps a batch of items to a fixed-width float32 embedding matrix.

    Implementations must be:

    - **Deterministic.** The same item encodes to the same vector on every run
      and every machine. Embeddings are cached to disk and reused across
      experiments; non-determinism would silently invalidate the cache.
    - **Order-independent.** `encode([a, b])` equals `[encode([a])[0],
      encode([b])[0]]`. Batching is a performance detail, never semantics.
    - **Frozen.** No training, no fitting on the batch. Anything fit on data
      belongs downstream of the train/test split, not here.
    """

    name: str
    dim: int

    def encode(self, batch: list) -> np.ndarray:  # -> (len(batch), dim) float32
        ...


def _stable_seed(item: Any, salt: int) -> int:
    """A 64-bit seed derived from the item's content, not its identity.

    `hash()` is salted per process in Python, so it cannot be used: the same
    report would embed differently on the next run. BLAKE2b of the item's
    repr is stable across runs, machines and interpreter versions.
    """
    payload = repr(item).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8, salt=str(salt).encode()[:16]).digest()
    return int.from_bytes(digest, "big")


class RandomEncoder:
    """Content-hash-seeded noise. The null arm.

    Deterministic in the item's *content*: identical text (or identical image
    path) always yields an identical vector, so genuinely duplicated inputs
    stay duplicated and the leak test stays honest. Distinct items are
    independent draws from N(0, 1), L2-normalised to match the geometry real
    encoders produce.
    """

    def __init__(self, name: str = "random", dim: int = 768, seed: int = 0) -> None:
        self.name = name
        self.dim = dim
        self.seed = seed

    def encode(self, batch: list) -> np.ndarray:
        out = np.empty((len(batch), self.dim), dtype=np.float32)
        for i, item in enumerate(batch):
            rng = np.random.default_rng(_stable_seed(item, self.seed))
            vec = rng.standard_normal(self.dim)
            out[i] = vec / np.linalg.norm(vec)
        return out

    def __repr__(self) -> str:
        return f"RandomEncoder(name={self.name!r}, dim={self.dim}, seed={self.seed})"


def get_encoder(key: str, config: dict | None = None) -> Encoder:
    """Instantiate the encoder registered under `key` in `config/encoders.yaml`.

    Swapping RAD-DINO for BiomedCLIP is a one-line config change, which is the
    entire point of the protocol.
    """
    config = config or encoder_config()
    registry = config["encoders"]
    if key not in registry:
        raise KeyError(f"unknown encoder {key!r}; registered: {sorted(registry)}")

    spec = registry[key]
    module_path, _, class_name = spec["impl"].partition(":")
    cls = getattr(import_module(module_path), class_name)

    params = dict(spec.get("params", {}))
    params.setdefault("dim", spec["dim"])
    encoder = cls(**params)

    if encoder.dim != spec["dim"]:
        raise ValueError(
            f"encoder {key!r} reports dim={encoder.dim} but config declares {spec['dim']}"
        )
    return encoder
