"""Vision encoders for chest radiographs (M5).

Default is `microsoft/rad-dino` — ViT-B/14, 87M params, 768-d CLS embedding,
DINOv2-style, pretrained on ~880k chest radiographs, run frozen.

`TorchXRayVisionEncoder` is the CPU-tolerable fallback and a useful second
comparator if GPU access (roadmap R2) does not materialise.

Known limitation, to be stated in the writeup: CLS-token pooling in frozen CXR
foundation models discards small-lesion signal. That cost cuts in a specific
direction — it makes the image arm look *worse* — so a null result on arm C is
partly attributable to pooling rather than to the report already containing
everything the image holds.
"""

from __future__ import annotations

import numpy as np


class RadDinoEncoder:
    """Frozen RAD-DINO. `batch` is a list of image paths."""

    def __init__(
        self,
        model_id: str = "microsoft/rad-dino",
        dim: int = 768,
        pooling: str = "cls",
        batch_size: int = 16,
    ) -> None:
        self.name = "rad_dino"
        self.model_id = model_id
        self.dim = dim
        self.pooling = pooling
        self.batch_size = batch_size

    def encode(self, batch: list) -> np.ndarray:
        raise NotImplementedError(
            "M5. Install the extra first: pip install -e '.[encoders]'. "
            "See scripts/extract_embeddings.py for the batched/parallel path."
        )


class TorchXRayVisionEncoder:
    """DenseNet-121 from `torchxrayvision`. 1024-d, CPU-tolerable fallback."""

    def __init__(
        self,
        weights: str = "densenet121-res224-all",
        dim: int = 1024,
        batch_size: int = 16,
    ) -> None:
        self.name = "torchxrayvision"
        self.weights = weights
        self.dim = dim
        self.batch_size = batch_size

    def encode(self, batch: list) -> np.ndarray:
        raise NotImplementedError("M5. Install the extra first: pip install -e '.[encoders]'.")
