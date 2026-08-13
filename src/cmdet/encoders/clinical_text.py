"""Text encoders for radiology reports (M5).

Default is `emilyalsentzer/Bio_ClinicalBERT`, mean-pooled over Findings +
Impression. Reports are short — well under 512 tokens — so the long-context
problem that motivates Clinical-Longformer mostly does not bite here. Measure
truncation before reaching for a long-context model.

Deliberately unimplemented until M4 is green: the pipeline must first produce
a three-row ablation table on `RandomEncoder`, where arm B must equal arm A
within noise. Implementing this earlier would mean debugging a transformer and
a data leak at the same time.
"""

from __future__ import annotations

import numpy as np


class ClinicalTextEncoder:
    """HuggingFace masked-LM encoder, frozen, mean-pooled over real tokens."""

    def __init__(
        self,
        model_id: str,
        dim: int = 768,
        pooling: str = "mean",
        max_length: int = 512,
        batch_size: int = 32,
        sections: list[str] | None = None,
    ) -> None:
        self.name = model_id.split("/")[-1]
        self.model_id = model_id
        self.dim = dim
        self.pooling = pooling
        self.max_length = max_length
        self.batch_size = batch_size
        self.sections = sections or ["findings", "impression"]

    def encode(self, batch: list) -> np.ndarray:
        raise NotImplementedError(
            "M5. Install the extra first: pip install -e '.[encoders]'. "
            "Do not implement until the RandomEncoder ablation (M4) is green."
        )
