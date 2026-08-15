"""Metrics — roadmap §7.

**AUPRC is the primary metric.** At a 3–8% event rate AUROC flatters
everything; a model that ranks the easy negatives well scores 0.80 without
finding a single deteriorating patient. AUROC is reported too, because it is
what everyone asks for, but the lead number is AUPRC.

Calibration is not optional here. A deterioration score that is used to decide
"ward or ICU?" has to mean what it says, and the reliability curve plus Brier
score is the cheapest signal that the project takes that seriously.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class Metrics:
    auprc: float
    auroc: float
    brier: float
    prevalence: float
    n: int
    n_events: int

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"AUPRC {self.auprc:.3f} | AUROC {self.auroc:.3f} | Brier {self.brier:.4f} "
            f"| n={self.n}, events={self.n_events} ({self.prevalence:.1%})"
        )


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Metrics:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs y_score {y_score.shape}")

    n_events = int(y_true.sum())
    single_class = n_events == 0 or n_events == len(y_true)
    return Metrics(
        auprc=float("nan") if single_class else float(average_precision_score(y_true, y_score)),
        auroc=float("nan") if single_class else float(roc_auc_score(y_true, y_score)),
        brier=float(brier_score_loss(y_true, y_score)),
        prevalence=float(y_true.mean()) if len(y_true) else float("nan"),
        n=int(len(y_true)),
        n_events=n_events,
    )


def calibration_curve(
    y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10, strategy: str = "quantile"
) -> dict[str, np.ndarray]:
    """Reliability curve points.

    Quantile bins by default: with a 3–8% event rate, uniform bins put almost
    every patient in the first bin and the curve says nothing.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)

    if strategy == "quantile":
        edges = np.unique(np.quantile(y_score, np.linspace(0, 1, n_bins + 1)))
    elif strategy == "uniform":
        edges = np.linspace(y_score.min(), y_score.max(), n_bins + 1)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")

    idx = np.clip(np.digitize(y_score, edges[1:-1], right=True), 0, len(edges) - 2)
    predicted, observed, counts = [], [], []
    for b in range(len(edges) - 1):
        mask = idx == b
        if not mask.any():
            continue
        predicted.append(y_score[mask].mean())
        observed.append(y_true[mask].mean())
        counts.append(int(mask.sum()))

    return {
        "mean_predicted": np.asarray(predicted),
        "observed_rate": np.asarray(observed),
        "count": np.asarray(counts),
    }
