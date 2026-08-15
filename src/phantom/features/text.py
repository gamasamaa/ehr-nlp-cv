"""Report selection and text embedding.

The MIMIC-IV demo release **excludes free-text notes**, so the text arm is
developed against Open-i / IU X-ray (~3.9k image–report pairs, no credentialing)
and pointed at MIMIC-IV-Note `radiology.csv` once credentialed. Both sources
are normalised to the same three columns — `report_id`, `text`, `image_paths` —
so downstream code never learns which one it is reading.

Leakage note (roadmap §5): only `radiology.csv` is ever admissible, filtered to
`charttime <= admittime`. Discharge summaries are written at discharge and
contain the outcome verbatim; they are excluded by `features.guards`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from phantom.config import DataPaths, data_paths
from phantom.encoders.base import Encoder

REPORT_COLUMNS = ["report_id", "text", "image_paths"]


def _join_sections(row: pd.Series, sections: list[str]) -> str:
    parts = []
    for section in sections:
        value = row.get(section)
        if isinstance(value, str) and value.strip():
            parts.append(f"{section.upper()}: {value.strip()}")
    return "\n".join(parts)


def load_openi_reports(
    paths: DataPaths | None = None,
    sections: list[str] | None = None,
    require_image: bool = True,
) -> pd.DataFrame:
    """Load IU X-ray reports joined to their image files.

    Returns one row per report (`uid`), with every projection's image path
    collected into `image_paths`. Reports with no usable text are dropped —
    a handful in this release have neither findings nor impression.
    """
    paths = paths or data_paths("demo")
    if paths.openi is None:
        raise ValueError(f"source {paths.source!r} has no Open-i path configured")

    sections = sections or ["indication", "findings", "impression"]
    reports = pd.read_csv(paths.openi / "indiana_reports.csv")
    projections = pd.read_csv(paths.openi / "indiana_projections.csv")

    image_root = paths.openi / "images" / "images_normalized"
    projections["path"] = projections["filename"].map(lambda f: str(image_root / f))
    grouped = projections.groupby("uid")["path"].apply(list).rename("image_paths")

    reports["text"] = reports.apply(_join_sections, axis=1, args=(sections,))
    out = reports.merge(grouped, on="uid", how="left" if not require_image else "inner")
    out = out[out["text"].str.len() > 0]
    out = out.rename(columns={"uid": "report_id"})
    return out[REPORT_COLUMNS + ["MeSH", "Problems"]].reset_index(drop=True)


def embed_reports(
    reports: pd.DataFrame,
    encoder: Encoder,
    text_col: str = "text",
    batch_size: int = 64,
) -> np.ndarray:
    """Encode reports in batches. Order out matches order in, always."""
    texts = reports[text_col].tolist()
    if not texts:
        return np.zeros((0, encoder.dim), dtype=np.float32)

    chunks = [
        encoder.encode(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)
    ]
    embeddings = np.vstack(chunks)
    if embeddings.shape != (len(texts), encoder.dim):
        raise ValueError(
            f"encoder {encoder.name!r} returned {embeddings.shape}, "
            f"expected {(len(texts), encoder.dim)}"
        )
    return embeddings.astype(np.float32)


def save_embeddings(
    embeddings: np.ndarray,
    index: pd.DataFrame,
    out_dir: Path,
    encoder_name: str,
    split: str = "all",
) -> Path:
    """Write `{encoder}_{split}.npy` plus its index parquet.

    The index is not optional. A bare `.npy` with no row identity is how you
    end up silently misaligning embeddings against labels, and that failure is
    invisible in every metric until someone recomputes it.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{encoder_name}_{split}"
    np.save(out_dir / f"{stem}.npy", embeddings)
    index.to_parquet(out_dir / f"{stem}_index.parquet", index=False)
    return out_dir / f"{stem}.npy"
