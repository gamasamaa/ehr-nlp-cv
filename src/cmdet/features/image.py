"""CXR selection and image embedding (M5).

Selection rule, which matters as much as the encoder: take the **last** study
whose time falls in `[ED arrival, admission]`. Last rather than first, because
it is the film the admitting decision was actually made on; and hard-filtered
at the landmark, because a repeat film at hour 30 exists *because* the patient
got sick (roadmap §5).

When a study has several projections, the frontal (PA/AP) view is used. Lateral
films are kept in the index but not embedded — RAD-DINO's pretraining is
overwhelmingly frontal, and averaging across views would blur the signal that
the ablation is trying to detect.

Embeddings are computed **once** and cached to `data/embeddings/` so that every
downstream experiment runs in under two minutes on a laptop. That property is
what lets this project survive a teaching load; protect it.
"""

from __future__ import annotations

#: Views admissible for embedding, in preference order.
FRONTAL_VIEWS = ("PA", "AP", "Frontal")
