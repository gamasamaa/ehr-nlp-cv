"""Clinical Multimodal Deterioration (`cmd`).

Predicting deterioration — ICU transfer or death — within 48 hours of an
ED-originated hospital admission, from structured data, the radiology report,
and the chest radiograph.

Package layout mirrors the pipeline: cohort -> features -> encoders -> models
-> eval. Nothing important lives in a notebook; notebooks call into here.
"""

__version__ = "0.1.0"
