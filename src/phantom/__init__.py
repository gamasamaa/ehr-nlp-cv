"""Phantom — multimodal clinical deterioration prediction.

A *phantom* is a calibration object imaged to test whether a scanner sees what
you think it sees. That is this project: testing whether the chest radiograph
carries signal the radiology report does not already contain. `RandomEncoder`
is the phantom in the literal sense too.

Predicting deterioration — ICU transfer or death — within 48 hours of an
ED-originated hospital admission, from structured data, the radiology report,
and the chest radiograph.

Package layout mirrors the pipeline: cohort -> features -> encoders -> models
-> eval. Nothing important lives in a notebook; notebooks call into here.
"""

__version__ = "0.1.0"
