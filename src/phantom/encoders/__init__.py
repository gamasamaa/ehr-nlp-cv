"""Encoders. Every implementation satisfies the `Encoder` protocol in `base`."""

from phantom.encoders.base import Encoder, RandomEncoder, get_encoder

__all__ = ["Encoder", "RandomEncoder", "get_encoder"]
