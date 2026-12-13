# app/infrastructure/extraction/__init__.py
"""MinerU extraction package."""

from __future__ import annotations


def __getattr__(name: str):
    if name == "MinerUExtractor":
        from .extractor import MinerUExtractor
        return MinerUExtractor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["MinerUExtractor"]