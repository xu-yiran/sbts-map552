"""SBTS: Schrödinger-bridge time-series generation (MAP552 project, paper 3a)."""
from .core import SBTSResult, generate, generate_exact  # noqa: F401

__all__ = ["generate", "generate_exact", "SBTSResult"]
