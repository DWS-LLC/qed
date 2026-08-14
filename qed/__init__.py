"""QED: speculative decoding for Qwen3.6-27B on Apple Silicon.

`decode` is the main entry point. The engine drafts with a small model and
verifies with the full 27B trunk, rolling back the DeltaNet recurrent state in
O(1) via per-token state capture.
"""
from .engine import speculative_generate as decode
from . import engine

__all__ = ["decode", "engine"]
