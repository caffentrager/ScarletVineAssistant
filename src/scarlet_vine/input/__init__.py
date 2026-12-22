"""Guarded Windows standard input verification (opt-in only; read-only by default)."""

from .windows_input import (
    InputAbortError,
    InputDisabledError,
    InputVerificationResult,
    SafeGameInput,
    to_virtual_desktop_coords,
)

__all__ = [
    "InputAbortError",
    "InputDisabledError",
    "InputVerificationResult",
    "SafeGameInput",
    "to_virtual_desktop_coords",
]
