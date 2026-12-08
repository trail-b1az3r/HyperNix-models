"""Transformers interoperability for native HyperNix0x models."""

from .configuration_hypernix0x import (
    ARCHITECTURE_ALIASES,
    HyperNix0xConfig,
    canonical_model_type,
)
from .modeling_hypernix0x import HyperNix0xForCausalLM
from .registry import register

__version__ = "0.1.0"

# Registration is intentionally explicit and local to this package. No remote
# code execution and no patching of the Transformers installation.
register()

__all__ = [
    "ARCHITECTURE_ALIASES",
    "HyperNix0xConfig",
    "HyperNix0xForCausalLM",
    "canonical_model_type",
    "register",
]
