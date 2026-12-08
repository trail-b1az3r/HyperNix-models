"""Bridge to the installed HyperNix runtime.

This module intentionally delegates tensor construction to HyperNix itself:
the 0xv3+ families have architecture-specific layouts and must not be
approximated by a stock Llama/Qwen implementation.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any


def _load_hypernix_snapshot(source: str, **kwargs: Any):
    try:
        hypernix = importlib.import_module("hypernix")
    except ImportError as exc:
        raise ImportError(
            "Loading a HyperNix0x checkpoint requires the HyperNix runtime. "
            "Install the HyperNix package that supports this checkpoint."
        ) from exc

    loader = getattr(hypernix, "load_snapshot", None)
    if loader is None:
        # Accommodate runtimes that expose the same public loader in a module.
        try:
            loader = getattr(importlib.import_module("hypernix.models"), "load_snapshot")
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "The installed HyperNix runtime does not expose load_snapshot(). "
                "Install a runtime release with native 0xv3+ snapshot support."
            ) from exc

    loaded = loader(source, **kwargs)
    if isinstance(loaded, tuple):
        model = loaded[0]
    else:
        model = loaded
    if model is None or not callable(model):
        raise TypeError("HyperNix load_snapshot() did not return a callable model")
    return model


def load_backend(source: str | Path, **kwargs: Any):
    """Load a native HyperNix model from a local directory or Hub identifier."""
    return _load_hypernix_snapshot(str(source), **kwargs)
