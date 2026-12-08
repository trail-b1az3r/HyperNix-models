"""Bridge to the installed HyperNix runtime.

Tensor construction is delegated to HyperNix itself: 0xv3+ families have
architecture-specific layouts and must never be approximated as Llama/Qwen.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download


def _load_hypernix_snapshot(source: str, **kwargs: Any):
    try:
        hypernix = importlib.import_module("hypernix")
    except ImportError as exc:
        raise ImportError(
            "Loading a HyperNix0x checkpoint requires the HyperNix runtime. "
            "Install a runtime release that supports this checkpoint."
        ) from exc

    loader = getattr(hypernix, "load_snapshot", None)
    if loader is None:
        try:
            loader = getattr(importlib.import_module("hypernix.models"), "load_snapshot")
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "The installed HyperNix runtime does not expose load_snapshot(). "
                "Install a runtime release with native 0xv3+ snapshot support."
            ) from exc

    loaded = loader(source, **kwargs)
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    if model is None or not callable(model):
        raise TypeError("HyperNix load_snapshot() did not return a callable model")
    return model


def load_backend(
    source: str | Path,
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
    token: str | bool | None = None,
    local_files_only: bool = False,
    force_download: bool = False,
    subfolder: str | None = None,
    **runtime_kwargs: Any,
):
    """Load from a local checkpoint or resolve a Hub repo to a local snapshot."""
    source = Path(source).expanduser()
    if source.exists():
        checkpoint_path = source / subfolder if subfolder else source
    else:
        checkpoint_path = Path(snapshot_download(
            repo_id=str(source),
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
            force_download=force_download,
        ))
        if subfolder:
            checkpoint_path = checkpoint_path / subfolder
    return _load_hypernix_snapshot(str(checkpoint_path), **runtime_kwargs)
