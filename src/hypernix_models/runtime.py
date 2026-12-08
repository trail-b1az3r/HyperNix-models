"""Bridge to HyperNix's native architecture loaders.

V3-family checkpoints must go through brewer_adapter.load(), not the generic
load_snapshot() fallback: the latter routes unknown model_type values into
Transformers AutoModel and cannot reconstruct the V3 tensor layout.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download


def _resolve_checkpoint(
    source: str | Path,
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
    token: str | bool | None = None,
    local_files_only: bool = False,
    force_download: bool = False,
    subfolder: str | None = None,
) -> Path:
    path = Path(source).expanduser()
    if path.exists():
        resolved = path / subfolder if subfolder else path
    else:
        resolved = Path(snapshot_download(
            repo_id=str(source),
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
            force_download=force_download,
        ))
        if subfolder:
            resolved = resolved / subfolder
    if not resolved.is_dir():
        raise FileNotFoundError(f"HyperNix checkpoint directory not found: {resolved}")
    if not (resolved / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in HyperNix checkpoint: {resolved}")
    return resolved


def _load_native(checkpoint: Path, config_data: dict[str, Any], **kwargs: Any):
    try:
        hypernix = importlib.import_module("hypernix")
    except ImportError as exc:
        raise ImportError(
            "Loading HyperNix0x checkpoints requires the HyperNix runtime. "
            "Install the HyperNix package release that supports this architecture."
        ) from exc

    arch = str(config_data.get("arch") or "").lower()
    if arch.startswith("hypernix0x-v3") or arch.startswith("hypernix0x_v3"):
        # The native adapter builds the exact Tidepool/Keel architecture and
        # loads its safetensors state. Never route this through HF AutoModel.
        try:
            module = importlib.import_module("hypernix.models.hnx0xv3_2")
            is_v3_family = getattr(module, "is_v3_family")
            if not is_v3_family(config_data):
                raise RuntimeError(
                    f"The installed HyperNix runtime does not recognize architecture {arch!r}. "
                    "Upgrade HyperNix to a release that implements this 0xV3 variant."
                )
            adapter = importlib.import_module("hypernix.models.brewer_adapter")
            loaded = adapter.load(checkpoint, device=kwargs.get("device"))
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "The installed HyperNix runtime is missing the native 0xV3 loader "
                "(hypernix.models.brewer_adapter)."
            ) from exc
    elif arch.startswith("hypernix0x-v4") or arch.startswith("hypernix0x_v4"):
        raise RuntimeError(
            f"Architecture {arch!r} is recognized as metadata but has no native "
            "Transformers adapter in this release. Refusing to route it through AutoModel."
        )
    else:
        loader = getattr(hypernix, "load_snapshot", None)
        if loader is None:
            raise RuntimeError("The installed HyperNix runtime does not expose load_snapshot().")
        loaded = loader(str(checkpoint))

    model = loaded[0] if isinstance(loaded, tuple) else loaded
    if model is None or not callable(model):
        raise TypeError("HyperNix native loader did not return a callable model")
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
    """Load the exact native architecture from a local folder or Hub repo."""
    checkpoint = _resolve_checkpoint(
        source,
        revision=revision,
        cache_dir=cache_dir,
        token=token,
        local_files_only=local_files_only,
        force_download=force_download,
        subfolder=subfolder,
    )
    config_data = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    return _load_native(checkpoint, config_data, **runtime_kwargs)
