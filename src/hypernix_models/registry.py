"""Register HyperNix0x configs and models with upstream Transformers."""
from __future__ import annotations

import re

from transformers import AutoConfig, AutoModelForCausalLM

from .configuration_hypernix0x import ARCHITECTURE_ALIASES, HyperNix0xConfig
from .modeling_hypernix0x import HyperNix0xForCausalLM

_registered = False
_CONFIG_CLASSES = {}


def _config_class_for(model_type: str):
    config_class = _CONFIG_CLASSES.get(model_type)
    if config_class is None:
        suffix = re.sub(r"[^a-zA-Z0-9]+", "_", model_type).strip("_")
        config_class = type(
            f"HyperNix0xConfig_{suffix}",
            (HyperNix0xConfig,),
            {"model_type": model_type, "__module__": HyperNix0xConfig.__module__},
        )
        _CONFIG_CLASSES[model_type] = config_class
    return config_class


def register(*, force: bool = False) -> None:
    """Register canonical and versioned identifiers with Transformers Auto APIs."""
    global _registered
    if _registered and not force:
        return

    for model_type in ARCHITECTURE_ALIASES:
        config_class = _config_class_for(model_type)
        try:
            AutoConfig.register(model_type, config_class, exist_ok=True)
        except TypeError:
            try:
                AutoConfig.register(model_type, config_class)
            except ValueError:
                pass
        try:
            AutoModelForCausalLM.register(config_class, HyperNix0xForCausalLM, exist_ok=True)
        except TypeError:
            try:
                AutoModelForCausalLM.register(config_class, HyperNix0xForCausalLM)
            except ValueError:
                pass
    _registered = True
