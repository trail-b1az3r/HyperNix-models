"""Register HyperNix0x configs and models with upstream Transformers."""

from transformers import AutoConfig, AutoModelForCausalLM

from .configuration_hypernix0x import ARCHITECTURE_ALIASES, HyperNix0xConfig
from .modeling_hypernix0x import HyperNix0xForCausalLM

_registered = False


def register(*, force: bool = False) -> None:
    """Register canonical and versioned model identifiers with Auto classes."""
    global _registered
    if _registered and not force:
        return

    # AutoConfig accepts aliases as keys; the config itself preserves the
    # original model_type in source_model_type for diagnostics.
    for model_type in ARCHITECTURE_ALIASES:
        try:
            AutoConfig.register(model_type, HyperNix0xConfig, exist_ok=True)
        except TypeError:  # Transformers releases before exist_ok support
            try:
                AutoConfig.register(model_type, HyperNix0xConfig)
            except ValueError:
                pass

    try:
        AutoModelForCausalLM.register(HyperNix0xConfig, HyperNix0xForCausalLM, exist_ok=True)
    except TypeError:
        try:
            AutoModelForCausalLM.register(HyperNix0xConfig, HyperNix0xForCausalLM)
        except ValueError:
            pass
    _registered = True
