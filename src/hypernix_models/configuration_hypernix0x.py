"""Transformers config for HyperNix0x architecture families."""
from transformers import PretrainedConfig

ARCHITECTURE_ALIASES = {
    "hypernix": "hypernix0x_v3",
    "hypernix0x_v3": "hypernix0x_v3",
    "hypernix0x-v3": "hypernix0x_v3",
    "hypernix0xv3": "hypernix0x_v3",
    "hypernix0x_v3_2": "hypernix0x_v3",
    "hypernix0x-v3.2": "hypernix0x_v3",
    "hypernix0x-v3-2": "hypernix0x_v3",
    "hypernix0xv3_2": "hypernix0x_v3",
    "hypernix0x_v3_3": "hypernix0x_v3",
    "hypernix0x-v3.3": "hypernix0x_v3",
    "hypernix0x-v3-3": "hypernix0x_v3",
    "hypernix0xv3_3": "hypernix0x_v3",
    "hypernix0x_v4": "hypernix0x_v4",
    "hypernix0x-v4": "hypernix0x_v4",
    "hypernix0xv4": "hypernix0x_v4",
    "hypernix0x_v4_moe": "hypernix0x_v4_moe",
    "hypernix0x-v4-moe": "hypernix0x_v4_moe",
    "hypernix0xv4moe": "hypernix0x_v4_moe",
}


def canonical_model_type(model_type: str) -> str:
    key = str(model_type).strip().lower()
    return ARCHITECTURE_ALIASES.get(key, key)


class HyperNix0xConfig(PretrainedConfig):
    """Config shim; all architecture-specific fields survive serialization."""

    model_type = "hypernix0x_v3"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, **kwargs):
        raw_type = kwargs.pop("model_type", self.model_type)
        arch = kwargs.get("arch")
        self.source_model_type = str(raw_type)
        self.hypernix_architecture = canonical_model_type(arch or raw_type)
        super().__init__(**kwargs)
        self.model_type = canonical_model_type(raw_type)
        if not hasattr(self, "use_cache"):
            self.use_cache = True
        self.is_decoder = True
        self.is_encoder_decoder = False
