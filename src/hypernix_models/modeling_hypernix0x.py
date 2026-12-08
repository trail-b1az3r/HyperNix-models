"""Transformers-facing causal-LM adapter for native HyperNix models."""
from __future__ import annotations

import inspect

import torch
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_hypernix0x import HyperNix0xConfig
from .runtime import load_backend


class HyperNix0xForCausalLM(PreTrainedModel):
    """Expose a native HyperNix model through the Transformers causal-LM API."""

    config_class = HyperNix0xConfig
    base_model_prefix = "hypernix"
    main_input_name = "input_ids"
    _supports_cache_class = False
    _no_split_modules = []

    def __init__(self, config: HyperNix0xConfig, backend=None):
        super().__init__(config)
        self.backend = backend
        self._supports_cache_class = False

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, config=None, **kwargs):
        if model_args:
            raise TypeError("Pass the config using config=; positional model arguments are unsupported")
        if config is None:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(
                pretrained_model_name_or_path,
                trust_remote_code=False,
                revision=kwargs.get("revision"),
                cache_dir=kwargs.get("cache_dir"),
                token=kwargs.get("token"),
                local_files_only=kwargs.get("local_files_only", False),
            )

        torch_dtype = kwargs.pop("torch_dtype", kwargs.pop("dtype", None))
        device_map = kwargs.pop("device_map", None)
        trust_remote_code = kwargs.pop("trust_remote_code", False)
        if trust_remote_code:
            raise ValueError("HyperNix models do not require trust_remote_code=True")

        hub_keys = {
            "revision", "cache_dir", "token", "local_files_only",
            "force_download", "subfolder",
        }
        hub_kwargs = {key: kwargs.pop(key) for key in list(kwargs) if key in hub_keys}
        # Options handled by Transformers but not by the native snapshot loader.
        for key in (
            "use_safetensors", "resume_download", "proxies", "attn_implementation",
            "quantization_config", "max_memory", "offload_folder", "offload_state_dict",
            "ignore_mismatched_sizes", "output_loading_info", "weights_only",
            "low_cpu_mem_usage",
        ):
            kwargs.pop(key, None)

        backend = load_backend(pretrained_model_name_or_path, **hub_kwargs, **kwargs)
        wrapped = cls(config, backend=backend)
        wrapped.eval()
        if torch_dtype not in (None, "auto"):
            dtype = getattr(torch, str(torch_dtype).replace("torch.", ""), torch_dtype)
            if not isinstance(dtype, torch.dtype):
                raise ValueError(f"Unsupported torch_dtype: {torch_dtype!r}")
            wrapped.to(dtype=dtype)

        if device_map == "auto":
            # A single-device fallback is deterministic and avoids pretending
            # Accelerate sharding works on a wrapped non-HF backend.
            wrapped.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
        elif device_map is not None:
            if isinstance(device_map, str):
                wrapped.to(torch.device(device_map))
            elif isinstance(device_map, dict) and device_map:
                target = next(iter(device_map.values()))
                if target not in ("disk", "cpu"):
                    wrapped.to(target)
            else:
                raise ValueError("Unsupported device_map for the HyperNix adapter")
        return wrapped

    def _call_backend(self, **kwargs):
        if self.backend is None:
            raise RuntimeError("No native HyperNix backend is attached; use from_pretrained().")
        forward = self.backend.forward if hasattr(self.backend, "forward") else self.backend
        try:
            signature = inspect.signature(forward)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in signature.parameters.values()
            )
            if not accepts_kwargs:
                kwargs = {key: value for key, value in kwargs.items() if key in signature.parameters}
        except (TypeError, ValueError):
            pass
        return self.backend(**kwargs)

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None,
        output_attentions=None, output_hidden_states=None, return_dict=True, **kwargs,
    ):
        call = dict(kwargs)
        for key, value in (
            ("input_ids", input_ids), ("attention_mask", attention_mask),
            ("position_ids", position_ids), ("past_key_values", past_key_values),
            ("inputs_embeds", inputs_embeds), ("labels", labels), ("use_cache", use_cache),
            ("output_attentions", output_attentions), ("output_hidden_states", output_hidden_states),
        ):
            if value is not None:
                call[key] = value
        # HyperNix native implementations may name this argument attn_mask.
        if "attention_mask" in call:
            try:
                parameters = inspect.signature(self.backend.forward).parameters
                if "attention_mask" not in parameters and "attn_mask" in parameters:
                    call["attn_mask"] = call.pop("attention_mask")
            except (AttributeError, TypeError, ValueError):
                pass
        output = self._call_backend(**call)

        if isinstance(output, CausalLMOutputWithPast):
            result = output
        elif isinstance(output, dict) or hasattr(output, "logits"):
            get = output.get if isinstance(output, dict) else lambda key, default=None: getattr(output, key, default)
            result = CausalLMOutputWithPast(
                loss=get("loss"),
                logits=get("logits"),
                past_key_values=get("past_key_values", get("cache")),
                hidden_states=get("hidden_states"),
                attentions=get("attentions"),
            )
        elif isinstance(output, (tuple, list)) and output:
            result = CausalLMOutputWithPast(
                loss=output[0] if labels is not None and len(output) > 1 else None,
                logits=output[1] if labels is not None and len(output) > 1 else output[0],
                past_key_values=output[2] if len(output) > 2 else None,
            )
        else:
            raise TypeError(f"Unsupported HyperNix forward output: {type(output)!r}")

        if result.logits is None:
            raise RuntimeError("HyperNix backend did not return logits")
        return result if return_dict else tuple(value for value in result.to_tuple() if value is not None)

    def get_input_embeddings(self):
        if self.backend is None:
            return None
        getter = getattr(self.backend, "get_input_embeddings", None)
        if getter:
            return getter()
        for name in ("embed", "embed_tokens", "tok_embeddings", "wte", "embedding"):
            module = getattr(self.backend, name, None)
            if isinstance(module, torch.nn.Module):
                return module
        return None

    def set_input_embeddings(self, value):
        setter = getattr(self.backend, "set_input_embeddings", None)
        if setter is None:
            raise NotImplementedError("This HyperNix backend does not expose embedding replacement")
        setter(value)

    def get_output_embeddings(self):
        if self.backend is None:
            return None
        getter = getattr(self.backend, "get_output_embeddings", None)
        return getter() if getter else getattr(self.backend, "lm_head", None)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        if self.backend is not None and hasattr(self.backend, "prepare_inputs_for_generation"):
            return self.backend.prepare_inputs_for_generation(input_ids, **kwargs)
        # Safe fallback: recompute the entire prefix when backend cache support
        # has not been explicitly exposed.
        kwargs.pop("past_key_values", None)
        kwargs.pop("cache_position", None)
        return {"input_ids": input_ids, **kwargs}
