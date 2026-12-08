import torch

from hypernix_models import HyperNix0xConfig, HyperNix0xForCausalLM, canonical_model_type


class DummyBackend(torch.nn.Module):
    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        batch, seq = input_ids.shape
        return {"logits": torch.zeros(batch, seq, 17)}


def test_aliases_are_registered_with_auto_config_and_auto_model():
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model("hypernix0x-v3.2", vocab_size=17)
    assert isinstance(config, HyperNix0xConfig)
    assert canonical_model_type("hypernix0x-v3.2") == "hypernix0x_v3"
    model = AutoModelForCausalLM.from_config(config)
    assert isinstance(model, HyperNix0xForCausalLM)


def test_adapter_returns_transformers_causal_lm_output():
    config = HyperNix0xConfig(vocab_size=17)
    model = HyperNix0xForCausalLM(config, backend=DummyBackend())
    output = model(input_ids=torch.ones((2, 4), dtype=torch.long))
    assert output.logits.shape == (2, 4, 17)
