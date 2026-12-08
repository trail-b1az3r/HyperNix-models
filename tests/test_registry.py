def test_registry_imports_and_exposes_aliases():
    import hypernix_models
    from transformers import AutoConfig, AutoModelForCausalLM

    assert hypernix_models.canonical_model_type("hypernix0x-v3.2") == "hypernix0x_v3"
    assert AutoConfig is not None
    assert AutoModelForCausalLM is not None
