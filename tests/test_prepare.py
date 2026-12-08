import json

from hypernix_models.cli import prepare_checkpoint


def test_prepare_adds_transformers_metadata_without_changing_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    original = {"arch": "hypernix0x-v3", "vocab_size": 31, "d_model": 64}
    (source / "config.json").write_text(json.dumps(original), encoding="utf-8")
    (source / "model.safetensors").write_bytes(b"test-placeholder")

    output = tmp_path / "prepared"
    result = prepare_checkpoint(str(source), str(output))

    prepared = json.loads((result / "config.json").read_text(encoding="utf-8"))
    untouched = json.loads((source / "config.json").read_text(encoding="utf-8"))
    assert prepared["model_type"] == "hypernix0x_v3"
    assert prepared["arch"] == "hypernix0x-v3"
    assert untouched == original
    assert (result / "model.safetensors").read_bytes() == b"test-placeholder"
