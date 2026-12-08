# hypernix-models

A standalone Python 3.12+ compatibility package that exposes native HyperNix0x language models through the standard Hugging Face Transformers interfaces. It is designed to let Transformers-based applications (including lm-evaluation-harness) load HyperNix checkpoints without installing a fork of Transformers.

> **Status:** initial integration scaffold. The adapter delegates checkpoint construction to the installed HyperNix runtime. Architecture-specific tensor layouts must be implemented by that runtime; this package does not guess or reinterpret unknown checkpoint weights.

## Install

```bash
python3.12 -m pip install "git+https://github.com/trail-b1az3r/HyperNix-models.git"
```

For a source checkout:

```bash
python3.12 -m pip install .
```

The package depends on upstream `transformers` and `torch`, and discovers the HyperNix runtime at load time. Install the HyperNix runtime that can read the checkpoint you intend to evaluate:

```bash
python3.12 -m pip install "git+https://github.com/trail-b1az3r/HyperNix-pip.git"
```

Once a release is published to PyPI, the shorter `pip install hypernix-models` command will be available.

## Register the model types

Importing the package registers the HyperNix model types with Transformers:

```python
import hypernix_models  # registers AutoConfig and AutoModelForCausalLM

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Native HyperNix0x config.json files use an "arch" field. Prepare a
# writable copy to add the model_type marker required by AutoConfig.
# Run once in the shell:
# hypernix-models prepare ray0rf1re/hyperNix.4-nano-core --output ./hypernix.4-nano-core-hf

model_id = "./hypernix.4-nano-core-hf"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
config = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    config=config,
    trust_remote_code=False,
    torch_dtype="auto",
    device_map="auto",  # single-device placement; not multi-GPU sharding
)
```

The checkpoint's `config.json` must identify its architecture using one of the supported model types (or an architecture alias recognized by this package). The adapter deliberately does not require `trust_remote_code=True`.

## lm-evaluation-harness

```bash
python3.12 -m pip install "lm-eval"
```

Use the included launcher so registration happens inside the evaluation process:

```bash
python3.12 -c 'import hypernix_models; from lm_eval import evaluator; print("HyperNix model types registered")'
```

The launcher imports the adapter before lm-eval constructs its Hugging Face model. It avoids relying on a custom Transformers build or a remote-code model implementation.

## Supported architecture identifiers

The registry recognizes V3, V3.2 and V3.3 identifier spellings. The installed HyperNix runtime must also recognize the checkpoint's exact `arch` value and provide its native loader; an alias alone never makes an architecture executable. V4 identifiers are reserved but are not claimed as loadable by this initial adapter.

## Runtime contract

The wrapper resolves Hub repositories to local snapshots and uses HyperNix's native `brewer_adapter.load()` path for supported 0xV3-family checkpoints. It deliberately does not call the generic `load_snapshot()` fallback for V3, because that fallback can route unknown model types into Transformers AutoModel. It then exposes a Transformers-compatible `PreTrainedModel` surface:

- `config`, `device`, `dtype`, `parameters()` and `get_input_embeddings()`
- causal-LM `forward()` returning `CausalLMOutputWithPast`
- standard Transformers `generate()` via the model's generation interface (full-prefix recomputation fallback when the backend has no cache adapter)
- `from_pretrained()` for local paths and Hub model IDs

No custom Transformers fork is installed or modified.

## Important limitations

- A model's tokenizer, chat template, special tokens and generation configuration still come from its checkpoint or tokenizer repository.
- Native HyperNix V3 config files identify their architecture with `arch`, not a Transformers `model_type`. Run `hypernix-models prepare` to make a writable copy with the metadata required by stock `AutoConfig`; the original checkpoint is not modified.
- The HyperNix runtime must support the checkpoint's exact architecture and tensor format. This package is an interoperability layer, not a substitute for the architecture implementation.
- For reproducible evaluation, record the HyperNix runtime version, Transformers version, model revision, tokenizer revision, dtype and device settings.
- `device_map="auto"` currently selects one available device; it does not shard the native backend across multiple GPUs.
- The first scaffold release should be treated as experimental until integration tests pass against real V3/V3.2/V3.3/V4 checkpoints and lm-eval tasks.

## Development

```bash
python3.12 -m pip install -e ".[dev]"
python3.12 -m pytest
```

## License

Apache-2.0.
