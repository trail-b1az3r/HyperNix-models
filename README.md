# hypernix-models

A standalone Python 3.12+ compatibility package that exposes native HyperNix0x language models through the standard Hugging Face Transformers interfaces. It is designed to let Transformers-based applications (including lm-evaluation-harness) load HyperNix checkpoints without installing a fork of Transformers.

> **Status:** initial integration scaffold. The adapter delegates checkpoint construction to the installed HyperNix runtime. Architecture-specific tensor layouts must be implemented by that runtime; this package does not guess or reinterpret unknown checkpoint weights.

## Install

```bash
python3.12 -m pip install "hypernix-models"
```

For a source checkout:

```bash
python3.12 -m pip install .
```

The package depends on upstream `transformers` and `torch`, and discovers the HyperNix runtime at load time. Install the HyperNix runtime that can read the checkpoint you intend to evaluate.

## Register the model types

Importing the package registers the HyperNix model types with Transformers:

```python
import hypernix_models  # registers AutoConfig and AutoModelForCausalLM

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

model_id = "ray0rf1re/hyperNix.4-nano-core"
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

After installing the package and importing it in the Python process, use the standard HF backend:

```bash
python3.12 -c 'import hypernix_models; from lm_eval import evaluator; print("HyperNix model types registered")'
```

For the harness CLI, ensure the process imports `hypernix_models` before the HF model is constructed. One simple option is a small launcher:

```python
# eval_hypernix.py
import hypernix_models  # noqa: F401
from lm_eval.__main__ import cli_evaluate

if __name__ == "__main__":
    cli_evaluate()
```

Then run the normal `lm_eval` arguments through that launcher. Exact task and device options remain those of lm-evaluation-harness.

## Supported architecture identifiers

The registry recognizes the canonical `hypernix0x_v3` identifier and versioned aliases for V3, V3.2 and V3.3, plus V4-family identifiers. Unknown future identifiers are not silently treated as V3: add an explicit alias or register a matching backend.

## Runtime contract

The wrapper uses the installed HyperNix runtime to construct the real architecture from a local checkpoint or Hub repository. It then exposes a Transformers-compatible `PreTrainedModel` surface:

- `config`, `device`, `dtype`, `parameters()` and `get_input_embeddings()`
- causal-LM `forward()` returning `CausalLMOutputWithPast`
- standard Transformers `generate()` via the model's generation interface (full-prefix recomputation fallback when the backend has no cache adapter)
- `from_pretrained()` for local paths and Hub model IDs

No custom Transformers fork is installed or modified.

## Important limitations

- A model's tokenizer, chat template, special tokens and generation configuration still come from its checkpoint or tokenizer repository.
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
