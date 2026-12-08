"""Run lm-evaluation-harness after registering HyperNix model classes.

Usage:
    python -m hypernix_models.lm_eval --model hf --model_args pretrained=...
"""
import hypernix_models  # noqa: F401 - registration side effect


def main():
    try:
        from lm_eval.__main__ import cli_evaluate
    except ImportError as exc:
        raise SystemExit(
            "lm-eval is not installed. Install with: pip install 'hypernix-models[eval]'"
        ) from exc
    cli_evaluate()


if __name__ == "__main__":
    main()
