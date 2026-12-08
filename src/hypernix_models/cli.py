"""Utilities for preparing native HyperNix snapshots for stock Transformers."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download


def prepare_checkpoint(source: str, output: str, *, revision: str | None = None, token=None) -> Path:
    """Copy a checkpoint and add the model_type metadata AutoConfig requires.

    Native 0xV3 configs are dataclass JSON and intentionally contain an
    arch field rather than a Transformers model_type. AutoConfig cannot
    infer a config class from arch alone, so this creates a writable copy.
    """
    src = Path(source).expanduser()
    if not src.exists():
        src = Path(snapshot_download(repo_id=source, revision=revision, token=token))
    src = src.resolve()
    dst = Path(output).expanduser().resolve()
    if src == dst or src in dst.parents:
        raise ValueError("Output must be a separate directory, not inside the source snapshot")
    if dst.exists():
        raise FileExistsError(f"Output already exists: {dst}")
    shutil.copytree(src, dst, symlinks=False)

    config_path = dst / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Checkpoint has no config.json: {src}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    arch = str(config.get("arch") or "").lower()
    if arch.startswith("hypernix0x-v3") or arch.startswith("hypernix0x_v3"):
        model_type = "hypernix0x_v3"
    elif arch.startswith("hypernix0x-v4") or arch.startswith("hypernix0x_v4"):
        raise ValueError("This release does not yet provide a native V4 model adapter.")
    elif config.get("model_type"):
        model_type = str(config["model_type"])
    else:
        raise ValueError("Cannot determine architecture from config.json; refusing to guess.")
    config["model_type"] = model_type
    config.setdefault("architectures", ["HyperNix0xForCausalLM"])
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return dst


def main():
    parser = argparse.ArgumentParser(prog="hypernix-models")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="prepare a Hub/local checkpoint for stock Transformers")
    prepare.add_argument("source", help="Hub repo ID or local checkpoint directory")
    prepare.add_argument("--output", required=True, help="new writable output directory")
    prepare.add_argument("--revision")
    prepare.add_argument("--token")
    args = parser.parse_args()
    if args.command == "prepare":
        path = prepare_checkpoint(args.source, args.output, revision=args.revision, token=args.token)
        print(path)


if __name__ == "__main__":
    main()