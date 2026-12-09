"""Merge a LoRA adapter into its base model and save a plain HF checkpoint for GGUF conversion.

Usage: python -m esg_llm.merge --config configs/smoke.yaml [--adapter DIR] [--out DIR]
The base is loaded un-quantized (bf16) even for QLoRA: merging into 4-bit weights would bake
quantization error into the export, and llama.cpp re-quantizes anyway.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from esg_llm.config import SMOKE_CONFIG, load_config


def merge(base: str, revision: str | None, adapter: Path, out: Path, dtype: str = "bfloat16") -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype=getattr(torch, dtype))
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(base, revision=revision).save_pretrained(str(out))
    (out / "merge_info.json").write_text(
        json.dumps({"base": base, "revision": revision, "adapter": str(adapter), "dtype": dtype}, indent=2)
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", type=Path)
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    cfg = load_config(SMOKE_CONFIG if args.smoke else args.config)
    adapter = args.adapter or cfg.output_dir / "adapter"
    out = args.out or cfg.output_dir / "merged"
    print(merge(cfg.model.name, cfg.model.revision, adapter, out))


if __name__ == "__main__":
    main()
