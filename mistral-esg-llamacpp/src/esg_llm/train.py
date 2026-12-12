"""(Q)LoRA supervised fine-tuning with transformers + peft + trl, logged to MLflow.

Usage:
  python -m esg_llm.train --config configs/mistral7b.yaml     # real run (CUDA GPU)
  python -m esg_llm.train --smoke                             # Qwen2.5-0.5B on CPU, minutes
  python -m esg_llm.train --smoke --max-steps 3               # CI-sized run
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from esg_llm.config import SMOKE_CONFIG, FinetuneConfig, load_config


def to_prompt_completion(record: dict, merge_system_into_user: bool) -> dict:
    """Conversational prompt/completion so TRL computes loss on the answer tokens only."""
    msgs = record["messages"]
    system = [m for m in msgs if m["role"] == "system"]
    prompt = [m for m in msgs if m["role"] == "user"]
    completion = [m for m in msgs if m["role"] == "assistant"]
    if merge_system_into_user and system:
        prompt = [{"role": "user", "content": system[0]["content"] + "\n\n" + prompt[0]["content"]}]
    else:
        prompt = system + prompt
    return {"prompt": prompt, "completion": completion}


def load_split(cfg: FinetuneConfig, split: str, limit: int | None):
    from datasets import load_dataset

    ds = load_dataset("json", data_files=str(cfg.data.dir / f"{split}.jsonl"), split="train")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    merge = cfg.model.merge_system_into_user
    return ds.map(lambda r: to_prompt_completion(r, merge), remove_columns=ds.column_names)


def build_model(cfg: FinetuneConfig):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg.model.precision]
    kwargs: dict = {"revision": cfg.model.revision, "dtype": dtype}
    q = cfg.model.quantization
    if q and q.load_in_4bit:
        if not torch.cuda.is_available():
            raise SystemExit("4-bit QLoRA needs a CUDA GPU; use --smoke (plain LoRA) on CPU.")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q.quant_type,
            bnb_4bit_use_double_quant=q.double_quant,
            bnb_4bit_compute_dtype=getattr(torch, q.compute_dtype),
        )
        kwargs["device_map"] = {"": 0}
    tok = AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model.name, **kwargs)
    if q and q.load_in_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.train.gradient_checkpointing
        )
    return model, tok


def train(cfg: FinetuneConfig, config_path: Path) -> dict:
    import mlflow
    import torch
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    os.environ.setdefault("MLFLOW_TRACKING_URI", cfg.mlflow.tracking_uri)
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", cfg.mlflow.experiment)
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])

    train_ds = load_split(cfg, "train", cfg.data.max_train_examples)
    eval_ds = load_split(cfg, "val", cfg.data.max_eval_examples)
    model, tok = build_model(cfg)
    t = cfg.train
    args = SFTConfig(
        output_dir=str(cfg.output_dir / "checkpoints"),
        run_name=cfg.run_name,
        num_train_epochs=t.epochs,
        max_steps=t.max_steps,
        per_device_train_batch_size=t.per_device_batch_size,
        per_device_eval_batch_size=t.per_device_batch_size,
        gradient_accumulation_steps=t.grad_accum,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler,
        warmup_ratio=t.warmup_ratio,
        weight_decay=t.weight_decay,
        eval_strategy="steps",
        eval_steps=t.eval_steps,
        logging_steps=t.logging_steps,
        save_strategy="no",
        seed=t.seed,
        bf16=cfg.model.precision == "bf16",
        fp16=cfg.model.precision == "fp16",
        gradient_checkpointing=t.gradient_checkpointing,
        max_length=t.max_seq_length,
        completion_only_loss=True,
        packing=False,
        report_to=["mlflow"],
        dataloader_num_workers=0,
        use_cpu=not torch.cuda.is_available(),
    )
    lora = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tok,
        peft_config=lora,
    )
    with mlflow.start_run(run_name=cfg.run_name) as run:
        mlflow.log_params(
            {
                "config_file": str(config_path),
                "base_model": cfg.model.name,
                "base_revision": cfg.model.revision,
                "train_examples": len(train_ds),
                "eval_examples": len(eval_ds),
            }
        )
        mlflow.log_artifact(str(config_path))
        start = time.perf_counter()
        result = trainer.train()
        train_seconds = time.perf_counter() - start
        eval_metrics = trainer.evaluate()
        adapter_dir = cfg.output_dir / "adapter"
        trainer.save_model(str(adapter_dir))
        tok.save_pretrained(str(adapter_dir))
        trainable, total = trainer.model.get_nb_trainable_parameters()
        summary = {
            "run_name": cfg.run_name,
            "mlflow_run_id": run.info.run_id,
            "base_model": cfg.model.name,
            "base_revision": cfg.model.revision,
            "train_examples": len(train_ds),
            "eval_examples": len(eval_ds),
            "global_steps": result.global_step,
            "train_loss": result.training_loss,
            "eval_loss": eval_metrics.get("eval_loss"),
            "train_seconds": round(train_seconds, 1),
            "trainable_params": trainable,
            "total_params": total,
            "adapter_dir": str(adapter_dir),
            "loss_history": [
                {k: h[k] for k in ("step", "loss", "eval_loss") if k in h}
                for h in trainer.state.log_history
                if "loss" in h or "eval_loss" in h
            ],
        }
        mlflow.log_metrics({"final_eval_loss": summary["eval_loss"], "train_seconds": train_seconds})
    (cfg.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="(Q)LoRA SFT for ESG Q&A")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", type=Path)
    g.add_argument("--smoke", action="store_true", help=f"use {SMOKE_CONFIG.name} (Qwen2.5-0.5B, CPU)")
    ap.add_argument("--max-steps", type=int, help="override train.max_steps")
    ap.add_argument("--output-dir", type=Path, help="override output_dir")
    args = ap.parse_args(argv)

    path = SMOKE_CONFIG if args.smoke else args.config
    cfg = load_config(path)
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
        cfg.train.eval_steps = max(1, min(cfg.train.eval_steps, args.max_steps))
    if args.output_dir:
        cfg.output_dir = args.output_dir
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    summary = train(cfg, path)
    print(json.dumps({k: v for k, v in summary.items() if k != "loss_history"}, indent=2))


if __name__ == "__main__":
    main()
