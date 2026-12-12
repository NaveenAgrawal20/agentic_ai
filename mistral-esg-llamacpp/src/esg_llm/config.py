"""Typed YAML configuration for fine-tuning."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
SMOKE_CONFIG = ROOT / "configs" / "smoke.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QuantCfg(_Strict):
    load_in_4bit: bool = True
    quant_type: Literal["nf4", "fp4"] = "nf4"
    double_quant: bool = True
    compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"


class ModelCfg(_Strict):
    name: str
    revision: str | None = None
    merge_system_into_user: bool = False
    quantization: QuantCfg | None = None
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"


class LoraCfg(_Strict):
    r: int = Field(16, gt=0)
    alpha: int = Field(32, gt=0)
    dropout: float = Field(0.05, ge=0, lt=1)
    target_modules: str | list[str] = "all-linear"


class DataCfg(_Strict):
    dir: Path = Path("data/processed")
    max_train_examples: int | None = None
    max_eval_examples: int | None = None


class TrainCfg(_Strict):
    max_seq_length: int = 768
    epochs: float = 1
    max_steps: int = -1
    per_device_batch_size: int = 4
    grad_accum: int = 1
    learning_rate: float = 2e-4
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    eval_steps: int = 25
    logging_steps: int = 5
    seed: int = 42
    gradient_checkpointing: bool = False


class MlflowCfg(_Strict):
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment: str = "esg-llamacpp"


class FinetuneConfig(_Strict):
    run_name: str
    model: ModelCfg
    lora: LoraCfg = LoraCfg()
    data: DataCfg = DataCfg()
    train: TrainCfg = TrainCfg()
    output_dir: Path
    mlflow: MlflowCfg = MlflowCfg()


def load_config(path: Path | str) -> FinetuneConfig:
    with open(path, encoding="utf-8") as f:
        return FinetuneConfig.model_validate(yaml.safe_load(f))
