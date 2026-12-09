import pytest
from pydantic import ValidationError

from esg_llm.config import ROOT, load_config
from esg_llm.train import to_prompt_completion

REC = {
    "messages": [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "B. b"},
    ]
}


@pytest.mark.parametrize("name", ["smoke.yaml", "mistral7b.yaml"])
def test_shipped_configs_validate(name):
    cfg = load_config(ROOT / "configs" / name)
    assert cfg.lora.r > 0 and cfg.model.revision


def test_smoke_is_cpu_friendly_and_real_run_is_qlora():
    smoke, real = load_config(ROOT / "configs/smoke.yaml"), load_config(ROOT / "configs/mistral7b.yaml")
    assert smoke.model.name.startswith("Qwen/Qwen2.5-0.5B") and smoke.model.quantization is None
    assert real.model.name.startswith("mistralai/Mistral-7B") and real.model.quantization.load_in_4bit


def test_unknown_keys_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("run_name: x\noutput_dir: o\nmodel: {name: m, typo_key: 1}\n")
    with pytest.raises(ValidationError):
        load_config(p)


def test_prompt_completion_keeps_answer_out_of_prompt():
    out = to_prompt_completion(REC, merge_system_into_user=False)
    assert [m["role"] for m in out["prompt"]] == ["system", "user"]
    assert out["completion"] == [{"role": "assistant", "content": "B. b"}]


def test_system_merged_for_templates_without_system_role():
    out = to_prompt_completion(REC, merge_system_into_user=True)
    assert out["prompt"] == [{"role": "user", "content": "SYS\n\nQ"}]
