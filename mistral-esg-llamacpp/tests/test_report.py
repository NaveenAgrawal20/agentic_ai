import json

import pytest

from esg_llm.bench import report as rp


def test_wilson_known_value():
    lo, hi = rp.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)


def test_mcnemar_exact():
    assert rp.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert rp.mcnemar_exact(3, 3) == 1.0
    assert rp.mcnemar_exact(0, 0) == 1.0


def _row(variant, quant, lat, tg, size, ppl, em):
    return {
        "variant": variant,
        "base_model": "M",
        "quant": quant,
        "latency_p50_ms": lat,
        "tg128_tps": tg,
        "file_mb": size,
        "ppl": ppl,
        "ppl_err": 0.1,
        "exact_match": em,
        "n_test": 4.0,
        "judge_mean": "",
        "judge_n": "",
    }


def test_claims_are_derived_from_rows(tmp_path):
    rows = [
        _row("base-F16", "F16", 1000, 10, 900, 7.0, 0.25),
        _row("ft-F16", "F16", 1000, 10, 900, 6.0, 0.5),
        _row("ft-Q8_0", "Q8_0", 800, 15, 450, 6.03, 0.5),
    ]
    raw = tmp_path / "raw"
    raw.mkdir()
    for v, correct in {"base-F16": [1, 0, 0, 0], "ft-F16": [1, 1, 0, 0], "ft-Q8_0": [1, 0, 1, 0]}.items():
        (raw / f"{v}-predictions.jsonl").write_text(
            "".join(
                json.dumps({"id": str(i), "gold": "A", "pred_letter": "A" if c else "B"}) + "\n"
                for i, c in enumerate(correct)
            )
        )
    text = rp.claims(rows, tmp_path)
    assert "p50 latency cut by 20.0% (1000 -> 800 ms)" in text
    assert "generation +50.0% tok/s" in text and "file size -50.0%" in text
    assert "val perplexity +0.030" in text
    assert "paired McNemar p=1 on 4 questions (not significant at 0.05)" in text
    assert "exact match 50.0% vs 25.0% (+25.0 pp)" in text


def test_inject_replaces_only_between_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("top\n<!-- BENCH:START -->\nold\n<!-- BENCH:END -->\nbottom\n")
    assert rp.inject(readme, "BENCH", "new\n")
    assert readme.read_text() == "top\n<!-- BENCH:START -->\nnew\n<!-- BENCH:END -->\nbottom\n"
    assert not rp.inject(readme, "CLAIMS", "x")
