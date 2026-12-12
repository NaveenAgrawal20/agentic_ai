from pathlib import Path

import pytest

from esg_llm import convert as cv

LLAMA = cv.LlamaCpp(cv.DEFAULT_LLAMACPP)
HAVE_LLAMACPP = LLAMA.convert_script.exists() and LLAMA.bin("llama-quantize").exists()


def test_commands_are_built_from_pinned_checkout(tmp_path):
    llama = cv.LlamaCpp(tmp_path / "llama.cpp")
    c = cv.convert_cmd(llama, Path("m"), Path("o.gguf"))
    assert c[1].endswith("convert_hf_to_gguf.py") and c[-4:] == ["--outtype", "f16", "--outfile", "o.gguf"]
    q = cv.quantize_cmd(llama, Path("a.gguf"), Path("b.gguf"), "Q4_K_M", threads=4)
    assert q[0].endswith("build/bin/llama-quantize") and q[1:] == ["a.gguf", "b.gguf", "Q4_K_M", "4"]


def test_rejects_unknown_quant(tmp_path):
    with pytest.raises(ValueError):
        cv.quantize_cmd(cv.LlamaCpp(tmp_path), Path("a"), Path("b"), "Q3_XYZ")


def test_missing_build_gives_actionable_error(tmp_path):
    with pytest.raises(cv.ConversionError, match="build_llamacpp.sh"):
        cv.convert(tmp_path, "x", tmp_path / "out", ["Q8_0"], cv.LlamaCpp(tmp_path / "nope"))


def test_validate_gguf_rejects_non_gguf(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\0" * 16)
    with pytest.raises(cv.ConversionError):
        cv.validate_gguf(bad)


def test_gguf_paths():
    assert cv.gguf_path(Path("m"), "ft", "Q8_0") == Path("m/ft-Q8_0.gguf")


@pytest.mark.llamacpp
@pytest.mark.skipif(not HAVE_LLAMACPP, reason="llama.cpp not built (scripts/build_llamacpp.sh)")
def test_tiny_model_roundtrip_through_real_llamacpp(tmp_path):
    """Random 2-layer Qwen2 + the real Qwen tokenizer -> F16 -> Q8_0, then read back metadata."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775"
        )
    except OSError:
        pytest.skip("tokenizer not downloadable")
    cfg = transformers.Qwen2Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    hf = tmp_path / "hf"
    transformers.Qwen2ForCausalLM(cfg).save_pretrained(hf)
    tok.save_pretrained(hf)
    m = cv.convert(hf, "tiny", tmp_path / "gguf", ["Q8_0"], LLAMA)
    assert set(m["files"]) == {"F16", "Q8_0"}
    assert m["files"]["F16"]["architecture"] == "qwen2"
    assert m["files"]["F16"]["file_type"] == 1  # LLAMA_FTYPE_MOSTLY_F16
    assert m["files"]["Q8_0"]["file_type"] == 7  # LLAMA_FTYPE_MOSTLY_Q8_0
    assert m["files"]["Q8_0"]["bytes"] < m["files"]["F16"]["bytes"]
    assert m["llama_cpp_commit"] and len(m["files"]["Q8_0"]["sha256"]) == 64
