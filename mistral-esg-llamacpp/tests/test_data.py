import json

from esg_llm import data


def _row(qid, q, ans="B", doc="GRI.pdf", page="1", src="passage"):
    return {
        "query_id": qid,
        "query": q,
        "answer": ans,
        "A": "a",
        "B": "b",
        "C": "c",
        "D": "d",
        "Z": "Not sure",
        "ref_doc": doc,
        "ref_page": page,
        "source_text": src,
    }


def test_clean_text_strips_controls_and_whitespace():
    assert data.clean_text("  a\x00b\n\n c d ") == "a b c d"
    assert data.clean_text("abcdef", max_len=3) == "abc"


def test_parse_rows_drops_invalid_and_duplicates():
    rows = [
        _row("1", "What is GRI?"),
        _row("2", "what is gri?  "),  # duplicate after normalisation
        _row("3", "Bad answer", ans="E"),  # invalid label
        {**_row("4", "Missing option"), "C": ""},
        _row("5", "Scope 3?", ans="d"),
    ]
    out = data.parse_rows(rows)
    assert [e.id for e in out] == ["1", "5"]
    assert out[1].answer == "D"
    assert out[1].answer_text == "D. d"


def test_split_is_deterministic_and_grouped_by_passage():
    rows = [_row(str(i), f"q{i}", doc=f"doc{i % 40}", page=str(i % 7)) for i in range(400)]
    exs = data.parse_rows(rows)
    s1, s2 = data.build(exs), data.build(list(reversed(exs)))
    assert {k: [e.id for e in v] for k, v in s1.items()} == {k: [e.id for e in v] for k, v in s2.items()}
    groups = {k: {e.group_key for e in v} for k, v in s1.items()}
    assert not groups["train"] & groups["test"]
    assert not groups["train"] & groups["val"]
    assert sum(map(len, s1.values())) == 400
    assert len(s1["test"]) > 0 and len(s1["val"]) > 0


def test_record_format_targets_letter_and_text():
    ex = data.parse_rows([_row("9", "Which scope?", ans="C")])[0]
    rec = data.to_record(ex)
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert rec["messages"][-1]["content"] == "C. c"
    assert "Z. Not sure" in rec["messages"][1]["content"]
    assert "C. c" not in rec["messages"][1]["content"].split("Options:")[0]


def test_corpus_dedup_and_main_end_to_end(tmp_path):
    rows = [
        _row(str(i), f"question {i}", doc=f"d{i % 30}", page="2", src=f"text {i % 30}") for i in range(300)
    ]
    csv_path = tmp_path / "in.csv"
    import csv as _csv

    with csv_path.open("w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "out"
    manifest = data.main(["--csv", str(csv_path), "--out", str(out), "--manifest", str(tmp_path / "m.json")])
    assert manifest["counts"]["corpus_passages"] == 30
    assert manifest["group_overlap"] == {"train_test": 0, "train_val": 0}
    n = sum(manifest["counts"][s] for s in data.SPLITS)
    assert n == 300
    first = json.loads((out / "train.jsonl").read_text().splitlines()[0])
    assert first["messages"][-1]["content"] == first["answer_text"]
    assert (out / "val_perplexity.txt").read_text().count("Answer:") == manifest["counts"]["val"]
