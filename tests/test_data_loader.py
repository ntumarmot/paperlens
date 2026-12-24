from __future__ import annotations

import json

import pytest

from paperlens.data_loader import DatasetError, load_beir_dataset


def _write_dataset(root, *, duplicate: bool = False):
    (root / "qrels").mkdir(parents=True)
    corpus = [
        {"_id": "d1", "title": "Alpha", "text": "alpha beta", "metadata": {}},
        {"_id": "d1" if duplicate else "d2", "title": "Beta", "text": "gamma", "metadata": {}},
    ]
    queries = [{"_id": "q1", "text": "alpha", "metadata": {}}]
    (root / "corpus.jsonl").write_text(
        "\n".join(json.dumps(row) for row in corpus) + "\n", encoding="utf-8"
    )
    (root / "queries.jsonl").write_text(
        "\n".join(json.dumps(row) for row in queries) + "\n", encoding="utf-8"
    )
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8"
    )


def test_load_beir_dataset(tmp_path):
    _write_dataset(tmp_path)
    dataset = load_beir_dataset(tmp_path, name="test")
    assert dataset.name == "test"
    assert [document.doc_id for document in dataset.documents] == ["d1", "d2"]
    assert dataset.qrels == {"q1": {"d1": 1}}


def test_duplicate_document_id_is_rejected(tmp_path):
    _write_dataset(tmp_path, duplicate=True)
    with pytest.raises(DatasetError, match="重複"):
        load_beir_dataset(tmp_path)


def test_discover_datasets_prefers_scifact_and_falls_back_to_demo(tmp_path):
    from paperlens.data_loader import discover_datasets

    def make(name):
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        (folder / "corpus.jsonl").write_text("", encoding="utf-8")
        (folder / "queries.jsonl").write_text("", encoding="utf-8")

    make("demo")
    assert list(discover_datasets(tmp_path)) == ["內建 Demo（小型資料）"]
    make("scifact")
    assert list(discover_datasets(tmp_path)) == ["SciFact（正式資料）", "內建 Demo（小型資料）"]

    make("litsearch")
    assert list(discover_datasets(tmp_path)) == [
        "SciFact（正式資料）",
        "LitSearch（文獻搜尋）",
        "內建 Demo（小型資料）",
    ]


def test_missing_title_is_kept_empty(tmp_path):
    from paperlens.data_loader import load_beir_dataset

    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        '{"_id": "d1", "title": "", "text": "abstract only"}\n', encoding="utf-8"
    )
    (tmp_path / "queries.jsonl").write_text('{"_id": "q1", "text": "query"}\n', encoding="utf-8")
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8"
    )
    document = load_beir_dataset(tmp_path).documents[0]
    assert document.title == ""
    assert document.searchable_text == "abstract only"
