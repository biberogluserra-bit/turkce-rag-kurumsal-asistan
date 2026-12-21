import json

import pytest

from rag import config
from rag.ingest import build_database, chunk_section, load_chunks, load_documents, parse_document

SAMPLE = """---
belge_id: T-01
baslik: Deneme Politikası
versiyon: 1.0
yururluk: 2025-01-01
durum: gecerli
erisim: genel
birim: Test
---
# Deneme Politikası

## 1. Amaç
Birinci bölüm metni.

## 2. Kurallar
İkinci bölüm. Ücret 15.000 TL'dir.
"""


def test_parse_document_reads_meta_and_sections():
    doc = parse_document(SAMPLE)
    assert doc.meta["belge_id"] == "T-01"
    assert [s.number for s in doc.sections] == ["1", "2"]
    assert doc.sections[1].text == "İkinci bölüm. Ücret 15.000 TL'dir."


def test_parse_document_rejects_missing_meta_and_bad_access():
    with pytest.raises(ValueError):
        parse_document(SAMPLE.replace("erisim: genel\n", ""))
    with pytest.raises(ValueError):
        parse_document(SAMPLE.replace("erisim: genel", "erisim: herkes"))


def test_chunk_section_splits_long_text_on_sentences_without_breaking_numbers():
    text = "Birinci cümle 15.000 TL içerir. İkinci cümle burada. Üçüncü cümle de var."
    assert chunk_section(text, max_words=100) == [text]
    parts = chunk_section(text, max_words=8)
    assert len(parts) > 1
    assert any("15.000" in p for p in parts)
    assert all(len(p.split()) <= 12 for p in parts)


def test_build_database_roundtrip(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "t.md").write_text(SAMPLE, encoding="utf-8")
    db = tmp_path / "x.sqlite"
    assert build_database(db, tmp_path / "docs") == 2
    chunks = load_chunks(db)
    assert [c.chunk_id for c in chunks] == ["T-01@1.0#1", "T-01@1.0#2"]
    assert chunks[0].section_key == "T-01#1"


def test_all_real_documents_parse_and_have_one_current_version():
    docs = load_documents()
    current = [d.meta["belge_id"] for d in docs if d.meta["durum"] == "gecerli"]
    assert len(current) == len(set(current)), "Her belgenin tek bir geçerli sürümü olmalı"


def test_question_set_is_consistent_with_documents(tmp_path):
    build_database(tmp_path / "db.sqlite")
    keys = {c.section_key for c in load_chunks(tmp_path / "db.sqlite") if c.durum == "gecerli"}
    qs = [json.loads(l) for l in config.QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if l]
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        assert q["bolum"] in {"dev", "test"}
        if q["tip"] == "cevapsiz":
            assert q["dogru_bolumler"] == [] and q["anahtar_bilgiler"] == []
        else:
            assert q["dogru_bolumler"], q["id"]
            assert set(q["dogru_bolumler"]) <= keys, q["id"]
