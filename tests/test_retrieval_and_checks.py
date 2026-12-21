import numpy as np
import pytest

from rag.faithfulness import check_answer, is_refusal
from rag.generate import cited_numbers
from rag.ingest import Chunk
from rag.retriever import Retriever, allowed_mask, rank_from_scores, rrf_fuse


def _chunk(i, belge, durum="gecerli", erisim="genel", text="metin"):
    return Chunk(f"{belge}@1.0#{i}", belge, "1.0", durum, erisim, f"{belge} Belgesi", str(i), "Bölüm", text)


CHUNKS = [
    _chunk(1, "IZN", text="Yıllık izin 16 iş günüdür."),
    _chunk(1, "IZN", durum="eski", text="Yıllık izin 14 iş günüdür."),
    _chunk(1, "UCR", erisim="ik", text="Yemek kartına günlük 400 TL yüklenir."),
    _chunk(1, "KRZ", erisim="yonetim", text="Kriz ekibi 2 saat içinde toplanır."),
    _chunk(1, "PRL", text="Parolalar en az 14 karakter olmalıdır."),
]


def test_allowed_mask_respects_role_and_version():
    assert allowed_mask(CHUNKS, "calisan").tolist() == [True, False, False, False, True]
    assert allowed_mask(CHUNKS, "ik").tolist() == [True, False, True, False, True]
    assert allowed_mask(CHUNKS, "yonetim", only_current=False).all()
    with pytest.raises(ValueError):
        allowed_mask(CHUNKS, "misafir")


def test_rank_from_scores_skips_masked():
    scores = np.array([0.1, 0.9, 0.5])
    assert rank_from_scores(scores, np.array([True, False, True]), 3) == [2, 0]


def test_rrf_rewards_agreement():
    # 7 iki listede de ikinci; 1 ve 9 yalnızca birer listede birinci.
    assert rrf_fuse([[1, 7, 3], [9, 7, 4]])[0] == 7


def test_bm25_finds_current_version_and_hides_restricted():
    r = Retriever(CHUNKS, use_dense=False)
    top = r.search("yıllık izin kaç gün", method="bm25", role="calisan", k=2)
    assert CHUNKS[top[0]].chunk_id == "IZN@1.0#1" and CHUNKS[top[0]].durum == "gecerli"
    assert all(CHUNKS[i].durum == "gecerli" for i in top)
    top = r.search("yemek kartı günlük", method="bm25", role="calisan", k=5)
    assert all(CHUNKS[i].belge_id != "UCR" for i in top)
    top = r.search("yemek kartı günlük", method="bm25", role="ik", k=1)
    assert CHUNKS[top[0]].belge_id == "UCR"


def test_dense_method_unavailable_without_model():
    r = Retriever(CHUNKS, use_dense=False)
    with pytest.raises(ValueError):
        r.search("izin", method="dense")


def test_citation_parsing_and_refusal():
    assert cited_numbers("16 gündür [1]. Ayrıca [2, 3].") == [1, 2, 3]
    assert is_refusal("Bu bilgi belgelerde yer almıyor.")
    assert not is_refusal("Yıllık izin 16 iş günüdür [1].")


def test_check_answer_error_types():
    ctx = [CHUNKS[0]]
    gold = {"IZN#1"}
    assert check_answer("Yıllık izin 16 iş günüdür [1].", ctx, gold, ["16"]).hata_turu == "dogru"
    chk = check_answer("Yıllık izin 18 iş günüdür [1].", ctx, gold, ["16"])
    assert chk.hata_turu == "desteksiz_bilgi" and chk.desteksiz_sayilar == ["18"]
    assert check_answer("Bu bilgi belgelerde yer almıyor.", ctx, gold, ["16"]).hata_turu == "gereksiz_red"
    assert check_answer("Bu bilgi belgelerde yer almıyor.", ctx, set(), []).hata_turu == "dogru_red"
    assert check_answer("Kreş yardımı 2.000 TL'dir [1].", ctx, set(), []).hata_turu == "uydurma_cevap"
    assert check_answer("16 iş günü.", ctx, gold, ["16"]).hata_turu == "dogru_ama_kaynaksiz"
    assert check_answer("Kaynak [7] der ki 16.", ctx, gold, ["16"]).gecersiz_kaynak


def test_checker_fixes_found_in_manual_review():
    ctx = [CHUNKS[0]]
    gold = {"IZN#1"}
    # "%70" ile "yüzde 70" aynı bilgi sayılmalı
    from rag.text import normalize_for_match
    assert normalize_for_match("%70'i") == "yüzde 70'i"
    # Sorudaki sayı desteksiz sayılmamalı; madde numaraları sayı sayılmamalı
    chk = check_answer("1. Yıllık izin 16 iş günüdür [1].\n2. 3 yıllık çalışan için de.", ctx, gold, ["16"],
                       question="3 yıldır çalışıyorum, kaç gün izin?")
    assert chk.desteksiz_sayilar == [] and chk.hata_turu == "dogru"
    # Doğru bilgiyi yazıp sonra "belgelerde yok" demek ayrı bir hata türü
    chk = check_answer("Yıllık izin 16 iş günüdür [1]. Bu bilgi belgelerde yer almıyor.", ctx, gold, ["16"])
    assert chk.hata_turu == "celiskili_red"
