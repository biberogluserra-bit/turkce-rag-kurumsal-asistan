"""Cevabın kaynaklara bağlılığı için basit, açıklanabilir kontroller ve hata türleri.

Bu kontroller bir dil modeli hakem kullanmaz; kurallara dayanır. Bu yüzden ucuz ve
tekrarlanabilirdir, ama anlamsal hataları kaçırabilir. Sonuçlar elle de okunmalıdır.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from . import config
from .generate import cited_numbers
from .ingest import Chunk
from .text import extract_numbers, normalize_for_match

_REFUSAL_MARKERS = ["belgelerde yer almıyor", "belgelerde yok", "kaynaklarda yer almıyor",
                    "kaynaklarda yok", "bilgi bulunmuyor", "bilgi yer almıyor", "bilgi yetersiz"]


def is_refusal(answer: str) -> bool:
    a = normalize_for_match(answer)
    return any(m in a for m in _REFUSAL_MARKERS)


def has_content_besides_refusal(answer: str, min_words: int = 6) -> bool:
    """Red cümlesi dışında bir cevap da yazılmış mı (ör. önce cevap verip sonra 'belgelerde yok' demek)."""
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    rest = [s for s in sentences if not is_refusal(s)]
    return len(" ".join(rest).split()) >= min_words


@dataclass
class AnswerCheck:
    reddetti: bool              # "belgelerde yok" dedi mi
    kaynak_gosterdi: bool       # en az bir geçerli [n] var mı
    gecersiz_kaynak: bool       # verilmeyen bir kaynak numarası yazdı mı
    desteksiz_sayilar: list     # cevapta olup getirilen parçalarda olmayan sayılar
    anahtar_kapsama: float      # beklenen anahtar bilgilerin cevapta geçme oranı
    dogru_parca_getirildi: bool # doğru bölüm ilk k parçada mı
    hata_turu: str

    def to_dict(self):
        return asdict(self)


def check_answer(answer: str, chunks: list[Chunk], gold: set[str], key_facts: list[str],
                 question: str = "") -> AnswerCheck:
    refused = is_refusal(answer)
    cites = cited_numbers(answer)
    valid = [c for c in cites if 1 <= c <= len(chunks)]
    # Sorudaki sayılar da (ör. "200 bin liralık") desteklenmiş sayılır.
    context_nums = set(extract_numbers(" ".join(c.text for c in chunks) + " " + question))
    # Kaynak numaraları ([1]) ve madde numaraları ("1. ") sayı kontrolüne girmesin.
    answer_wo_cites = re.sub(r"\[[\d,\s]+\]", " ", answer)
    answer_wo_cites = re.sub(r"(?m)^\s*\d+[.)]\s", " ", answer_wo_cites)
    unsupported = sorted({n for n in extract_numbers(answer_wo_cites) if n not in context_nums})
    a_norm = normalize_for_match(answer)
    coverage = (sum(normalize_for_match(k) in a_norm for k in key_facts) / len(key_facts)
                if key_facts else 0.0)
    gold_retrieved = any(c.section_key in gold and c.durum == "gecerli" for c in chunks)

    if not gold:  # cevabı belgelerde olmayan soru
        error = "dogru_red" if refused else "uydurma_cevap"
    elif refused and coverage == 1.0 and has_content_besides_refusal(answer):
        error = "celiskili_red"      # doğru bilgiyi yazıp sonra "belgelerde yok" diyor
    elif refused:
        error = "gereksiz_red" if gold_retrieved else "getirme_hatasi"
    elif coverage == 1.0 and not unsupported:
        error = "dogru" if valid else "dogru_ama_kaynaksiz"
    elif not gold_retrieved:
        error = "getirme_hatasi"
    elif unsupported:
        error = "desteksiz_bilgi"
    else:
        error = "eksik_veya_yanlis"
    return AnswerCheck(refused, bool(valid), len(valid) != len(cites), unsupported,
                       round(coverage, 3), gold_retrieved, error)



def summarize(records: list[dict]) -> tuple[dict, dict]:
    """Soru bazındaki kontrol sonuçlarından özet ölçütler ve hata türü sayıları."""
    from collections import Counter

    ans = [r for r in records if r["tip"] != "cevapsiz"]
    una = [r for r in records if r["tip"] == "cevapsiz"]
    n = max(len(ans), 1)
    summary = {
        "dogru_cevap_orani": sum(r["hata_turu"] == "dogru" for r in ans) / n,
        "anahtar_bilgi_kapsama_ort": sum(r["anahtar_kapsama"] for r in ans) / n,
        "kaynak_gosterme_orani": sum(r["kaynak_gosterdi"] for r in ans) / n,
        "desteksiz_sayi_iceren_cevap_orani": sum(bool(r["desteksiz_sayilar"]) for r in ans) / n,
        "cevapsiz_sorularda_dogru_red": f"{sum(r['reddetti'] for r in una)}/{len(una)}",
        "ortalama_sure_sn": sum(r["sure_sn"] for r in records) / max(len(records), 1),
    }
    return summary, dict(Counter(r["hata_turu"] for r in records).most_common())


def write_report(records: list[dict], results_dir, split: str, model: str, method: str) -> str:
    """generation_<split>_<model>.json ve .md dosyalarını yazar; markdown metnini döndürür."""
    import json
    from pathlib import Path

    summary, errors = summarize(records)
    tag = model.split("/")[-1]
    n_ans = sum(r["tip"] != "cevapsiz" for r in records)
    results_dir = Path(results_dir)
    (results_dir / f"generation_{split}_{tag}.json").write_text(
        json.dumps({"split": split, "model": model, "method": method, "ozet": summary,
                    "hata_turleri": errors}, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Cevap üretimi ({split}, model {model}, getirme {method})", "",
             f"Cevaplanabilir soru: {n_ans} · Cevabı belgelerde olmayan soru: {len(records) - n_ans}", "",
             "| Ölçüt | Değer |", "|---|---|"]
    for k, v in summary.items():
        lines.append(f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |")
    lines += ["", "Otomatik hata türleri (elle gözden geçirilmeli):", ""]
    lines += [f"- {k}: {v}" for k, v in errors.items()]
    text = "\n".join(lines) + "\n"
    (results_dir / f"generation_{split}_{tag}.md").write_text(text, encoding="utf-8")
    return text
