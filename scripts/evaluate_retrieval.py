"""Getirme yöntemlerini test setinde karşılaştırır: hit@5, recall@5, MRR@10.

Kullanım:
    python scripts/evaluate_retrieval.py --split test                 # tüm yöntemler
    python scripts/evaluate_retrieval.py --split test --no-dense      # yalnızca BM25
    python scripts/evaluate_retrieval.py --split dev --grid           # dev'de ayar seçimi

Sonuçlar results/retrieval_<split>.json ve .md dosyalarına yazılır.
"""
import argparse
import json
import time

from _common import config, load_questions
from rag.ingest import build_database, load_chunks
from rag.metrics import bootstrap_ci, hit_at_k, paired_bootstrap_diff, reciprocal_rank, recall_at_k
from rag.retriever import Retriever

ROLE = "yonetim"   # değerlendirmede tüm erişim etiketleri açık; filtreler ayrıca test edilir


def per_question(retriever, questions, method, k=config.TOP_K, only_current=True):
    rows = []
    for q in questions:
        ids = retriever.search(q["soru"], method=method, role=ROLE, k=10, only_current=only_current)
        chunks = [retriever.chunks[i] for i in ids]
        keys = [c.section_key if c.durum == "gecerli" else c.chunk_id for c in chunks]
        gold = set(q["dogru_bolumler"])
        rows.append({
            "id": q["id"], "tip": q["tip"], "getirilen": [c.chunk_id for c in chunks[:k]],
            "hit@5": hit_at_k(keys, gold, k), "recall@5": recall_at_k(keys, gold, k),
            "mrr@10": reciprocal_rank(keys, gold, 10),
            "eski_surum_ilk5te": any(c.durum == "eski" for c in chunks[:k]),
        })
    return rows


def summarize(rows):
    out = {"n": len(rows)}
    for m in ("hit@5", "recall@5", "mrr@10"):
        mean, lo, hi = bootstrap_ci([r[m] for r in rows])
        out[m] = {"ortalama": round(mean, 3), "ci95": [round(lo, 3), round(hi, 3)]}
    for t in ("dogrudan", "esanlamli"):
        sub = [r for r in rows if r["tip"] == t]
        if sub:
            out[f"recall@5_{t}"] = round(sum(r["recall@5"] for r in sub) / len(sub), 3)
            out[f"n_{t}"] = len(sub)
    return out


def run_grid(questions):
    """Dev bölümünde BM25 sözcük ayırma ve parça boyutu seçimi (test setine bakmadan)."""
    print("Dev ayar taraması (BM25):")
    for max_words in (40, 120):
        build_database(max_words=max_words)
        chunks = load_chunks()
        for tok in ("raw", "f5"):
            r = Retriever(chunks, use_dense=False, bm25_tokenizer=tok)
            s = summarize(per_question(r, questions, "bm25"))
            print(f"  max_words={max_words:<4} tokenizer={tok:<4} parça={len(chunks):<4} "
                  f"recall@5={s['recall@5']['ortalama']:.3f}  mrr@10={s['mrr@10']['ortalama']:.3f}")
    build_database()  # varsayılan ayara geri dön


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--grid", action="store_true", help="dev'de BM25 ayar taraması")
    args = ap.parse_args()

    questions = load_questions(args.split, answerable_only=True)
    if args.grid:
        run_grid(questions)
        return

    build_database()
    chunks = load_chunks()
    retriever = Retriever(chunks, use_dense=not args.no_dense,
                          use_reranker=not (args.no_dense or args.no_rerank))
    results, per_q, timing = {}, {}, {}
    for method in retriever.available_methods():
        t0 = time.perf_counter()
        rows = per_question(retriever, questions, method)
        timing[method] = round((time.perf_counter() - t0) / len(questions) * 1000, 1)
        per_q[method] = rows
        results[method] = summarize(rows)
        results[method]["ms_soru_basi"] = timing[method]

    # Sürüm filtresi ablasyonu: filtre kapalıyken eski sürüm ilk 5'e giriyor mu?
    ablation = {}
    for method in [m for m in ("bm25", "dense") if m in retriever.available_methods()]:
        rows = per_question(retriever, questions, method, only_current=False)
        ablation[method] = {
            "eski_surum_ilk5te_soru_sayisi": sum(r["eski_surum_ilk5te"] for r in rows),
            "recall@5_filtresiz": round(sum(r["recall@5"] for r in rows) / len(rows), 3),
        }

    comparisons = {}
    base = [r["recall@5"] for r in per_q["bm25"]]
    for method in retriever.available_methods():
        if method == "bm25":
            continue
        mean, lo, hi = paired_bootstrap_diff([r["recall@5"] for r in per_q[method]], base)
        comparisons[f"{method} - bm25 (recall@5)"] = {"fark": round(mean, 3), "ci95": [round(lo, 3), round(hi, 3)]}

    out = {"split": args.split, "rol": ROLE, "parca_sayisi": len(chunks),
           "parca_ust_siniri_kelime": config.CHUNK_MAX_WORDS, "bm25_tokenizer": config.BM25_TOKENIZER,
           "embedding_model": config.EMBEDDING_MODEL if not args.no_dense else None,
           "reranker_model": config.RERANKER_MODEL if "hybrid_rerank" in results else None,
           "sonuclar": results, "karsilastirma": comparisons, "surum_filtresi_ablasyonu": ablation,
           "soru_bazinda": per_q}
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / f"retrieval_{args.split}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# Getirme sonuçları ({args.split}, {len(questions)} cevaplanabilir soru, {len(chunks)} parça)", "",
             "| Yöntem | hit@5 | recall@5 (95% GA) | MRR@10 (95% GA) | recall@5 doğrudan | recall@5 eşanlamlı | ms/soru |",
             "|---|---|---|---|---|---|---|"]
    for m, s in results.items():
        r, mr = s["recall@5"], s["mrr@10"]
        lines.append(f"| {m} | {s['hit@5']['ortalama']:.3f} | {r['ortalama']:.3f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] | "
                     f"{mr['ortalama']:.3f} [{mr['ci95'][0]:.2f}, {mr['ci95'][1]:.2f}] | "
                     f"{s.get('recall@5_dogrudan', '-')} | {s.get('recall@5_esanlamli', '-')} | {s['ms_soru_basi']} |")
    lines += ["", "Eşleştirilmiş bootstrap farkı (aynı sorular, 10.000 tekrar):", ""]
    lines += [f"- {k}: {v['fark']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in comparisons.items()]
    lines += ["", "Sürüm filtresi kapalıyken (eski izin politikası da aranırsa):", ""]
    lines += [f"- {k}: eski sürüm {v['eski_surum_ilk5te_soru_sayisi']} soruda ilk 5'e girdi; recall@5 {v['recall@5_filtresiz']}"
              for k, v in ablation.items()]
    (config.RESULTS_DIR / f"retrieval_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
