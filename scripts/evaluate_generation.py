"""Getirilen parçalardan cevap üretir ve kaynağa bağlılığı kontrol eder.

Kullanım:
    python scripts/evaluate_generation.py --split test
    python scripts/evaluate_generation.py --split dev --model Qwen/Qwen3-1.7B   # model seçimi

Çıktılar: results/answers_<split>_<model>.jsonl ve results/generation_<split>_<model>.md
"""
import argparse
import json
import time

from _common import config, load_questions
from rag.faithfulness import check_answer, write_report
from rag.generate import Generator
from rag.ingest import build_database, load_chunks
from rag.retriever import Retriever

ROLE = "yonetim"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--method", default="hybrid_rerank")
    ap.add_argument("--model", default=config.GENERATION_MODEL)
    ap.add_argument("--limit", type=int, default=0, help="yalnızca ilk N soru (hızlı deneme)")
    args = ap.parse_args()

    questions = load_questions(args.split)
    if args.limit:
        questions = questions[:args.limit]
    build_database()
    chunks = load_chunks()
    retriever = Retriever(chunks, use_dense=args.method != "bm25", use_reranker=args.method == "hybrid_rerank")
    gen = Generator(args.model)
    tag = args.model.split("/")[-1]

    records = []
    for q in questions:
        ids = retriever.search(q["soru"], method=args.method, role=ROLE, k=config.TOP_K)
        ctx = [chunks[i] for i in ids]
        t0 = time.perf_counter()
        answer = gen.answer(q["soru"], ctx)
        sec = time.perf_counter() - t0
        chk = check_answer(answer, ctx, set(q["dogru_bolumler"]), q["anahtar_bilgiler"], q["soru"])
        records.append({"id": q["id"], "tip": q["tip"], "soru": q["soru"], "cevap": answer,
                        "kaynaklar": [c.chunk_id for c in ctx], "sure_sn": round(sec, 1), **chk.to_dict()})
        print(f"{q['id']} [{chk.hata_turu}] {answer[:100]!r}", flush=True)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(config.RESULTS_DIR / f"answers_{args.split}_{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(write_report(records, config.RESULTS_DIR, args.split, args.model, args.method))


if __name__ == "__main__":
    main()
