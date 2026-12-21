"""Kaydedilmiş cevapları (answers_*.jsonl) modeli yeniden çalıştırmadan, güncel kontrollerle puanlar.

Model çıktısı aynı kaldığı için bu adım GPU istemez ve her bilgisayarda aynı sonucu verir.
Kullanım:
    python scripts/rescore_answers.py results/colab_ilk_calisma/answers_test_Qwen3-1.7B.jsonl --split test
"""
import argparse
import json
from pathlib import Path

from _common import config, load_questions
from rag.faithfulness import check_answer, write_report
from rag.ingest import build_database, load_chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=Path)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--model", default=None, help="rapordaki model adı (varsayılan: dosya adından)")
    ap.add_argument("--method", default="hybrid_rerank")
    args = ap.parse_args()

    build_database()
    by_id = {c.chunk_id: c for c in load_chunks()}
    questions = {q["id"]: q for q in load_questions(args.split)}
    model = args.model or "Qwen/" + args.answers.stem.split("_", 2)[2]

    records = []
    for line in args.answers.read_text(encoding="utf-8").splitlines():
        old = json.loads(line)
        q = questions[old["id"]]
        ctx = [by_id[cid] for cid in old["kaynaklar"]]
        chk = check_answer(old["cevap"], ctx, set(q["dogru_bolumler"]), q["anahtar_bilgiler"], q["soru"])
        records.append({k: old[k] for k in ("id", "tip", "soru", "cevap", "kaynaklar", "sure_sn")} | chk.to_dict())

    config.RESULTS_DIR.mkdir(exist_ok=True)
    tag = model.split("/")[-1]
    with open(config.RESULTS_DIR / f"answers_{args.split}_{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(write_report(records, config.RESULTS_DIR, args.split, model, args.method))


if __name__ == "__main__":
    main()
