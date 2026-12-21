"""Belgeleri okuyup SQLite veritabanını ve (istenirse) FAISS dizinini kurar.

Kullanım:
    python scripts/build_index.py            # SQLite + e5/FAISS dizini
    python scripts/build_index.py --no-dense # yalnızca SQLite (model indirmeden)
"""
import argparse

from _common import config  # noqa: F401  (src yolunu ekler)
from rag.ingest import build_database, load_chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-dense", action="store_true", help="FAISS dizinini kurma")
    args = ap.parse_args()

    n = build_database()
    chunks = load_chunks()
    n_docs = len({(c.belge_id, c.versiyon) for c in chunks})
    print(f"SQLite: {config.DB_PATH} ({n_docs} belge sürümü, {n} parça)")
    if not args.no_dense:
        if config.FAISS_PATH.exists():
            config.FAISS_PATH.unlink()
        from rag.retriever import DenseRetriever
        DenseRetriever(chunks)
        print(f"FAISS: {config.FAISS_PATH}")


if __name__ == "__main__":
    main()
