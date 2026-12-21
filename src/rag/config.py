"""Proje genelindeki yollar, model adları ve sabit ayarlar."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "belgeler"
QUESTIONS_PATH = DATA_DIR / "sorular.jsonl"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"          # üretilen dosyalar (git'e girmez)
DB_PATH = ARTIFACTS_DIR / "belgeler.sqlite"
FAISS_PATH = ARTIFACTS_DIR / "e5.faiss"
RESULTS_DIR = PROJECT_ROOT / "results"

# Modeller (Hugging Face Hub adları). Ortam değişkeniyle başka model veya yerel klasör verilebilir.
EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
RERANKER_MODEL = os.environ.get("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
GENERATION_MODEL = os.environ.get("RAG_GENERATION_MODEL", "Qwen/Qwen3-1.7B")  # dev'de seçildi

# Parçalama: her bölüm bir parça; bölüm bu sınırdan uzunsa cümle sınırından bölünür.
CHUNK_MAX_WORDS = 120

# Getirme ayarları
TOP_K = 5                 # kullanıcıya / modele verilen parça sayısı
RERANK_CANDIDATES = 20    # yeniden sıralamaya giren aday sayısı
RRF_K = 60                # Reciprocal Rank Fusion sabiti (Cormack vd., 2009)
BM25_TOKENIZER = "f5"     # "raw" veya "f5"; dev bölümünde seçildi

# Rollere göre görebilecekleri erişim etiketleri
ROLE_ACCESS = {
    "calisan": {"genel"},
    "ik": {"genel", "ik"},
    "yonetim": {"genel", "ik", "yonetim"},
}

REFUSAL_TEXT = "Bu bilgi belgelerde yer almıyor."


def get_device() -> str:
    """RAG_DEVICE ortam değişkeni verilmişse onu, yoksa GPU varsa 'cuda', değilse 'cpu'."""
    env = os.environ.get("RAG_DEVICE")
    if env:
        return env
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
