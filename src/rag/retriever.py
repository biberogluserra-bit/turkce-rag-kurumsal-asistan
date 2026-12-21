"""BM25, yoğun vektör (e5 + FAISS), hibrit (RRF) ve yeniden sıralamalı getirme."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .ingest import Chunk
from .text import tokenize


def allowed_mask(chunks: list[Chunk], role: str, only_current: bool = True) -> np.ndarray:
    """Rolün görebileceği ve (istenirse) yalnızca geçerli sürümdeki parçalar için True."""
    if role not in config.ROLE_ACCESS:
        raise ValueError(f"Bilinmeyen rol: {role}")
    labels = config.ROLE_ACCESS[role]
    return np.array([(c.erisim in labels) and (c.durum == "gecerli" or not only_current)
                     for c in chunks])


def rank_from_scores(scores: np.ndarray, mask: np.ndarray, k: int) -> list[int]:
    """Maskelenmiş parçaları dışarıda bırakarak en yüksek puanlı k indeks."""
    s = np.where(mask, scores, -np.inf)
    order = np.argsort(-s, kind="stable")
    return [int(i) for i in order[:k] if np.isfinite(s[i])]


def rrf_fuse(rankings: list[list[int]], k: int = config.RRF_K, top_n: int | None = None) -> list[int]:
    """Reciprocal Rank Fusion: puan(d) = Σ 1 / (k + sıra). Eşitlikte ilk listedeki sıra korunur."""
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    pos = 0
    for ranking in rankings:
        for r, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + r)
            if doc not in first_seen:
                first_seen[doc] = pos
                pos += 1
    fused = sorted(scores, key=lambda d: (-scores[d], first_seen[d]))
    return fused[:top_n] if top_n else fused


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], tokenizer: str = config.BM25_TOKENIZER):
        self.chunks = chunks
        self.tokenizer = tokenizer
        # Başlık da metne eklenir: bölüm başlığı çoğu zaman konuyu en iyi özetleyen kısımdır.
        corpus = [tokenize(f"{c.baslik} {c.bolum_baslik} {c.text}", tokenizer) for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query, self.tokenizer)))


class DenseRetriever:
    """intfloat/multilingual-e5-base: sorulara 'query: ', parçalara 'passage: ' öneki eklenir."""

    def __init__(self, chunks: list[Chunk], model_name: str = config.EMBEDDING_MODEL,
                 index_path: Path | None = config.FAISS_PATH):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.model = SentenceTransformer(model_name, device=config.get_device())
        texts = [f"passage: {c.baslik}. {c.bolum_baslik}. {c.text}" for c in chunks]
        index_path = Path(index_path) if index_path else None
        if index_path and index_path.exists():
            self.index = faiss.read_index(str(index_path))
            if self.index.ntotal != len(chunks):  # belgeler değişmişse yeniden kur
                self.index = None
        else:
            self.index = None
        if self.index is None:
            emb = self.model.encode(texts, batch_size=16, normalize_embeddings=True,
                                    show_progress_bar=False).astype("float32")
            self.index = faiss.IndexFlatIP(emb.shape[1])   # normalize vektörde iç çarpım = kosinüs
            self.index.add(emb)
            if index_path:
                index_path.parent.mkdir(parents=True, exist_ok=True)
                faiss.write_index(self.index, str(index_path))

    def scores(self, query: str) -> np.ndarray:
        q = self.model.encode([f"query: {query}"], normalize_embeddings=True).astype("float32")
        # Küçük derlemde tüm parçalar puanlanır; filtre sonra uygulanır.
        sims, ids = self.index.search(q, self.index.ntotal)
        out = np.full(len(self.chunks), -np.inf)
        out[ids[0]] = sims[0]
        return out


class Reranker:
    def __init__(self, model_name: str = config.RERANKER_MODEL):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=config.get_device(), max_length=512)

    def rerank(self, query: str, chunks: list[Chunk], candidate_ids: list[int]) -> list[int]:
        if not candidate_ids:
            return []
        pairs = [(query, f"{chunks[i].baslik}. {chunks[i].bolum_baslik}. {chunks[i].text}")
                 for i in candidate_ids]
        scores = self.model.predict(pairs, batch_size=8, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [candidate_ids[i] for i in order]


class Retriever:
    """Tek arayüz: method ∈ {bm25, dense, hybrid, hybrid_rerank}."""

    METHODS = ("bm25", "dense", "hybrid", "hybrid_rerank")

    def __init__(self, chunks: list[Chunk], use_dense: bool = True, use_reranker: bool = False,
                 bm25_tokenizer: str = config.BM25_TOKENIZER):
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks, bm25_tokenizer)
        self.dense = DenseRetriever(chunks) if use_dense else None
        self.reranker = Reranker() if use_reranker else None

    def available_methods(self) -> list[str]:
        out = ["bm25"]
        if self.dense:
            out += ["dense", "hybrid"]
            if self.reranker:
                out.append("hybrid_rerank")
        return out

    def search(self, query: str, method: str = "bm25", role: str = "calisan",
               k: int = config.TOP_K, only_current: bool = True) -> list[int]:
        if method not in self.available_methods():
            raise ValueError(f"'{method}' yöntemi bu kurulumda yok: {self.available_methods()}")
        mask = allowed_mask(self.chunks, role, only_current)
        n_cand = max(config.RERANK_CANDIDATES, k)
        if method == "bm25":
            return rank_from_scores(self.bm25.scores(query), mask, k)
        if method == "dense":
            return rank_from_scores(self.dense.scores(query), mask, k)
        bm = rank_from_scores(self.bm25.scores(query), mask, n_cand)
        de = rank_from_scores(self.dense.scores(query), mask, n_cand)
        fused = rrf_fuse([de, bm])
        if method == "hybrid":
            return fused[:k]
        return self.reranker.rerank(query, self.chunks, fused[:config.RERANK_CANDIDATES])[:k]
