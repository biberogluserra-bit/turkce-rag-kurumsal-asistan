"""Getirme metrikleri ve bootstrap güven aralıkları."""
from __future__ import annotations

import numpy as np


def hit_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """İlk k sonuçtan en az biri doğru bölümse 1, değilse 0."""
    return float(any(r in gold for r in retrieved[:k]))


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """Doğru bölümlerin kaçta kaçı ilk k sonuçta (aynı bölümün birden çok parçası tek sayılır)."""
    if not gold:
        raise ValueError("Doğru bölüm listesi boş olamaz")
    return len(set(retrieved[:k]) & gold) / len(gold)


def reciprocal_rank(retrieved: list[str], gold: set[str], k: int = 10) -> float:
    """İlk doğru sonucun sırasının tersi (1/sıra); ilk k içinde yoksa 0."""
    for rank, r in enumerate(retrieved[:k], start=1):
        if r in gold:
            return 1.0 / rank
    return 0.0


def bootstrap_ci(values, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """Soru düzeyindeki değerlerin ortalaması için yüzdelik bootstrap güven aralığı."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a, b, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """Aynı sorularda iki yöntemin farkı (a - b) için eşleştirilmiş bootstrap aralığı."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("Eşleştirilmiş karşılaştırmada iki dizi aynı uzunlukta olmalı")
    return bootstrap_ci(a - b, n_boot, alpha, seed)
