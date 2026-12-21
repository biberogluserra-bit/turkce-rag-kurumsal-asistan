# Getirme sonuçları (test, 36 cevaplanabilir soru, 126 parça)

| Yöntem | hit@5 | recall@5 (95% GA) | MRR@10 (95% GA) | recall@5 doğrudan | recall@5 eşanlamlı | ms/soru |
|---|---|---|---|---|---|---|
| bm25 | 0.944 | 0.931 [0.85, 1.00] | 0.791 [0.68, 0.89] | 0.938 | 0.925 | 0.3 |
| dense | 1.000 | 1.000 [1.00, 1.00] | 0.964 [0.91, 1.00] | 1.0 | 1.0 | 21.5 |
| hybrid | 0.972 | 0.972 [0.92, 1.00] | 0.917 [0.83, 0.99] | 0.938 | 1.0 | 18.1 |
| hybrid_rerank | 1.000 | 1.000 [1.00, 1.00] | 0.986 [0.96, 1.00] | 1.0 | 1.0 | 341.0 |

Eşleştirilmiş bootstrap farkı (aynı sorular, 10.000 tekrar):

- dense - bm25 (recall@5): +0.069 [+0.000, +0.153]
- hybrid - bm25 (recall@5): +0.042 [+0.000, +0.111]
- hybrid_rerank - bm25 (recall@5): +0.069 [+0.000, +0.153]

Sürüm filtresi kapalıyken (eski izin politikası da aranırsa):

- bm25: eski sürüm 10 soruda ilk 5'e girdi; recall@5 0.903
- dense: eski sürüm 8 soruda ilk 5'e girdi; recall@5 0.972
