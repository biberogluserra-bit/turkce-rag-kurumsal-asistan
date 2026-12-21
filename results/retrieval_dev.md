# Getirme sonuçları (dev, 10 cevaplanabilir soru, 126 parça)

| Yöntem | hit@5 | recall@5 (95% GA) | MRR@10 (95% GA) | recall@5 doğrudan | recall@5 eşanlamlı | ms/soru |
|---|---|---|---|---|---|---|
| bm25 | 0.900 | 0.900 [0.70, 1.00] | 0.642 [0.41, 0.87] | 1.0 | 0.8 | 0.6 |
| dense | 1.000 | 1.000 [1.00, 1.00] | 0.950 [0.85, 1.00] | 1.0 | 1.0 | 74.6 |
| hybrid | 1.000 | 1.000 [1.00, 1.00] | 0.933 [0.80, 1.00] | 1.0 | 1.0 | 18.6 |
| hybrid_rerank | 1.000 | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 1.0 | 1.0 | 332.4 |

Eşleştirilmiş bootstrap farkı (aynı sorular, 10.000 tekrar):

- dense - bm25 (recall@5): +0.100 [+0.000, +0.300]
- hybrid - bm25 (recall@5): +0.100 [+0.000, +0.300]
- hybrid_rerank - bm25 (recall@5): +0.100 [+0.000, +0.300]

Sürüm filtresi kapalıyken (eski izin politikası da aranırsa):

- bm25: eski sürüm 2 soruda ilk 5'e girdi; recall@5 0.9
- dense: eski sürüm 2 soruda ilk 5'e girdi; recall@5 1.0
