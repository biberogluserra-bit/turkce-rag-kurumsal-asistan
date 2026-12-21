import pytest

from rag.metrics import bootstrap_ci, hit_at_k, paired_bootstrap_diff, reciprocal_rank, recall_at_k
from rag.text import extract_numbers, normalize_for_match, tokenize, turkish_lower


def test_turkish_lower_handles_dotted_and_dotless_i():
    assert turkish_lower("IŞIK İzmir") == "ışık izmir"


def test_tokenize_drops_suffix_after_apostrophe_and_stopwords():
    assert tokenize("Adayların CV'leri ne kadar tutuluyor?", mode="raw") == ["adayların", "cv", "tutuluyor"]


def test_f5_truncates_words_but_keeps_numbers():
    assert tokenize("Konaklama 15.000 TL", mode="f5") == ["konak", "15.000", "tl"]


def test_unknown_tokenizer_mode_raises():
    with pytest.raises(ValueError):
        tokenize("metin", mode="stem")


def test_numbers_are_normalized():
    assert extract_numbers("15.000 TL ve 08.00 ile 3,5") == ["15000", "08.00", "3.5"]
    assert normalize_for_match("15.000 TL") == "15000 tl"


def test_retrieval_metrics():
    retrieved = ["A#1", "B#2", "C#3"]
    assert hit_at_k(retrieved, {"B#2"}, 1) == 0.0
    assert hit_at_k(retrieved, {"B#2"}, 2) == 1.0
    assert recall_at_k(retrieved, {"B#2", "Z#9"}, 3) == 0.5
    assert reciprocal_rank(retrieved, {"C#3"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(retrieved, {"Z#9"}) == 0.0
    # Aynı bölümün iki parçası recall'u şişirmemeli
    assert recall_at_k(["A#1", "A#1"], {"A#1", "B#1"}, 2) == 0.5


def test_recall_requires_gold():
    with pytest.raises(ValueError):
        recall_at_k(["A#1"], set(), 5)


def test_bootstrap_ci_contains_mean_and_is_zero_width_for_constant():
    mean, lo, hi = bootstrap_ci([1, 1, 1, 1])
    assert (mean, lo, hi) == (1.0, 1.0, 1.0)
    mean, lo, hi = bootstrap_ci([0, 1, 0, 1, 1, 0, 1, 1])
    assert lo <= mean <= hi


def test_paired_diff_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1, 0], [1])
