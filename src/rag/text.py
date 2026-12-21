"""Türkçe metin normalleştirme ve BM25 için sözcüklere ayırma."""
import re

_TR_UPPER_TO_LOWER = str.maketrans({"I": "ı", "İ": "i"})

# Kısa bir Türkçe durak sözcük listesi (soru ekleri ve bağlaçlar).
STOPWORDS = {
    "ve", "ile", "bir", "bu", "şu", "o", "için", "mi", "mı", "mu", "mü", "ne", "da", "de",
    "ki", "ya", "veya", "ama", "gibi", "kadar", "olan", "olarak", "en", "çok", "her",
    "ben", "benim", "bana", "beni", "sen", "biz", "bize", "var", "yok", "nasıl", "neler",
    "nedir", "kaç", "hangi", "kim", "kimler", "midir", "mıdır", "ise", "daha", "sonra",
}

# Sayıları (15.000, 08.00, 3,5) tek parça tutar; diğerlerinde harf/rakam dizileri.
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+", re.UNICODE)
_APOSTROPHE_RE = re.compile(r"['’`]\w*")


def turkish_lower(text: str) -> str:
    """Türkçeye uygun küçük harfe çevirme (I→ı, İ→i)."""
    return text.translate(_TR_UPPER_TO_LOWER).lower()


def tokenize(text: str, mode: str = "f5", remove_stopwords: bool = True) -> list[str]:
    """Metni BM25 için sözcüklere ayırır.

    mode="raw": küçük harfli tam sözcükler.
    mode="f5" : her sözcüğün ilk 5 harfi. Türkçe gibi eklemeli dillerde basit ve
                etkili bir kök bulma yaklaşımıdır (Can vd., 2008, JASIST 59(3)).
    Kesme işaretinden sonraki ek atılır: "CV'leri" -> "cv".
    """
    if mode not in {"raw", "f5"}:
        raise ValueError(f"Bilinmeyen tokenizer modu: {mode}")
    text = _APOSTROPHE_RE.sub("", turkish_lower(text))
    tokens = _TOKEN_RE.findall(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if mode == "f5":
        tokens = [t if t[0].isdigit() else t[:5] for t in tokens]
    return tokens


def normalize_for_match(text: str) -> str:
    """Anahtar bilgi karşılaştırması için: küçük harf, tek boşluk, sayılarda nokta yok."""
    text = turkish_lower(text)
    text = re.sub(r"%\s*(?=\d)", "yüzde ", text)           # %70 -> yüzde 70
    text = re.sub(r"(?<=\d)[.](?=\d{3}\b)", "", text)   # 15.000 -> 15000
    text = text.replace("–", "-")
    return re.sub(r"\s+", " ", text).strip()


def extract_numbers(text: str) -> list[str]:
    """Metindeki sayıları normalleştirilmiş biçimde döndürür (15.000 -> 15000)."""
    nums = re.findall(r"\d+(?:[.,]\d+)*", text)
    out = []
    for n in nums:
        n = re.sub(r"[.](?=\d{3}\b)", "", n)
        out.append(n.replace(",", "."))
    return out
