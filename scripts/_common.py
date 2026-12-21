"""Betiklerin ortak yardımcıları: src/ yolunu ekler, soruları okur."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag import config  # noqa: E402


def load_questions(split: str | None = None, answerable_only: bool = False) -> list[dict]:
    qs = [json.loads(line) for line in config.QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
          if line.strip()]
    if split:
        qs = [q for q in qs if q["bolum"] == split]
    if answerable_only:
        qs = [q for q in qs if q["dogru_bolumler"]]
    return qs
