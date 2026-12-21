"""Belgeleri okuma, bölümlere ve parçalara ayırma, SQLite'a yazma."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from . import config

REQUIRED_META = ["belge_id", "baslik", "versiyon", "yururluk", "durum", "erisim", "birim"]


@dataclass
class Section:
    number: str
    title: str
    text: str


@dataclass
class Document:
    meta: dict
    sections: list[Section] = field(default_factory=list)
    path: str = ""


@dataclass
class Chunk:
    chunk_id: str
    belge_id: str
    versiyon: str
    durum: str
    erisim: str
    baslik: str
    bolum_no: str
    bolum_baslik: str
    text: str

    @property
    def section_key(self) -> str:
        """Test setindeki doğru cevap biçimi: BELGE#BÖLÜM (yalnızca geçerli sürüm)."""
        return f"{self.belge_id}#{self.bolum_no}"

    def citation(self) -> str:
        return f"{self.baslik} (v{self.versiyon}), Bölüm {self.bolum_no}: {self.bolum_baslik}"


def parse_document(raw: str, path: str = "") -> Document:
    """Üst bilgi (--- ... ---) ve '## N. Başlık' bölümleri olan bir markdown belgesini okur."""
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.S)
    if not m:
        raise ValueError(f"Üst bilgi bulunamadı: {path}")
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"{path}: eksik üst bilgi alanları {missing}")
    if meta["durum"] not in {"gecerli", "eski"}:
        raise ValueError(f"{path}: durum 'gecerli' veya 'eski' olmalı")
    if meta["erisim"] not in {"genel", "ik", "yonetim"}:
        raise ValueError(f"{path}: bilinmeyen erişim etiketi {meta['erisim']}")

    doc = Document(meta=meta, path=path)
    parts = re.split(r"^## +", m.group(2), flags=re.M)[1:]
    for part in parts:
        header, _, body = part.partition("\n")
        hm = re.match(r"(\d+)\.\s*(.+)", header.strip())
        if not hm:
            raise ValueError(f"{path}: bölüm başlığı 'N. Başlık' biçiminde değil: {header}")
        body = " ".join(body.split())
        if body:
            doc.sections.append(Section(hm.group(1), hm.group(2).strip(), body))
    if not doc.sections:
        raise ValueError(f"{path}: hiç bölüm yok")
    return doc


def split_sentences(text: str) -> list[str]:
    # Sayı içindeki noktalarda (15.000, 08.00) bölmez.
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9])", text) if s]


def chunk_section(text: str, max_words: int) -> list[str]:
    """Bölüm kısaysa tek parça; uzunsa cümle sınırlarından max_words'ü aşmayan parçalar."""
    if len(text.split()) <= max_words:
        return [text]
    chunks, current = [], []
    for sent in split_sentences(text):
        if current and len(" ".join(current + [sent]).split()) > max_words:
            chunks.append(" ".join(current))
            current = [current[-1]]  # bir cümle örtüşme
        current.append(sent)
    if current:
        chunks.append(" ".join(current))
    return chunks


def document_to_chunks(doc: Document, max_words: int = config.CHUNK_MAX_WORDS) -> list[Chunk]:
    out = []
    m = doc.meta
    for sec in doc.sections:
        pieces = chunk_section(sec.text, max_words)
        for i, piece in enumerate(pieces):
            cid = f"{m['belge_id']}@{m['versiyon']}#{sec.number}"
            if len(pieces) > 1:
                cid += f"-p{i + 1}"
            out.append(Chunk(cid, m["belge_id"], m["versiyon"], m["durum"], m["erisim"],
                             m["baslik"], sec.number, sec.title, piece))
    return out


def load_documents(docs_dir: Path = config.DOCS_DIR) -> list[Document]:
    paths = sorted(Path(docs_dir).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"{docs_dir} içinde belge yok")
    return [parse_document(p.read_text(encoding="utf-8"), str(p.name)) for p in paths]


SCHEMA = """
CREATE TABLE belgeler (
    belge_id TEXT NOT NULL, versiyon TEXT NOT NULL, baslik TEXT NOT NULL,
    yururluk TEXT NOT NULL, durum TEXT NOT NULL, erisim TEXT NOT NULL,
    birim TEXT NOT NULL, dosya TEXT NOT NULL,
    PRIMARY KEY (belge_id, versiyon)
);
CREATE TABLE parcalar (
    chunk_id TEXT PRIMARY KEY, belge_id TEXT NOT NULL, versiyon TEXT NOT NULL,
    bolum_no TEXT NOT NULL, bolum_baslik TEXT NOT NULL, metin TEXT NOT NULL,
    sira INTEGER NOT NULL,
    FOREIGN KEY (belge_id, versiyon) REFERENCES belgeler(belge_id, versiyon)
);
"""


def build_database(db_path: Path = config.DB_PATH, docs_dir: Path = config.DOCS_DIR,
                   max_words: int = config.CHUNK_MAX_WORDS) -> int:
    """Veritabanını sıfırdan kurar; yazılan parça sayısını döndürür."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    docs = load_documents(docs_dir)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    n = 0
    for doc in docs:
        m = doc.meta
        con.execute("INSERT INTO belgeler VALUES (?,?,?,?,?,?,?,?)",
                    (m["belge_id"], m["versiyon"], m["baslik"], m["yururluk"], m["durum"],
                     m["erisim"], m["birim"], doc.path))
        for c in document_to_chunks(doc, max_words):
            con.execute("INSERT INTO parcalar VALUES (?,?,?,?,?,?,?)",
                        (c.chunk_id, c.belge_id, c.versiyon, c.bolum_no, c.bolum_baslik,
                         c.text, n))
            n += 1
    con.commit()
    con.close()
    return n


def load_chunks(db_path: Path = config.DB_PATH) -> list[Chunk]:
    """Tüm parçaları üst bilgileriyle birlikte, ekleme sırasıyla okur."""
    con = sqlite3.connect(db_path)
    rows = con.execute(
        """SELECT p.chunk_id, p.belge_id, p.versiyon, b.durum, b.erisim, b.baslik,
                  p.bolum_no, p.bolum_baslik, p.metin
           FROM parcalar p JOIN belgeler b USING (belge_id, versiyon)
           ORDER BY p.sira"""
    ).fetchall()
    con.close()
    return [Chunk(*r) for r in rows]
