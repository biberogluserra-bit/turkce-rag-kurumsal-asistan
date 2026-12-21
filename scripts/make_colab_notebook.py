"""Projeyi tek bir Colab defterine (colab/RAG_Colab.ipynb) gömer.

Defter açılınca proje dosyaları defterin içinden çıkarılır; ayrıca dosya yüklemek gerekmez.
Kod değiştiyse bu betiği yeniden çalıştırın:  python scripts/make_colab_notebook.py
"""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "scripts", "tests", "data", "app.py", "requirements.txt"]
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def project_zip_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
            for f in files:
                if not SKIP_PARTS & set(f.parts):
                    z.write(f, f.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def main():
    b64 = project_zip_b64()
    cells = [
        md("""
# Türkçe Kurumsal Doküman Asistanı (RAG): tam değerlendirme

Bu defter projenin tüm deneylerini çalıştırır ve sonuçları `sonuclar.zip` olarak indirir.

1. Üst menüden **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçip **Kaydet**.
2. **Çalışma zamanı → Tümünü çalıştır**.
3. Son hücre `sonuclar.zip` dosyasını bilgisayarına indirir. Bu dosyayı geri gönder.

Süre: yaklaşık 20–40 dakika (modellerin ilk indirilmesi dahil).
"""),
        code("""
# 1) Donanım kontrolü
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "YOK (CPU ile çok daha yavaş çalışır)")
"""),
        code(f'# 2) Proje paketi (kod, belgeler, sorular)\nPROJECT_B64 = "{b64}"\nprint("Proje paketi:", len(PROJECT_B64) // 1024, "KB")'),
    ]
    cells += [
        code("""
# 3) Proje dosyalarını çıkar
import base64, io, zipfile, os, shutil
PROJECT = "/content/rag-kurumsal-asistan"
shutil.rmtree(PROJECT, ignore_errors=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PROJECT_B64))).extractall(PROJECT)
os.chdir(PROJECT)
print(sorted(os.listdir(PROJECT)))
"""),
        code("""
# 4) Eksik kütüphaneleri kur (torch Colab'da hazır)
!pip install -q "rank-bm25==0.2.2" "faiss-cpu>=1.8" "sentence-transformers>=3.0" "transformers>=4.51" "streamlit>=1.40" "pytest>=8.0"
"""),
        code("""
# 5) Tüm deneyler: testler, dizin, getirme (dev+test), model seçimi (dev), üretim (test), arayüz denemesi
!python scripts/colab_full_run.py
"""),
        code("""
# 6) Özet sonuçlar
from pathlib import Path
for p in sorted(Path("results").glob("*.md")):
    print("=" * 80, "\\n", p.name, "\\n", p.read_text(encoding="utf-8"))
"""),
        code("""
# 7) Sonuçları indir
from google.colab import files
files.download("sonuclar.zip")
"""),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = ROOT / "colab" / "RAG_Colab.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out} yazıldı ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
