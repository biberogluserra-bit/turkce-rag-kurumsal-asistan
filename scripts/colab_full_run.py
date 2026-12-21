"""Colab'da (veya modellerin indirilebildiği herhangi bir makinede) tüm deneyleri sırayla çalıştırır.

Adımlar:
 1. Birim testleri
 2. SQLite + e5/FAISS dizini
 3. Getirme: dev ve test (BM25, vektör, hibrit, hibrit + yeniden sıralama)
 4. Cevap üretimi: iki aday model dev bölümünde denenir, dev'de daha iyi olan test'te çalışır
 5. Streamlit arayüzü modellerle bir kez denenir
Her adımın çıktısı results/colab_log.txt dosyasına yazılır; bir adım hata verirse
sonraki adımlar yine de denenir. Sonunda results/ klasörü sonuclar.zip olarak paketlenir.

Kullanım:  python scripts/colab_full_run.py
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LOG = RESULTS / "colab_log.txt"
CANDIDATES = os.environ.get("RAG_CANDIDATES", "Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen3-1.7B").split(",")


def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def step(name, args):
    """Komutu çalıştırır; çıktısını hem ekrana hem günlüğe satır satır yazar."""
    log(f"\n===== {name} =====\n$ {' '.join(args)}")
    t0 = time.time()
    p = subprocess.Popen([sys.executable, *args], cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        line = line.rstrip()
        if "it/s]" in line or "Warning" in line:   # ilerleme çubuklarını ve uyarıları ekrana basma
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            continue
        log(line)
    p.wait()
    log(f"[{name}] çıkış kodu {p.returncode}, {time.time() - t0:.0f} sn")
    return p.returncode == 0


def environment():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:
        info["torch"] = f"yok ({e})"
    for pkg in ("transformers", "sentence_transformers", "faiss", "rank_bm25", "streamlit", "numpy"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "?")
        except Exception as e:
            info[pkg] = f"yok ({e})"
    (RESULTS / "ortam.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    log(json.dumps(info, ensure_ascii=False))


def pick_model():
    """Dev'de en yüksek doğru cevap oranı; eşitlikte daha az desteksiz sayı, sonra listedeki sıra."""
    scores = []
    for m in CANDIDATES:
        p = RESULTS / f"generation_dev_{m.split('/')[-1]}.json"
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8"))["ozet"]
            scores.append((-s["dogru_cevap_orani"], s["desteksiz_sayi_iceren_cevap_orani"], CANDIDATES.index(m), m, s))
    if not scores:
        return None
    best = sorted(scores)[0]
    (RESULTS / "model_secimi.json").write_text(json.dumps(
        {"secilen": best[3], "dev_ozetleri": {x[3]: x[4] for x in scores},
         "kural": "dev doğru cevap oranı, eşitlikte desteksiz sayı oranı"}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return best[3]


APP_CHECK = r'''
import json, sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(sys.argv[1], default_timeout=900)
at.run()
at.sidebar.toggle[1].set_value(True).run()   # cevap üret
at.text_input[0].input("Yurt içi iş gezisinde günlük yemek parası ne kadar?").run()
out = {"hatalar": [str(e.value) for e in at.exception],
       "uyarilar": [w.value for w in at.warning],
       "yontem": at.sidebar.selectbox[0].value,
       "kaynaklar": [e.label for e in at.expander],
       "cevap": [m.value for m in at.markdown][:6]}
print(json.dumps(out, ensure_ascii=False, indent=2))
'''


def main():
    RESULTS.mkdir(exist_ok=True)
    LOG.write_text("", encoding="utf-8")
    environment()
    step("Birim testleri", ["-m", "pytest", "-q", "-p", "no:cacheprovider"])
    step("Dizin kurulumu", ["scripts/build_index.py"])
    step("Getirme dev", ["scripts/evaluate_retrieval.py", "--split", "dev"])
    step("Getirme test", ["scripts/evaluate_retrieval.py", "--split", "test"])
    for m in CANDIDATES:
        step(f"Üretim dev {m}", ["scripts/evaluate_generation.py", "--split", "dev", "--model", m])
    chosen = pick_model()
    log(f"Dev'e göre seçilen model: {chosen}")
    if chosen:
        step(f"Üretim test {chosen}", ["scripts/evaluate_generation.py", "--split", "test", "--model", chosen])
    check = RESULTS / "_app_check.py"
    check.write_text(APP_CHECK, encoding="utf-8")
    ok = step("Streamlit arayüz denemesi", [str(check), str(ROOT / "app.py")])
    check.unlink()
    log(f"Arayüz denemesi {'başarılı' if ok else 'başarısız'}")
    zip_path = shutil.make_archive(str(ROOT / "sonuclar"), "zip", RESULTS)
    log(f"Paket hazır: {zip_path}")


if __name__ == "__main__":
    main()
