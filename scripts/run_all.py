"""Tek komutla tüm değerlendirme: dizin kurulumu, getirme testi, cevap üretimi testi.

Kullanım:
    python scripts/run_all.py                 # her şey (modeller ilk çalıştırmada indirilir)
    python scripts/run_all.py --no-generation # yalnızca getirme
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args):
    print(f"\n>>> {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=HERE.parent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-generation", action="store_true")
    a = ap.parse_args()
    run(str(HERE / "build_index.py"))
    run(str(HERE / "evaluate_retrieval.py"), "--split", "test")
    if not a.no_generation:
        run(str(HERE / "evaluate_generation.py"), "--split", "test")


if __name__ == "__main__":
    main()
