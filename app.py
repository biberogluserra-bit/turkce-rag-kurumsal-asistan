"""Streamlit arayüzü: soru sor, cevabı ve kaynak parçaları gör.

Çalıştırma:  streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rag import config  # noqa: E402
from rag.ingest import build_database, load_chunks  # noqa: E402
from rag.retriever import Retriever  # noqa: E402

METHOD_LABELS = {
    "bm25": "BM25 (anahtar kelime)",
    "dense": "Vektör (multilingual-e5 + FAISS)",
    "hybrid": "Hibrit (BM25 + vektör, RRF)",
    "hybrid_rerank": "Hibrit + yeniden sıralama",
}
ROLE_LABELS = {"calisan": "Çalışan", "ik": "İnsan Kaynakları", "yonetim": "Üst yönetim"}

st.set_page_config(page_title="Kurumsal Doküman Asistanı", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Belgeler ve modeller yükleniyor...")
def get_retriever(use_models: bool):
    if not config.DB_PATH.exists():
        build_database()
    chunks = load_chunks()
    if use_models:
        try:
            return Retriever(chunks, use_dense=True, use_reranker=True), None
        except Exception as e:  # model indirilemezse BM25 ile devam et
            return Retriever(chunks, use_dense=False), f"Vektör modelleri yüklenemedi, yalnızca BM25 açık: {e}"
    return Retriever(chunks, use_dense=False), None


@st.cache_resource(show_spinner="Dil modeli yükleniyor (ilk seferde birkaç dakika sürebilir)...")
def get_generator():
    from rag.generate import Generator
    return Generator()


st.title("Kurumsal Doküman Asistanı")
st.caption("Örnek Teknoloji A.Ş. politikaları üzerinde soru-cevap. Belgeler kurgusaldır (sentetik).")

with st.sidebar:
    st.header("Ayarlar")
    use_models = st.toggle("Vektör modellerini kullan", value=True,
                           help="Kapalıyken yalnızca BM25 çalışır; model indirmesi gerekmez.")
    retriever, warning = get_retriever(use_models)
    if warning:
        st.warning(warning)
    methods = retriever.available_methods()
    method = st.selectbox("Getirme yöntemi", methods, index=len(methods) - 1,
                          format_func=lambda m: METHOD_LABELS[m])
    role = st.selectbox("Rol (erişim filtresi)", list(ROLE_LABELS), format_func=ROLE_LABELS.get)
    generate = st.toggle("Cevap üret (küçük dil modeli)", value=False,
                         help=f"{config.GENERATION_MODEL}, CPU'da çalışır; cevap birkaç saniye sürebilir.")
    st.caption("Yalnızca geçerli sürümdeki belgeler aranır; eski sürümler filtrelenir.")

question = st.text_input("Sorunuz", placeholder="Örn. Yurt içi seyahatte günlük yemek parası ne kadar?")

if question:
    ids = retriever.search(question, method=method, role=role, k=config.TOP_K)
    chunks = [retriever.chunks[i] for i in ids]
    if generate:
        with st.spinner("Cevap yazılıyor..."):
            answer = get_generator().answer(question, chunks)
        st.subheader("Cevap")
        st.write(answer)
        st.caption("Cevap yalnızca aşağıdaki kaynaklardan üretilir; köşeli parantezdeki numara kaynağı gösterir. "
                   "Önemli kararlardan önce kaynağı okuyun.")
    if not chunks:
        st.info("Bu rol için uygun belge bulunamadı.")
    st.subheader("Kaynaklar")
    for n, c in enumerate(chunks, 1):
        with st.expander(f"[{n}] {c.citation()}", expanded=(n == 1)):
            st.write(c.text)
            st.caption(f"Parça: {c.chunk_id} · Erişim: {c.erisim}")
