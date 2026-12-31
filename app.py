"""SehatSearch - Tugas 3 Temu Kembali Informasi.
Metode, parameter, dan pemotongan dokumen sama dengan notebook Tugas 3."""
import html
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

FOLDER = Path(__file__).parent
NAMA_MODEL = "intfloat/multilingual-e5-small"
KATA_PER_POTONGAN, TUMPANG_TINDIH = 200, 40
BM25_K1, BM25_B, RRF_K = 1.2, 0.75, 60

st.set_page_config(page_title="SehatSearch", page_icon="🌿")


@st.cache_resource(show_spinner="Menyiapkan SehatSearch. Tunggu sebentar...")
def siapkan():
    df = pd.read_csv(FOLDER / "corpus_bersih.csv")
    stemmer = StemmerFactory().create_stemmer()
    stopword = set(StopWordRemoverFactory().get_stop_words())
    memo = {}

    def praproses(teks):
        hasil = []
        for kata in re.findall(r"[a-z]+", teks.lower()):
            if kata in stopword or len(kata) < 2:
                continue
            if kata not in memo:
                memo[kata] = stemmer.stem(kata)
            hasil.append(memo[kata])
        return hasil

    # token.json dan embedding.npy dihitung lebih dulu supaya web tidak berat
    file_token = FOLDER / "token.json"
    if file_token.exists():
        token = json.loads(file_token.read_text(encoding="utf-8"))
    else:
        token = [praproses(f"{j}. {c}") for j, c in zip(df["title"], df["content"])]
    tfidf = TfidfVectorizer(analyzer=lambda t: t)
    matriks = tfidf.fit_transform(token)
    tf = [Counter(t) for t in token]
    panjang = np.array([len(t) for t in token])

    potongan, pemilik = [], []
    langkah = KATA_PER_POTONGAN - TUMPANG_TINDIH
    for i, isi in enumerate(df["content"]):
        kata = isi.split()
        for a in range(0, max(len(kata) - TUMPANG_TINDIH, 1), langkah):
            potongan.append(" ".join(kata[a:a + KATA_PER_POTONGAN]))
            pemilik.append(i)

    model = SentenceTransformer(NAMA_MODEL)
    file_embedding = FOLDER / "embedding.npy"
    embedding = np.load(file_embedding) if file_embedding.exists() else None
    if embedding is None or len(embedding) != len(potongan):
        teks = [f"passage: {df['title'][i]}. {p}" for i, p in zip(pemilik, potongan)]
        embedding = model.encode(teks, batch_size=32, normalize_embeddings=True)
    return dict(
        df=df, praproses=praproses, tfidf=tfidf, matriks=matriks, tf=tf,
        df_term=Counter(k for t in tf for k in t),
        norma=BM25_K1 * (1 - BM25_B + BM25_B * panjang / panjang.mean()),
        potongan=potongan, pemilik=np.array(pemilik), model=model,
        embedding=embedding,
    )


def urutkan(skor):
    return [(int(i), float(skor[i])) for i in np.argsort(-skor, kind="stable") if skor[i] > 0]


def cari_tfidf(s, query):
    return urutkan((s["matriks"] @ s["tfidf"].transform([s["praproses"](query)]).T).toarray().ravel())


def cari_bm25(s, query):
    n_dok = len(s["df"])
    skor = np.zeros(n_dok)
    for kata in s["praproses"](query):
        n = s["df_term"].get(kata, 0)
        if n:
            f = np.array([t[kata] for t in s["tf"]])
            skor += math.log(1 + (n_dok - n + 0.5) / (n + 0.5)) * f * (BM25_K1 + 1) / (f + s["norma"])
    return urutkan(skor)


def cari_semantic(s, query):
    """Mengembalikan peringkat dokumen dan potongan terbaik tiap dokumen."""
    q = s["model"].encode([f"query: {query}"], normalize_embeddings=True)[0]
    mirip = s["embedding"] @ q
    hasil, cuplikan = [], {}
    for c in np.argsort(-mirip, kind="stable"):
        i = int(s["pemilik"][c])
        if i not in cuplikan:
            cuplikan[i] = s["potongan"][c]
            hasil.append((i, float(mirip[c])))
    return hasil, cuplikan


def gabung_rrf(*daftar):
    skor = {}
    for hasil in daftar:
        for r, (i, _) in enumerate(hasil, 1):
            skor[i] = skor.get(i, 0) + 1 / (RRF_K + r)
    return sorted(skor.items(), key=lambda x: -x[1])


LABEL = {"Semantic Search": "Cosine similarity", "Hybrid (RRF)": "Skor RRF",
         "BM25": "Skor BM25", "TF-IDF + Cosine": "Cosine TF-IDF"}

st.markdown(
    '<div style="background:#286746;color:#fff;border-radius:14px;padding:26px 28px;margin-bottom:18px">'
    '<div style="font-size:2rem;font-weight:700;line-height:1.2">🌿 SehatSearch</div>'
    '<div style="margin-top:6px">Cari artikel kesehatan dengan bahasa sehari-hari</div></div>',
    unsafe_allow_html=True)

s = siapkan()

with st.form("cari"):
    query = st.text_input("Mau cari apa?", placeholder="Contoh: penglihatan buram karena lensa mata keruh")
    metode = st.radio("Metode", list(LABEL), horizontal=True)
    jumlah = st.slider("Jumlah hasil", 5, 10, 5)
    ditekan = st.form_submit_button("Cari", type="primary")

if ditekan and not query.strip():
    st.warning("Ketik dulu yang mau dicari.")
elif ditekan:
    semantic, cuplikan = cari_semantic(s, query)
    if metode == "Semantic Search":
        hasil = semantic
    elif metode == "BM25":
        hasil = cari_bm25(s, query)
    elif metode == "TF-IDF + Cosine":
        hasil = cari_tfidf(s, query)
    else:
        hasil = gabung_rrf(cari_bm25(s, query), semantic)

    if not hasil:
        st.info("Tidak ada artikel dengan kata yang cocok. Coba Semantic Search.")
    else:
        st.subheader(f"{min(jumlah, len(hasil))} hasil teratas: {metode}")
    for r, (i, skor) in enumerate(hasil[:jumlah], 1):
        d = s["df"].iloc[i]
        with st.container(border=True):
            st.markdown(
                f'<a href="{html.escape(d["url"])}" target="_blank" rel="noopener" '
                f'style="font-size:1.1rem;font-weight:600">{r}. {html.escape(d["title"])}</a>',
                unsafe_allow_html=True)
            st.caption(f"{d['doc_id']} | {LABEL[metode]}: {skor:.4f}")
            st.text(cuplikan[i][:350] + "...")

st.caption("Sumber: 500 artikel keslan.kemkes.go.id. Sistem menghitung kedekatan teks, bukan memberi nasihat medis.")
