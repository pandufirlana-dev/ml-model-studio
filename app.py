"""Demo Machine Learning - Regresi Linear, KNN, dan Naive Bayes (Kelompok 8).

Aplikasi ini TIDAK melatih model. Model dilatih di notebook, disimpan ke file
.joblib (folder model/), lalu dimuat di sini untuk membuat prediksi.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

MODEL_DIR = Path(__file__).parent / "model"
st.set_page_config(page_title="Demo Machine Learning", layout="wide")

# Nama file model hasil notebook, untuk tiap algoritma dan dataset
FILE_MODEL = {
    "Regresi": {
        "Kuat Tekan Beton (Concrete)": "model_regresi_concrete.joblib",
        "Harga Rumah": "model_regresi_harga_rumah.joblib",
    },
    "KNN": {
        "Iris": "model_knn_iris.joblib",
        "Balance Scale": "model_knn_balance_scale.joblib",
    },
    "Naive Bayes": {
        "Iris": "model_nb_iris.joblib",
        "Balance Scale": "model_nb_balance_scale.joblib",
    },
}
LABEL_METRIK = {"R2": "R²"}


@st.cache_resource
def muat_model(nama_file):
    """Memuat model (paket) yang sudah disimpan dari notebook."""
    return joblib.load(MODEL_DIR / nama_file)


def ambil_model(nama_file):
    if not (MODEL_DIR / nama_file).exists():
        st.error(
            f"File model `{nama_file}` tidak ditemukan di folder `model/`. "
            "Jalankan notebook-nya sampai selesai, lalu salin file `.joblib` ke folder `model/`."
        )
        st.stop()
    return muat_model(nama_file)


def halaman(algo, tab):
    with tab:
        dataset = st.selectbox("Dataset", list(FILE_MODEL[algo]), key=f"ds_{algo}")
        nama_file = FILE_MODEL[algo][dataset]
        paket = ambil_model(nama_file)

        if paket.get("versi_sklearn") != sklearn.__version__:
            st.warning(
                f"Model dilatih dengan scikit-learn {paket.get('versi_sklearn')}, "
                f"sedangkan aplikasi memakai {sklearn.__version__}. "
                "Samakan versi di requirements.txt agar hasilnya sama dengan notebook."
            )

        scaler = paket.get("scaler")
        if algo == "Regresi":
            model = paket["model"]
            metrik = paket["metrik"]
            st.caption("Model dimuat dari notebook regresi (split 80:20).")
        else:
            label = st.radio("Skenario split (train : test)", list(paket["skenario"]),
                             horizontal=True, key=f"sp_{algo}")
            model = paket["skenario"][label]["model"]
            metrik = {"Akurasi": paket["skenario"][label]["akurasi"]}

        fitur, lo_all, hi_all = paket["fitur"], paket["min"], paket["max"]
        med_all, des_all = paket["median"], paket["desimal"]

        kiri, kanan = st.columns([3, 2], gap="large")
        with kiri:
            st.subheader("Input data baru")
            nilai = []
            grid = st.columns(2)
            for i, f in enumerate(fitur):
                lo, hi, des = lo_all[i], hi_all[i], des_all[i]
                kw = dict(label=f, help=f"Rentang di dataset: {lo:g} – {hi:g}",
                          key=f"in_{algo}_{dataset}_{f}")
                with grid[i % 2]:
                    if des == 0:
                        nilai.append(st.number_input(
                            value=int(round(med_all[i])), step=1,
                            min_value=0 if lo >= 0 else None, format="%d", **kw))
                    else:
                        nilai.append(st.number_input(
                            value=float(round(med_all[i], des)), step=10.0 ** -des,
                            min_value=0.0 if lo >= 0 else None, format=f"%.{des}f", **kw))
            jalan = st.button("Prediksi", type="primary", key=f"btn_{algo}")
        with kanan:
            st.subheader("Performa model")
            kolom = st.columns(len(metrik))
            for col, (k, v) in zip(kolom, metrik.items()):
                col.metric(LABEL_METRIK.get(k, k), f"{v:.2%}" if k == "Akurasi" else f"{v:.3f}")
            if algo == "KNN":
                st.caption(f"K = {paket['k']}, jarak Euclidean, fitur diskalakan MinMax.")
            if algo == "Regresi":
                koef = pd.DataFrame({"Fitur": fitur, "Koefisien": model.coef_.ravel()})
                st.dataframe(koef, hide_index=True, width="stretch")

        if jalan:
            x = np.array([nilai], dtype=float)
            if scaler is not None:
                x = scaler.transform(x)
            hasil = model.predict(x)[0]
            target = paket["target"]
            if algo == "Regresi":
                st.success(f"Prediksi **{target}**: **{float(np.ravel(hasil)[0]):,.2f} {paket['satuan']}**")
            else:
                st.success(f"Prediksi kelas **{target}**: **{hasil}**")
                if hasattr(model, "predict_proba"):
                    pr = pd.Series(model.predict_proba(x)[0], index=model.classes_, name="Probabilitas")
                    st.bar_chart(pr)

        with st.expander("Detail model"):
            st.caption(f"Dimuat dari `model/{nama_file}` · dilatih dengan scikit-learn "
                       f"{paket.get('versi_sklearn')}")
            st.json({k: str(v) for k, v in model.get_params().items()})


st.title("Demo Machine Learning")
st.caption("Kelompok 8 · Regresi Linear, K-Nearest Neighbors, dan Naive Bayes")

tab_reg, tab_knn, tab_nb = st.tabs(["Regresi Linear", "KNN", "Naive Bayes"])
halaman("Regresi", tab_reg)
halaman("KNN", tab_knn)
halaman("Naive Bayes", tab_nb)
