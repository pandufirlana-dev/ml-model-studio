"""
ML Model Studio - Multi-Algorithm Machine Learning Predictor.

Aplikasi ini TIDAK melatih model. Model dimuat dari folder model/ (hasil notebook).
Dataset di folder notebook/ hanya dipakai untuk membangun ulang data uji agar grafik
evaluasi bisa ditampilkan, dengan parameter split yang sama seperti di notebook.
"""
import re
import traceback
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent
MODEL_DIR = BASE / 'model'
DATA_DIR = BASE / 'notebook'

st.set_page_config(page_title='ML Model Studio', page_icon='📊', layout='wide')

FILE_MODEL = {
    'Regresi Linear': {'Harga Rumah': 'model_regresi_harga_rumah.joblib',
                       'Kuat Tekan Beton (Concrete)': 'model_regresi_concrete.joblib'},
    'KNN': {'Iris': 'model_knn_iris.joblib', 'Balance Scale': 'model_knn_balance_scale.joblib'},
    'Gaussian Naive Bayes': {'Iris': 'model_nb_iris.joblib', 'Balance Scale': 'model_nb_balance_scale.joblib'},
    'Categorical Naive Bayes': {'Iris': 'model_cnb_iris.joblib',
                                'Balance Scale': 'model_cnb_balance_scale.joblib'},
}
DATA_FILE = {
    'Harga Rumah': 'DatasetHargaRumah.xlsx',
    'Kuat Tekan Beton (Concrete)': 'Concrete_Data.xls',
    'Iris': 'iris.csv',
    'Balance Scale': 'balance-scale.csv',
}
DESKRIPSI_ALGO = {
    'Regresi Linear': 'Mengestimasi nilai target sebagai kombinasi linear dari fitur. Dievaluasi dengan R², MAE, dan RMSE.',
    'KNN': 'Menentukan kelas data baru dari mayoritas tetangga terdekat. Fitur dinormalisasi dengan MinMax.',
    'Gaussian Naive Bayes': 'Naive Bayes Gaussian: setiap fitur numerik diasumsikan berdistribusi normal pada tiap kelas.',
    'Categorical Naive Bayes': 'Naive Bayes untuk fitur kategori. Pada Iris, fitur numerik dibagi menjadi 5 kategori terlebih dahulu.',
}
DESKRIPSI_DATA = {
    'Harga Rumah': '1.500 data rumah. Harga dipengaruhi luas bangunan, jumlah kamar, usia rumah, dan jarak ke pusat kota.',
    'Kuat Tekan Beton (Concrete)': 'Campuran beton (kg per m³) dan umur beton. Data duplikat dihapus sebelum training, sesuai notebook.',
    'Iris': '150 bunga iris dari 3 spesies, diukur panjang dan lebar sepal serta petal (cm).',
    'Balance Scale': '625 kondisi timbangan. Setiap lengan punya berat dan jarak berkategori 1–5. Kelas: L, R, B.',
}
CAT_DS = {'Balance Scale'}          # fitur kategori 1-5 ditampilkan sebagai pilihan (dropdown)
SPLIT = {'80:20': 0.2, '70:30': 0.3, '60:40': 0.4}


def nama_pendek(teks):
    """Membuang keterangan dalam kurung, misalnya 'Cement (component 1)(kg...)' -> 'Cement'."""
    return re.sub(r'\s*\(.*?\)', '', str(teks)).strip()


@st.cache_resource
def ambil_paket(nama_file):
    return joblib.load(MODEL_DIR / nama_file)


@st.cache_resource
def ambil_data(nama_ds):
    """Mengembalikan (data mentah untuk pratinjau, X, y) sesuai kolom yang dipakai notebook."""
    path = DATA_DIR / DATA_FILE[nama_ds]
    raw = pd.read_csv(path) if path.suffix == '.csv' else pd.read_excel(path)
    df = raw.drop(columns=['Id'], errors='ignore')
    if nama_ds == 'Iris':
        X, y = df.iloc[:, :4], df.iloc[:, 4]
    elif nama_ds == 'Balance Scale':
        X, y = df.iloc[:, 1:5], df.iloc[:, 0]
    elif nama_ds == 'Harga Rumah':
        X, y = df.iloc[:, :5], df.iloc[:, 5]
    else:  # Concrete: notebook menghapus data duplikat sebelum split
        df = df.drop_duplicates().reset_index(drop=True)
        X, y = df.iloc[:, :8], df.iloc[:, 8]
    return raw, X.astype(float).values, y.values


def data_uji(paket, nama_ds, test_size):
    """Membangun ulang split data uji seperti di notebook (random_state=0)."""
    _, X, y = ambil_data(nama_ds)
    X = np.asarray(X, dtype=float)          # pastikan bentuk array 2-D numerik
    y = np.asarray(y).ravel()               # pastikan target 1-D
    if paket.get('scaler') is not None:     # KNN: MinMax; CategoricalNB: KBins (sudah di-fit di notebook)
        X = paket['scaler'].transform(X)
    if paket.get('jenis') == 'categorical_nb':
        X = X.astype(int)
    return train_test_split(X, y, test_size=test_size, random_state=0)  # xtr, xte, ytr, yte


def set_values(algo, ds, nilai):
    for i, v in enumerate(nilai):
        st.session_state[f'in_{algo}_{ds}_{i}'] = v


# ============================================================ PILIHAN (di atas)
st.title('ML Model Studio')
st.caption('Multi-Algorithm Machine Learning Predictor')

algo = st.radio('Algoritma', list(FILE_MODEL), horizontal=True, key='algo')
ds = st.radio('Dataset', list(FILE_MODEL[algo]), horizontal=True, key=f'ds__{algo}')
st.divider()

nama_file = FILE_MODEL[algo][ds]
if not (MODEL_DIR / nama_file).exists():
    st.error(f'File model `{nama_file}` tidak ditemukan di folder `model/`.')
    st.stop()
paket = ambil_paket(nama_file)
fitur = paket['fitur']
kind = 'reg' if paket['jenis'] == 'regresi' else 'clf'

st.header(algo)
st.caption(f'Dataset: {ds}')
st.write(DESKRIPSI_ALGO[algo])
if paket.get('versi_sklearn') != sklearn.__version__:
    st.warning(f"Model dilatih dengan scikit-learn {paket.get('versi_sklearn')}, aplikasi memakai "
               f"{sklearn.__version__}. Samakan versi di requirements.txt.")

if kind == 'clf':
    sp = st.radio('Skenario split (train : test)', list(paket['skenario']), horizontal=True,
                  key=f'sp_{algo}_{ds}')
    model = paket['skenario'][sp]['model']
    akurasi = paket['skenario'][sp]['akurasi']
    test_size = SPLIT[sp]
else:
    sp = None
    model = paket['model']
    test_size = 0.2

ada_data = True
try:
    xtr, xte, ytr, yte = data_uji(paket, ds, test_size)
except Exception as e:
    ada_data = False
    st.warning(f'Data `{DATA_FILE[ds]}` di folder notebook/ tidak dapat dibaca: {e}')
    with st.expander('Detail error (untuk diagnosis)'):
        try:
            raw_d, X_d, y_d = ambil_data(ds)
            st.code(f'X: shape={X_d.shape} dtype={X_d.dtype}\n'
                    f'y: shape={y_d.shape} dtype={y_d.dtype}\n'
                    f'kolom: {list(raw_d.columns)}\n'
                    f'baris pertama: {raw_d.head(2).to_string()}')
        except Exception as e2:
            st.code(f'Gagal membaca data: {e2}')
        st.code(traceback.format_exc())

# ============================================================ METRIK / INFORMASI MODEL
if kind == 'clf':
    items = [('Akurasi (data uji)', f'{akurasi:.2%}'),
             ('Data latih', f'{len(ytr):,}' if ada_data else '-'),
             ('Data uji', f'{len(yte):,}' if ada_data else '-'),
             ('Jumlah kelas', len(model.classes_))]
    if algo == 'KNN':
        st.caption(f"k = {paket['k']}, jarak Euclidean, fitur dinormalisasi MinMax (sesuai notebook).")
else:
    m = paket['metrik']
    items = [('R²', f"{m['R2']:.4f}"),
             ('MAE', f"{m['MAE']:,.2f} {paket['satuan']}"),
             ('RMSE', f"{m['RMSE']:,.2f} {paket['satuan']}"),
             ('Data uji', f'{len(yte):,}' if ada_data else '-')]
for col, (label, value) in zip(st.columns(4), items):
    col.metric(label, value)

# ============================================================ INPUT & HASIL
fmin, fmax, fdes, fmed = paket['min'], paket['max'], paket['desimal'], paket['median']


def konversi(i, v):
    return int(round(float(v))) if fdes[i] == 0 else round(float(v), fdes[i])


median_default = [konversi(i, fmed[i]) for i in range(len(fitur))]
sample = [konversi(i, v) for i, v in enumerate(ambil_data(ds)[1][0])] if ada_data else median_default
cur_key = (algo, ds, sp)

kiri, kanan = st.columns([3, 2], gap='large')

with kiri:
    with st.container(border=True):
        st.subheader('Input Parameter')
        grid = st.columns(2)
        nilai = []
        for i, f in enumerate(fitur):
            key = f'in_{algo}_{ds}_{i}'
            st.session_state.setdefault(key, median_default[i])
            lo, hi, des = fmin[i], fmax[i], fdes[i]
            with grid[i % 2]:
                if ds in CAT_DS:
                    st.selectbox(nama_pendek(f), options=list(range(int(lo), int(hi) + 1)), key=key)
                elif des == 0:
                    st.number_input(nama_pendek(f), min_value=int(lo), max_value=int(hi), step=1,
                                    format='%d', key=key)
                else:
                    st.number_input(nama_pendek(f), min_value=float(lo), max_value=float(hi),
                                    step=10.0 ** -des, format=f'%.{des}f', key=key)
            nilai.append(st.session_state[key])

        tombol = st.columns(3)
        tombol[0].button('Fill Sample Data', on_click=set_values, args=(algo, ds, sample))
        tombol[1].button('Reset', on_click=set_values, args=(algo, ds, median_default))
        jalan = tombol[2].button('Run Prediction', type='primary')

if jalan:
    x = np.array([nilai], dtype=float)
    if paket.get('scaler') is not None:
        x = paket['scaler'].transform(x)
    if paket.get('jenis') == 'categorical_nb':
        x = x.astype(int)
    if kind == 'clf':
        st.session_state['hasil'] = dict(
            key=cur_key, kind=kind, label=str(model.predict(x)[0]),
            classes=[str(c) for c in model.classes_], proba=model.predict_proba(x)[0].tolist())
    else:
        coef = np.ravel(model.coef_)
        st.session_state['hasil'] = dict(
            key=cur_key, kind=kind, nilai=float(np.ravel(model.predict(x))[0]),
            intercept=float(np.ravel(model.intercept_)[0]),
            fitur=[nama_pendek(f) for f in fitur],
            kontribusi=(coef * np.array(nilai, dtype=float)).tolist())

hasil = st.session_state.get('hasil')
hasil = hasil if hasil and hasil['key'] == cur_key else None

with kanan:
    with st.container(border=True):
        st.subheader('Hasil Prediksi')
        if hasil is None:
            st.info('Isi input lalu tekan Run Prediction.')
        elif hasil['kind'] == 'clf':
            st.markdown('Hasil klasifikasi')
            st.markdown(f"## {hasil['label']}")
            tabel = pd.DataFrame({'Kelas': hasil['classes'],
                                  'Probabilitas': hasil['proba']})
            st.dataframe(tabel, hide_index=True, column_config={
                'Probabilitas': st.column_config.ProgressColumn('Probabilitas', min_value=0, max_value=1,
                                                               format='%.1f')})
        else:
            st.markdown(f"Estimasi **{paket['target']}**")
            st.markdown(f"## {hasil['nilai']:,.2f} {paket['satuan']}")
            st.caption(f"Intercept model: {hasil['intercept']:,.2f}. Grafik menunjukkan kontribusi tiap fitur.")

# ============================================================ VISUALISASI HASIL PREDIKSI
st.subheader('Visualisasi Hasil Prediksi')
if hasil is None:
    st.caption('Grafik akan muncul setelah Run Prediction.')
elif hasil['kind'] == 'clf':
    df = pd.DataFrame({'Kelas': hasil['classes'], 'Probabilitas (%)': np.array(hasil['proba']) * 100})
    st.altair_chart(alt.Chart(df).mark_bar(cornerRadius=4, color='#2563eb').encode(
        x=alt.X('Probabilitas (%):Q', scale=alt.Scale(domain=[0, 100])),
        y=alt.Y('Kelas:N', sort=None, title=None)).properties(height=220), use_container_width=True)
else:
    df = pd.DataFrame({'Fitur': hasil['fitur'], 'Kontribusi': hasil['kontribusi']})
    st.altair_chart(alt.Chart(df).mark_bar(cornerRadius=4).encode(
        x=alt.X('Kontribusi:Q', title=f"Kontribusi ({paket['satuan']})"),
        y=alt.Y('Fitur:N', sort=None, title=None),
        color=alt.condition(alt.datum.Kontribusi >= 0, alt.value('#2563eb'), alt.value('#dc2626'))
    ).properties(height=260), use_container_width=True)

# ============================================================ DATASET & FEATURE REFERENCE
st.subheader('Dataset & Feature Reference')
r1, r2 = st.columns(2)
with r1:
    with st.container(border=True):
        st.write(DESKRIPSI_DATA[ds])
        jumlah = f'{len(ambil_data(ds)[2]):,}' if ada_data else '-'
        satuan = paket.get('satuan', '')  # hanya ada di paket regresi
        st.caption(f"Jumlah data: {jumlah} baris · Target: {nama_pendek(paket['target'])}"
                   + (f" ({satuan})" if satuan else ''))
        st.dataframe(pd.DataFrame({
            'Fitur': [nama_pendek(f) for f in fitur],
            'Rentang': [f'{fmin[i]:g} – {fmax[i]:g}' for i in range(len(fitur))],
            'Median': median_default,
        }), hide_index=True)
with r2:
    with st.container(border=True):
        st.markdown('**Tabel preview dataset (10 baris pertama)**')
        if ada_data:
            st.dataframe(ambil_data(ds)[0].head(10), hide_index=True)
        else:
            st.info('Data tidak tersedia.')

# ============================================================ GRAFIK EVALUASI MODEL
st.subheader('Grafik Evaluasi Model')
if not ada_data:
    st.info('Grafik evaluasi memerlukan file dataset di folder notebook/.')
elif kind == 'clf':
    e1, e2 = st.columns(2)
    labels = [str(c) for c in model.classes_]
    cm = confusion_matrix(yte, model.predict(xte), labels=model.classes_)
    long = pd.DataFrame([(labels[i], labels[j], int(cm[i][j]))
                         for i in range(len(labels)) for j in range(len(labels))],
                        columns=['Aktual', 'Prediksi', 'Jumlah'])
    base = alt.Chart(long).encode(x='Prediksi:N', y='Aktual:N')
    heat = base.mark_rect().encode(
        color=alt.Color('Jumlah:Q', scale=alt.Scale(scheme='blues'), legend=None)).properties(height=260)
    mid = long['Jumlah'].max() / 2
    teks = base.mark_text(fontSize=14).encode(
        text='Jumlah:Q', color=alt.condition(alt.datum.Jumlah > mid, alt.value('white'), alt.value('black')))
    e1.markdown('**Confusion Matrix (data uji)**')
    e1.altair_chart(heat + teks, use_container_width=True)

    recall = [cm[i][i] / max(cm[i].sum(), 1) * 100 for i in range(len(labels))]
    e2.markdown('**Recall per kelas**')
    e2.altair_chart(alt.Chart(pd.DataFrame({'Kelas': labels, 'Recall (%)': recall})).mark_bar(
        cornerRadius=4, color='#2563eb').encode(
        x='Kelas:N', y=alt.Y('Recall (%):Q', scale=alt.Scale(domain=[0, 100]))).properties(height=260),
        use_container_width=True)
else:
    e1, e2 = st.columns(2)
    act = np.ravel(yte)
    pred = np.ravel(model.predict(xte))
    pts = pd.DataFrame({'Aktual': act, 'Prediksi': pred})
    lo, hi = float(min(act.min(), pred.min())), float(max(act.max(), pred.max()))
    garis = pd.DataFrame({'Aktual': [lo, hi], 'Prediksi': [lo, hi]})
    e1.markdown('**Actual vs Predicted (data uji)**')
    e1.altair_chart(
        alt.Chart(pts).mark_circle(size=40, opacity=0.5).encode(
            x=alt.X('Aktual:Q', title=f"Aktual ({paket['satuan']})"),
            y=alt.Y('Prediksi:Q', title=f"Prediksi ({paket['satuan']})"))
        + alt.Chart(garis).mark_line(color='#f59e0b', strokeWidth=2).encode(x='Aktual:Q', y='Prediksi:Q'),
        use_container_width=True)
    e2.markdown('**Distribusi residual (prediksi − aktual)**')
    e2.altair_chart(alt.Chart(pd.DataFrame({'Residual': pred - act})).mark_bar(color='#2563eb').encode(
        x=alt.X('Residual:Q', bin=alt.Bin(maxbins=20), title='Residual'),
        y=alt.Y('count()', title='Jumlah data')).properties(height=260), use_container_width=True)
