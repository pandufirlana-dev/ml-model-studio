"""
ML Model Studio - Multi-Algorithm Machine Learning Predictor
------------------------------------------------------------
Cara menjalankan:
    pip install -r requirements.txt
    python app.py
Lalu buka http://localhost:8000 di browser.

Struktur kode:
- F()        : definisi satu fitur (kolom, label, satuan, rentang, contoh)
- DATASETS   : definisi keempat dataset
- ALGOS      : definisi kelima algoritma dan dataset yang sesuai
- fit()      : melatih model scikit-learn dan menghitung metrik evaluasi
- run()      : menjalankan prediksi berdasarkan input pengguna
- Handler    : server HTTP sederhana (melayani index.html dan API)
"""
import json
import os
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
SEED = 42  # seed tetap agar hasil dapat direproduksi saat demo


def F(col, label, unit, lo, hi, step, sample, cat=False):
    """Definisi satu fitur: nama kolom, label, satuan, rentang, langkah, dan contoh nilai."""
    return dict(col=col, label=label, unit=unit, lo=lo, hi=hi, step=step, sample=sample, cat=cat)


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
DATASETS = {
    'iris': dict(
        name='Iris', file='iris.csv', target='Species', target_label='Spesies', target_unit='',
        desc='150 bunga iris dari 3 spesies. Setiap bunga diukur panjang dan lebar kelopak (sepal) serta mahkota (petal).',
        features=[
            F('sepal_length', 'Panjang Sepal', 'cm', 4.0, 8.0, 0.1, 5.1),
            F('sepal_width', 'Lebar Sepal', 'cm', 2.0, 4.5, 0.1, 3.5),
            F('petal_length', 'Panjang Petal', 'cm', 1.0, 7.0, 0.1, 1.4),
            F('petal_width', 'Lebar Petal', 'cm', 0.1, 2.5, 0.1, 0.2),
        ]),
    'balance': dict(
        name='Balance Scale', file='balance_scale.csv', target='Class', target_label='Kelas', target_unit='',
        desc='625 kondisi timbangan. Setiap lengan punya berat dan jarak berkategori 1-5. '
             'Kelas L: sisi kiri turun, R: sisi kanan turun, B: seimbang.',
        features=[
            F('L-Weight', 'Berat Kiri', '', 1, 5, 1, 5, True),
            F('L-Distance', 'Jarak Kiri', '', 1, 5, 1, 5, True),
            F('R-Weight', 'Berat Kanan', '', 1, 5, 1, 1, True),
            F('R-Distance', 'Jarak Kanan', '', 1, 5, 1, 1, True),
        ]),
    'harga': dict(
        name='Harga Rumah', file='harga_rumah.csv', target='harga_juta', target_label='Harga Rumah', target_unit='juta Rp',
        desc='1.500 data rumah. Harga dipengaruhi luas bangunan, jumlah kamar, usia rumah, dan jarak ke pusat kota.',
        features=[
            F('luas_m2', 'Luas Bangunan', 'm²', 36, 250, 1, 150),
            F('kamar', 'Jumlah Kamar', '', 1, 6, 1, 3),
            F('kamar_mandi', 'Jumlah Kamar Mandi', '', 1, 4, 1, 2),
            F('usia_rumah', 'Usia Rumah', 'tahun', 0, 30, 1, 10),
            F('jarak_kota_km', 'Jarak ke Pusat Kota', 'km', 0.8, 20, 0.1, 5.0),
        ]),
    'concrete': dict(
        name='Concrete', file='concrete.csv', target='strength', target_label='Kuat Tekan Beton', target_unit='MPa',
        desc='1.030 campuran beton. Fitur berupa komposisi bahan (kg per m³) dan umur beton dalam hari.',
        features=[
            F('cement', 'Semen', 'kg/m³', 102, 540, 1, 540),
            F('slag', 'Terak Tanur Tinggi', 'kg/m³', 0, 360, 1, 0),
            F('fly_ash', 'Abu Terbang', 'kg/m³', 0, 200, 1, 0),
            F('water', 'Air', 'kg/m³', 120, 250, 1, 162),
            F('superplasticizer', 'Superplasticizer', 'kg/m³', 0, 33, 0.1, 2.5),
            F('coarse_agg', 'Agregat Kasar', 'kg/m³', 800, 1150, 1, 1040),
            F('fine_agg', 'Agregat Halus', 'kg/m³', 590, 1000, 1, 676),
            F('age', 'Umur Beton', 'hari', 1, 365, 1, 28),
        ]),
}

# ---------------------------------------------------------------------------
# ALGORITMA (dataset yang sesuai untuk tiap algoritma)
# ---------------------------------------------------------------------------
ALGOS = {
    'knn': dict(name='K-Nearest Neighbors (KNN)', kind='clf', datasets=['iris', 'balance'],
                desc='Menentukan kelas data baru dari mayoritas k tetangga terdekat pada data latih.',
                hyper=dict(label='Jumlah tetangga (k)', default=5, min=1, max=15)),
    'gnb': dict(name='Gaussian Naive Bayes', kind='clf', datasets=['iris'],
                desc='Naive Bayes untuk fitur numerik. Setiap fitur diasumsikan berdistribusi normal pada tiap kelas.',
                hyper=None),
    'cnb': dict(name='Categorical Naive Bayes', kind='clf', datasets=['balance'],
                desc='Naive Bayes untuk fitur kategorikal. Peluang dihitung untuk setiap kategori pada tiap kelas.',
                hyper=None),
    'lr': dict(name='Linear Regression', kind='reg', datasets=['harga', 'concrete'],
               desc='Mengestimasi nilai target sebagai kombinasi linear dari fitur. Dievaluasi dengan R², MAE, dan RMSE.',
               hyper=None),
    'kmeans': dict(name='K-Means Clustering', kind='clu', datasets=['iris', 'harga', 'concrete'],
                   desc='Mengelompokkan data tanpa label ke dalam k cluster. Input Anda ditempatkan pada cluster terdekat.',
                   hyper=dict(label='Jumlah cluster (k)', default=3, min=2, max=10)),
}


def feature_cols(ds):
    return [f['col'] for f in DATASETS[ds]['features']]


def data_path(filename):
    """Cari file di folder data/ dulu; jika tidak ada, cari di folder yang sama dengan app.py."""
    in_data = os.path.join(DATA, filename)
    return in_data if os.path.exists(in_data) else os.path.join(BASE, filename)


@lru_cache(maxsize=None)
def load(ds):
    return pd.read_csv(data_path(DATASETS[ds]['file']))


def encode(algo, X):
    """CategoricalNB membutuhkan indeks kategori mulai dari 0; nilai 1-5 diubah menjadi 0-4."""
    return X.astype(int) - 1 if algo == 'cnb' else X


def to_num(value, label):
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Nilai '{label}' tidak valid.")


# ---------------------------------------------------------------------------
# TRAINING & EVALUASI
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def elbow(ds):
    """Inertia untuk k = 1..10 (metode Elbow)."""
    Z = StandardScaler().fit_transform(load(ds)[feature_cols(ds)])
    return [{'k': k, 'inertia': float(KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z).inertia_)}
            for k in range(1, 11)]


@lru_cache(maxsize=None)
def fit(algo, ds, k):
    """Melatih model sekali lalu menyimpannya di cache. Mengembalikan model dan metrik evaluasi."""
    cfg, kind = DATASETS[ds], ALGOS[algo]['kind']
    cols = feature_cols(ds)
    df = load(ds)
    X, y = df[cols], df[cfg['target']]

    if kind == 'clf':
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
        model = {'knn': KNeighborsClassifier(n_neighbors=k),
                 'gnb': GaussianNB(),
                 'cnb': CategoricalNB(min_categories=5, alpha=1.0)}[algo]
        model.fit(encode(algo, Xtr), ytr)
        pred = model.predict(encode(algo, Xte))
        cm = confusion_matrix(yte, pred, labels=model.classes_)
        ev = dict(accuracy=float(accuracy_score(yte, pred)), labels=[str(c) for c in model.classes_],
                  confusion=cm.tolist(), n_train=len(ytr), n_test=len(yte))
        return dict(model=model, cols=cols, eval=ev)

    if kind == 'reg':
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
        model = LinearRegression().fit(Xtr, ytr)
        pred = model.predict(Xte)
        counts, edges = np.histogram(pred - yte.values, bins=20)
        idx = np.random.RandomState(SEED).choice(len(yte), min(300, len(yte)), replace=False)
        ev = dict(r2=float(r2_score(yte, pred)), mae=float(mean_absolute_error(yte, pred)),
                  rmse=float(np.sqrt(mean_squared_error(yte, pred))),
                  scatter=[[float(yte.iloc[i]), float(pred[i])] for i in idx],
                  hist=dict(counts=counts.tolist(), edges=[round(e, 2) for e in edges.tolist()]),
                  n_train=len(ytr), n_test=len(yte))
        return dict(model=model, cols=cols, eval=ev)

    # K-Means: unsupervised, memakai seluruh fitur tanpa label
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    pca = PCA(n_components=2, random_state=SEED).fit(Z)
    P = pca.transform(Z)
    idx = np.random.RandomState(SEED).choice(len(Z), min(500, len(Z)), replace=False)
    ev = dict(inertia=float(km.inertia_), silhouette=float(silhouette_score(Z, km.labels_)),
              k=k, n=len(Z), sizes=np.bincount(km.labels_, minlength=k).tolist(),
              scatter=[dict(x=float(P[i, 0]), y=float(P[i, 1]), c=int(km.labels_[i])) for i in idx],
              elbow=elbow(ds))
    return dict(model=km, scaler=scaler, pca=pca, cols=cols, eval=ev)


# ---------------------------------------------------------------------------
# PREDIKSI
# ---------------------------------------------------------------------------
def run(body):
    algo, ds = body.get('algorithm'), body.get('dataset')
    if algo not in ALGOS:
        raise ValueError('Algoritma tidak dikenal.')
    if ds not in ALGOS[algo]['datasets']:
        raise ValueError('Dataset ini tidak sesuai dengan algoritma yang dipilih.')
    kind, hyper, cfg = ALGOS[algo]['kind'], ALGOS[algo]['hyper'], DATASETS[ds]

    k = 0
    if hyper:
        raw = body.get('k')
        k = int(to_num(hyper['default'] if raw in (None, '') else raw, hyper['label']))
        if not hyper['min'] <= k <= hyper['max']:
            raise ValueError(f"{hyper['label']} harus antara {hyper['min']} dan {hyper['max']}.")

    values = body.get('values') or {}
    row = {}
    for f in cfg['features']:
        v = to_num(values.get(f['col']), f['label'])
        if not f['lo'] <= v <= f['hi']:
            raise ValueError(f"{f['label']} harus antara {f['lo']} dan {f['hi']}.")
        row[f['col']] = v
    x = pd.DataFrame([row], columns=feature_cols(ds))

    m = fit(algo, ds, k)
    out = dict(algorithm=algo, dataset=ds, kind=kind, input=row, evaluation=m['eval'])

    if kind == 'clf':
        model = m['model']
        proba = model.predict_proba(encode(algo, x))[0]
        best = int(np.argmax(proba))
        out['prediction'] = dict(
            label=str(model.classes_[best]),
            probabilities=[dict(label=str(c), prob=float(p)) for c, p in zip(model.classes_, proba)])

    elif kind == 'reg':
        model = m['model']
        out['prediction'] = dict(
            value=float(model.predict(x)[0]),
            intercept=float(model.intercept_),
            # kontribusi tiap fitur = koefisien x nilai input
            contributions=[dict(label=f['label'], value=float(model.coef_[i] * row[f['col']]))
                           for i, f in enumerate(cfg['features'])])

    else:
        km, scaler, pca = m['model'], m['scaler'], m['pca']
        z = scaler.transform(x)
        c = int(km.predict(z)[0])
        centroids = scaler.inverse_transform(km.cluster_centers_)
        out['k'] = k
        out['prediction'] = dict(
            cluster=c,
            centroids=[dict(cluster=i, size=m['eval']['sizes'][i],
                            values={col: float(v) for col, v in zip(m['cols'], centroids[i])})
                       for i in range(k)])
        p = pca.transform(z)[0]
        out['input_point'] = dict(x=float(p[0]), y=float(p[1]))

    return out


# ---------------------------------------------------------------------------
# METADATA untuk frontend (daftar algoritma, dataset, fitur, dan pratinjau)
# ---------------------------------------------------------------------------
def meta():
    datasets = {}
    for key, cfg in DATASETS.items():
        df = load(key)
        feats = []
        for f in cfg['features']:
            dec = 0 if f['step'] >= 1 else 1
            feats.append({**f, 'default': round(float(df[f['col']].median()), dec)})
        datasets[key] = dict(
            name=cfg['name'], desc=cfg['desc'], target_label=cfg['target_label'], target_unit=cfg['target_unit'],
            rows=len(df), features=feats,
            preview=dict(columns=list(df.columns), rows=df.head(10).round(3).values.tolist()))
    return dict(algorithms=ALGOS, datasets=datasets)


# ---------------------------------------------------------------------------
# SERVER HTTP
# ---------------------------------------------------------------------------
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE, **kwargs)

    def do_GET(self):
        if self.path.startswith('/api/meta'):
            return self.send_json(meta())
        return super().do_GET()

    def do_POST(self):
        if self.path != '/api/run':
            return self.send_json({'error': 'Endpoint tidak ditemukan.'}, 404)
        try:
            length = int(self.headers.get('Content-Length', 0))
            body = json.loads(self.rfile.read(length) or b'{}')
            self.send_json(run(body))
        except ValueError as e:  # input tidak valid (termasuk JSON rusak)
            self.send_json({'error': str(e)}, 400)
        except Exception as e:  # kesalahan tak terduga
            self.send_json({'error': f'Kesalahan server: {e}'}, 500)

    def send_json(self, obj, code=200):
        data = json.dumps(obj, default=lambda o: o.item() if hasattr(o, 'item') else str(o)).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # sembunyikan log per request agar terminal bersih
        pass


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    print(f'ML Model Studio berjalan di http://localhost:{port}  (Ctrl+C untuk berhenti)')
    # 0.0.0.0 agar bisa diakses dari internet saat di-deploy (platform hosting mengatur PORT)
    ThreadingHTTPServer(('0.0.0.0', port), Handler).serve_forever()
