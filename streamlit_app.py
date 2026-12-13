"""
ML Model Studio - versi Streamlit (untuk Streamlit Community Cloud).
Logika ML (training, prediksi, metrik) diambil dari app.py.
Jalankan lokal: streamlit run streamlit_app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

from app import ALGOS, DATASETS, fit, meta, run

st.set_page_config(page_title='ML Model Studio', page_icon='📊', layout='wide')

M = meta()
PRED_KEY = 'last_result'


def widget_key(ds, col):
    return f'{ds}__{col}'


def _cast(f, v):
    return int(v) if f['cat'] else float(v)


def init_values(algo, ds):
    """Beri nilai awal pada widget sebelum widget dibuat (hanya jika belum ada)."""
    for f in M['datasets'][ds]['features']:
        st.session_state.setdefault(widget_key(ds, f['col']), _cast(f, f['default']))
    if ALGOS[algo]['hyper']:
        st.session_state.setdefault(f'{algo}__k', ALGOS[algo]['hyper']['default'])


def apply_values(algo, ds, which):
    """Dipanggil dari tombol: which = 'sample' (Fill Sample Data) atau 'default' (Reset)."""
    for f in M['datasets'][ds]['features']:
        st.session_state[widget_key(ds, f['col'])] = _cast(f, f[which])
    if ALGOS[algo]['hyper']:
        st.session_state[f'{algo}__k'] = ALGOS[algo]['hyper']['default']
    if which == 'default':
        st.session_state.pop(PRED_KEY, None)


# ---------------------------------------------------------------- SIDEBAR
with st.sidebar:
    st.header('ML Model Studio')
    st.caption('Multi-Algorithm Machine Learning Predictor')
    st.markdown('**Algoritma**')
    algo = st.radio('Algoritma', list(ALGOS), format_func=lambda a: ALGOS[a]['name'],
                    label_visibility='collapsed', key='algo')
    st.markdown('**Dataset**')
    ds = st.radio('Dataset', ALGOS[algo]['datasets'], format_func=lambda d: DATASETS[d]['name'],
                  label_visibility='collapsed', key=f'ds__{algo}')

A, D = ALGOS[algo], M['datasets'][ds]
FEATS = D['features']
HK = f'{algo}__k'
init_values(algo, ds)

# ---------------------------------------------------------------- HEADER & METRIK
st.title(A['name'])
st.caption(f"Dataset: {D['name']}")
st.write(A['desc'])

k = int(st.session_state[HK]) if A['hyper'] else 0
ev = fit(algo, ds, k)['eval']
kind = A['kind']

if kind == 'clf':
    items = [('Akurasi (data uji)', f"{ev['accuracy'] * 100:.1f}%"), ('Data latih', f"{ev['n_train']:,}"),
             ('Data uji', f"{ev['n_test']:,}"), ('Jumlah kelas', len(ev['labels']))]
elif kind == 'reg':
    items = [('R²', f"{ev['r2']:.4f}"), ('MAE', f"{ev['mae']:,.2f} {D['target_unit']}"),
             ('RMSE', f"{ev['rmse']:,.2f} {D['target_unit']}"), ('Data uji', f"{ev['n_test']:,}")]
else:
    items = [('Inertia', f"{ev['inertia']:,.1f}"), ('Silhouette Score', f"{ev['silhouette']:.4f}"),
             ('Jumlah cluster', ev['k']), ('Jumlah data', f"{ev['n']:,}")]

for col, (label, value) in zip(st.columns(4), items):
    col.metric(label, value)

# ---------------------------------------------------------------- INPUT & HASIL
left, right = st.columns(2)

with left:
    with st.container(border=True):
        st.subheader('Input Parameter')
        field_cols = st.columns(2)
        for i, f in enumerate(FEATS):
            key = widget_key(ds, f['col'])
            label = f"{f['label']} ({f['unit']})" if f['unit'] else f['label']
            with field_cols[i % 2]:
                if f['cat']:
                    st.selectbox(label, options=list(range(int(f['lo']), int(f['hi']) + 1)), key=key)
                else:
                    st.number_input(label, min_value=float(f['lo']), max_value=float(f['hi']),
                                    step=float(f['step']), key=key)
        if A['hyper']:
            h = A['hyper']
            st.number_input(h['label'], min_value=int(h['min']), max_value=int(h['max']), step=1, key=HK)

        b1, b2, b3 = st.columns(3)
        b1.button('Fill Sample Data', on_click=apply_values, args=(algo, ds, 'sample'))
        b2.button('Reset', on_click=apply_values, args=(algo, ds, 'default'))
        run_clicked = b3.button('Run Prediction', type='primary')

        if run_clicked:
            values = {f['col']: st.session_state[widget_key(ds, f['col'])] for f in FEATS}
            try:
                st.session_state[PRED_KEY] = run({'algorithm': algo, 'dataset': ds,
                                                  'k': st.session_state.get(HK), 'values': values})
            except ValueError as e:
                st.session_state.pop(PRED_KEY, None)
                st.error(str(e))

res = st.session_state.get(PRED_KEY)
if res and (res['algorithm'], res['dataset']) != (algo, ds):
    res = None

with right:
    with st.container(border=True):
        st.subheader('Hasil Prediksi')
        if not res:
            st.info('Isi input lalu tekan Run Prediction.')
        elif kind == 'clf':
            p = res['prediction']
            st.metric('Hasil klasifikasi', p['label'])
            df = pd.DataFrame(p['probabilities']).rename(columns={'label': 'Kelas', 'prob': 'Probabilitas'})
            st.dataframe(df, hide_index=True, column_config={
                'Probabilitas': st.column_config.ProgressColumn('Probabilitas', min_value=0, max_value=1, format='%.1f')})
        elif kind == 'reg':
            p = res['prediction']
            st.metric(f"Estimasi {D['target_label']}", f"{p['value']:,.2f} {D['target_unit']}")
            st.caption(f"Intercept model: {p['intercept']:,.2f}. Grafik di bawah menunjukkan kontribusi tiap fitur.")
        else:
            p = res['prediction']
            st.metric('Data termasuk ke', f"Cluster {p['cluster'] + 1}")
            rows = [{'Cluster': c['cluster'] + 1, 'Jumlah': c['size'],
                     **{f['label']: round(c['values'][f['col']], 2) for f in FEATS}} for c in p['centroids']]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption('Centroid dalam satuan asli.')

# ---------------------------------------------------------------- VISUALISASI HASIL
st.subheader('Visualisasi Hasil Prediksi')
if res:
    if kind == 'clf':
        df = pd.DataFrame(res['prediction']['probabilities'])
        df['prob'] = df['prob'] * 100
        chart = alt.Chart(df).mark_bar(cornerRadius=4, color='#2563eb').encode(
            x=alt.X('prob:Q', title='Probabilitas (%)', scale=alt.Scale(domain=[0, 100])),
            y=alt.Y('label:N', sort=None, title=None)).properties(height=220)
    elif kind == 'reg':
        df = pd.DataFrame(res['prediction']['contributions'])
        chart = alt.Chart(df).mark_bar(cornerRadius=4).encode(
            x=alt.X('value:Q', title=f"Kontribusi ({D['target_unit']})"),
            y=alt.Y('label:N', sort=None, title=None),
            color=alt.condition(alt.datum.value >= 0, alt.value('#2563eb'), alt.value('#dc2626'))
        ).properties(height=260)
    else:
        sc = pd.DataFrame(ev['scatter'])
        sc['Cluster'] = (sc['c'] + 1).map(lambda v: f'Cluster {v}')
        base = alt.Chart(sc).mark_circle(size=60, opacity=0.7).encode(
            x=alt.X('x:Q', title='PC1'), y=alt.Y('y:Q', title='PC2'),
            color=alt.Color('Cluster:N'))
        point = alt.Chart(pd.DataFrame([res['input_point']])).mark_point(
            shape='diamond', size=300, color='black', filled=True).encode(x='x:Q', y='y:Q')
        chart = (base + point).properties(height=340, title='Persebaran cluster (proyeksi PCA 2D). Titik hitam = input Anda')
    st.altair_chart(chart, use_container_width=True)
else:
    st.caption('Grafik akan muncul setelah Run Prediction.')

# ---------------------------------------------------------------- DATASET REFERENCE
st.subheader('Dataset & Feature Reference')
ref1, ref2 = st.columns(2)
with ref1:
    with st.container(border=True):
        target = 'tanpa label (unsupervised)' if kind == 'clu' else \
            f"{D['target_label']}" + (f" ({D['target_unit']})" if D['target_unit'] else '')
        st.write(D['desc'])
        st.caption(f"Jumlah data: {D['rows']:,} baris · Target: {target}")
        feat_df = pd.DataFrame([{
            'Fitur': f['label'], 'Kolom': f['col'], 'Satuan': f['unit'] or '-',
            'Rentang': f"{f['lo']}–{f['hi']}" + (' (kategori)' if f['cat'] else ''),
            'Contoh': f['sample']} for f in FEATS])
        st.dataframe(feat_df, hide_index=True)
with ref2:
    with st.container(border=True):
        st.markdown('**Tabel preview dataset (10 baris pertama)**')
        pv = D['preview']
        st.dataframe(pd.DataFrame(pv['rows'], columns=pv['columns']), hide_index=True)

# ---------------------------------------------------------------- GRAFIK EVALUASI
st.subheader('Grafik Evaluasi Model')
e1, e2 = st.columns(2)

if kind == 'clf':
    cm = pd.DataFrame(ev['confusion'], index=ev['labels'], columns=ev['labels']) \
        .reset_index().melt(id_vars='index', var_name='Prediksi', value_name='Jumlah') \
        .rename(columns={'index': 'Aktual'})
    base = alt.Chart(cm).encode(x='Prediksi:N', y='Aktual:N')
    heat = base.mark_rect().encode(
        color=alt.Color('Jumlah:Q', scale=alt.Scale(scheme='blues'), legend=None)).properties(height=260)
    mid = cm['Jumlah'].max() / 2
    numbers = base.mark_text(fontSize=14).encode(
        text='Jumlah:Q',
        color=alt.condition(alt.datum.Jumlah > mid, alt.value('white'), alt.value('black')))
    e1.markdown('**Confusion Matrix (data uji)**')
    e1.altair_chart(heat + numbers, use_container_width=True)

    recall = pd.DataFrame({'Kelas': ev['labels'],
                           'Recall (%)': [row[i] / max(sum(row), 1) * 100 for i, row in enumerate(ev['confusion'])]})
    e2.markdown('**Recall per kelas**')
    e2.altair_chart(alt.Chart(recall).mark_bar(cornerRadius=4, color='#2563eb').encode(
        x='Kelas:N', y=alt.Y('Recall (%):Q', scale=alt.Scale(domain=[0, 100]))).properties(height=260),
        use_container_width=True)

elif kind == 'reg':
    pts = pd.DataFrame(ev['scatter'], columns=['Aktual', 'Prediksi'])
    lo, hi = float(pts.values.min()), float(pts.values.max())
    line = pd.DataFrame({'Aktual': [lo, hi], 'Prediksi': [lo, hi]})
    e1.markdown('**Actual vs Predicted (data uji)**')
    e1.altair_chart(
        alt.Chart(pts).mark_circle(size=40, opacity=0.5).encode(x=alt.X('Aktual:Q', title=f"Aktual ({D['target_unit']})"),
                                                                 y=alt.Y('Prediksi:Q', title=f"Prediksi ({D['target_unit']})"))
        + alt.Chart(line).mark_line(color='#f59e0b', strokeWidth=2).encode(x='Aktual:Q', y='Prediksi:Q'),
        use_container_width=True)

    h = ev['hist']
    hist = pd.DataFrame({'Residual': [(a + b) / 2 for a, b in zip(h['edges'][:-1], h['edges'][1:])],
                         'Jumlah data': h['counts']})
    e2.markdown('**Distribusi residual (prediksi − aktual)**')
    e2.altair_chart(alt.Chart(hist).mark_bar(color='#2563eb').encode(
        x=alt.X('Residual:Q', title='Nilai residual'), y='Jumlah data:Q').properties(height=260),
        use_container_width=True)

else:
    el = pd.DataFrame(ev['elbow'])
    e1.markdown('**Elbow Method (inertia vs jumlah cluster)**')
    e1.altair_chart(alt.Chart(el).mark_line(point=True, color='#2563eb').encode(
        x=alt.X('k:O', title='Jumlah cluster (k)'), y=alt.Y('inertia:Q', title='Inertia')).properties(height=260),
        use_container_width=True)

    sizes = pd.DataFrame({'Cluster': [f'Cluster {i + 1}' for i in range(len(ev['sizes']))],
                          'Jumlah data': ev['sizes']})
    e2.markdown('**Ukuran setiap cluster**')
    e2.altair_chart(alt.Chart(sizes).mark_bar(cornerRadius=4, color='#2563eb').encode(
        x='Cluster:N', y='Jumlah data:Q').properties(height=260), use_container_width=True)
