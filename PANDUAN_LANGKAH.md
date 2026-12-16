# Panduan: web memuat model dari notebook (tanpa training ulang)

Alur baru: notebook melatih model -> model disimpan ke file .joblib -> web (app.py) hanya memuat file itu.

## 1. Ganti notebook
Timpa keenam notebook asli dengan versi di folder `notebook/` (nama file sama).
Letakkan di folder yang berisi dataset (Concrete_Data.xls, DatasetHargaRumah.xlsx, Iris.csv, iris.csv, balance-scale.csv).
Yang berubah hanya penambahan sel:
- Di dua sel paling bawah: sel "Simpan model untuk deploy" (menyimpan file .joblib).
- Di notebook KNN dan Naive Bayes: satu sel di paling atas (perbaikan pandas + pyarrow).

## 2. Jalankan tiap notebook (Run All)
Setelah selesai, sel terakhir mencetak:
    Model tersimpan: model_xxx.joblib
    Isi requirements.txt:  scikit-learn==X.Y.Z
Catat versi scikit-learn-nya. Akan muncul 6 file .joblib di folder notebook.

## 3. Salin ke proyek
Salin 6 file .joblib ke folder `model/` di proyek ini.
Buka `requirements.txt`, ganti baris `scikit-learn` dengan versi yang dicetak, misalnya `scikit-learn==1.9.1`.

## 4. Tes di laptop
    pip install -r requirements.txt
    streamlit run app.py

## 5. Update GitHub
Upload: app.py, requirements.txt, folder model/ (berisi 6 file .joblib), dan folder notebook/ (opsional, untuk dokumentasi).
File dengan nama sama akan tertimpa. Folder data/ lama boleh dibiarkan, aplikasi tidak memakainya lagi.
