================================================================================
PENJELASAN FILE KODE PROGRAM PYTHON
FINAL PROJECT DATA MINING
================================================================================

Judul Kasus  : Klasifikasi Risiko Penyakit Jantung Berbasis Fitur Klinis
               Menggunakan Pendekatan CRISP-DM pada Dataset UCI Cleveland
Task         : Klasifikasi (Supervised Learning — Klasifikasi Biner)
Dataset      : FP-DM-[KELAS]-[NO]-DATASET.csv (UCI Heart Disease — Cleveland)

--------------------------------------------------------------------------------
1. DAFTAR DAN PENJELASAN FILE PYTHON
--------------------------------------------------------------------------------
Karena kode program dipisahkan menjadi dua bagian (analisis utama dan aplikasi
visualisasi), berikut adalah fungsi dari masing-masing file:

1) FP-DM-[KELOMPOK 3]-KODEPROGRAM-1.py
   Berisi alur lengkap proses Data Mining sesuai kerangka kerja CRISP-DM:
   - Mengunduh/memuat dataset mentah UCI Heart Disease (Cleveland) dan
     menyimpannya sebagai file CSV mentah sebelum prapemrosesan.
   - Data Understanding & EDA: pemeriksaan dimensi (303 x 14), duplikat,
     missing values ('?'), distribusi kelas target, dan penyimpanan grafik
     EDA (gambar_3_1_eda.png).
   - Data Preparation: binerisasi target, Stratified Train-Test Split (80:20),
     serta enkapsulasi SimpleImputer, StandardScaler, dan OneHotEncoder di
     dalam Scikit-Learn Pipeline untuk mencegah data leakage.
   - Modeling & Evaluation: melatih dan membandingkan Logistic Regression,
     Random Forest, dan SVM (RBF) menggunakan 5-Fold Stratified Cross-Validation
     dan pengujian pada Test Set, serta menyimpan grafik Confusion Matrix dan
     Kurva ROC (gambar_3_2_evaluasi.png).

2) FP-DM-[KELAS]-[NO]-KODEPROGRAM-2.py
   Berisi kode aplikasi dashboard interaktif berbasis Streamlit yang menyajikan:
   - Halaman 1: Ringkasan Data & Exploratory Data Analysis (EDA).
   - Halaman 2: Tabel Evaluasi, Confusion Matrix, dan Kurva ROC antar model.
   - Halaman 3: Analisis Fitur Klinis Paling Berpengaruh (Feature Importance).
   - Halaman 4: Simulasi Prediksi Risiko Penyakit Jantung secara interaktif.

--------------------------------------------------------------------------------
2. PUSTAKA (LIBRARIES) YANG DIBUTUHKAN
--------------------------------------------------------------------------------
Pastikan pustaka Python berikut sudah terpasang sebelum menjalankan program:
  pip install pandas numpy scikit-learn matplotlib seaborn streamlit ucimlrepo

--------------------------------------------------------------------------------
3. CARA MENJALANKAN PROGRAM
--------------------------------------------------------------------------------
Pastikan seluruh file (.py dan .csv) berada dalam satu folder yang sama, lalu
jalankan perintah berikut melalui terminal:

- Menjalankan skrip analisis utama:
  python FP-DM-[KELAS]-[NO]-KODEPROGRAM-1.py

- Menjalankan aplikasi visualisasi Streamlit secara lokal:
  streamlit run FP-DM-[KELAS]-[NO]-KODEPROGRAM-2.py

Catatan: Pastikan variabel RAW_CSV di bagian atas kedua file Python sudah
disesuaikan dengan nama file dataset (.csv) yang berada di folder yang sama.
