# Klasifikasi Genus Tanaman Anggrek (K-Means vs Otsu + CNN)

Aplikasi web berbasis Streamlit untuk identifikasi 5 genus tanaman anggrek (**Cattleya**, **Dendrobium**, **Oncidium**, **Phalaenopsis**, **Vanda**) menggunakan **Convolutional Neural Network (CNN)** dengan perbandingan prapemrosesan segmentasi **K-Means Clustering** dan **Otsu Thresholding**.

## Dataset
- Sumber: Kaggle - `raihanallaam/orchid-genus` (2.500 citra, 5 kelas genus).

## Cara Menjalankan di Lokal
```bash
py -3.12 -m pip install -r requirements.txt
py -3.12 -m streamlit run app.py
```

## Struktur Folder
- `app.py`: Aplikasi utama Streamlit.
- `style.css`: File gaya tampilan antarmuka.
- `requirements.txt`: Daftar *library* untuk instalasi lokal & Streamlit Cloud.
- `models/`: Tempat menyimpan file bobot model hasil *training* (`model_kmeans_cnn.h5` dan `model_otsu_cnn.h5`).
