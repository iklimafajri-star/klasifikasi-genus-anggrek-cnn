from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="Klasifikasi Genus Anggrek - K-Means vs Otsu + CNN",
    page_icon="🌸",
    layout="wide",
)

GENERA = ["Cattleya", "Dendrobium", "Oncidium", "Phalaenopsis", "Vanda"]
IMG_SIZE = (128, 128)

# =========================
# LOAD CSS
# =========================
css_path = Path("style.css")
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# =========================
# LOAD MODEL CNN
# =========================
model_kmeans = None
model_otsu = None

if TF_AVAILABLE:
    km_path = Path("models/model_kmeans_cnn.h5")
    otsu_path = Path("models/model_otsu_cnn.h5")
    if km_path.exists():
        model_kmeans = tf.keras.models.load_model(km_path)
    if otsu_path.exists():
        model_otsu = tf.keras.models.load_model(otsu_path)

# =========================
# HEADER
# =========================
st.markdown(
    """
    <div class="hero">
        <p class="badge">Skripsi - Segmentasi Citra & Convolutional Neural Network</p>
        <h1>Klasifikasi Genus Tanaman Anggrek</h1>
        <p>
            Perbandingan metode segmentasi <strong>K-Means Clustering</strong> dan
            <strong>Otsu Thresholding</strong> pada klasifikasi 5 genus anggrek
            (<em>Cattleya</em>, <em>Dendrobium</em>, <em>Oncidium</em>, <em>Phalaenopsis</em>, <em>Vanda</em>)
            menggunakan CNN.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================
# INPUT & INFORMASI SISTEM
# =========================
col_input, col_info = st.columns([1.1, 1.1], gap="large")

with col_input:
    st.subheader("Input Citra Anggrek")
    uploaded_file = st.file_uploader(
        "Unggah citra bunga/tanaman anggrek (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
    )
    metode_utama = st.selectbox(
        "Metode Segmentasi Utama",
        ["K-Means Clustering", "Otsu Thresholding"],
    )
    kmeans_k = st.slider(
        "Jumlah Cluster K (untuk K-Means)",
        min_value=2,
        max_value=6,
        value=3,
        step=1,
    )
    proses = st.button("Jalankan Klasifikasi & Segmentasi", use_container_width=True)

with col_info:
    st.subheader("Ringkasan Arsitektur & Dataset")
    st.write(
        """
        Sistem membandingkan hasil segmentasi citra sebelum masuk ke model CNN untuk
        mengidentifikasi genus anggrek berdasarkan dataset Kaggle (`raihanallaam/orchid-genus`).
        """
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="mini-card">
                <h4>Dataset</h4>
                <p>Orchid Genus (2.500)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="mini-card">
                <h4>Kelas Genus</h4>
                <p>5 Genus</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="mini-card">
                <h4>Arsitektur</h4>
                <p>CNN</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    status_km = "Terpasang (.h5)" if model_kmeans is not None else "Mode Simulasi"
    status_otsu = "Terpasang (.h5)" if model_otsu is not None else "Mode Simulasi"
    st.caption(f"Status bobot model - K-Means CNN: {status_km} | Otsu CNN: {status_otsu}")

# =========================
# PROSES & HASIL
# =========================
if proses:
    if uploaded_file is None:
        st.warning("Silakan unggah citra anggrek terlebih dahulu sebelum menjalankan klasifikasi.")
    else:
        pil_img = Image.open(uploaded_file).convert("RGB")
        rgb_img = np.array(pil_img)

        resized = cv2.resize(rgb_img, IMG_SIZE)
        hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
        kernel = np.ones((5, 5), np.uint8)

        # 1. Segmentasi K-Means pada HSV + mask vegetasi (background jadi 0)
        pixels = hsv.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels, kmeans_k, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS
        )
        labels_2d = labels.reshape(resized.shape[:2])

        best_cluster = 0
        best_score = -1.0
        for c_idx in range(kmeans_k):
            h_val, s_val, v_val = centers[c_idx]
            is_green_hue = 1.0 if (25 <= h_val <= 95 and s_val >= 35 and v_val >= 25) else 0.0
            sat_norm = s_val / 255.0
            score = is_green_hue + 0.5 * sat_norm
            if score > best_score:
                best_score = score
                best_cluster = c_idx

        km_mask = np.where(labels_2d == best_cluster, 255, 0).astype(np.uint8)
        km_mask = cv2.morphologyEx(km_mask, cv2.MORPH_CLOSE, kernel)
        km_mask = cv2.morphologyEx(km_mask, cv2.MORPH_OPEN, kernel)
        seg_km = cv2.bitwise_and(resized, resized, mask=km_mask)

        # 2. Segmentasi Otsu pada kanal Saturation (HSV) + operasi morfologi
        sat_channel = hsv[:, :, 1]
        _, otsu_mask = cv2.threshold(sat_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel)
        otsu_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, kernel)
        seg_otsu = cv2.bitwise_and(resized, resized, mask=otsu_mask)

        st.subheader("Perbandingan Hasil Segmentasi")
        v1, v2, v3 = st.columns(3)
        with v1:
            st.image(resized, caption="Citra Asli (Resized)", use_container_width=True)
        with v2:
            st.image(seg_km, caption=f"K-Means Clustering (K={kmeans_k})", use_container_width=True)
        with v3:
            st.image(seg_otsu, caption="Otsu Thresholding", use_container_width=True)

        # 3. Prediksi Genus
        chosen_img = seg_km if metode_utama == "K-Means Clustering" else seg_otsu
        active_model = model_kmeans if metode_utama == "K-Means Clustering" else model_otsu
        normalized = chosen_img.astype(np.float32) / 255.0
        batch = np.expand_dims(normalized, axis=0)

        if active_model is not None:
            probs = np.array(active_model.predict(batch, verbose=0)[0], dtype=float)
            if probs.shape[0] != len(GENERA):
                probs = np.ones(len(GENERA)) / len(GENERA)
            is_demo = False
        else:
            mean_rgb = float(np.mean(normalized))
            seed_val = int((mean_rgb * 10000) + (17 if metode_utama == "K-Means Clustering" else 43))
            rng = np.random.default_rng(seed_val)
            probs = rng.dirichlet(np.ones(len(GENERA)) * 1.4)
            is_demo = True

        probs = probs / np.sum(probs)
        top_idx = int(np.argmax(probs))
        genus_pred = GENERA[top_idx]
        conf_pred = float(probs[top_idx])

        st.subheader("Hasil Prediksi Genus")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Prediksi Genus", genus_pred)
        with m2:
            st.metric("Tingkat Keyakinan (Confidence)", f"{conf_pred * 100:.2f}%")
        with m3:
            st.metric("Metode Segmentasi", metode_utama)

        if is_demo:
            st.info(
                "File bobot model (models/model_kmeans_cnn.h5 atau models/model_otsu_cnn.h5) belum ditemukan, "
                "sehingga sistem menampilkan probabilitas simulasi."
            )

        prob_df = pd.DataFrame({
            "Genus": GENERA,
            "Probabilitas": np.round(probs * 100, 2),
        }).sort_values("Probabilitas", ascending=False)

        st.dataframe(prob_df, hide_index=True, use_container_width=True)

# =========================
# FOOTER
# =========================
st.markdown(
    """
    <div class="footer">
        Proyek Skripsi - Klasifikasi Genus Anggrek (K-Means Clustering & Otsu Thresholding + CNN).
    </div>
    """,
    unsafe_allow_html=True,
)