# Desain Deployment Streamlit: Deteksi Kematangan Pisang (IS794 Fengsui Shi)

**Tanggal:** 2026-12-13  
**Sumber Notebook:** `IS794_AL_FENGSHUI4_Final_Complete_(4).ipynb` (Kelompok Fengsui Shi, IS794 - AL, Universitas Multimedia Nusantara)  
**Target:** Aplikasi Streamlit siap deploy di Streamlit Community Cloud dan dapat dijalankan secara lokal, bertema visual Botanical Tropis Cerah.

## 1. Tujuan & Ruang Lingkup
Aplikasi ini mengubah pipeline inferensi dan evaluasi dari notebook UAS menjadi antarmuka web Streamlit yang mudah didemokan saat presentasi dan dapat dipakai langsung oleh pengguna:
1. Deteksi dan segmentasi kematangan pisang secara berdampingan antara `YOLO26s-seg + Frozen COCO-80 Gate` dan `TF-EfficientNetB0 + Frozen ImageNet-1K Gate` dari unggahan foto maupun kamera browser (`st.camera_input`).
2. Audit *Explainable AI* (`Grad-CAM` layer `top_conv`) untuk setiap buah pisang yang terdeteksi (atau potongan foto yang diunggah langsung) beserta grafik probabilitas 5 kelas.
3. Ringkasan benchmark asli dari eksperimen notebook (tanpa data buatan) termasuk studi ablasi *Symmetric Open-Set Gate*, analisis error ordinal (*Adjacent* vs *Severe*), dan keterbatasan *Stay-Green Cultivars*.

## 2. Arsitektur Modular (Opsi 1)
Direktori proyek: `C:\Users\Acer\.gemini\antigravity\scratch\banana-ripeness-streamlit`

- `app.py`: Entrypoint Streamlit, header botani pisang, sidebar kontrol model & bobot, serta 3 tab utama (`Deteksi Foto & Kamera`, `Audit Grad-CAM`, `Ringkasan Benchmark UAS`).
- `.streamlit/config.toml`: Konfigurasi tema dasar Streamlit (`#FFFDF4`, `#F6EED5`, `#1B4332`) dan batas unggah `200 MB`.
- `src/theme.py`: CSS kustom *Botanical Tropis Cerah* (mengacu pada `DESIGN.md`), logo vektor SVG pisang custom, pita legenda 4 fase kematangan, komponen kartu metrik dan status yang responsif untuk mobile, tablet, dan desktop.
- `src/weights.py`: Resolver bobot multi-sumber dengan prioritas:
  1. Path lokal standar (`weights/best.pt`, `weights/tf_efficientnetb0_5cls_v3_best.keras`, serta folder `YOLO26_Kematangan_Outputs/`).
  2. Konfigurasi `st.secrets`, environment variable, atau input sidebar Google Drive ID / URL langsung menggunakan `gdown` / `urllib` ke direktori cache lokal `.cache_weights/`.
  3. Unggah langsung file `.pt` dan `.keras` melalui sidebar.
- `src/inference.py`: Porting presisi algoritma notebook Sel 7.4 (`compute_gradcam`) dan Sel 8.4a (`infer_dual_models`, `_prep_crop_shape`, `_prep_ctx_pair`, `_split_coco_preds`, `_coco_ban_match`, `_imgnet_gate_ok`, `_draw_preds`).
  - Memisahkan pemuatan model per komponen (`load_yolo_custom`, `load_coco_gate`, `load_effnet_custom`, `load_imagenet_gate`) dengan `@st.cache_resource` (*lazy load*).
  - Menyediakan 3 mode eksekusi di sidebar agar aman di RAM gratis Streamlit Community Cloud (~1 GB):
    - `Dual-Model + Open-Set Gate Lengkap` (sama persis dengan Sel 8.4a notebook)
    - `Dual-Model Tanpa Frozen Gate` (lebih hemat RAM, tetap membandingkan YOLO vs EffNet)
    - `YOLO26s-seg Saja (Hemat RAM)` (paling ringan untuk cloud)
  - Menyimpan objek hasil deteksi (termasuk *masked crop 224x224*, poligon, skor confidence, dan keputusan gate) di `st.session_state` agar langsung dapat dibedah di Tab 2 (*Audit Grad-CAM*).
- `src/benchmark_data.py`: Konstanta terverifikasi langsung dari output sel notebook (Sel 14, 52, 54, 64, 69, 73, 77, 83) dan generator grafik Matplotlib berlatar krem pisang.
- `requirements.txt` & `packages.txt`: Dependensi Python dan pustaka sistem Linux (`libgl1`, `libglib2.0-0`) untuk Streamlit Community Cloud.
- `tests/test_core_logic.py`: Pengujian unit terisolasi untuk fungsi geometri, filter COCO/ImageNet, preprocessing crop 224x224, resolver bobot, dan integritas data benchmark.

## 3. Penanganan State & Error
- **Empty State (Tanpa Bobot):** Menampilkan panel setup bobot dengan 3 pilihan konkret di Tab 1 & 2 tanpa menghentikan aplikasi; Tab 3 (*Ringkasan Benchmark UAS*) tetap berfungsi penuh.
- **Empty State (Belum Ada Foto):** Menampilkan panduan singkat pencahayaan dan sudut foto pisang sebelum pengguna memilih berkas atau membuka kamera.
- **Loading State:** `st.spinner` eksplisit menjelaskan tahapan yang sedang berlangsung (unduh bobot, muat model, inferensi dual-model, atau hitung `Grad-CAM`).
- **Error State:** Menangani file gambar rusak, bobot tidak valid, gagal unduh Google Drive, dan paket `torch`/`tensorflow` yang belum terpasang dengan pesan pemulihan yang jelas dalam bahasa Indonesia.
- **Hasil 0 Pisang (Open-Set / Hard-Negative):** Menampilkan jumlah kandidat mentah yang terdeteksi lalu ditolak oleh *COCO-80 Gate* atau *ImageNet-1K Gate*.

## 4. Kriteria Keberhasilan
1. Seluruh fitur 3 tab bekerja sesuai kontrak notebook tanpa klaim atau angka rekayasa.
2. Desain pisang *Botanical Tropis Cerah* memenuhi semua aturan `antislop` (kontras WCAG AA terverifikasi, tanpa emoji dekoratif, tanpa em dash, responsif lintas lebar layar, fokus keyboard terjaga).
3. Siap langsung didorong ke GitHub dan di-deploy di Streamlit Community Cloud maupun dijalankan lokal dengan `streamlit run app.py`.
