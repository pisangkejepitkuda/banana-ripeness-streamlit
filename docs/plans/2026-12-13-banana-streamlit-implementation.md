# Banana Ripeness Streamlit Implementation Plan

> **For Antigravity:** REQUIRED WORKFLOW: Execute this plan task-by-task in single-flow mode, updating `docs/plans/task.md` before and after each task.

**Goal:** Membangun aplikasi Streamlit bertema pisang (*Botanical Tropis Cerah*) untuk men-deploy model `YOLO26s-seg` + `TF-EfficientNetB0` (*Symmetric Open-Set Gate* & `Grad-CAM`) dari notebook IS794 Kelompok Fengsui Shi agar siap di Streamlit Community Cloud dan lokal.

**Architecture:** Aplikasi modular dengan pemisahan ketat antara lapisan tema/UI (`src/theme.py`, `app.py`), manajemen bobot multi-sumber (`src/weights.py`), logika inferensi + Grad-CAM ter-cache secara lazy (`src/inference.py`), dan data evaluasi riil notebook (`src/benchmark_data.py`). File konfigurasi deployment (`.streamlit/config.toml`, `requirements.txt`, `packages.txt`, `README.md`, `weights/README.md`) disiapkan langsung di root proyek.

**Tech Stack:** Python 3.10+, Streamlit, Ultralytics (`YOLO26s-seg`), TensorFlow/Keras (`EfficientNetB0` + `Grad-CAM`), OpenCV (`opencv-python-headless`), Pillow, NumPy, Pandas, Matplotlib, `gdown`.

---

### Task 1: Inisialisasi Proyek & Konfigurasi Deployment Streamlit

**Files:**
- Create: `.gitignore`
- Create: `.streamlit/config.toml`
- Create: `requirements.txt`
- Create: `packages.txt`
- Create: `weights/README.md`
- Create: `src/__init__.py`

**Steps:**
1. Buat `.gitignore` agar bobot besar lokal, cache unduhan `.cache_weights/`, `__pycache__/`, dan `.streamlit/secrets.toml` tidak ikut ter-commit secara tidak sengaja.
2. Buat `.streamlit/config.toml` dengan palet *Botanical Tropis Cerah* (`#FFFDF4`, `#F6EED5`, `#1B4332`) dan `maxUploadSize = 200`.
3. Buat `requirements.txt` (`streamlit`, `ultralytics`, `tensorflow`, `opencv-python-headless`, `pillow`, `numpy`, `pandas`, `matplotlib`, `gdown`, `pyyaml`) dan `packages.txt` (`libgl1`, `libglib2.0-0`).
4. Buat `weights/README.md` menjelaskan lokasi `best.pt` dan `tf_efficientnetb0_5cls_v3_best.keras`.
5. Commit batch konfigurasi awal.

---

### Task 2: Modul Data Benchmark Riil Notebook (`src/benchmark_data.py`)

**Files:**
- Create: `src/benchmark_data.py`
- Create: `tests/test_core_logic.py` (test integritas metrik benchmark)

**Steps:**
1. Definisikan konstanta kelas (`CLASS_NAMES`, `BIO_ORDER`, `EFF_CLASSES`, `PHASE_META`), identitas Kelompok Fengsui Shi (`IS794 - AL`), statistik dataset audit (382 citra, 4.966 poligon, 114 hard-negative), tabel perbandingan utama (Sel 69), F1 per fase (Sel 54 & 64), studi ablasi *Symmetric Open-Set Gate* (Sel 77), error ordinal *Adjacent* vs *Severe* (Sel 73), serta keterbatasan riset (Sel 83).
2. Buat fungsi pembuat grafik Matplotlib bergaya *Botanical Tropis Cerah*:
   - `build_f1_comparison_figure()` (pertanyaan: "Fase kematangan mana yang paling kuat pada tiap model?")
   - `build_ablation_figure()` (pertanyaan: "Bagaimana dampak Frozen Open-Set Gate terhadap penolakan non-pisang dan recall?")
   - `build_class_distribution_figure()` (pertanyaan: "Bagaimana sebaran 4.966 poligon pisang pada dataset uji dan latih?")
3. Tambahkan unit test di `tests/test_core_logic.py` untuk memverifikasi keutuhan angka dan struktur dataframe benchmark.

---

### Task 3: Modul Resolver Bobot Multi-Sumber (`src/weights.py`)

**Files:**
- Create: `src/weights.py`
- Modify: `tests/test_core_logic.py`

**Steps:**
1. Implementasikan `resolve_local_weights(project_root)` untuk mencari `best.pt` dan `tf_efficientnetb0_5cls_v3_best.keras` di `weights/`, `YOLO26_Kematangan_Outputs/`, dan environment variable (`BANANA_YOLO_WEIGHTS`, `BANANA_EFFNET_WEIGHTS`).
2. Implementasikan `extract_gdrive_id(raw_value)` dan `download_weight_from_source(source, dest_path)` yang mendukung Google Drive file ID, URL share Google Drive (`gdown`), dan URL HTTP/HTTPS langsung dengan validasi ukuran file minimal dan penanganan error yang ramah.
3. Implementasikan `save_uploaded_weight(uploaded_file, target_name, cache_dir)` untuk unggahan manual dari sidebar.
4. Tambahkan unit test untuk `extract_gdrive_id` dan `resolve_local_weights`.

---

### Task 4: Modul Inferensi Dual-Model & Grad-CAM (`src/inference.py`)

**Files:**
- Create: `src/inference.py`
- Modify: `tests/test_core_logic.py`

**Steps:**
1. Porting bersih fungsi murni tanpa ketergantungan bobot dari Sel 8.4a:
   - `box_metrics(b1, b2)`
   - `coco_ban_match(...)`
   - `imgnet_gate_ok(...)`
   - `prep_crop_shape(rgb, xyxy, poly)`
   - `prep_ctx_pair(rgb, xyxy)`
   - `draw_predictions(rgb, detections, banner)`
   - `letterbox_square(rgb, size=224)` (untuk unggah crop mandiri di Tab 2 Grad-CAM)
2. Porting loader model terpisah (`load_yolo_model`, `load_coco_gate_model`, `load_effnet_model`, `load_imagenet_gate_model`) + helper `run_inference_pipeline(...)` dengan dukungan 3 mode eksekusi:
   - `full` (`YOLO26s-seg + COCO-80 Gate` & `TF-EfficientNetB0 + ImageNet-1K Gate`)
   - `dual_no_gate` (`YOLO26s-seg` & `TF-EfficientNetB0` tanpa *Frozen Gate*)
   - `yolo_only` (`YOLO26s-seg` saja untuk hemat RAM)
3. Porting `compute_gradcam(eff_model, rgb_crop, cls_idx)` dari Sel 7.4 dan `render_gradcam_overlay(rgb_crop, cam)`.
4. Tambahkan unit test di `tests/test_core_logic.py` untuk menguji `box_metrics`, `coco_ban_match`, `imgnet_gate_ok`, dan `prep_crop_shape` dengan kasus normal, *Overripe* gelap, dan objek kompetitor non-pisang.

---

### Task 5: Modul Tema Visual Pisang & Komponen UI (`src/theme.py`)

**Files:**
- Create: `src/theme.py`

**Steps:**
1. Tulis fungsi `inject_banana_theme()` yang memuat Google Fonts (`Fraunces`, `Plus Jakarta Sans`, `JetBrains Mono`) dan CSS kustom berbasis `DESIGN.md`:
   - Palet krem `#FFFDF4`, gading `#F6EED5`, daun pisang tua `#1B4332`, batang cokelat `#4A3219`, aksen kuning pisang matang `#F2C12E` dengan border kontras `#8A6200`.
   - Indikator `:focus-visible` 3px kontras tinggi (`#1B4332` / `#8A6200`), `cursor: pointer` pada semua kontrol aktif, `cursor: not-allowed` pada tombol nonaktif, minimum tap target `44px`.
   - Aturan responsif tiga rentang lebar (ponsel `< 640px`, tablet `640px-1024px`, desktop `> 1024px`) tanpa horizontal overflow.
   - Dukungan `@media (prefers-reduced-motion: reduce)`.
2. Buat SVG vektor pisang botani custom (`BANANA_EMBLEM_SVG`) dengan `aria-hidden="true"` untuk header utama.
3. Buat komponen HTML bersih (`render_hero_header()`, `render_ripeness_legend()`, `render_weight_status_row()`, `render_callout()`, `render_metric_cards()`, `render_phase_counts_strip()`) bebas em dash (U+2014) dan bebas emoji dekoratif.

---

### Task 6: Aplikasi Utama Streamlit (`app.py`) & Dokumentasi (`README.md`)

**Files:**
- Create: `app.py`
- Create: `README.md`

**Steps:**
1. Rangkai `app.py`:
   - `st.set_page_config(...)` dengan title unik dan `layout="wide"`.
   - Panggil `inject_banana_theme()` dan `render_hero_header()`.
   - Sidebar terstruktur dengan grup jelas: (a) Status & Pemuat Bobot (Lokal / Google Drive / Upload), (b) Mode Eksekusi & Parameter Deteksi (`Confidence`, `IoU`, toggle *Symmetric Open-Set Gate*), (c) Catatan singkat keterbatasan *Stay-Green*.
   - Tab 1 (`Deteksi Foto & Kamera`): radio sumber (*Unggah Foto* / *Kamera Langsung*), tombol aksi `Analisis Kematangan Pisang`, *empty/loading/error state* yang jelas, visualisasi hasil berdampingan, ringkasan jumlah per fase, tabel rincian objek (dengan kolom informatif: ID, Fase YOLO, Skor YOLO, Status COCO Gate, Fase EffNet, Skor EffNet, Status ImageNet Gate), dan tombol unduh gambar hasil (`.png`).
   - Tab 2 (`Audit Grad-CAM`): pilih objek pisang dari hasil deteksi Tab 1 atau unggah gambar potongan mandiri, tampilkan 3 panel (*Masked-Polygon Crop 224x224*, *Peta Aktivasi Grad-CAM*, *Grafik Probabilitas 5 Kelas*).
   - Tab 3 (`Ringkasan Benchmark UAS`): kartu metrik kunci asli notebook, tabel perbandingan dua model, grafik F1 per fase & ablasi Open-Set Gate, tabel error ordinal, catatan keterbatasan & rekomendasi, dan kartu identitas Kelompok Fengsui Shi.
2. Tulis `README.md` berisi panduan instalasi lokal, tata cara menaruh bobot atau mengisi `st.secrets` Google Drive, serta langkah deploy ke Streamlit Community Cloud.

---

### Task 7: Verifikasi, Audit Kode & Antislop Delivery Gate

**Files:**
- Verify: seluruh file di `banana-ripeness-streamlit/`
- Update: `docs/plans/task.md`

**Steps:**
1. Jalankan pemeriksaan statis & pengujian: cek syntax/linting, jalankan `pytest`/`unittest` (atau verifikasi yang tersedia di environment), cek tidak ada em dash (U+2014), tidak ada emoji dekoratif, tidak ada buzzword AI, tidak ada komentar AI-slop, dan seluruh pairing warna memenuhi WCAG AA.
2. Periksa jika Python + Streamlit tersedia untuk menjalankan `streamlit run app.py` dan verifikasi klik elemen di browser. Jika Python belum terpasang di mesin ini, laporkan secara jujur dan sertakan verifikasi berbasis inspeksi kode dan pemeriksaan statis yang telah dijalankan (R-35 & `verification-before-completion`).
3. Commit final dan tampilkan laporan *Antislop Delivery Gate* lengkap (4 blok).
