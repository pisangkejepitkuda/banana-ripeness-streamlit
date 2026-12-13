# Deteksi Tingkat Kematangan Pisang (Streamlit Deployment)

Aplikasi web Streamlit bertema **Botanical Tropis Cerah** untuk men-deploy hasil eksperimen notebook `IS794_AL_FENGSHUI4_Final_Complete_(4).ipynb` dari Kelompok Fengsui Shi (`IS794 - AL`, Universitas Multimedia Nusantara).

## Fitur Utama
1. **Deteksi Foto & Kamera:** Perbandingan langsung `YOLO26s-seg + Frozen COCO-80 Gate` dan `TF-EfficientNetB0 + Frozen ImageNet-1K Gate` dari unggahan foto maupun kamera browser (`st.camera_input`), lengkap dengan ringkasan fase, tabel rincian objek, dan unduh hasil anotasi PNG.
2. **Audit Grad-CAM Interaktif:** Membedah fokus aktivasi layer `top_conv` TF-EfficientNetB0 pada buah pisang hasil deteksi maupun potongan foto mandiri, lengkap dengan grafik probabilitas 5 kelas.
3. **Ringkasan Benchmark UAS:** Menyajikan metrik evaluasi asli dari notebook (tabel perbandingan, F1 per fase biologis, studi ablasi Open-Set Gate, error ordinal Adjacent vs Severe, keterbatasan varietas *Stay-Green*, dan identitas tim).

## Menjalankan Secara Lokal

1. Pastikan Python 3.11 atau 3.12 sudah terpasang.
2. Buat virtual environment dan pasang dependensi:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

3. Letakkan kedua file bobot hasil pelatihan Google Drive ke folder `weights/`:
   - `weights/best.pt`
   - `weights/tf_efficientnetb0_5cls_v3_best.keras`
   *(Opsional: Anda juga dapat memuat bobot langsung lewat sidebar Google Drive / unggah manual saat aplikasi sudah berjalan).*

4. Jalankan Streamlit:

```bash
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Push isi folder proyek ini ke repository GitHub (jangan commit file bobot besar tanpa Git LFS; `.gitignore` sudah menanganinya).
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repository Anda, set **Main file path** ke `app.py`, dan pilih **Python 3.11** pada menu *Advanced settings*.
3. File `requirements.txt` dan `packages.txt` akan otomatis dipasang oleh Streamlit Cloud.
4. Untuk memuat bobot otomatis dari Google Drive tanpa menyimpannya di GitHub, ubah izin berbagi file `best.pt` dan `tf_efficientnetb0_5cls_v3_best.keras` menjadi **Anyone with the link**, lalu tambahkan ke menu **App Settings -> Secrets**:

```toml
YOLO_GDRIVE_ID = "MASUKKAN_FILE_ID_BEST_PT"
EFFNET_GDRIVE_ID = "MASUKKAN_FILE_ID_EFFNET_KERAS"
```

> **Tip RAM Streamlit Cloud (~1 GB):** Jika kapasitas memori server penuh saat menjalankan 4 model sekaligus (YOLO + COCO-80 + EffNet-5 + ImageNet-1K), pilih mode **Dual-Model Tanpa Frozen Gate** atau **YOLO26s-seg Saja (Hemat RAM)** di sidebar.

## Menjalankan Unit Test

```bash
python -m unittest discover -s tests -v
```
