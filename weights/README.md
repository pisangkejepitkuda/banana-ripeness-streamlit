# Lokasi File Bobot Model Terlatih

Letakkan kedua file bobot dari Google Drive (`YOLO26_Kematangan_Outputs/`) ke folder ini saat menjalankan aplikasi secara lokal atau saat menggunakan Git LFS:

1. `best.pt`
   Sumber notebook: `YOLO26_Kematangan_Outputs/runs_yolo26s_seg/banana_ripeness_v3_clean/weights/best.pt`
2. `tf_efficientnetb0_5cls_v3_best.keras`
   Sumber notebook: `YOLO26_Kematangan_Outputs/tf_efficientnetb0_5cls_v3_best.keras`

## Alternatif Tanpa Commit File Besar ke Git

Untuk deployment di **Streamlit Community Cloud**, Anda dapat menyimpan file bobot di Google Drive (set akses *Anyone with the link*), lalu tambahkan ke menu **App Settings -> Secrets**:

```toml
YOLO_GDRIVE_ID = "MASUKKAN_FILE_ID_BEST_PT"
EFFNET_GDRIVE_ID = "MASUKKAN_FILE_ID_EFFNET_KERAS"
```

Atau gunakan tautan langsung:

```toml
YOLO_WEIGHTS_URL = "https://..."
EFFNET_WEIGHTS_URL = "https://..."
```

Bobot `yolo26s-seg.pt` (Frozen COCO-80 Gate) dan `EfficientNetB0` ImageNet-1K akan diunduh otomatis oleh `ultralytics` dan `tensorflow.keras` saat mode Open-Set Gate diaktifkan.
