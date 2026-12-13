# Desain Fitur Kamera Real-Time (Live WebRTC)

**Tanggal:** 2026-12-13  
**Pendekatan Disetujui:** Opsi 1 (Pilihan ke-3 "Kamera Real-Time (Live)" di radio Sumber Citra pada Tab 1).

## Arsitektur
- **Dependensi Cloud:** `streamlit-webrtc>=0.47.0` dan `av>=11.0.0` di `requirements.txt`, serta pustaka multimedia `ffmpeg`, `pkg-config`, `libavcodec-dev`, `libavformat-dev`, `libavutil-dev`, `libswscale-dev`, `libavdevice-dev` di `packages.txt`.
- **Modul Baru (`src/live_camera.py`):**
  - `build_rtc_configuration(secrets)`: Menyusun `iceServers` public STUN Google (`stun.l.google.com:19302`, `stun1`, `stun2`) ditambah dukungan opsional TURN server dari `st.secrets` (`WEBRTC_TURN_URL`, `WEBRTC_TURN_USERNAME`, `WEBRTC_TURN_CREDENTIAL`).
  - `build_media_constraints(camera_facing)`: Mengatur resolusi ideal `640x480` tanpa audio dengan pilihan `environment` (kamera belakang HP) atau `user` (kamera depan laptop).
  - `LiveBananaProcessor`: Objek *thread-safe* (`threading.Lock`) yang memegang referensi model ter-cache dari main thread, menerima `av.VideoFrame` lewat `process_frame(frame)`, menurunkan skala frame > 640px agar latensi CPU cloud tetap ringan, menjalankan `run_inference_pipeline(...)`, menggambar hasil anotasi langsung ke frame video, dan menyimpan `latest_report` agar dapat disimpan ke Tab 1 & Tab 2 (*Audit Grad-CAM*) kapan saja.
- **Integrasi Tab 1 (`app.py`):**
  - Pilihan sumber citra: `Unggah Foto`, `Ambil 1 Foto Kamera`, `Kamera Real-Time (Live)`.
  - Kontrol khusus mode live: pilihan kamera (`Belakang / Lingkungan` vs `Depan / Webcam`) dan mode live (`YOLO26s-seg Live Cepat` vs `Dual-Model Live Berdampingan`).
  - Tombol `Simpan Frame Terakhir ke Hasil & Audit Grad-CAM` untuk membekukan satu frame terbaik dari live stream menjadi laporan lengkap + crop Grad-CAM.
  - Empty/error state jelas bila bobot belum siap, pustaka WebRTC belum terpasang, atau jaringan memblokir WebRTC UDP (mengarahkan ke cadangan `Ambil 1 Foto Kamera`).
