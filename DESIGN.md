# DESIGN.md: Banana Ripeness Streamlit (Botanical Tropis Cerah)

> Direction file for the Streamlit deployment of IS794 Deep Learning Final Project (Kelompok Fengsui Shi, Universitas Multimedia Nusantara).

## Design Read
Reading this as: aplikasi web interaktif deteksi tingkat kematangan pisang (Streamlit) untuk mahasiswa, dosen penguji UAS, dan pengguna umum, dengan gaya Botanical Tropis Cerah, dial `ENERGY 2 / RHYTHM 2 / MOTION 1`.

## Dials
- `Dial: ENERGY 2 / RHYTHM 2 / MOTION 1`
- **ENERGY 2 (Balanced):** Hangat dan jelas bernuansa buah pisang tropis melalui latar krem daging buah, aksen kuning matang terukur, serta ilustrasi vektor pisang custom, sambil menjaga keterbacaan tabel dan citra medis/agronomi untuk presentasi akademik.
- **RHYTHM 2 (Consistent with intentional breaks):** Header botani penuh membuka halaman dengan pita spektrum 4 fase pisang, diikuti alur kerja 3 tab yang berbeda komposisinya (Tab 1 kontrol input + dua kanvas citra berdampingan, Tab 2 audit 3-panel Grad-CAM, Tab 3 ringkasan metrik dan grafik evaluasi UAS).
- **MOTION 1 (Hover and focus states only):** Transisi warna/border halus 150ms pada tombol, tab, dan kartu kontrol; nol animasi melayang atau berdenyut; seluruh transisi berhenti di bawah `@media (prefers-reduced-motion: reduce)`.

## Palette (WCAG 2.1 AA Verified)
Core palette (3 core colors + 1 deliberate accent + neutral surfaces):
- **Canvas background:** `#FFFDF4` (krem daging pisang bagian dalam)
- **Secondary surface (sidebar, panel):** `#F6EED5` (gading kulit dalam pisang)
- **Core dark ink & headings:** `#1B4332` (hijau daun pisang tua; `10.87:1` di `#FFFDF4`, `9.55:1` di `#F6EED5`)
- **Core secondary ink & labels:** `#4A3219` (cokelat batang pisang; `11.70:1` di `#FFFDF4`, `10.28:1` di `#F6EED5`)
- **Deliberate accent:** `#F2C12E` (kuning pisang matang; teks `#1F180A` di atasnya `10.43:1`, tepi `#8A6200` `5.38:1` di `#FFFDF4`, hover `#E2B01E` `8.77:1`)
- **Focus & UI border ink:** `#8A6200` di `#FFFDF4` (`5.38:1`) dan `#785200` di `#F6EED5` (`6.03:1`)

Semantic banana ripeness scale (reserved strictly for biological ripeness labels, bounding masks, legends, and evaluation charts):
- `Underripe`: `#15803D` dengan teks `#FFFDF4` (`4.92:1`)
- `Barely Ripe`: `#B9E24A` dengan teks `#1B3309` (`9.21:1`)
- `Ripe`: `#F2C12E` dengan teks `#1F180A` (`10.43:1`)
- `Overripe`: `#78350F` dengan teks `#FFFDF4` (`8.90:1`)
- `Non-Banana`: `#475569` dengan teks `#FFFDF4` (`7.44:1`)

System feedback states:
- Error surface `#FEF2F2` dengan teks `#991B1B` (`7.60:1`)
- Warning surface `#FEF3C7` dengan teks `#7C2D12` (`8.42:1`)

## Typography
- **Display & Headings:** `Fraunces` (serif organik dengan lengkung lembut yang selaras dengan bentuk alami buah pisang dan katalog botani, menghindari tampilan default generik).
- **Body, Controls & Metrics:** `Plus Jakarta Sans` (keterbacaan tinggi untuk bahasa Indonesia, angka proporsional dan tabular jelas saat dibaca di proyektor kelas maupun layar ponsel).
- **Technical Identifiers (file path, class code):** `JetBrains Mono` pada ukuran kecil (`0.85rem`), tidak dipakai untuk heading.
- **Fluid Scale:** Menggunakan `clamp()` agar judul dan padding menyusut proporsional pada layar sempit tanpa overflow.

## Identity Motif & Visual Decisions (R-31 One-Line Reasons)
- **Why banana cream + leaf green + banana yellow:** Merepresentasikan anatomi visual buah pisang secara langsung sambil menjaga kontras teks > 9.5:1 di seluruh permukaan.
- **Why custom SVG banana emblem in header:** Memberi tanda visual spesifik untuk proyek klasifikasi pisang tanpa memakai ikon AI generik atau emoji dekoratif.
- **Why 4-stage ripeness spectrum strip:** Mengubah skala biologis notebook (`Underripe` -> `Barely Ripe` -> `Ripe` -> `Overripe`) menjadi legenda fungsional sekaligus motif identitas lintas tab.
- **Why structured radius hierarchy (10px buttons, 12px metric cards, 16px image frames):** Membedakan aksi, metrik, dan kanvas foto tanpa membuat semua komponen berbentuk kapsul seragam.
- **Why thin borders instead of floating shadows:** Menjaga tampilan tajam dan datar pada antarmuka analisis citra agar perhatian tetap tertuju pada foto dan masker segmentasi.
- **Why light-only botanical theme (no broken dark toggle):** Warna kulit pisang (hijau, kuning, cokelat) dan citra kamera paling jujur dinilai di atas latar krem terang yang netral hangat.
- **Why 3 tabs + control sidebar:** Memisahkan tiga tugas nyata pengguna (uji foto/kamera, bedah Grad-CAM per buah, dan tinjauan metrik UAS) tanpa menumpuk konten panjang di satu layar.
