"""Data evaluasi terverifikasi dan grafik Matplotlib dari notebook IS794 Fengsui Shi."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Urutan kelas sesuai data.yaml pelatihan YOLO dan classifier 5-kelas EfficientNetB0.
CLASS_NAMES: list[str] = ["Barely Ripe", "Overripe", "Ripe", "Underripe"]
BIO_ORDER: list[str] = ["Underripe", "Barely Ripe", "Ripe", "Overripe"]
EFF_CLASSES: list[str] = CLASS_NAMES + ["Non-Banana"]

# Palet fase biologis pisang yang lolos kontras WCAG AA pada badge dan overlay.
PHASE_META: dict[str, dict[str, str]] = {
    "Underripe": {
        "label_id": "Mentah",
        "bg": "#15803D",
        "fg": "#FFFDF4",
        "overlay_hex": "#15803D",
        "summary": "Kulit dominan hijau; daging masih keras dan belum siap konsumsi langsung.",
    },
    "Barely Ripe": {
        "label_id": "Mengkal",
        "bg": "#B9E24A",
        "fg": "#1B3309",
        "overlay_hex": "#65A30D",
        "summary": "Transisi hijau ke kuning; cocok disimpan 1 sampai 2 hari atau diolah.",
    },
    "Ripe": {
        "label_id": "Matang Optimal",
        "bg": "#F2C12E",
        "fg": "#1F180A",
        "overlay_hex": "#CA8A04",
        "summary": "Kulit kuning merata; fase konsumsi segar dengan tekstur dan rasa optimal.",
    },
    "Overripe": {
        "label_id": "Terlalu Matang",
        "bg": "#78350F",
        "fg": "#FFFDF4",
        "overlay_hex": "#78350F",
        "summary": "Bercak cokelat meluas dan daging lunak; cocok untuk olahan kue atau smoothie.",
    },
    "Non-Banana": {
        "label_id": "Bukan Pisang",
        "bg": "#475569",
        "fg": "#FFFDF4",
        "overlay_hex": "#475569",
        "summary": "Objek latar atau buah pengecoh di luar 4 fase pisang.",
    },
}

TEAM_INFO: dict[str, object] = {
    "group_name": "Kelompok Fengsui Shi",
    "course": "LAB IS794 Deep Learning",
    "class_code": "IS794 - AL",
    "semester": "Odd Semester 2026/2027",
    "institution": "Universitas Multimedia Nusantara",
    "members": [
        {"Nama": "Kevin Sakia Putra", "NIM": "00000115491"},
        {"Nama": "Wibisana Theomen Kasriady", "NIM": "00000119106"},
        {"Nama": "Arya Pannadana", "NIM": "00000107859"},
        {"Nama": "Julio Michael Putra Kwary", "NIM": "00000115692"},
        {"Nama": "Stefanus Albertus", "NIM": "00000111434"},
    ],
}

DATASET_AUDIT: dict[str, object] = {
    "total_images": 382,
    "corrupt_images": 0,
    "sha256_duplicates": 0,
    "dhash_near_duplicates": 0,
    "cross_split_leakage": 0,
    "total_polygons": 4966,
    "hard_negative_images": 114,
    "hard_negative_pct": 29.8,
    "multi_ripeness_pct": 23.3,
    "imbalance_ratio": "6.55:1",
    "median_elongation": 2.69,
    "p10_elongation": 1.45,
    "total_effnet_crops": 6106,
}

CLASS_DISTRIBUTION_ROWS: list[dict[str, object]] = [
    {"Fase": "Underripe", "Poligon": 2345, "Proporsi (%)": 47.22},
    {"Fase": "Barely Ripe", "Poligon": 1008, "Proporsi (%)": 20.30},
    {"Fase": "Ripe", "Poligon": 1255, "Proporsi (%)": 25.27},
    {"Fase": "Overripe", "Poligon": 358, "Proporsi (%)": 7.21},
]

MODEL_BENCHMARK_ROWS: list[dict[str, object]] = [
    {
        "Model": "YOLO26s-seg (End-to-End)",
        "Tugas": "Detect + Seg (640px)",
        "Params (M)": 11.44,
        "Ukuran (MB)": 22.27,
        "Mask mAP@50-95": "0.4623",
        "Det Recall": "0.7820",
        "Cls Acc (4-Pisang)": "0.7090",
        "Macro F1 (4-Pisang)": "0.7291",
        "FP Negatif": "2 box (2/11 img)",
        "Latensi/Img (ms)": "23.73",
    },
    {
        "Model": "TF-EfficientNetB0 (5-Cls)",
        "Tugas": "Classify + Non-Banana (224px)",
        "Params (M)": 4.06,
        "Ukuran (MB)": 31.95,
        "Mask mAP@50-95": "N/A",
        "Det Recall": "N/A",
        "Cls Acc (4-Pisang)": "0.7151",
        "Macro F1 (4-Pisang)": "0.7211",
        "FP Negatif": "1/110 crop (Rej 99.1%)",
        "Latensi/Img (ms)": "259.69 (+Detektor)",
    },
]

PER_CLASS_F1: dict[str, dict[str, float]] = {
    "Underripe": {"YOLO26s-seg": 0.83, "TF-EfficientNetB0": 0.80},
    "Barely Ripe": {"YOLO26s-seg": 0.50, "TF-EfficientNetB0": 0.52},
    "Ripe": {"YOLO26s-seg": 0.69, "TF-EfficientNetB0": 0.75},
    "Overripe": {"YOLO26s-seg": 0.90, "TF-EfficientNetB0": 0.80},
}

ORDINAL_ERROR_ROWS: list[dict[str, object]] = [
    {
        "Model": "YOLO26s-seg",
        "Total GT": 409,
        "Salah": 119,
        "Error (%)": 29.10,
        "Adjacent (1 Fase)": 114,
        "Severe (>=2 Fase)": 5,
        "Porsi Adjacent (%)": 95.8,
    },
    {
        "Model": "TF-EfficientNetB0",
        "Total GT": 523,
        "Salah": 149,
        "Error (%)": 28.49,
        "Adjacent (1 Fase)": 133,
        "Severe (>=2 Fase)": 15,
        "Porsi Adjacent (%)": 89.3,
    },
]

ABLATION_ROWS: list[dict[str, object]] = [
    {
        "Konfigurasi": "YOLO26s-seg (Murni)",
        "Retensi / Recall Pisang (%)": 78.20,
        "Macro F1 4-Kelas (%)": 72.91,
        "Penolakan Citra Negatif (%)": 81.82,
        "False Positive Negatif": "2/11 img (2 box)",
    },
    {
        "Konfigurasi": "YOLO26s-seg + COCO-80 Gate",
        "Retensi / Recall Pisang (%)": 58.51,
        "Macro F1 4-Kelas (%)": 75.34,
        "Penolakan Citra Negatif (%)": 100.00,
        "False Positive Negatif": "0/11 img (0 box)",
    },
    {
        "Konfigurasi": "TF-EfficientNetB0 (Murni 5-Cls)",
        "Retensi / Recall Pisang (%)": 98.66,
        "Macro F1 4-Kelas (%)": 69.33,
        "Penolakan Citra Negatif (%)": 81.82,
        "False Positive Negatif": "2/11 img (2/55 region)",
    },
    {
        "Konfigurasi": "TF-EfficientNetB0 + ImageNet Gate",
        "Retensi / Recall Pisang (%)": 78.59,
        "Macro F1 4-Kelas (%)": 65.58,
        "Penolakan Citra Negatif (%)": 90.91,
        "False Positive Negatif": "1/11 img (1/55 region)",
    },
]

LIMITATIONS: list[dict[str, str]] = [
    {
        "title": "Bias Varietas Kulit Kuning (Stay-Green Cultivars)",
        "detail": (
            "Dataset latih didominasi pisang yang berubah warna hijau ke kuning lalu cokelat. "
            "Varietas yang tetap hijau saat matang penuh seperti pisang kepok hijau berisiko terbaca Underripe."
        ),
    },
    {
        "title": "Kualitas Kamera, Pencahayaan, dan Foto Ulang Layar",
        "detail": (
            "Cahaya redup, motion blur, atau memotret layar ponsel dari webcam mengaburkan tekstur kulit buah "
            "dan menurunkan stabilitas skor Frozen COCO-80 serta ImageNet-1K Gate."
        ),
    },
    {
        "title": "Ketergantungan Citra RGB Tunggal",
        "detail": (
            "Prediksi hanya membaca permukaan visual dari satu frame RGB tanpa sensor kekerasan daging, gas etilen, "
            "atau citra hyperspectral untuk perubahan fisiologis bagian dalam."
        ),
    },
]


def get_benchmark_dataframes() -> dict[str, pd.DataFrame]:
    return {
        "distribution": pd.DataFrame(CLASS_DISTRIBUTION_ROWS),
        "comparison": pd.DataFrame(MODEL_BENCHMARK_ROWS),
        "ordinal": pd.DataFrame(ORDINAL_ERROR_ROWS),
        "ablation": pd.DataFrame(ABLATION_ROWS),
        "members": pd.DataFrame(TEAM_INFO["members"]),
    }


def _apply_botanical_axes_style(fig: plt.Figure, ax: plt.Axes) -> None:
    fig.patch.set_facecolor("#FFFDF4")
    ax.set_facecolor("#FFFDF4")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8A6200")
    ax.spines["bottom"].set_color("#8A6200")
    ax.tick_params(colors="#1B4332", labelsize=9.5)
    ax.xaxis.label.set_color("#4A3219")
    ax.yaxis.label.set_color("#4A3219")
    ax.title.set_color("#1B4332")
    ax.grid(axis="y", linestyle="--", color="#D8CCA5", alpha=0.7)
    ax.set_axisbelow(True)


def build_f1_comparison_figure() -> plt.Figure:
    """Plot perbandingan F1-Score 4 fase biologis antara YOLO26s-seg dan TF-EfficientNetB0."""
    phases = BIO_ORDER
    yolo_vals = [PER_CLASS_F1[p]["YOLO26s-seg"] for p in phases]
    eff_vals = [PER_CLASS_F1[p]["TF-EfficientNetB0"] for p in phases]

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=130)
    _apply_botanical_axes_style(fig, ax)

    x = np.arange(len(phases))
    width = 0.35
    bars_y = ax.bar(
        x - width / 2,
        yolo_vals,
        width=width,
        label="YOLO26s-seg",
        color="#1B4332",
        edgecolor="#132F23",
        linewidth=0.9,
    )
    bars_e = ax.bar(
        x + width / 2,
        eff_vals,
        width=width,
        label="TF-EfficientNetB0",
        color="#E2B01E",
        edgecolor="#8A6200",
        linewidth=0.9,
    )

    for bar in list(bars_y) + list(bars_e):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.025,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1B4332",
        )

    ax.set_title("Fase Kematangan Mana yang Paling Kuat pada Tiap Model?", fontsize=11, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(phases)
    ax.set_ylabel("F1-Score (Test Set)")
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=True, facecolor="#F6EED5", edgecolor="#C7B685", labelcolor="#1B4332")
    fig.tight_layout()
    return fig


def build_ablation_figure() -> plt.Figure:
    """Plot dampak Frozen Open-Set Gate terhadap penolakan negatif dan retensi pisang."""
    labels = ["YOLO\nMurni", "YOLO +\nCOCO Gate", "EffNet\nMurni", "EffNet +\nImageNet Gate"]
    recall_vals = [row["Retensi / Recall Pisang (%)"] for row in ABLATION_ROWS]
    reject_vals = [row["Penolakan Citra Negatif (%)"] for row in ABLATION_ROWS]

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=130)
    _apply_botanical_axes_style(fig, ax)

    x = np.arange(len(labels))
    width = 0.35
    bars_r = ax.bar(
        x - width / 2,
        recall_vals,
        width=width,
        label="Retensi / Recall Pisang (%)",
        color="#4A3219",
        edgecolor="#332210",
        linewidth=0.9,
    )
    bars_n = ax.bar(
        x + width / 2,
        reject_vals,
        width=width,
        label="Penolakan Citra Negatif (%)",
        color="#15803D",
        edgecolor="#0E592A",
        linewidth=0.9,
    )

    for bar in list(bars_r) + list(bars_n):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 1.8,
            f"{height:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1B4332",
        )

    ax.set_title(
        "Bagaimana Dampak Open-Set Gate terhadap Penolakan Non-Pisang?",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Persentase (%)")
    ax.set_ylim(0, 114)
    ax.legend(frameon=True, facecolor="#F6EED5", edgecolor="#C7B685", labelcolor="#1B4332")
    fig.tight_layout()
    return fig


def build_class_distribution_figure() -> plt.Figure:
    """Plot sebaran 4.966 poligon pisang pada dataset audit."""
    phases = [row["Fase"] for row in CLASS_DISTRIBUTION_ROWS]
    counts = [int(row["Poligon"]) for row in CLASS_DISTRIBUTION_ROWS]
    pcts = [float(row["Proporsi (%)"]) for row in CLASS_DISTRIBUTION_ROWS]
    colors = [PHASE_META[p]["bg"] for p in phases]

    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=130)
    _apply_botanical_axes_style(fig, ax)

    bars = ax.bar(phases, counts, color=colors, edgecolor="#4A3219", linewidth=0.9, width=0.55)
    for bar, pct in zip(bars, pcts):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 55,
            f"{height:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1B4332",
        )

    ax.set_title("Distribusi 4.966 Poligon Anotasi pada Dataset Pisang", fontsize=11, fontweight="bold", pad=12)
    ax.set_ylabel("Jumlah Poligon")
    ax.set_ylim(0, 2850)
    fig.tight_layout()
    return fig


def build_probability_figure(probs: dict[str, float]) -> plt.Figure:
    """Plot grafik batang horizontal probabilitas 5 kelas TF-EfficientNetB0 untuk audit Grad-CAM."""
    ordered_classes = BIO_ORDER + ["Non-Banana"]
    values = [float(probs.get(c, 0.0)) * 100.0 for c in ordered_classes]
    colors = [PHASE_META[c]["bg"] for c in ordered_classes]

    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=130)
    _apply_botanical_axes_style(fig, ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", linestyle="--", color="#D8CCA5", alpha=0.7)

    y_pos = np.arange(len(ordered_classes))
    bars = ax.barh(y_pos, values, color=colors, edgecolor="#4A3219", linewidth=0.8, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ordered_classes)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Probabilitas (%)")
    ax.set_title("Distribusi Probabilitas 5 Kelas (TF-EfficientNetB0)", fontsize=10, fontweight="bold", pad=10)

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 2.0, 102.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#1B4332",
        )

    fig.tight_layout()
    return fig
