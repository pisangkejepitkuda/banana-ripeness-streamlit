"""Aplikasi Streamlit Deteksi Tingkat Kematangan Pisang (LAB IS794 Kelompok Fengsui Shi)."""

from __future__ import annotations

import hashlib
import html
import io
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.benchmark_data import (
    BIO_ORDER,
    DATASET_AUDIT,
    EFF_CLASSES,
    LIMITATIONS,
    PHASE_META,
    TEAM_INFO,
    build_ablation_figure,
    build_class_distribution_figure,
    build_f1_comparison_figure,
    build_probability_figure,
    get_benchmark_dataframes,
)
from src.inference import (
    YOLO_CONF_THRES,
    YOLO_IOU_THRES,
    InferenceReport,
    compute_gradcam,
    letterbox_square,
    load_coco_gate_model,
    load_effnet_model,
    load_imagenet_gate_model,
    load_yolo_model,
    predict_single_crop,
    render_gradcam_overlay,
    run_inference_pipeline,
)
from src.live_camera import (
    LiveBananaProcessor,
    build_media_constraints,
    build_rtc_configuration,
    check_webrtc_available,
)
from src.theme import (
    inject_banana_theme,
    render_callout,
    render_hero_header,
    render_limitations_cards,
    render_metric_cards,
    render_phase_counts_strip,
    render_ripeness_legend,
    render_weight_status_row,
)
from src.weights import (
    WeightResolution,
    download_weight_from_source,
    get_cache_dir,
    read_secret_or_env,
    resolve_local_weights,
    save_uploaded_weight,
)

PROJECT_ROOT = Path(__file__).resolve().parent
FAVICON_PATH = PROJECT_ROOT / "assets" / "banana_favicon.svg"

MODE_OPTIONS: dict[str, str] = {
    "Dual-Model + Open-Set Gate Lengkap": "full",
    "Dual-Model Tanpa Frozen Gate": "dual_no_gate",
    "YOLO26s-seg Saja (Hemat RAM)": "yolo_only",
}

LIVE_MODE_OPTIONS: dict[str, str] = {
    "YOLO26s-seg Live (Cepat di CPU Cloud)": "yolo_only",
    "Dual-Model Tanpa Frozen Gate": "dual_no_gate",
    "Dual-Model + Open-Set Gate Lengkap": "full",
}

CAMERA_FACING_OPTIONS: dict[str, str] = {
    "Kamera Belakang (HP / Lingkungan)": "environment",
    "Kamera Depan (Laptop / Webcam)": "user",
}

st.set_page_config(
    page_title="Deteksi Kematangan Pisang | IS794 Fengsui Shi",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.is_file() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def _cached_yolo(weights_path: str) -> Any:
    return load_yolo_model(weights_path)


@st.cache_resource(show_spinner=False)
def _cached_coco_gate() -> tuple[Any, int]:
    return load_coco_gate_model()


@st.cache_resource(show_spinner=False)
def _cached_effnet(weights_path: str) -> tuple[Any, Any]:
    return load_effnet_model(weights_path)


@st.cache_resource(show_spinner=False)
def _cached_imagenet_gate() -> Any:
    return load_imagenet_gate_model()


def _bootstrap_secret_weights(cache_dir: Path) -> str | None:
    """Unduh bobot sekali bila st.secrets atau env menyediakan tautan Google Drive / URL."""
    if st.session_state.get("secrets_bootstrap_done"):
        return st.session_state.get("secrets_bootstrap_error")

    st.session_state["secrets_bootstrap_done"] = True
    resolution = resolve_local_weights(PROJECT_ROOT)
    secrets_obj = getattr(st, "secrets", None)
    errors: list[str] = []

    if resolution.yolo_path is None:
        yolo_src = read_secret_or_env(secrets_obj, "YOLO_GDRIVE_ID") or read_secret_or_env(
            secrets_obj, "YOLO_WEIGHTS_URL"
        )
        if yolo_src:
            try:
                with st.spinner("Mengunduh bobot YOLO26s-seg dari konfigurasi secrets..."):
                    saved = download_weight_from_source(yolo_src, cache_dir / "best.pt")
                    st.session_state["custom_yolo_path"] = str(saved)
            except Exception as exc:
                errors.append(f"Gagal mengunduh bobot YOLO26s-seg dari secrets: {exc}")

    if resolution.effnet_path is None:
        eff_src = read_secret_or_env(secrets_obj, "EFFNET_GDRIVE_ID") or read_secret_or_env(
            secrets_obj, "EFFNET_WEIGHTS_URL"
        )
        if eff_src:
            try:
                with st.spinner("Mengunduh bobot TF-EfficientNetB0 dari konfigurasi secrets..."):
                    saved = download_weight_from_source(
                        eff_src, cache_dir / "tf_efficientnetb0_5cls_v3_best.keras"
                    )
                    st.session_state["custom_effnet_path"] = str(saved)
            except Exception as exc:
                errors.append(f"Gagal mengunduh bobot TF-EfficientNetB0 dari secrets: {exc}")

    err_msg = " | ".join(errors) if errors else None
    st.session_state["secrets_bootstrap_error"] = err_msg
    return err_msg


def _get_active_weights() -> WeightResolution:
    extra_yolo = Path(st.session_state["custom_yolo_path"]) if st.session_state.get("custom_yolo_path") else None
    extra_eff = Path(st.session_state["custom_effnet_path"]) if st.session_state.get("custom_effnet_path") else None
    return resolve_local_weights(PROJECT_ROOT, extra_yolo=extra_yolo, extra_effnet=extra_eff)


def _decode_image_rgb(raw_bytes: bytes) -> np.ndarray:
    """Dekode berkas foto dengan koreksi orientasi EXIF smartphone menjadi array RGB uint8."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fixed = ImageOps.exif_transpose(img).convert("RGB")
            return np.asarray(fixed, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Berkas gambar tidak dapat dibaca. Gunakan foto berformat JPG, PNG, atau WEBP yang tidak rusak."
        ) from exc


def _encode_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _compose_side_by_side(vis_yolo: np.ndarray, vis_eff: np.ndarray | None) -> np.ndarray:
    if vis_eff is None:
        return vis_yolo
    h = vis_yolo.shape[0]
    w2 = int(round(vis_eff.shape[1] * (h / max(1, vis_eff.shape[0]))))
    right = cv2.resize(vis_eff, (max(1, w2), h))
    divider = np.full((h, 6, 3), (246, 238, 213), dtype=np.uint8)
    return np.hstack([vis_yolo, divider, right])


def _render_sidebar(cache_dir: Path, bootstrap_error: str | None) -> tuple[WeightResolution, str, float, float]:
    with st.sidebar:
        st.markdown("### Kontrol Model & Bobot")
        resolution = _get_active_weights()

        render_weight_status_row("YOLO26s-seg (best.pt)", resolution.yolo_path is not None, resolution.yolo_source)
        render_weight_status_row(
            "TF-EfficientNetB0 (.keras)",
            resolution.effnet_path is not None,
            resolution.effnet_source,
        )

        if bootstrap_error:
            render_callout("Kendala Unduhan Secrets", f"<p>{html.escape(bootstrap_error)}</p>", variant="error")

        sidebar_notice = st.session_state.pop("sidebar_notice", None)
        if sidebar_notice:
            st.success(sidebar_notice)

        with st.expander("Muat Bobot dari Google Drive / URL", expanded=False):
            yolo_src_in = st.text_input(
                "ID Google Drive atau URL best.pt",
                key="sidebar_yolo_url",
                placeholder="Tempel File ID atau tautan berbagi Google Drive",
            )
            eff_src_in = st.text_input(
                "ID Google Drive atau URL .keras",
                key="sidebar_eff_url",
                placeholder="Tempel File ID atau tautan berbagi Google Drive",
            )
            if st.button("Unduh Bobot ke Cache", use_container_width=True):
                if not yolo_src_in.strip() and not eff_src_in.strip():
                    st.warning("Isi minimal satu tautan atau ID Google Drive terlebih dahulu.")
                else:
                    loaded_labels: list[str] = []
                    if yolo_src_in.strip():
                        try:
                            with st.spinner("Mengunduh best.pt ke cache lokal..."):
                                saved_y = download_weight_from_source(yolo_src_in, cache_dir / "best.pt")
                                st.session_state["custom_yolo_path"] = str(saved_y)
                            loaded_labels.append("YOLO26s-seg")
                        except Exception as exc:
                            st.error(f"Unduhan YOLO26s-seg gagal: {exc}")
                    if eff_src_in.strip():
                        try:
                            with st.spinner("Mengunduh tf_efficientnetb0_5cls_v3_best.keras..."):
                                saved_e = download_weight_from_source(
                                    eff_src_in, cache_dir / "tf_efficientnetb0_5cls_v3_best.keras"
                                )
                                st.session_state["custom_effnet_path"] = str(saved_e)
                            loaded_labels.append("TF-EfficientNetB0")
                        except Exception as exc:
                            st.error(f"Unduhan TF-EfficientNetB0 gagal: {exc}")
                    if loaded_labels:
                        st.session_state["sidebar_notice"] = f"Bobot siap digunakan: {', '.join(loaded_labels)}."
                        st.rerun()

        with st.expander("Unggah Bobot Manual (.pt / .keras)", expanded=False):
            up_yolo = st.file_uploader("File bobot YOLO26s-seg (.pt)", type=["pt"], key="up_yolo_file")
            if up_yolo is not None:
                sig = f"{up_yolo.name}:{up_yolo.size}"
                if st.session_state.get("uploaded_yolo_sig") != sig:
                    try:
                        with st.spinner("Menyimpan bobot YOLO26s-seg..."):
                            saved = save_uploaded_weight(up_yolo, "best.pt", cache_dir)
                            st.session_state["custom_yolo_path"] = str(saved)
                            st.session_state["uploaded_yolo_sig"] = sig
                            st.session_state["sidebar_notice"] = "Bobot best.pt tersimpan dan siap digunakan."
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal menyimpan best.pt: {exc}")

            up_eff = st.file_uploader(
                "File bobot TF-EfficientNetB0 (.keras)", type=["keras", "h5"], key="up_eff_file"
            )
            if up_eff is not None:
                sig = f"{up_eff.name}:{up_eff.size}"
                if st.session_state.get("uploaded_eff_sig") != sig:
                    try:
                        with st.spinner("Menyimpan bobot TF-EfficientNetB0..."):
                            saved = save_uploaded_weight(
                                up_eff, "tf_efficientnetb0_5cls_v3_best.keras", cache_dir
                            )
                            st.session_state["custom_effnet_path"] = str(saved)
                            st.session_state["uploaded_eff_sig"] = sig
                            st.session_state["sidebar_notice"] = (
                                "Bobot TF-EfficientNetB0 tersimpan dan siap digunakan."
                            )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal menyimpan bobot EfficientNetB0: {exc}")

        st.divider()
        st.markdown("### Mode & Parameter Deteksi")
        selected_label = st.radio(
            "Mode Inferensi",
            options=list(MODE_OPTIONS.keys()),
            index=0,
            help=(
                "Pilih mode lengkap untuk Symmetric Open-Set Gate sesuai notebook, atau pilih YOLO26s-seg Saja "
                "bila RAM server Streamlit Community Cloud terbatas."
            ),
        )
        mode_key = MODE_OPTIONS[selected_label]

        conf_thres = st.slider(
            "Ambang Confidence YOLO",
            min_value=0.15,
            max_value=0.85,
            value=float(YOLO_CONF_THRES),
            step=0.05,
            help="Turunkan ke 0.35 jika kamera kurang sensitif pada pisang kecil atau redup.",
        )
        iou_thres = st.slider(
            "Ambang NMS IoU",
            min_value=0.30,
            max_value=0.90,
            value=float(YOLO_IOU_THRES),
            step=0.05,
            help="Default notebook 0.65 agar pisang berdempetan dalam satu sisir tetap terpisah.",
        )

        st.divider()
        st.caption(
            "Catatan varietas: model dilatih pada pisang berkulit hijau ke kuning hingga cokelat. "
            "Varietas tetap hijau saat matang (misalnya pisang kepok hijau) dapat terbaca Underripe."
        )

    return resolution, mode_key, conf_thres, iou_thres


def _render_missing_weights_notice(missing_names: list[str]) -> None:
    missing_txt = ", ".join(missing_names)
    render_callout(
        f"File Bobot Belum Tersedia ({missing_txt})",
        """
        <p>Inferensi belum dapat dijalankan karena bobot terlatih belum ditemukan di folder proyek.</p>
        <ol style="margin:0.4rem 0 0.4rem 1.2rem;padding:0;">
          <li><strong>Lokal:</strong> salin <code>best.pt</code> dan <code>tf_efficientnetb0_5cls_v3_best.keras</code> ke folder <code>weights/</code>.</li>
          <li><strong>Streamlit Community Cloud:</strong> masukkan <code>YOLO_GDRIVE_ID</code> dan <code>EFFNET_GDRIVE_ID</code> di menu <em>Secrets</em>, atau gunakan panel <strong>Muat Bobot dari Google Drive / URL</strong> di sidebar kiri.</li>
          <li><strong>Uji cepat:</strong> unggah langsung kedua file bobot melalui panel <strong>Unggah Bobot Manual</strong> di sidebar kiri.</li>
        </ol>
        <p style="margin:0.45rem 0 0 0;">Sementara itu, tab <strong>Ringkasan Benchmark UAS</strong> sudah siap dieksplorasi tanpa memerlukan file bobot.</p>
        """,
        variant="warn",
    )


def _render_inference_report(report: InferenceReport, export_name: str) -> None:
    st.markdown("### Hasil Deteksi & Perbandingan Model")
    if report.vis_effnet is not None:
        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            st.image(
                report.vis_yolo,
                caption=f"YOLO26s-seg ({report.kept_yolo}/{report.total_candidates} pisang valid, {report.yolo_ms:.1f} ms)",
                use_container_width=True,
            )
        with c_right:
            st.image(
                report.vis_effnet,
                caption=f"TF-EfficientNetB0 ({report.kept_effnet}/{report.total_candidates} pisang valid, +{report.effnet_ms:.1f} ms)",
                use_container_width=True,
            )
    else:
        st.image(
            report.vis_yolo,
            caption=f"YOLO26s-seg ({report.kept_yolo}/{report.total_candidates} pisang valid, {report.yolo_ms:.1f} ms)",
            use_container_width=True,
        )

    # Ringkasan jumlah fase berdasarkan cabang utama (EffNet jika aktif, selain itu YOLO).
    phase_counts = {phase: 0 for phase in BIO_ORDER}
    for det in report.detections:
        if report.vis_effnet is not None:
            if det.eff_accepted and det.eff_class in phase_counts:
                phase_counts[det.eff_class] += 1
        elif det.yolo_accepted and det.yolo_class in phase_counts:
            phase_counts[det.yolo_class] += 1

    valid_total = sum(phase_counts.values())
    if valid_total == 0:
        rejected_y = report.total_candidates - report.kept_yolo
        rejected_e = report.total_candidates - report.kept_effnet
        render_callout(
            "Tidak Ada Pisang Valid yang Lolos Saringan",
            f"<p style='margin:0;'>Kandidat mentah YOLO: <strong>{report.total_candidates}</strong>. "
            f"Ditolak cabang YOLO/COCO Gate: <strong>{rejected_y}</strong>; "
            f"ditolak cabang EffNet/ImageNet Gate: <strong>{rejected_e}</strong>. "
            "Jika foto benar berisi pisang namun redup atau terlalu jauh, turunkan ambang Confidence di sidebar ke 0.35 atau coba mode tanpa Frozen Gate.</p>",
            variant="warn",
        )
    else:
        st.markdown("#### Distribusi Fase Buah Terdeteksi")
        render_phase_counts_strip(phase_counts)

    render_metric_cards(
        [
            {
                "label": "Kandidat Awal YOLO",
                "value": str(report.total_candidates),
                "note": "Kotak lolos filter ukuran minimal",
            },
            {
                "label": "Valid Cabang YOLO",
                "value": f"{report.kept_yolo} / {report.total_candidates}",
                "note": f"Waktu: {report.yolo_ms:.1f} ms",
                "focal": "true",
            },
            {
                "label": "Valid Cabang EffNet",
                "value": (
                    f"{report.kept_effnet} / {report.total_candidates}"
                    if report.vis_effnet is not None
                    else "Nonaktif"
                ),
                "note": (
                    f"Tambahan waktu: {report.effnet_ms:.1f} ms"
                    if report.vis_effnet is not None
                    else "Aktifkan mode Dual-Model di sidebar"
                ),
            },
            {
                "label": "Audit Grad-CAM",
                "value": f"{len(report.detections)} Crop",
                "note": "Siap dibedah di Tab 2 (Audit Grad-CAM)",
            },
        ]
    )

    if report.detections:
        rows = []
        for det in report.detections:
            rows.append(
                {
                    "Objek": f"#{det.index}",
                    "Fase YOLO": det.yolo_class,
                    "Skor YOLO": round(det.yolo_conf, 3),
                    "Status COCO Gate": det.yolo_status,
                    "Fase EffNet": det.eff_class or "-",
                    "Skor EffNet": round(det.eff_conf, 3) if det.eff_conf is not None else None,
                    "Status ImageNet Gate": det.eff_status,
                    "Elongation": det.elongation,
                }
            )
        st.markdown("#### Rincian Prediksi per Objek")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    combined_png = _encode_png_bytes(_compose_side_by_side(report.vis_yolo, report.vis_effnet))
    st.download_button(
        label="Unduh Gambar Hasil Anotasi (PNG)",
        data=combined_png,
        file_name=f"hasil_pisang_{Path(export_name).stem}.png",
        mime="image/png",
    )


def _render_live_camera_panel(
    resolution: WeightResolution,
    conf_thres: float,
    iou_thres: float,
) -> None:
    webrtc_ok, import_err = check_webrtc_available()
    if not webrtc_ok:
        render_callout(
            "Pustaka Kamera Real-Time Belum Terpasang",
            f"<p style='margin:0;'>Pasang dependensi <code>streamlit-webrtc</code> dan <code>av</code> "
            f"(<code>pip install -r requirements.txt</code>) untuk mengaktifkan streaming video live. "
            f"Detail: <code>{html.escape(import_err or '')}</code></p>",
            variant="error",
        )
        return

    col_m, col_c = st.columns(2, gap="medium")
    with col_m:
        live_mode_label = st.selectbox(
            "Mode Inferensi Kamera Real-Time",
            options=list(LIVE_MODE_OPTIONS.keys()),
            index=0,
            key="live_mode_select",
            help="YOLO26s-seg Live paling ringan dan responsif untuk CPU Streamlit Community Cloud.",
        )
    with col_c:
        facing_label = st.selectbox(
            "Pilihan Kamera",
            options=list(CAMERA_FACING_OPTIONS.keys()),
            index=0,
            key="live_camera_facing_select",
        )

    live_mode = LIVE_MODE_OPTIONS[live_mode_label]
    facing_mode = CAMERA_FACING_OPTIONS[facing_label]

    missing: list[str] = []
    if resolution.yolo_path is None:
        missing.append("best.pt")
    if live_mode in ("full", "dual_no_gate") and resolution.effnet_path is None:
        missing.append("tf_efficientnetb0_5cls_v3_best.keras")
    if missing:
        _render_missing_weights_notice(missing)
        return

    try:
        with st.spinner("Menyiapkan model untuk deteksi kamera real-time..."):
            yolo_model = _cached_yolo(str(resolution.yolo_path))
            coco_bundle = _cached_coco_gate() if live_mode == "full" else None
            eff_runner = None
            im1k_runner = None
            if live_mode in ("full", "dual_no_gate") and resolution.effnet_path is not None:
                _, eff_runner = _cached_effnet(str(resolution.effnet_path))
            if live_mode == "full":
                im1k_runner = _cached_imagenet_gate()
    except Exception as exc:
        render_callout(
            "Gagal Memuat Model Live",
            f"<p style='margin:0;'>Kendala saat menyiapkan model kamera real-time: <code>{html.escape(str(exc))}</code>.</p>",
            variant="error",
        )
        return

    processor: LiveBananaProcessor | None = st.session_state.get("live_banana_processor")
    if processor is None:
        processor = LiveBananaProcessor()
        st.session_state["live_banana_processor"] = processor

    processor.update_config(
        yolo_model=yolo_model,
        mode=live_mode,
        conf=conf_thres,
        iou=iou_thres,
        coco_bundle=coco_bundle,
        effnet_runner=eff_runner,
        imagenet_runner=im1k_runner,
    )

    render_callout(
        "Panduan Kamera Real-Time (Tanpa Tombol Jepret)",
        """
        <p style="margin:0;">
          Klik tombol <strong>START</strong> di bawah lalu izinkan akses kamera browser. Kotak deteksi, kontur masker,
          dan label fase pisang akan langsung muncul di video secara otomatis.
          Slider <em>Confidence</em> dan <em>IoU</em> di sidebar kiri dapat digeser saat kamera aktif.
          Jika jaringan WiFi kampus memblokir aliran WebRTC, gunakan pilihan <strong>Ambil 1 Foto Kamera</strong>.
        </p>
        """,
    )

    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    webrtc_streamer(
        key=f"banana-live-{facing_mode}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=build_rtc_configuration(getattr(st, "secrets", None)),
        media_stream_constraints=build_media_constraints(facing_mode),
        video_frame_callback=processor.video_frame_callback,
        async_processing=True,
    )

    latest_report, live_err, frame_count = processor.get_snapshot()
    if live_err:
        render_callout(
            "Kendala Pemrosesan Frame Live",
            f"<p style='margin:0;'><code>{html.escape(live_err)}</code></p>",
            variant="error",
        )

    col_btn, col_stat = st.columns([1.2, 1.0], gap="medium")
    with col_btn:
        capture_live = st.button(
            "Simpan Frame Terakhir ke Hasil & Audit Grad-CAM",
            type="primary",
            use_container_width=True,
        )
    with col_stat:
        st.caption(
            f"Frame terproses pada sesi kamera ini: {frame_count}. "
            "Simpan satu frame kapan saja untuk melihat tabel objek dan membuka audit Grad-CAM di Tab 2."
        )

    if capture_live:
        if latest_report is None:
            render_callout(
                "Belum Ada Frame Kamera Terproses",
                "<p style='margin:0;'>Klik tombol <strong>START</strong> pada layar kamera di atas dan tunggu video muncul sebelum menyimpan frame.</p>",
                variant="warn",
            )
        else:
            st.session_state["last_report"] = latest_report
            st.session_state["last_run_sig"] = "live_snapshot"
            st.session_state["last_source_name"] = "kamera_realtime.png"

    if st.session_state.get("last_run_sig") == "live_snapshot":
        saved_report: InferenceReport | None = st.session_state.get("last_report")
        if saved_report is not None:
            _render_inference_report(saved_report, "kamera_realtime.png")


def _render_detection_tab(
    resolution: WeightResolution,
    mode_key: str,
    conf_thres: float,
    iou_thres: float,
) -> None:
    source_choice = st.radio(
        "Pilih Sumber Citra",
        options=["Unggah Foto", "Ambil 1 Foto Kamera", "Kamera Real-Time (Live)"],
        horizontal=True,
        key="input_source_radio",
    )

    if source_choice == "Kamera Real-Time (Live)":
        _render_live_camera_panel(resolution, conf_thres, iou_thres)
        return

    missing: list[str] = []
    if resolution.yolo_path is None:
        missing.append("best.pt")
    if mode_key in ("full", "dual_no_gate") and resolution.effnet_path is None:
        missing.append("tf_efficientnetb0_5cls_v3_best.keras")

    if missing:
        _render_missing_weights_notice(missing)

    raw_bytes: bytes | None = None
    source_name = "kamera_pisang.png"
    if source_choice == "Unggah Foto":
        uploaded = st.file_uploader(
            "Unggah foto buah atau sisir pisang (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="banana_photo_uploader",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            source_name = uploaded.name
    else:
        cam_photo = st.camera_input(
            "Arahkan kamera ke buah pisang dengan pencahayaan terang",
            key="banana_camera_input",
        )
        if cam_photo is not None:
            raw_bytes = cam_photo.getvalue()
            source_name = "tangkapan_kamera.png"

    if raw_bytes is None:
        render_callout(
            "Belum Ada Foto yang Dipilih",
            """
            <p style="margin:0;">
              Unggah foto pisang, ambil 1 foto dari kamera, atau pilih <strong>Kamera Real-Time (Live)</strong>
              untuk deteksi langsung tanpa tombol jepret.
              Untuk hasil terbaik, gunakan pencahayaan ruangan atau siang hari yang merata dan hindari memotret ulang layar ponsel.
            </p>
            """,
        )
        return

    try:
        rgb_input = _decode_image_rgb(raw_bytes)
    except ValueError as exc:
        render_callout("Gagal Membaca Gambar", f"<p style='margin:0;'>{html.escape(str(exc))}</p>", variant="error")
        return

    col_prev, col_act = st.columns([1.4, 1.0], gap="large")
    with col_prev:
        st.image(
            rgb_input,
            caption=f"Citra Input: {source_name} ({rgb_input.shape[1]} x {rgb_input.shape[0]} px)",
            use_container_width=True,
        )
    with col_act:
        st.markdown("#### Siap Dianalisis")
        st.write(
            f"Mode aktif: **{next(k for k, v in MODE_OPTIONS.items() if v == mode_key)}** "
            f"(Confidence `{conf_thres:.2f}`, IoU `{iou_thres:.2f}`)."
        )
        run_clicked = st.button(
            "Analisis Kematangan Pisang",
            type="primary",
            disabled=bool(missing),
            use_container_width=True,
        )
        if missing:
            st.caption("Tombol aktif setelah file bobot yang dibutuhkan tersedia di sidebar.")

    image_sig = hashlib.sha256(raw_bytes).hexdigest()[:16]
    run_sig = f"{image_sig}:{mode_key}:{conf_thres:.2f}:{iou_thres:.2f}"

    if run_clicked and not missing and resolution.yolo_path is not None:
        try:
            with st.spinner("Memuat model terlatih ke memori (cache)..."):
                yolo_model = _cached_yolo(str(resolution.yolo_path))
                coco_bundle = _cached_coco_gate() if mode_key == "full" else None
                eff_runner = None
                im1k_runner = None
                if mode_key in ("full", "dual_no_gate") and resolution.effnet_path is not None:
                    _, eff_runner = _cached_effnet(str(resolution.effnet_path))
                if mode_key == "full":
                    im1k_runner = _cached_imagenet_gate()

            with st.spinner("Menjalankan segmentasi dan klasifikasi kematangan pisang..."):
                report = run_inference_pipeline(
                    rgb_input,
                    yolo_model,
                    mode=mode_key,
                    conf=conf_thres,
                    iou=iou_thres,
                    coco_bundle=coco_bundle,
                    effnet_runner=eff_runner,
                    imagenet_runner=im1k_runner,
                )
            st.session_state["last_report"] = report
            st.session_state["last_run_sig"] = run_sig
            st.session_state["last_source_name"] = source_name
        except Exception as exc:
            render_callout(
                "Inferensi Gagal Dijalankan",
                f"<p style='margin:0;'>Terjadi kendala saat menjalankan model: <code>{html.escape(str(exc))}</code>. "
                "Periksa kecocokan bobot serta paket ultralytics/tensorflow pada environment.</p>",
                variant="error",
            )
            return

    report: InferenceReport | None = st.session_state.get("last_report")
    if report is None:
        return

    if st.session_state.get("last_run_sig") != run_sig:
        render_callout(
            "Parameter atau Foto Berubah",
            "<p style='margin:0;'>Klik tombol <strong>Analisis Kematangan Pisang</strong> untuk memperbarui hasil sesuai input atau parameter terbaru.</p>",
            variant="warn",
        )

    export_name = st.session_state.get("last_source_name", source_name)
    _render_inference_report(report, export_name)


def _render_gradcam_tab(resolution: WeightResolution) -> None:
    st.markdown("### Audit Explainable AI (Grad-CAM `top_conv`)")
    st.write(
        "Visualisasi peta panas ini memeriksa apakah TF-EfficientNetB0 benar berfokus pada warna kulit, "
        "bintik cokelat, dan tekstur permukaan buah, bukan pada latar abu-abu 114."
    )

    if resolution.effnet_path is None:
        _render_missing_weights_notice(["tf_efficientnetb0_5cls_v3_best.keras"])
        return

    report: InferenceReport | None = st.session_state.get("last_report")
    has_crops = report is not None and len(report.detections) > 0

    source_options = ["Pilih Pisang dari Hasil Tab 1", "Unggah Potongan Foto Mandiri"]
    default_idx = 0 if has_crops else 1
    cam_source = st.radio(
        "Sumber Crop 224x224 untuk Grad-CAM",
        options=source_options,
        index=default_idx,
        horizontal=True,
        key="gradcam_source_radio",
    )

    selected_crop: np.ndarray | None = None
    crop_label = "Crop Mandiri"

    if cam_source == "Pilih Pisang dari Hasil Tab 1":
        if not has_crops or report is None:
            render_callout(
                "Belum Ada Objek Hasil Deteksi dari Tab 1",
                "<p style='margin:0;'>Jalankan analisis foto di Tab 1 terlebih dahulu agar potongan masker tiap buah pisang muncul di sini, "
                "atau pindah ke pilihan <strong>Unggah Potongan Foto Mandiri</strong>.</p>",
            )
            return

        labels = [
            f"Objek #{d.index} | YOLO: {d.yolo_class} ({d.yolo_conf:.2f}) | EffNet: {d.eff_class or '-'} | {d.eff_status}"
            for d in report.detections
        ]
        chosen_idx = st.selectbox(
            "Pilih buah pisang yang ingin diaudit",
            options=list(range(len(labels))),
            format_func=lambda idx: labels[idx],
        )
        chosen_det = report.detections[chosen_idx]
        selected_crop = chosen_det.crop_224
        crop_label = f"Objek #{chosen_det.index} (Masked Polygon 224x224)"
    else:
        up_crop = st.file_uploader(
            "Unggah potongan foto buah atau objek uji non-pisang (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="gradcam_standalone_uploader",
        )
        if up_crop is None:
            render_callout(
                "Menunggu Unggahan Potongan Foto",
                "<p style='margin:0;'>Unggah gambar objek apa pun (pisang maupun non-pisang seperti durian/mangga) "
                "untuk melihat fokus aktivasi konvolusi terakhir TF-EfficientNetB0.</p>",
            )
            return
        try:
            rgb_raw = _decode_image_rgb(up_crop.getvalue())
            selected_crop = letterbox_square(rgb_raw, size=224, pad_value=114)
            crop_label = f"{up_crop.name} (Letterbox 224x224)"
        except ValueError as exc:
            render_callout("Gagal Membaca Gambar", f"<p style='margin:0;'>{html.escape(str(exc))}</p>", variant="error")
            return

    target_choice = st.selectbox(
        "Kelas Target Peta Aktivasi Grad-CAM",
        options=["Prediksi Tertinggi Model"] + EFF_CLASSES,
        index=0,
        help="Pilih kelas tertentu untuk melihat bagian kulit pisang yang mendorong skor kelas tersebut.",
    )

    if st.button("Hitung Peta Aktivasi Grad-CAM", type="primary"):
        try:
            with st.spinner("Memuat bobot TF-EfficientNetB0 dan menghitung gradien layer top_conv..."):
                eff_model, _ = _cached_effnet(str(resolution.effnet_path))
                pred_idx, probs_map = predict_single_crop(eff_model, selected_crop)
                target_idx = pred_idx if target_choice == "Prediksi Tertinggi Model" else EFF_CLASSES.index(target_choice)
                cam = compute_gradcam(eff_model, selected_crop, target_idx)
                overlay = render_gradcam_overlay(selected_crop, cam)

            st.session_state["last_gradcam"] = {
                "crop": selected_crop,
                "overlay": overlay,
                "probs": probs_map,
                "pred_cls": EFF_CLASSES[pred_idx],
                "pred_conf": probs_map[EFF_CLASSES[pred_idx]],
                "target_cls": EFF_CLASSES[target_idx],
                "label": crop_label,
            }
        except Exception as exc:
            render_callout(
                "Perhitungan Grad-CAM Gagal",
                f"<p style='margin:0;'>Kendala saat menghitung gradien layer <code>top_conv</code>: <code>{html.escape(str(exc))}</code>.</p>",
                variant="error",
            )
            return

    cam_res = st.session_state.get("last_gradcam")
    if cam_res is None:
        return

    pred_meta = PHASE_META.get(cam_res["pred_cls"], PHASE_META["Non-Banana"])
    render_metric_cards(
        [
            {
                "label": "Prediksi Tertinggi EffNet",
                "value": cam_res["pred_cls"],
                "note": pred_meta["label_id"],
                "focal": "true",
            },
            {
                "label": "Probabilitas Prediksi",
                "value": f"{cam_res['pred_conf'] * 100:.1f}%",
                "note": "Skor softmax kelas teratas",
            },
            {
                "label": "Target Heatmap Grad-CAM",
                "value": cam_res["target_cls"],
                "note": "Lapisan konvolusi top_conv",
            },
            {
                "label": "Probabilitas Non-Banana",
                "value": f"{cam_res['probs'].get('Non-Banana', 0.0) * 100:.1f}%",
                "note": "Indikator penolakan objek asing",
            },
        ]
    )

    c1, c2, c3 = st.columns([1.0, 1.0, 1.4], gap="medium")
    with c1:
        st.image(cam_res["crop"], caption=cam_res["label"], use_container_width=True)
    with c2:
        st.image(
            cam_res["overlay"],
            caption=f"Overlay Grad-CAM (Target: {cam_res['target_cls']})",
            use_container_width=True,
        )
    with c3:
        prob_fig = build_probability_figure(cam_res["probs"])
        st.pyplot(prob_fig, use_container_width=True)
        plt.close(prob_fig)

    st.download_button(
        label="Unduh Overlay Grad-CAM (PNG)",
        data=_encode_png_bytes(cam_res["overlay"]),
        file_name=f"gradcam_{cam_res['target_cls'].lower().replace(' ', '_')}.png",
        mime="image/png",
    )


def _render_benchmark_tab() -> None:
    dfs = get_benchmark_dataframes()

    st.markdown("### Ringkasan Hasil Eksperimen Notebook (Test Set)")
    st.write(
        "Seluruh metrik di halaman ini diambil langsung dari eksekusi resmi notebook "
        "IS794 Kelompok Fengsui Shi pada 38 citra uji (523 poligon buah + 11 citra hard-negative) "
        "dan 633 crop uji EfficientNetB0."
    )

    render_metric_cards(
        [
            {
                "label": "Audit Dataset Bersih",
                "value": f"{DATASET_AUDIT['total_images']} Citra",
                "note": f"{DATASET_AUDIT['total_polygons']:,} poligon, 0 rusak, 0 leakage",
            },
            {
                "label": "YOLO26s-seg Mask mAP@50-95",
                "value": "0.4623",
                "note": "Macro F1 0.7291 | Latensi 23.73 ms/img",
                "focal": "true",
            },
            {
                "label": "EffNet Penolakan Negatif",
                "value": "99.1%",
                "note": "109/110 crop Non-Banana | Pos4 Macro F1 0.7211",
            },
            {
                "label": "Porsi Error Bertetangga",
                "value": "95.8% / 89.3%",
                "note": "Selisih 1 fase biologis (YOLO / EffNet)",
            },
        ]
    )

    st.markdown("#### Tabel Perbandingan Utama Dua Arsitektur")
    st.dataframe(dfs["comparison"], use_container_width=True, hide_index=True)

    col_chart1, col_chart2 = st.columns(2, gap="medium")
    with col_chart1:
        fig_f1 = build_f1_comparison_figure()
        st.pyplot(fig_f1, use_container_width=True)
        plt.close(fig_f1)
        st.caption(
            "YOLO26s-seg lebih kuat pada fase ekstrem Overripe (0.90) dan Underripe (0.83), "
            "sedangkan TF-EfficientNetB0 unggul pada kelas transisi Barely Ripe (0.52) dan Ripe (0.75)."
        )
    with col_chart2:
        fig_abl = build_ablation_figure()
        st.pyplot(fig_abl, use_container_width=True)
        plt.close(fig_abl)
        st.caption(
            "Frozen COCO-80 Gate menekan false positive citra negatif YOLO menjadi 0/11 (100% penolakan), "
            "sementara ImageNet-1K Gate menaikkan penolakan negatif EfficientNetB0 dari 81.8% ke 90.9%."
        )

    col_tbl1, col_tbl2 = st.columns(2, gap="medium")
    with col_tbl1:
        st.markdown("#### Studi Ablasi Symmetric Open-Set Gate")
        st.dataframe(dfs["ablation"], use_container_width=True, hide_index=True)
    with col_tbl2:
        st.markdown("#### Kesalahan Ordinal (Adjacent vs Severe)")
        st.dataframe(dfs["ordinal"], use_container_width=True, hide_index=True)

    st.markdown("#### Sebaran Kelas Dataset (Rasio Imbalance 6.55:1)")
    col_dist_chart, col_dist_tbl = st.columns([1.4, 1.0], gap="medium")
    with col_dist_chart:
        fig_dist = build_class_distribution_figure()
        st.pyplot(fig_dist, use_container_width=True)
        plt.close(fig_dist)
    with col_dist_tbl:
        st.dataframe(dfs["distribution"], use_container_width=True, hide_index=True)
        st.caption(
            f"Hard-negative: {DATASET_AUDIT['hard_negative_images']} citra ({DATASET_AUDIT['hard_negative_pct']}%). "
            f"Citra multi-ripeness: {DATASET_AUDIT['multi_ripeness_pct']}%. "
            f"Median elongation poligon: {DATASET_AUDIT['median_elongation']} (P10 = {DATASET_AUDIT['p10_elongation']})."
        )

    st.markdown("#### Keterbatasan Sistem & Catatan Lapangan")
    render_limitations_cards(LIMITATIONS)

    st.markdown(f"#### Identitas Tim: {TEAM_INFO['group_name']} ({TEAM_INFO['class_code']})")
    st.caption(f"{TEAM_INFO['course']} | {TEAM_INFO['semester']} | {TEAM_INFO['institution']}")
    st.dataframe(dfs["members"], use_container_width=True, hide_index=True)


def main() -> None:
    inject_banana_theme()
    cache_dir = get_cache_dir(PROJECT_ROOT)
    bootstrap_error = _bootstrap_secret_weights(cache_dir)

    resolution, mode_key, conf_thres, iou_thres = _render_sidebar(cache_dir, bootstrap_error)

    render_hero_header()
    render_ripeness_legend()

    tab_detect, tab_gradcam, tab_bench = st.tabs(
        [
            "Deteksi Foto & Kamera",
            "Audit Grad-CAM",
            "Ringkasan Benchmark UAS",
        ]
    )

    with tab_detect:
        _render_detection_tab(resolution, mode_key, conf_thres, iou_thres)
    with tab_gradcam:
        _render_gradcam_tab(resolution)
    with tab_bench:
        _render_benchmark_tab()


if __name__ == "__main__":
    main()
