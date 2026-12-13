"""Modul streaming kamera real-time berbasis WebRTC (streamlit-webrtc) untuk deteksi pisang."""

from __future__ import annotations

import threading
from typing import Any, Mapping

import cv2
import numpy as np

from src.benchmark_data import BIO_ORDER
from src.inference import (
    YOLO_CONF_THRES,
    YOLO_IOU_THRES,
    InferenceReport,
    run_inference_pipeline,
)
from src.weights import read_secret_or_env

DEFAULT_STUN_URLS: list[str] = [
    "stun:stun.l.google.com:19302",
    "stun:stun1.l.google.com:19302",
    "stun:stun2.l.google.com:19302",
]


def build_rtc_configuration(secrets: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Bangun konfigurasi ICE server (STUN publik Google + TURN opsional dari st.secrets)."""
    ice_servers: list[dict[str, Any]] = [{"urls": list(DEFAULT_STUN_URLS)}]
    turn_url = read_secret_or_env(secrets, "WEBRTC_TURN_URL")
    if turn_url:
        turn_entry: dict[str, Any] = {"urls": [turn_url]}
        turn_user = read_secret_or_env(secrets, "WEBRTC_TURN_USERNAME")
        turn_cred = read_secret_or_env(secrets, "WEBRTC_TURN_CREDENTIAL")
        if turn_user:
            turn_entry["username"] = turn_user
        if turn_cred:
            turn_entry["credential"] = turn_cred
        ice_servers.append(turn_entry)
    return {"iceServers": ice_servers}


def build_media_constraints(facing_mode: str = "environment") -> dict[str, Any]:
    """Konfigurasi video 640x480 tanpa audio agar latensi inferensi CPU tetap stabil."""
    safe_facing = "user" if facing_mode == "user" else "environment"
    return {
        "video": {
            "width": {"ideal": 640},
            "height": {"ideal": 480},
            "facingMode": {"ideal": safe_facing},
        },
        "audio": False,
    }


def compose_live_canvas(report: InferenceReport, max_height: int = 380) -> np.ndarray:
    """Gabungkan hasil YOLO dan EffNet berdampingan untuk frame WebRTC, atau kembalikan YOLO saja."""
    if report.vis_effnet is None:
        return report.vis_yolo
    left = report.vis_yolo
    right = report.vis_effnet
    scale = min(1.0, float(max_height) / max(1, left.shape[0]))
    lh = max(1, int(round(left.shape[0] * scale)))
    lw = max(1, int(round(left.shape[1] * scale)))
    rh = lh
    rw = max(1, int(round(right.shape[1] * (rh / max(1, right.shape[0])))))
    left_r = cv2.resize(left, (lw, lh))
    right_r = cv2.resize(right, (rw, rh))
    divider = np.full((lh, 4, 3), (246, 238, 213), dtype=np.uint8)
    return np.hstack([left_r, divider, right_r])


def _draw_live_footer_strip(rgb: np.ndarray, report: InferenceReport) -> np.ndarray:
    """Tambahkan pita ringkas jumlah fase terdeteksi di bagian bawah frame video live."""
    counts = {phase: 0 for phase in BIO_ORDER}
    for det in report.detections:
        if report.vis_effnet is not None:
            if det.eff_accepted and det.eff_class in counts:
                counts[det.eff_class] += 1
        elif det.yolo_accepted and det.yolo_class in counts:
            counts[det.yolo_class] += 1

    active_parts = [f"{p}:{counts[p]}" for p in BIO_ORDER if counts[p] > 0]
    summary = " | ".join(active_parts) if active_parts else "Tidak ada pisang valid"
    out = rgb.copy()
    h, w = out.shape[:2]
    bar_h = 30
    cv2.rectangle(out, (0, max(0, h - bar_h)), (w, h), (27, 67, 50), -1)
    cv2.putText(
        out,
        summary,
        (10, max(18, h - 9)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 253, 244),
        1,
        cv2.LINE_AA,
    )
    return out


def downscale_rgb_frame(rgb: np.ndarray, max_width: int = 640) -> np.ndarray:
    """Kecilkan frame video lebar berlebih secara proporsional sebelum inferensi CPU."""
    h, w = rgb.shape[:2]
    if w <= max_width or w == 0:
        return rgb
    scale = float(max_width) / float(w)
    return cv2.resize(rgb, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


class LiveBananaProcessor:
    """Pemroses frame video WebRTC yang thread-safe tanpa memanggil API UI Streamlit di worker thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._yolo_model: Any | None = None
        self._coco_bundle: tuple[Any, int] | None = None
        self._effnet_runner: Any | None = None
        self._imagenet_runner: Any | None = None
        self._mode: str = "yolo_only"
        self._conf: float = float(YOLO_CONF_THRES)
        self._iou: float = float(YOLO_IOU_THRES)
        self._latest_report: InferenceReport | None = None
        self._last_annotated: np.ndarray | None = None
        self._last_error: str | None = None
        self._processed_frames: int = 0

    def update_config(
        self,
        *,
        yolo_model: Any,
        mode: str,
        conf: float,
        iou: float,
        coco_bundle: tuple[Any, int] | None = None,
        effnet_runner: Any | None = None,
        imagenet_runner: Any | None = None,
    ) -> None:
        with self._lock:
            self._yolo_model = yolo_model
            self._mode = mode
            self._conf = float(conf)
            self._iou = float(iou)
            self._coco_bundle = coco_bundle
            self._effnet_runner = effnet_runner
            self._imagenet_runner = imagenet_runner

    def get_snapshot(self) -> tuple[InferenceReport | None, str | None, int]:
        with self._lock:
            return self._latest_report, self._last_error, self._processed_frames

    def process_rgb_array(self, rgb: np.ndarray) -> np.ndarray:
        """Jalankan inferensi pada satu frame RGB dan kembalikan frame RGB teranotasi."""
        with self._lock:
            yolo_model = self._yolo_model
            mode = self._mode
            conf = self._conf
            iou = self._iou
            coco_bundle = self._coco_bundle
            effnet_runner = self._effnet_runner
            imagenet_runner = self._imagenet_runner

        if yolo_model is None:
            return rgb

        rgb_small = downscale_rgb_frame(rgb, max_width=640)
        # Skip frame baru saat CPU masih memproses frame sebelumnya agar antrean video tidak menumpuk lag.
        if not self._infer_lock.acquire(blocking=False):
            with self._lock:
                return self._last_annotated if self._last_annotated is not None else rgb_small

        try:
            report = run_inference_pipeline(
                rgb_small,
                yolo_model,
                mode=mode,
                conf=conf,
                iou=iou,
                coco_bundle=coco_bundle,
                effnet_runner=effnet_runner,
                imagenet_runner=imagenet_runner,
            )
            annotated = _draw_live_footer_strip(compose_live_canvas(report), report)
            with self._lock:
                self._latest_report = report
                self._last_annotated = annotated
                self._last_error = None
                self._processed_frames += 1
            return annotated
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            out = rgb_small.copy()
            cv2.rectangle(out, (8, 8), (min(out.shape[1] - 8, 460), 42), (153, 27, 27), -1)
            cv2.putText(
                out,
                "Inferensi frame gagal; periksa mode/bobot",
                (16, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 253, 244),
                1,
                cv2.LINE_AA,
            )
            return out
        finally:
            self._infer_lock.release()

    def video_frame_callback(self, frame: Any) -> Any:
        import av

        rgb = frame.to_ndarray(format="rgb24")
        out_rgb = self.process_rgb_array(rgb)
        return av.VideoFrame.from_ndarray(out_rgb, format="rgb24")


def check_webrtc_available() -> tuple[bool, str | None]:
    try:
        import av  # noqa: F401
        import streamlit_webrtc  # noqa: F401
        return True, None
    except ImportError as exc:
        return False, str(exc)
