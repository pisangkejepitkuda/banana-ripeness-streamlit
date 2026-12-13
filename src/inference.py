"""Pipeline inferensi dual-model (YOLO26s-seg + TF-EfficientNetB0), Open-Set Gate, dan Grad-CAM."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.benchmark_data import CLASS_NAMES, EFF_CLASSES, PHASE_META

# Ambang default mengikuti Sel 8.4a notebook IS794 Kelompok Fengsui Shi.
YOLO_CONF_THRES = 0.45
YOLO_IOU_THRES = 0.65
EFF_BANANA_MIN = 0.62
IM_BANANA_IDX = 954
COCO_CONF_THRES = 0.25
COCO_COMPETE_MIN = 0.32
COCO_COMPETE_IDS = {0, 39, 41, 47, 49, 50, 51, 52, 53, 54, 55}
IM_COMPETE_IDS = [939, 940, 941, 942, 943, 948, 950, 951, 952, 953, 955, 956, 957]


@dataclass
class DetectedBanana:
    index: int
    box_xyxy: tuple[int, int, int, int]
    elongation: float
    crop_224: np.ndarray
    yolo_class: str
    yolo_conf: float
    yolo_accepted: bool
    yolo_status: str
    eff_class: str | None = None
    eff_conf: float | None = None
    eff_probs: dict[str, float] = field(default_factory=dict)
    eff_accepted: bool = False
    eff_status: str = "Tidak dijalankan"


@dataclass
class InferenceReport:
    mode: str
    vis_yolo: np.ndarray
    vis_effnet: np.ndarray | None
    detections: list[DetectedBanana]
    total_candidates: int
    kept_yolo: int
    kept_effnet: int
    yolo_ms: float
    effnet_ms: float


def letterbox_square(rgb: np.ndarray, size: int = 224, pad_value: int = 114) -> np.ndarray:
    """Skalakan citra RGB secara proporsional ke persegi dengan padding abu-abu 114."""
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return np.full((size, size, 3), pad_value, dtype=np.uint8)
    scale = float(size) / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    y_off, x_off = (size - nh) // 2, (size - nw) // 2
    canvas[y_off : y_off + nh, x_off : x_off + nw] = resized
    return canvas


def prep_crop_shape(rgb: np.ndarray, xyxy: np.ndarray, poly: np.ndarray | None) -> tuple[np.ndarray, float]:
    """Siapkan masked-polygon crop 224x224 berlatar abu-abu 114 dan hitung rasio elongation."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [int(np.clip(v, 0, lim)) for v, lim in zip(xyxy, (w, h, w, h))]
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return np.full((224, 224, 3), 114, dtype=np.uint8), 1.0

    patch = rgb[y1:y2, x1:x2].copy()
    elongation = max(x2 - x1, y2 - y1) / max(1.0, min(x2 - x1, y2 - y1))
    if poly is not None and len(poly) >= 3:
        pts = np.round(np.asarray(poly, dtype=np.float32) - np.array([x1, y1], dtype=np.float32)).astype(np.int32)
        clipped = np.column_stack(
            [
                np.clip(pts[:, 0], 0, x2 - x1 - 1),
                np.clip(pts[:, 1], 0, y2 - y1 - 1),
            ]
        )
        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.fillPoly(mask, [clipped], 255)
        patch = np.where(mask[:, :, None] > 0, patch, np.full_like(patch, 114))
        _, (rw, rh), _ = cv2.minAreaRect(pts.astype(np.float32))
        elongation = float(max(rw, rh) / max(1e-3, min(rw, rh)))

    return letterbox_square(patch, size=224, pad_value=114), elongation


def prep_ctx_pair(rgb: np.ndarray, xyxy: np.ndarray) -> list[np.ndarray]:
    """Ekstrak sepasang crop konteks +18% dan +65% berukuran 224x224 untuk ImageNet-1K Gate."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    crops: list[np.ndarray] = []
    for pad in (0.18, 0.65):
        cy1, cy2 = max(0, int(y1 - pad * bh)), min(h, int(y2 + pad * bh))
        cx1, cx2 = max(0, int(x1 - pad * bw)), min(w, int(x2 + pad * bw))
        sub = rgb[cy1:cy2, cx1:cx2]
        crops.append(cv2.resize(sub, (224, 224)) if sub.size else np.full((224, 224, 3), 114, dtype=np.uint8))
    return crops


def box_metrics(b1: np.ndarray, b2: np.ndarray) -> tuple[float, float, float]:
    """Hitung IoA terhadap b1, IoU gabungan, serta rasio luas b2/b1."""
    inter_w = max(0.0, float(min(b1[2], b2[2]) - max(b1[0], b2[0])))
    inter_h = max(0.0, float(min(b1[3], b2[3]) - max(b1[1], b2[1])))
    inter = inter_w * inter_h
    a1 = max(1.0, float((b1[2] - b1[0]) * (b1[3] - b1[1])))
    a2 = max(1.0, float((b2[2] - b2[0]) * (b2[3] - b2[1])))
    return inter / a1, inter / max(1.0, a1 + a2 - inter), a2 / a1


def split_coco_preds(res: Any, coco_ban_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pisahkan deteksi COCO-80 menjadi kotak kelas banana dan kotak kelas kompetitor non-pisang."""
    if res.boxes is None or len(res.boxes) == 0:
        empty_b, empty_c = np.zeros((0, 4)), np.zeros((0,))
        return empty_b, empty_c, empty_b, empty_c
    bx = res.boxes.xyxy.cpu().numpy()
    cf = res.boxes.conf.cpu().numpy()
    cl = res.boxes.cls.cpu().numpy().astype(int)
    m_ban = cl == coco_ban_id
    m_oth = np.isin(cl, list(COCO_COMPETE_IDS))
    return bx[m_ban], cf[m_ban], bx[m_oth], cf[m_oth]


def coco_ban_match(
    box_xyxy: np.ndarray,
    y_cls_name: str,
    y_conf: float,
    elongation: float,
    cb_ban: np.ndarray,
    cc_ban: np.ndarray,
    cb_oth: np.ndarray,
    cc_oth: np.ndarray,
) -> bool:
    """Verifikasi keselarasan kandidat YOLO terhadap Frozen COCO-80 Gate."""
    best_tight, best_cluster = 0.0, 0.0
    for cb, cf in zip(cb_ban, cc_ban):
        ioa, iou, area_ratio = box_metrics(box_xyxy, cb)
        if ioa >= 0.25 or iou >= 0.20:
            if area_ratio <= 5.5:
                best_tight = max(best_tight, float(cf))
            elif float(cf) >= 0.45 and y_conf >= 0.45:
                best_cluster = max(best_cluster, float(cf))
    best_ban = max(best_tight, best_cluster)

    best_oth = 0.0
    for ob, cf in zip(cb_oth, cc_oth):
        ioa, iou, _ = box_metrics(box_xyxy, ob)
        if (ioa >= 0.35 or iou >= 0.25) and float(cf) >= COCO_COMPETE_MIN:
            best_oth = max(best_oth, float(cf))

    if best_oth > best_ban + 0.05 and best_oth >= 0.35:
        return False
    if best_ban >= COCO_CONF_THRES:
        return True
    # Pertahankan pisang Overripe berwarna gelap yang memanjang saat tidak bentrok kelas pesaing.
    if y_cls_name == "Overripe" and y_conf >= 0.58 and elongation >= 1.35 and best_oth < 0.35:
        return True
    return False


def imgnet_gate_ok(
    cls_name: str,
    p_ban_tot: float,
    elongation: float,
    im_a: np.ndarray,
    im_b: np.ndarray,
) -> bool:
    """Verifikasi probabilitas gabungan EffNet-5 dengan konteks ImageNet-1K adaptif fase."""
    if (cls_name == "Non-Banana") or (p_ban_tot < EFF_BANANA_MIN) or (elongation < 1.25 and p_ban_tot < 0.72):
        return False

    p_ban_im = max(float(im_a[IM_BANANA_IDX]), float(im_b[IM_BANANA_IDX]))
    p_comp_im = max(float(im_a[IM_COMPETE_IDS].max()), float(im_b[IM_COMPETE_IDS].max()))
    rk_im = min(
        int(np.sum(im_a > im_a[IM_BANANA_IDX])) + 1,
        int(np.sum(im_b > im_b[IM_BANANA_IDX])) + 1,
    )

    if rk_im <= 5 and p_ban_im >= 0.010 and p_comp_im < 3.0 * max(p_ban_im, 1e-6):
        return True
    if p_ban_tot >= 0.88 and rk_im <= 15 and p_ban_im >= 0.004 and p_comp_im < 3.5 * max(p_ban_im, 1e-6):
        return True
    if cls_name == "Underripe" and p_ban_tot >= 0.82 and elongation >= 1.35 and p_ban_im >= 0.002 and p_comp_im < 0.35:
        return True
    if cls_name == "Overripe" and p_ban_tot >= 0.88 and elongation >= 1.35 and p_comp_im < 0.30:
        return True
    return False


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    clean = hex_color.lstrip("#")
    return tuple(int(clean[i : i + 2], 16) for i in (0, 2, 4))


def draw_predictions(
    rgb: np.ndarray,
    boxes: np.ndarray,
    polys: list[np.ndarray | None],
    labels: list[str],
    confs: list[float],
    indices: list[int],
    banner: str,
) -> np.ndarray:
    """Gambar kontur masker, kotak deteksi, nomor objek, serta banner ringkas pada salinan RGB."""
    vis = rgb.copy()
    overlay = rgb.copy()
    lw = max(2, rgb.shape[1] // 320)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.48, min(0.72, rgb.shape[1] / 1200.0))

    for box, poly, cname, cf, idx in zip(boxes, polys, labels, confs, indices):
        if cname.startswith("Ditolak"):
            continue
        meta = PHASE_META.get(cname, PHASE_META["Ripe"])
        col = _hex_to_rgb(meta["overlay_hex"])
        txt_col = _hex_to_rgb(meta["fg"])

        if poly is not None and len(poly) >= 3:
            cv2.fillPoly(overlay, [np.round(poly).astype(np.int32)], col)

        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, lw)

        tag = f"#{idx} {cname} {cf:.2f}"
        (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(vis, (x1, ty - th - 8), (min(rgb.shape[1] - 1, x1 + tw + 10), ty + baseline - 2), col, -1)
        cv2.putText(vis, tag, (x1 + 5, ty - 4), font, font_scale, txt_col, 2, cv2.LINE_AA)

    out = cv2.addWeighted(overlay, 0.28, vis, 0.72, 0)
    (bw, bh), _ = cv2.getTextSize(banner, font, 0.58, 2)
    cv2.rectangle(out, (8, 8), (min(out.shape[1] - 8, 24 + bw), 20 + bh), (27, 67, 50), -1)
    cv2.putText(out, banner, (16, 14 + bh), font, 0.58, (255, 253, 244), 2, cv2.LINE_AA)
    return out


def load_yolo_model(weights_path: str | Path) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Pustaka ultralytics belum terpasang. Jalankan pip install ultralytics.") from exc
    return YOLO(str(weights_path))


def load_coco_gate_model() -> tuple[Any, int]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Pustaka ultralytics belum terpasang.") from exc
    coco_model = YOLO("yolo26s-seg.pt")
    ban_id = next((int(k) for k, v in coco_model.names.items() if "banana" in str(v).lower()), 46)
    return coco_model, ban_id


def load_effnet_model(weights_path: str | Path) -> tuple[Any, Any]:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Pustaka tensorflow belum terpasang. Jalankan pip install tensorflow.") from exc

    model = tf.keras.models.load_model(str(weights_path))

    @tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
    def run_eff5(x: Any) -> Any:
        return model(x, training=False)

    _ = run_eff5(tf.zeros((1, 224, 224, 3), tf.float32))
    return model, run_eff5


def load_imagenet_gate_model() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Pustaka tensorflow belum terpasang.") from exc

    im1k = tf.keras.applications.EfficientNetB0(weights="imagenet")

    @tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
    def run_im1k(x: Any) -> Any:
        return im1k(tf.keras.applications.efficientnet.preprocess_input(x), training=False)

    _ = run_im1k(tf.zeros((1, 224, 224, 3), tf.float32))
    return run_im1k


def run_inference_pipeline(
    rgb: np.ndarray,
    yolo_model: Any,
    *,
    mode: str = "full",
    conf: float = YOLO_CONF_THRES,
    iou: float = YOLO_IOU_THRES,
    coco_bundle: tuple[Any, int] | None = None,
    effnet_runner: Any | None = None,
    imagenet_runner: Any | None = None,
) -> InferenceReport:
    """Jalankan inferensi sesuai mode (full, dual_no_gate, atau yolo_only) pada citra RGB."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ih, iw = rgb.shape[:2]
    sc_640 = 640.0 / max(1, iw, ih)

    t0 = time.perf_counter()
    ry = yolo_model.predict(bgr, imgsz=640, conf=conf, iou=iou, retina_masks=True, verbose=False)[0]
    t_yolo = (time.perf_counter() - t0) * 1000.0

    yb_raw = ry.boxes.xyxy.cpu().numpy() if ry.boxes is not None and len(ry.boxes) else np.zeros((0, 4))
    yl_raw = [CLASS_NAMES[int(i)] for i in ry.boxes.cls.cpu().numpy().astype(int)] if len(yb_raw) else []
    yc_raw = ry.boxes.conf.cpu().numpy() if len(yb_raw) else np.zeros((0,))
    yp_raw = ry.masks.xy if (ry.masks is not None and len(yb_raw)) else [None] * len(yb_raw)

    keep_i = [
        i
        for i, b in enumerate(yb_raw)
        if min((b[2] - b[0]) * sc_640, (b[3] - b[1]) * sc_640) >= 10.0
        and ((b[2] - b[0]) * (b[3] - b[1])) / max(1, iw * ih) >= 0.0004
    ]
    yb = yb_raw[keep_i] if keep_i else np.zeros((0, 4))
    yl = [yl_raw[i] for i in keep_i]
    yc = yc_raw[keep_i] if keep_i else np.zeros((0,))
    yp = [yp_raw[i] for i in keep_i]

    crops_el = [prep_crop_shape(rgb, b, p) for b, p in zip(yb, yp)]
    use_coco = mode == "full" and coco_bundle is not None
    use_eff = mode in ("full", "dual_no_gate") and effnet_runner is not None
    use_im1k = mode == "full" and imagenet_runner is not None

    t_coco = 0.0
    cb_ban = cb_oth = np.zeros((0, 4))
    cc_ban = cc_oth = np.zeros((0,))
    if len(yb) and use_coco and coco_bundle is not None:
        coco_model, coco_ban_id = coco_bundle
        tc = time.perf_counter()
        rc = coco_model.predict(
            bgr,
            imgsz=640,
            conf=min(COCO_CONF_THRES, COCO_COMPETE_MIN),
            iou=0.65,
            verbose=False,
        )[0]
        t_coco = (time.perf_counter() - tc) * 1000.0
        cb_ban, cc_ban, cb_oth, cc_oth = split_coco_preds(rc, coco_ban_id)

    t_eff = 0.0
    probs_eff = np.zeros((0, len(EFF_CLASSES)), dtype=np.float32)
    probs_im = np.zeros((0, 1000), dtype=np.float32)
    if len(yb) and use_eff:
        import tensorflow as tf

        crop_tensor = tf.convert_to_tensor(np.stack([c for c, _ in crops_el]).astype(np.float32))
        t1 = time.perf_counter()
        probs_eff = effnet_runner(crop_tensor).numpy()
        if use_im1k:
            ctx_imgs = [im for b in yb for im in prep_ctx_pair(rgb, b)]
            ctx_tensor = tf.convert_to_tensor(np.stack(ctx_imgs).astype(np.float32))
            probs_im = imagenet_runner(ctx_tensor).numpy()
        t_eff = (time.perf_counter() - t1) * 1000.0

    non_id = EFF_CLASSES.index("Non-Banana")
    detections: list[DetectedBanana] = []
    yolo_draw_labels: list[str] = []
    eff_draw_labels: list[str] = []
    eff_draw_confs: list[float] = []
    kept_yolo = 0
    kept_eff = 0

    for i in range(len(yb)):
        box = yb[i]
        crop_224, elongation = crops_el[i]
        cn_y, cf_y = yl[i], float(yc[i])

        if use_coco:
            ok_y = coco_ban_match(box, cn_y, cf_y, elongation, cb_ban, cc_ban, cb_oth, cc_oth)
            y_stat = "Lolos COCO-80 Gate" if ok_y else "Ditolak: Non-Banana (COCO)"
        else:
            ok_y = True
            y_stat = "Aktif (Tanpa COCO Gate)"

        if ok_y:
            kept_yolo += 1
            yolo_draw_labels.append(cn_y)
        else:
            yolo_draw_labels.append(y_stat)

        eff_cls: str | None = None
        eff_cf: float | None = None
        eff_probs_map: dict[str, float] = {}
        ok_e = False
        e_stat = "Mode YOLO Saja"

        if use_eff and len(probs_eff) > i:
            row_p = probs_eff[i]
            eff_probs_map = {EFF_CLASSES[k]: float(row_p[k]) for k in range(len(EFF_CLASSES))}
            cidx = int(np.argmax(row_p))
            eff_cls = EFF_CLASSES[cidx]
            eff_cf = float(row_p[cidx])
            p_ban_tot = 1.0 - float(row_p[non_id])

            if use_im1k and len(probs_im) >= 2 * (i + 1):
                ok_e = imgnet_gate_ok(eff_cls, p_ban_tot, elongation, probs_im[2 * i], probs_im[2 * i + 1])
                e_stat = "Lolos ImageNet-1K Gate" if ok_e else "Ditolak: OOD / Non-Banana"
            else:
                ok_e = eff_cls != "Non-Banana" and p_ban_tot >= EFF_BANANA_MIN
                e_stat = "Lolos EffNet 5-Cls" if ok_e else "Ditolak: Non-Banana (EffNet)"

            if ok_e:
                kept_eff += 1
                eff_draw_labels.append(eff_cls)
                eff_draw_confs.append(eff_cf)
            else:
                eff_draw_labels.append(e_stat)
                eff_draw_confs.append(eff_cf)

        detections.append(
            DetectedBanana(
                index=i + 1,
                box_xyxy=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                elongation=round(elongation, 2),
                crop_224=crop_224,
                yolo_class=cn_y,
                yolo_conf=cf_y,
                yolo_accepted=ok_y,
                yolo_status=y_stat,
                eff_class=eff_cls,
                eff_conf=eff_cf,
                eff_probs=eff_probs_map,
                eff_accepted=ok_e,
                eff_status=e_stat,
            )
        )

    idx_list = [d.index for d in detections]
    yolo_banner_tag = "YOLO26s-seg + COCO Gate" if use_coco else "YOLO26s-seg (Murni)"
    vis_yolo = draw_predictions(
        rgb,
        yb,
        yp,
        yolo_draw_labels,
        [float(c) for c in yc],
        idx_list,
        f"{yolo_banner_tag}: {kept_yolo}/{len(yb)} ({t_yolo + t_coco:.1f} ms)",
    )

    vis_eff: np.ndarray | None = None
    if use_eff:
        eff_banner_tag = "TF-EffNetB0 + ImageNet Gate" if use_im1k else "TF-EffNetB0 (5-Cls)"
        vis_eff = draw_predictions(
            rgb,
            yb,
            yp,
            eff_draw_labels,
            eff_draw_confs,
            idx_list,
            f"{eff_banner_tag}: {kept_eff}/{len(yb)} ({t_yolo + t_eff:.1f} ms)",
        )

    return InferenceReport(
        mode=mode,
        vis_yolo=vis_yolo,
        vis_effnet=vis_eff,
        detections=detections,
        total_candidates=len(yb),
        kept_yolo=kept_yolo,
        kept_effnet=kept_eff,
        yolo_ms=t_yolo + t_coco,
        effnet_ms=t_eff,
    )


def predict_single_crop(eff_model: Any, rgb_crop_224: np.ndarray) -> tuple[int, dict[str, float]]:
    """Prediksi probabilitas 5 kelas TF-EfficientNetB0 pada satu citra crop 224x224."""
    batch = rgb_crop_224[None, ...].astype(np.float32)
    probs = eff_model.predict(batch, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    return pred_idx, {EFF_CLASSES[i]: float(probs[i]) for i in range(len(EFF_CLASSES))}


def compute_gradcam(eff_model: Any, rgb_crop_224: np.ndarray, cls_idx: int) -> np.ndarray:
    """Hitung peta aktivasi Grad-CAM ternormalisasi [0..1] dari layer top_conv EfficientNetB0."""
    import tensorflow as tf
    from tensorflow import keras

    base_m = next(lyr for lyr in eff_model.layers if "efficientnet" in lyr.name.lower())
    head_layers = eff_model.layers[eff_model.layers.index(base_m) + 1 :]
    sub_conv = keras.Model(base_m.input, base_m.get_layer("top_conv").output)
    tail_base = [base_m.get_layer("top_bn"), base_m.get_layer("top_activation")]
    x_pre = keras.applications.efficientnet.preprocess_input(tf.cast(rgb_crop_224[None, ...], tf.float32))

    with tf.GradientTape() as tape:
        conv_out = sub_conv(x_pre, training=False)
        tape.watch(conv_out)
        z = conv_out
        for lyr in tail_base + head_layers:
            z = lyr(z, training=False)
        score = z[:, cls_idx]

    grads = tape.gradient(score, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1)).numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def render_gradcam_overlay(rgb_crop_224: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Gabungkan peta panas Grad-CAM (colormap JET) ke citra masked-polygon crop 224x224."""
    cam_resized = cv2.resize(cam, (224, 224))
    heat_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb_crop_224, 0.58, heat_rgb, 0.42, 0)
