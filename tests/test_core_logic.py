"""Unit test untuk logika inti Open-Set Gate, crop 224x224, resolver bobot, dan data benchmark."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from src.benchmark_data import (
    ABLATION_ROWS,
    BIO_ORDER,
    CLASS_DISTRIBUTION_ROWS,
    CLASS_NAMES,
    DATASET_AUDIT,
    EFF_CLASSES,
    ORDINAL_ERROR_ROWS,
    PER_CLASS_F1,
    get_benchmark_dataframes,
)
from src.inference import (
    IM_BANANA_IDX,
    IM_COMPETE_IDS,
    box_metrics,
    coco_ban_match,
    imgnet_gate_ok,
    letterbox_square,
    prep_crop_shape,
)
from src.live_camera import (
    DEFAULT_STUN_URLS,
    LiveBananaProcessor,
    build_media_constraints,
    build_rtc_configuration,
    downscale_rgb_frame,
)
from src.weights import download_weight_from_source, extract_gdrive_id, resolve_local_weights


class TestThemeHtmlSanitizer(unittest.TestCase):
    def test_compact_html_strips_indentation_and_blank_lines(self) -> None:
        from src.theme import compact_html

        raw = """
        <div class="banana-metric-grid">
            <div class="banana-metric-card">A</div>

            <div class="banana-metric-card">B</div>
        </div>
        """
        cleaned = compact_html(raw)
        self.assertNotIn("\n\n", cleaned)
        for line in cleaned.splitlines():
            self.assertFalse(line.startswith(" "), f"Unexpected leading space: {line!r}")


class TestBenchmarkData(unittest.TestCase):
    def test_polygon_totals_match_audit(self) -> None:
        total = sum(int(row["Poligon"]) for row in CLASS_DISTRIBUTION_ROWS)
        self.assertEqual(total, DATASET_AUDIT["total_polygons"])
        self.assertEqual(len(CLASS_NAMES), 4)
        self.assertEqual(len(EFF_CLASSES), 5)

    def test_all_bio_phases_present_in_f1(self) -> None:
        for phase in BIO_ORDER:
            self.assertIn(phase, PER_CLASS_F1)
            self.assertGreater(PER_CLASS_F1[phase]["YOLO26s-seg"], 0.0)
            self.assertGreater(PER_CLASS_F1[phase]["TF-EfficientNetB0"], 0.0)

    def test_dataframes_non_empty(self) -> None:
        dfs = get_benchmark_dataframes()
        self.assertEqual(len(dfs["ablation"]), len(ABLATION_ROWS))
        self.assertEqual(len(dfs["ordinal"]), len(ORDINAL_ERROR_ROWS))
        self.assertEqual(len(dfs["members"]), 5)


class TestWeightResolver(unittest.TestCase):
    def test_extract_gdrive_id_variants(self) -> None:
        sample_id = "1K_Yh21gl62RacHuJaCvV7mVxXf5i0eIt"
        self.assertEqual(extract_gdrive_id(sample_id), sample_id)
        self.assertEqual(
            extract_gdrive_id(f"https://drive.google.com/file/d/{sample_id}/view?usp=sharing"),
            sample_id,
        )
        self.assertEqual(
            extract_gdrive_id(f"https://drive.google.com/open?id={sample_id}"),
            sample_id,
        )
        self.assertIsNone(extract_gdrive_id("https://example.com/model.pt"))
        self.assertIsNone(extract_gdrive_id(""))

    def test_resolve_local_weights_rejects_html_and_accepts_binary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = root / "weights"
            weights_dir.mkdir(parents=True, exist_ok=True)

            # File HTML palsu harus ditolak meskipun ukurannya besar.
            fake_html = weights_dir / "best.pt"
            fake_html.write_bytes(b"<!DOCTYPE html>" + b"x" * 150_000)
            res_invalid = resolve_local_weights(root)
            self.assertIsNone(res_invalid.yolo_path)

            # File biner >= 100KB harus ditemukan.
            fake_html.write_bytes(b"\x80\x04\x95" + b"\x00" * 150_000)
            eff_file = weights_dir / "tf_efficientnetb0_5cls_v3_best.keras"
            eff_file.write_bytes(b"PK\x03\x04" + b"\x00" * 150_000)
            res_valid = resolve_local_weights(root)
            self.assertEqual(res_valid.yolo_path, fake_html)
            self.assertEqual(res_valid.effnet_path, eff_file)

    def test_download_weight_from_gdrive_does_not_pass_fuzzy_kwarg(self) -> None:
        calls: list[tuple[str, str, bool]] = []

        def fake_download(url: str, output: str, quiet: bool = False) -> str:
            calls.append((url, output, quiet))
            Path(output).write_bytes(b"\x80\x04\x95" + b"\x00" * 150_000)
            return output

        fake_gdown = types.SimpleNamespace(download=fake_download)
        prev = sys.modules.get("gdown")
        sys.modules["gdown"] = fake_gdown
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "best.pt"
                sample_id = "1toT_v_6u7xYEyFeglqrYcLxkR0TLKFiu"
                saved = download_weight_from_source(sample_id, dest)
                self.assertEqual(saved, dest)
                self.assertTrue(dest.is_file())
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][0], f"https://drive.google.com/uc?id={sample_id}")
                self.assertTrue(calls[0][2])
        finally:
            if prev is None:
                sys.modules.pop("gdown", None)
            else:
                sys.modules["gdown"] = prev


class TestOpenSetGatesAndPreprocessing(unittest.TestCase):
    def test_box_metrics_exact_overlap(self) -> None:
        b = np.array([10.0, 20.0, 110.0, 120.0])
        ioa, iou, ratio = box_metrics(b, b)
        self.assertAlmostEqual(ioa, 1.0, places=5)
        self.assertAlmostEqual(iou, 1.0, places=5)
        self.assertAlmostEqual(ratio, 1.0, places=5)

    def test_coco_gate_accepts_matching_banana_and_blocks_competitor(self) -> None:
        box = np.array([10.0, 10.0, 110.0, 60.0])
        cb_ban = np.array([[12.0, 10.0, 108.0, 58.0]])
        cc_ban = np.array([0.60])
        empty_b, empty_c = np.zeros((0, 4)), np.zeros((0,))
        self.assertTrue(coco_ban_match(box, "Ripe", 0.72, 2.0, cb_ban, cc_ban, empty_b, empty_c))

        cb_oth = np.array([[10.0, 10.0, 110.0, 60.0]])
        cc_oth = np.array([0.85])
        self.assertFalse(coco_ban_match(box, "Ripe", 0.72, 2.0, cb_ban, cc_ban, cb_oth, cc_oth))

    def test_coco_gate_preserves_dark_overripe_elongated_banana(self) -> None:
        box = np.array([10.0, 10.0, 150.0, 60.0])
        empty_b, empty_c = np.zeros((0, 4)), np.zeros((0,))
        self.assertTrue(coco_ban_match(box, "Overripe", 0.65, 2.4, empty_b, empty_c, empty_b, empty_c))
        self.assertFalse(coco_ban_match(box, "Ripe", 0.65, 2.4, empty_b, empty_c, empty_b, empty_c))

    def test_imagenet_gate_accepts_banana_and_rejects_competitor(self) -> None:
        im_ok = np.full(1000, 1e-5, dtype=np.float32)
        im_ok[IM_BANANA_IDX] = 0.42
        self.assertTrue(imgnet_gate_ok("Ripe", 0.94, 2.1, im_ok, im_ok))

        im_orange = np.full(1000, 1e-5, dtype=np.float32)
        im_orange[IM_COMPETE_IDS[0]] = 0.85
        im_orange[IM_BANANA_IDX] = 0.001
        self.assertFalse(imgnet_gate_ok("Ripe", 0.94, 2.1, im_orange, im_orange))
        self.assertFalse(imgnet_gate_ok("Non-Banana", 0.15, 2.1, im_ok, im_ok))

    def test_prep_crop_shape_returns_224_with_gray_padding(self) -> None:
        rgb = np.full((200, 300, 3), 240, dtype=np.uint8)
        poly = np.array([[50, 60], [220, 60], [220, 120], [50, 120]], dtype=np.float32)
        crop, elongation = prep_crop_shape(rgb, np.array([40, 50, 230, 130]), poly)
        self.assertEqual(crop.shape, (224, 224, 3))
        self.assertGreater(elongation, 2.0)
        # Sudut kanvas letterbox harus abu-abu 114 sesuai kontrak notebook.
        self.assertTrue(np.all(crop[0, 0] == 114))

    def test_letterbox_square_handles_rectangular_input(self) -> None:
        rect = np.full((80, 160, 3), 200, dtype=np.uint8)
        out = letterbox_square(rect, size=224)
        self.assertEqual(out.shape, (224, 224, 3))
        self.assertTrue(np.all(out[0, 0] == 114))


class TestLiveCameraUtilities(unittest.TestCase):
    def test_rtc_configuration_default_and_turn_override(self) -> None:
        cfg_default = build_rtc_configuration({})
        self.assertEqual(len(cfg_default["iceServers"]), 1)
        self.assertEqual(cfg_default["iceServers"][0]["urls"], DEFAULT_STUN_URLS)

        cfg_turn = build_rtc_configuration(
            {
                "WEBRTC_TURN_URL": "turn:turn.example.com:3478",
                "WEBRTC_TURN_USERNAME": "demo",
                "WEBRTC_TURN_CREDENTIAL": "secret",
            }
        )
        self.assertEqual(len(cfg_turn["iceServers"]), 2)
        self.assertEqual(cfg_turn["iceServers"][1]["username"], "demo")

    def test_media_constraints_facing_mode_sanitization(self) -> None:
        back = build_media_constraints("environment")
        front = build_media_constraints("user")
        fallback = build_media_constraints("invalid")
        self.assertEqual(back["video"]["facingMode"]["ideal"], "environment")
        self.assertEqual(front["video"]["facingMode"]["ideal"], "user")
        self.assertEqual(fallback["video"]["facingMode"]["ideal"], "environment")
        self.assertFalse(back["audio"])

    def test_downscale_rgb_frame_caps_width_at_640(self) -> None:
        wide = np.zeros((720, 1280, 3), dtype=np.uint8)
        small = downscale_rgb_frame(wide, max_width=640)
        self.assertEqual(small.shape, (360, 640, 3))

        already_small = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(downscale_rgb_frame(already_small, max_width=640).shape, (240, 320, 3))

    def test_live_processor_returns_raw_frame_when_unconfigured(self) -> None:
        proc = LiveBananaProcessor()
        frame = np.full((120, 160, 3), 80, dtype=np.uint8)
        out = proc.process_rgb_array(frame)
        self.assertEqual(out.shape, frame.shape)
        rep, err, count = proc.get_snapshot()
        self.assertIsNone(rep)
        self.assertIsNone(err)
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
