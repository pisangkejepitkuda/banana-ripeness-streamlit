"""Pencari, pengunduh, dan penyimpan file bobot YOLO26s-seg serta TF-EfficientNetB0."""

from __future__ import annotations

import os
import re
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

MIN_WEIGHT_BYTES = 100_000
GDRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{20,}$")
GDRIVE_URL_PATTERNS = (
    re.compile(r"/file/d/([A-Za-z0-9_-]{20,})"),
    re.compile(r"[?&]id=([A-Za-z0-9_-]{20,})"),
    re.compile(r"/d/([A-Za-z0-9_-]{20,})"),
)


@dataclass(frozen=True)
class WeightResolution:
    yolo_path: Path | None
    effnet_path: Path | None
    yolo_source: str
    effnet_source: str


def get_cache_dir(project_root: Path) -> Path:
    cache_dir = project_root / ".cache_weights"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def extract_gdrive_id(raw_value: str) -> str | None:
    """Ambil Google Drive file ID dari ID mentah atau URL berbagi Google Drive."""
    value = raw_value.strip()
    if not value:
        return None
    if GDRIVE_ID_RE.match(value):
        return value
    if "drive.google.com" in value or "docs.google.com" in value:
        for pattern in GDRIVE_URL_PATTERNS:
            match = pattern.search(value)
            if match:
                return match.group(1)
    return None


def _is_valid_weight_file(path: Path) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size < MIN_WEIGHT_BYTES:
        return False
    # Deteksi halaman HTML kesalahan Google Drive agar tidak dianggap bobot biner valid.
    with path.open("rb") as fh:
        head = fh.read(256).lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        return False
    return True


def _iter_candidate_roots(project_root: Path) -> list[Path]:
    bases = [
        project_root,
        project_root.parent,
        Path.cwd(),
        Path("/content/drive/MyDrive/DeepLearning/UAS"),
        Path("/content/drive/MyDrive/UAS"),
        Path("/content/drive/.shortcut-targets-by-id/1K_Yh21gl62RacHuJaCvV7mVxXf5i0eIt/UAS"),
    ]
    roots: list[Path] = []
    for base in bases:
        for cand in (base / "weights", base / ".cache_weights", base / "YOLO26_Kematangan_Outputs", base):
            if cand not in roots:
                roots.append(cand)
    return roots


def resolve_local_weights(
    project_root: Path,
    extra_yolo: Path | None = None,
    extra_effnet: Path | None = None,
) -> WeightResolution:
    """Cari file bobot best.pt dan tf_efficientnetb0_5cls_v3_best.keras pada jalur lokal."""
    roots = _iter_candidate_roots(project_root)

    yolo_candidates: list[tuple[Path, str]] = []
    if extra_yolo is not None:
        yolo_candidates.append((extra_yolo, "Unggahan / Cache Sesi"))
    env_yolo = os.environ.get("BANANA_YOLO_WEIGHTS", "").strip()
    if env_yolo:
        yolo_candidates.append((Path(env_yolo), "Environment Variable"))
    for root in roots:
        for rel in (
            "best.pt",
            "runs_yolo26s_seg/banana_ripeness_v3_clean/weights/best.pt",
            "runs_yolo26s_seg/banana_ripeness_v2_hardneg/weights/best.pt",
            "runs_yolo26s_seg/banana_ripeness_v1/weights/best.pt",
        ):
            yolo_candidates.append((root / rel, f"Lokal ({root.name})"))

    eff_candidates: list[tuple[Path, str]] = []
    if extra_effnet is not None:
        eff_candidates.append((extra_effnet, "Unggahan / Cache Sesi"))
    env_eff = os.environ.get("BANANA_EFFNET_WEIGHTS", "").strip()
    if env_eff:
        eff_candidates.append((Path(env_eff), "Environment Variable"))
    for root in roots:
        for rel in (
            "tf_efficientnetb0_5cls_v3_best.keras",
            "tf_efficientnetb0_5cls_best.keras",
            "tf_efficientnetb0_best.keras",
        ):
            eff_candidates.append((root / rel, f"Lokal ({root.name})"))

    yolo_found: Path | None = None
    yolo_src = "Belum tersedia"
    for cand, src in yolo_candidates:
        if _is_valid_weight_file(cand):
            yolo_found, yolo_src = cand, src
            break

    eff_found: Path | None = None
    eff_src = "Belum tersedia"
    for cand, src in eff_candidates:
        if _is_valid_weight_file(cand):
            eff_found, eff_src = cand, src
            break

    return WeightResolution(
        yolo_path=yolo_found,
        effnet_path=eff_found,
        yolo_source=yolo_src,
        effnet_source=eff_src,
    )


def read_secret_or_env(secrets: Mapping[str, Any] | None, key: str) -> str:
    """Baca konfigurasi secara aman dari Streamlit secrets atau environment variable."""
    if secrets is not None:
        try:
            if key in secrets:
                return str(secrets[key]).strip()
        except Exception:
            pass
    return os.environ.get(key, "").strip()


def download_weight_from_source(source: str, dest_path: Path) -> Path:
    """Unduh bobot dari Google Drive ID/URL atau tautan HTTPS langsung ke dest_path."""
    cleaned = source.strip()
    if not cleaned:
        raise ValueError("Sumber tautan atau ID Google Drive masih kosong.")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    gdrive_id = extract_gdrive_id(cleaned)
    try:
        if gdrive_id is not None:
            try:
                import gdown
            except ImportError as exc:
                raise RuntimeError("Pustaka gdown belum terpasang. Jalankan pip install gdown.") from exc
            url = f"https://drive.google.com/uc?id={gdrive_id}"
            # Gunakan argumen inti (url, output, quiet) agar kompatibel di semua versi gdown.
            result = gdown.download(url, str(tmp_path), quiet=True)
            if not result or not tmp_path.is_file():
                raise RuntimeError(
                    "Unduhan Google Drive gagal. Pastikan izin file diatur ke Anyone with the link."
                )
        elif cleaned.startswith(("http://", "https://")):
            req = urllib.request.Request(cleaned, headers={"User-Agent": "BananaRipenessStreamlit/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out_fh:
                shutil.copyfileobj(resp, out_fh)
        else:
            raise ValueError(
                "Format sumber tidak dikenali. Masukkan File ID Google Drive atau URL http/https yang valid."
            )

        if not _is_valid_weight_file(tmp_path):
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                "File yang diunduh bukan bobot model yang valid (kemungkinan halaman izin HTML atau ukuran terlalu kecil)."
            )
        tmp_path.replace(dest_path)
        return dest_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def save_uploaded_weight(uploaded_file: Any, target_name: str, cache_dir: Path) -> Path:
    """Simpan file bobot dari st.file_uploader ke direktori cache lokal dengan validasi ukuran."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / target_name
    tmp = dest.with_suffix(dest.suffix + ".part")
    data = uploaded_file.getvalue()
    if len(data) < MIN_WEIGHT_BYTES:
        raise ValueError(
            f"Ukuran file '{target_name}' terlalu kecil ({len(data)} byte). Pastikan Anda mengunggah bobot terlatih yang utuh."
        )
    tmp.write_bytes(data)
    if not _is_valid_weight_file(tmp):
        tmp.unlink(missing_ok=True)
        raise ValueError(f"File '{target_name}' tidak lolos validasi bobot biner.")
    tmp.replace(dest)
    return dest
