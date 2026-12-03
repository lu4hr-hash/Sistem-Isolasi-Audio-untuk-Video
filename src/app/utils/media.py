"""Utilitas FFprobe dan FFmpeg untuk pembacaan, ekstraksi, dan remuxing media."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class MediaMetadata:
    container_format: str
    duration_seconds: float
    file_size_mb: float
    overall_bitrate_kbps: float
    width: int
    height: int
    aspect_ratio: str
    fps: float
    total_frames: int
    video_codec: str
    pixel_format: str
    video_bitrate_kbps: float
    has_audio_stream: bool
    audio_codec: str | None
    audio_sample_rate_hz: int | None
    audio_channels: int | None


def _ensure_binary(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(
            f"Binary '{name}' tidak ditemukan di PATH. Pastikan FFmpeg/FFprobe terpasang."
        )
    return found


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        den = float(den_s)
        return float(num_s) / den if den != 0 else 0.0
    return float(rate_str)


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"


def probe_media(video_path: Path) -> MediaMetadata:
    """Mengambil metadata teknis lengkap dari file video menggunakan ffprobe."""
    ffprobe = _ensure_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data: dict[str, Any] = json.loads(res.stdout)

    fmt = data.get("format", {})
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if v_stream is None:
        raise ValueError(f"File '{video_path.name}' tidak memiliki stream video.")

    duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    size_bytes = float(fmt.get("size") or video_path.stat().st_size)
    overall_bps = float(fmt.get("bit_rate") or 0.0)

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    gcd = math.gcd(width, height) if width > 0 and height > 0 else 1
    aspect_ratio = f"{width // gcd}:{height // gcd}" if gcd else "0:0"

    fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate"))
    nb_frames_raw = v_stream.get("nb_frames")
    total_frames = (
        int(nb_frames_raw)
        if nb_frames_raw and str(nb_frames_raw).isdigit()
        else int(round(duration * fps))
    )

    v_bps = float(v_stream.get("bit_rate") or 0.0)
    if v_bps <= 0 and overall_bps > 0:
        v_bps = overall_bps

    return MediaMetadata(
        container_format=str(fmt.get("format_name") or video_path.suffix.lstrip(".")),
        duration_seconds=round(duration, 4),
        file_size_mb=round(size_bytes / (1024 * 1024), 4),
        overall_bitrate_kbps=round(overall_bps / 1000.0, 2),
        width=width,
        height=height,
        aspect_ratio=aspect_ratio,
        fps=round(fps, 3),
        total_frames=total_frames,
        video_codec=str(v_stream.get("codec_name") or "unknown"),
        pixel_format=str(v_stream.get("pix_fmt") or "unknown"),
        video_bitrate_kbps=round(v_bps / 1000.0, 2),
        has_audio_stream=a_stream is not None,
        audio_codec=str(a_stream.get("codec_name")) if a_stream else None,
        audio_sample_rate_hz=(
            int(a_stream["sample_rate"])
            if a_stream and a_stream.get("sample_rate")
            else None
        ),
        audio_channels=(
            int(a_stream["channels"]) if a_stream and a_stream.get("channels") else None
        ),
    )


def extract_audio_to_wav(
    input_media: Path,
    output_wav: Path,
    sample_rate: int = 44100,
    channels: int = 2,
) -> Path:
    """Mengekstrak atau mengkonversi audio menjadi PCM WAV float32/pcm_s24le."""
    ffmpeg = _ensure_binary("ffmpeg")
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_media),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Gagal mengekstrak audio dari {input_media.name}: {proc.stderr.strip()}"
        )
    return output_wav


def load_audio_array(
    wav_path: Path,
    target_sr: int | None = None,
    mono: bool = False,
) -> tuple[np.ndarray, int]:
    """Membaca file audio WAV menjadi array float32 (samples,) atau (samples, channels)."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if mono:
        audio = np.mean(audio, axis=1, keepdims=False)
    if target_sr is not None and sr != target_sr:
        import librosa

        if audio.ndim == 1:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        else:
            ch_list = [
                librosa.resample(audio[:, ch], orig_sr=sr, target_sr=target_sr)
                for ch in range(audio.shape[1])
            ]
            audio = np.stack(ch_list, axis=1)
        sr = target_sr
    return audio.astype(np.float32), sr


def save_audio_wav(wav_path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Menyimpan array audio float32 ke file WAV dengan proteksi clipping."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 0.99:
        arr = arr * (0.98 / peak)
    sf.write(str(wav_path), arr, sample_rate, subtype="PCM_16")
    return wav_path


def remux_video_with_clean_audio(
    original_video: Path,
    clean_audio_wav: Path,
    output_video: Path,
) -> Path:
    """Menggabungkan stream video asli dengan audio bersih bebas noise dan suara ganda."""
    ffmpeg = _ensure_binary("ffmpeg")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(original_video),
        "-i",
        str(clean_audio_wav),
        "-c:v",
        "copy",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(output_video),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Gagal menggabungkan audio bersih ke video: {proc.stderr.strip()}"
        )
    return output_video
