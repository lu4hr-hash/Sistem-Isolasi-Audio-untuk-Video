"""Kriteria 1b: Analisis kualitas visual video (ketajaman, exposure, kontras, noise, kompresi)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.analyzers.video_technical import SampledVideoData, sample_video_frames
from app.schemas import VideoQualityReport


def _estimate_immerkaer_noise(gray: np.ndarray) -> float:
    """Estimator noise visual Immerkær (standar CV cepat untuk deviasi noise Gaussian)."""
    h, w = gray.shape
    if h < 4 or w < 4:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kernel)
    sigma = float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))
    return sigma


def _estimate_blockiness(gray: np.ndarray) -> float:
    """Mengukur rasio artefak blok kompresi DCT 8x8."""
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0
    arr = gray.astype(np.float32)
    dx = np.abs(np.diff(arr, axis=1))
    dy = np.abs(np.diff(arr, axis=0))

    bx_mask = (np.arange(dx.shape[1]) % 8) == 7
    by_mask = (np.arange(dy.shape[0]) % 8) == 7

    boundary_grad = float(
        0.5 * (np.mean(dx[:, bx_mask]) + np.mean(dy[by_mask, :]))
    )
    interior_grad = float(
        0.5 * (np.mean(dx[:, ~bx_mask]) + np.mean(dy[~by_mask, :]))
    )
    ratio = boundary_grad / max(interior_grad, 1e-3)
    return max(0.0, ratio - 1.0)


def analyze_video_quality(source: Path | SampledVideoData) -> VideoQualityReport:
    """Menganalisis metrik kualitas video dan menyusun skor serta rekomendasi."""
    sampled = (
        source if isinstance(source, SampledVideoData) else sample_video_frames(source)
    )
    meta = sampled.metadata
    frames = sampled.frames_bgr

    if not frames:
        raise ValueError("Tidak ada frame video yang dapat dianalisis kualitasnya.")

    sharpness_vals: list[float] = []
    brightness_vals: list[float] = []
    underexp_vals: list[float] = []
    overexp_vals: list[float] = []
    contrast_vals: list[float] = []
    dyn_range_vals: list[float] = []
    noise_vals: list[float] = []
    block_vals: list[float] = []

    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_vals.append(lap_var)
        brightness_vals.append(float(np.mean(gray)))
        underexp_vals.append(float(np.mean(gray < 20)))
        overexp_vals.append(float(np.mean(gray > 240)))
        contrast_vals.append(float(np.std(gray)))
        p95, p5 = np.percentile(gray, [95, 5])
        dyn_range_vals.append(float(p95 - p5))
        noise_vals.append(_estimate_immerkaer_noise(gray))
        block_vals.append(_estimate_blockiness(gray))

    sharp_med = float(np.median(sharpness_vals))
    blur_ratio = float(np.mean([v < 55.0 for v in sharpness_vals]))
    bright_mean = float(np.mean(brightness_vals))
    under_ratio = float(np.mean(underexp_vals))
    over_ratio = float(np.mean(overexp_vals))
    contrast_mean = float(np.mean(contrast_vals))
    dyn_mean = float(np.mean(dyn_range_vals))
    noise_mean = float(np.mean(noise_vals))
    block_mean = float(np.mean(block_vals))

    pixels_per_sec = max(1.0, meta.width * meta.height * max(meta.fps, 1.0))
    bppf = (meta.video_bitrate_kbps * 1000.0) / pixels_per_sec

    # Normalisasi sub-skor 0..100
    sharp_score = float(np.clip((np.log1p(sharp_med) / np.log1p(650.0)) * 100.0, 0.0, 100.0))
    res_score = float(np.clip((min(meta.width, 1920) / 1920.0) * 60.0 + (min(meta.height, 1080) / 1080.0) * 40.0, 15.0, 100.0))
    exposure_penalty = (under_ratio + over_ratio) * 120.0 + abs(bright_mean - 125.0) * 0.25
    exposure_score = float(np.clip(100.0 - exposure_penalty, 10.0, 100.0))
    contrast_score = float(np.clip((contrast_mean / 58.0) * 70.0 + (dyn_mean / 195.0) * 30.0, 10.0, 100.0))
    noise_score = float(np.clip(100.0 - max(0.0, noise_mean - 2.0) * 4.5, 15.0, 100.0))
    comp_score = float(np.clip(100.0 - block_mean * 90.0, 20.0, 100.0))

    overall = (
        0.28 * sharp_score
        + 0.22 * res_score
        + 0.18 * exposure_score
        + 0.14 * contrast_score
        + 0.10 * noise_score
        + 0.08 * comp_score
    )
    overall = round(float(np.clip(overall, 0.0, 100.0)), 2)

    if overall >= 82.0:
        grade = "Sangat Baik"
    elif overall >= 65.0:
        grade = "Baik"
    elif overall >= 45.0:
        grade = "Cukup"
    else:
        grade = "Perlu Perbaikan"

    diagnostics: list[str] = []
    if meta.height >= 1080:
        diagnostics.append(f"Resolusi tinggi ({meta.width}x{meta.height}, {meta.fps} fps).")
    elif meta.height >= 720:
        diagnostics.append(f"Resolusi HD standar ({meta.width}x{meta.height}, {meta.fps} fps).")
    else:
        diagnostics.append(f"Resolusi relatif rendah ({meta.width}x{meta.height}), detail visual terbatas.")

    if blur_ratio > 0.35:
        diagnostics.append(f"Terdeteksi frame kurang tajam/blur pada {blur_ratio * 100:.0f}% durasi.")
    else:
        diagnostics.append("Ketajaman visual terjaga baik di sebagian besar durasi.")

    if under_ratio > 0.25:
        diagnostics.append("Video cenderung gelap / underexposed pada beberapa area.")
    elif over_ratio > 0.20:
        diagnostics.append("Terdapat area sorotan terlalu terang / overexposed.")
    else:
        diagnostics.append("Pencahayaan dan eksposur seimbang.")

    if noise_mean > 8.5:
        diagnostics.append(f"Noise visual/grain cukup terlihat (sigma={noise_mean:.1f}).")
    if block_mean > 0.25:
        diagnostics.append("Terdeteksi artefak blok kompresi bitrate rendah.")

    return VideoQualityReport(
        overall_score=overall,
        quality_grade=grade,
        sharpness_score=round(sharp_score, 2),
        blur_ratio=round(blur_ratio, 4),
        brightness_mean=round(bright_mean, 2),
        underexposed_ratio=round(under_ratio, 4),
        overexposed_ratio=round(over_ratio, 4),
        contrast_rms=round(contrast_mean, 2),
        dynamic_range=round(dyn_mean, 2),
        visual_noise_sigma=round(noise_mean, 3),
        compression_blockiness=round(block_mean, 4),
        bits_per_pixel_per_frame=round(bppf, 5),
        diagnostics=diagnostics,
    )
