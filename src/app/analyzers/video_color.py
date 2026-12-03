"""Kriteria 1d: Analisis palet warna dominan, temperatur, saturasi, dan timeline warna."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from app.analyzers.video_technical import SampledVideoData, sample_video_frames
from app.schemas import DominantColorItem, VideoColorReport


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}".upper()


def _name_color_indonesian(rgb: tuple[int, int, int]) -> str:
    pixel = np.uint8([[[rgb[2], rgb[1], rgb[0]]]])
    h, s, v = [int(x) for x in cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]]

    if v < 38:
        return "Hitam Pekat"
    if v > 220 and s < 28:
        return "Putih Bersih"
    if s < 35:
        if v < 95:
            return "Abu-abu Gelap"
        if v < 175:
            return "Abu-abu Netral"
        return "Abu-abu Terang"

    # Hue di OpenCV: 0..179 (mewakili 0..360 derajat / 2)
    tone = "Gelap" if v < 95 else ("Cerah" if v > 180 and s > 130 else "")
    if h < 8 or h >= 170:
        base = "Merah"
    elif h < 20:
        base = "Oranye"
    elif h < 34:
        base = "Kuning"
    elif h < 78:
        base = "Hijau"
    elif h < 100:
        base = "Tosca / Cyan"
    elif h < 130:
        base = "Biru"
    elif h < 152:
        base = "Ungu"
    else:
        base = "Magenta / Merah Muda"

    return f"{base} {tone}".strip()


def analyze_video_color(source: Path | SampledVideoData) -> VideoColorReport:
    """Mengekstrak palet warna dominan (K-Means), temperatur warna, saturasi, dan timeline."""
    sampled = (
        source if isinstance(source, SampledVideoData) else sample_video_frames(source)
    )
    frames = sampled.frames_bgr
    times = sampled.timestamps

    if not frames:
        raise ValueError("Tidak ada frame video untuk analisis warna.")

    pixel_batches: list[np.ndarray] = []
    rgb_means: list[np.ndarray] = []
    hsv_means: list[np.ndarray] = []
    color_timeline: list[dict[str, float | str]] = []

    for frame, t_sec in zip(frames, times):
        small_bgr = cv2.resize(frame, (80, 45), interpolation=cv2.INTER_AREA)
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        small_hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)

        rgb_means.append(np.mean(small_rgb, axis=(0, 1)))
        hsv_means.append(np.mean(small_hsv, axis=(0, 1)))
        pixel_batches.append(small_rgb.reshape(-1, 3))

        med_rgb = np.median(small_rgb.reshape(-1, 3), axis=0).astype(int)
        color_timeline.append(
            {
                "t": round(t_sec, 2),
                "dominant_hex": _rgb_to_hex((int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2]))),
                "brightness": round(float(np.mean(small_hsv[:, :, 2])), 1),
                "saturation": round(float(np.mean(small_hsv[:, :, 1])), 1),
            }
        )

    all_pixels = np.vstack(pixel_batches).astype(np.float32)
    n_clusters = min(5, max(1, len(np.unique(all_pixels, axis=0))))
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=42,
        batch_size=2048,
        n_init=3,
    )
    labels = kmeans.fit_predict(all_pixels)
    counts = np.bincount(labels, minlength=n_clusters)
    order = np.argsort(-counts)

    total_px = float(len(labels))
    dominant_colors: list[DominantColorItem] = []
    for idx in order:
        center = np.clip(np.round(kmeans.cluster_centers_[idx]), 0, 255).astype(int)
        rgb_tuple = (int(center[0]), int(center[1]), int(center[2]))
        pct = round((counts[idx] / total_px) * 100.0, 2)
        dominant_colors.append(
            DominantColorItem(
                hex_code=_rgb_to_hex(rgb_tuple),
                rgb=list(rgb_tuple),
                percentage=pct,
                color_name=_name_color_indonesian(rgb_tuple),
            )
        )

    mean_rgb = [round(float(x), 2) for x in np.mean(rgb_means, axis=0)]
    mean_hsv = [round(float(x), 2) for x in np.mean(hsv_means, axis=0)]

    warmth_delta = mean_rgb[0] - mean_rgb[2]
    if warmth_delta > 12.0:
        color_temp = "Hangat (Warm)"
    elif warmth_delta < -12.0:
        color_temp = "Sejuk (Cool)"
    else:
        color_temp = "Netral"

    sat_val = mean_hsv[1]
    if sat_val > 125.0:
        sat_level = "Sangat Cerah (Vibrant)"
    elif sat_val > 55.0:
        sat_level = "Natural / Seimbang"
    else:
        sat_level = "Redup / Monokromatik"

    val_mean = mean_hsv[2]
    if val_mean > 165.0:
        bright_mood = "Terang"
    elif val_mean > 80.0:
        bright_mood = "Seimbang"
    else:
        bright_mood = "Gelap / Low-Key"

    top_desc = ", ".join(
        f"{c.color_name} ({c.hex_code}, {c.percentage:.1f}%)" for c in dominant_colors[:3]
    )
    summary = (
        f"Nuansa warna video bernuansa {bright_mood.lower()} dengan temperatur {color_temp.lower()} "
        f"dan saturasi {sat_level.lower()}. Warna utama: {top_desc}."
    )

    return VideoColorReport(
        dominant_colors=dominant_colors,
        mean_rgb=mean_rgb,
        mean_hsv=mean_hsv,
        color_temperature=color_temp,
        saturation_level=sat_level,
        brightness_mood=bright_mood,
        color_timeline=color_timeline,
        summary=summary,
    )
