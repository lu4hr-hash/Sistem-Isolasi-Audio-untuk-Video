"""Kriteria 1a & 1c: Analisis teknis video, scene cut, gerakan, dan durasi."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.schemas import VideoTechnicalReport
from app.utils.media import MediaMetadata, format_duration, probe_media


@dataclass
class SampledVideoData:
    """Cache frame tersampel agar seluruh analyzer video membaca file hanya satu kali."""

    video_path: Path
    metadata: MediaMetadata
    frames_bgr: list[np.ndarray]
    timestamps: list[float]


def sample_video_frames(
    video_path: Path,
    sample_fps: float = 2.0,
    max_frames: int = 120,
    resize_max_width: int = 640,
) -> SampledVideoData:
    """Membaca video satu kali dan mengambil sampel frame terdistribusi merata."""
    meta = probe_media(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV gagal membuka file video: {video_path}")

    frames: list[np.ndarray] = []
    timestamps: list[float] = []

    try:
        duration = max(meta.duration_seconds, 0.1)
        native_fps = meta.fps if meta.fps > 0 else 25.0
        total_est = max(1, meta.total_frames or int(duration * native_fps))
        desired_count = min(max_frames, max(4, int(round(duration * sample_fps))))

        if total_est <= desired_count:
            step = 1
        else:
            step = max(1, total_est // desired_count)

        frame_idx = 0
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                h, w = frame.shape[:2]
                if w > resize_max_width and w > 0:
                    scale = resize_max_width / float(w)
                    frame = cv2.resize(
                        frame,
                        (resize_max_width, max(1, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                t_sec = frame_idx / native_fps
                frames.append(frame)
                timestamps.append(round(t_sec, 3))
            frame_idx += 1
    finally:
        cap.release()

    return SampledVideoData(
        video_path=video_path,
        metadata=meta,
        frames_bgr=frames,
        timestamps=timestamps,
    )


def analyze_video_technical(
    source: Path | SampledVideoData,
    sample_fps: float = 2.0,
    max_frames: int = 120,
) -> VideoTechnicalReport:
    """Menganalisis parameter teknis video, durasi aktif/statis, gerakan, dan scene cut."""
    sampled = (
        source
        if isinstance(source, SampledVideoData)
        else sample_video_frames(source, sample_fps=sample_fps, max_frames=max_frames)
    )
    meta = sampled.metadata
    frames = sampled.frames_bgr
    times = sampled.timestamps

    scene_cuts: list[float] = []
    motion_timeline: list[dict[str, float]] = []
    motion_scores: list[float] = []

    prev_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    last_cut_t = -10.0

    for frame, t_sec in zip(frames, times):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

        if prev_gray is not None and prev_hist is not None:
            diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
            # Skala 0..100 (diff 25/255 sudah termasuk gerakan sangat tinggi)
            motion_val = float(np.clip((diff / 30.0) * 100.0, 0.0, 100.0))
            motion_scores.append(motion_val)
            motion_timeline.append({"t": round(t_sec, 2), "motion": round(motion_val, 2)})

            bhatt = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if (bhatt > 0.36 or diff > 32.0) and (t_sec - last_cut_t >= 0.7):
                scene_cuts.append(round(t_sec, 2))
                last_cut_t = t_sec
        else:
            motion_timeline.append({"t": round(t_sec, 2), "motion": 0.0})

        prev_gray = gray
        prev_hist = hist

    mean_motion = float(np.mean(motion_scores)) if motion_scores else 0.0
    active_ratio = (
        float(np.mean([m >= 3.5 for m in motion_scores])) if motion_scores else 0.0
    )
    active_sec = round(meta.duration_seconds * active_ratio, 3)
    static_sec = round(max(0.0, meta.duration_seconds - active_sec), 3)

    return VideoTechnicalReport(
        file_name=sampled.video_path.name,
        container_format=meta.container_format,
        file_size_mb=meta.file_size_mb,
        width=meta.width,
        height=meta.height,
        aspect_ratio=meta.aspect_ratio,
        fps=meta.fps,
        total_frames=meta.total_frames,
        video_codec=meta.video_codec,
        pixel_format=meta.pixel_format,
        video_bitrate_kbps=meta.video_bitrate_kbps,
        has_audio_stream=meta.has_audio_stream,
        audio_codec=meta.audio_codec,
        audio_sample_rate_hz=meta.audio_sample_rate_hz,
        audio_channels=meta.audio_channels,
        duration_seconds=meta.duration_seconds,
        duration_formatted=format_duration(meta.duration_seconds),
        active_visual_seconds=active_sec,
        static_visual_seconds=static_sec,
        active_visual_ratio=round(active_ratio, 4),
        scene_cut_timestamps=scene_cuts,
        motion_timeline=motion_timeline,
        mean_motion_score=round(mean_motion, 2),
    )
