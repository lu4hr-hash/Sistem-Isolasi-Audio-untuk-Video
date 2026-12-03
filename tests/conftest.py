"""Fixture media sintetis untuk pengujian end-to-end tanpa dependensi file eksternal."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf
from scipy import signal


def synthesize_harmonic_voice(
    duration_sec: float,
    sr: int,
    f0_hz: float = 135.0,
    syllable_rate_hz: float = 3.5,
    active_intervals: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Menghasilkan sinyal suara ucapan sintetis berbasis pulsa glottal + filter formant."""
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr
    # Vibrato/intonasi alami agar F0 tidak datar
    f0_t = f0_hz * (1.0 + 0.06 * np.sin(2.0 * np.pi * 1.4 * t))
    phase = 2.0 * np.pi * np.cumsum(f0_t) / sr

    glottal = np.zeros_like(t)
    for k in range(1, 14):
        glottal += (1.0 / (k**1.15)) * np.sin(k * phase)
    glottal /= np.max(np.abs(glottal)) + 1e-6

    # Filter formant sederhana di sekitar 550 Hz dan 1550 Hz
    sos1 = signal.butter(2, [420.0 / (sr * 0.5), 720.0 / (sr * 0.5)], btype="bandpass", output="sos")
    sos2 = signal.butter(2, [1350.0 / (sr * 0.5), 1850.0 / (sr * 0.5)], btype="bandpass", output="sos")
    voice = 0.65 * signal.sosfilt(sos1, glottal) + 0.35 * signal.sosfilt(sos2, glottal) + 0.15 * glottal

    # Amplop silabis (jeda antar suku kata)
    syll = np.maximum(0.0, np.sin(2.0 * np.pi * syllable_rate_hz * t)) ** 0.7
    gate = np.zeros_like(t)
    if active_intervals is None:
        gate[:] = 1.0
    else:
        for s0, s1 in active_intervals:
            i0, i1 = int(s0 * sr), min(len(t), int(s1 * sr))
            gate[i0:i1] = 1.0
            # Fade 20ms
            fade = min(int(0.02 * sr), (i1 - i0) // 4)
            if fade > 1:
                gate[i0 : i0 + fade] = np.linspace(0, 1, fade)
                gate[i1 - fade : i1] = np.linspace(1, 0, fade)

    out = voice * syll * gate
    out = out / (np.max(np.abs(out)) + 1e-6) * 0.45
    return out.astype(np.float32)


def synthesize_music_track(duration_sec: float, sr: int) -> np.ndarray:
    """Menghasilkan musik latar harmonik + ketukan ritmis 120 BPM."""
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr
    # Akor C mayor berkesinambungan (261.6, 329.6, 392.0 Hz)
    pad = (
        0.35 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.28 * np.sin(2.0 * np.pi * 329.63 * t)
        + 0.25 * np.sin(2.0 * np.pi * 392.00 * t)
        + 0.30 * np.sin(2.0 * np.pi * 130.81 * t)
    )
    # Ketukan kick setiap 0.5 detik (120 BPM)
    beat_phase = t % 0.5
    kick = np.exp(-beat_phase * 22.0) * np.sin(2.0 * np.pi * 65.0 * beat_phase) * 0.45
    music = (pad * 0.22 + kick * 0.45).astype(np.float32)
    return music


def synthesize_game_sfx(duration_sec: float, sr: int) -> np.ndarray:
    """Menghasilkan efek suara game transien (laser/impact burst)."""
    n = int(duration_sec * sr)
    sfx = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(123)
    for t_hit in (2.4, 2.85, 5.35):
        idx = int(t_hit * sr)
        burst_len = min(int(0.18 * sr), n - idx)
        if burst_len > 10:
            bt = np.arange(burst_len, dtype=np.float32) / sr
            sweep = np.sin(2.0 * np.pi * (1800.0 - 1200.0 * bt / 0.18) * bt)
            crack = rng.normal(0, 0.35, burst_len)
            env = np.exp(-bt * 24.0)
            sfx[idx : idx + burst_len] += ((0.65 * sweep + 0.35 * crack) * env * 0.55).astype(np.float32)
    return sfx


@pytest.fixture()
def synthetic_media_bundle(tmp_path: Path) -> dict[str, Path]:
    """Membuat video MP4 (dengan webcam & motion) + audio bertumpuk/noise + rekaman referensi."""
    sr = 44100
    duration = 6.0
    fps = 24
    w, h = 640, 360

    # 1. Buat rekaman referensi suara pengguna (bersih)
    user_ref_mono = synthesize_harmonic_voice(
        duration_sec=2.6,
        sr=sr,
        f0_hz=138.0,
        syllable_rate_hz=3.4,
        active_intervals=[(0.15, 2.4)],
    )
    user_ref_wav = tmp_path / "user_reference_voice.wav"
    sf.write(str(user_ref_wav), user_ref_mono, sr, subtype="PCM_16")

    # 2. Buat audio video campuran: suara pengguna + gema ganda (110ms) + musik + game + hum 50Hz + hiss
    user_in_video = synthesize_harmonic_voice(
        duration_sec=duration,
        sr=sr,
        f0_hz=138.0,
        syllable_rate_hz=3.4,
        active_intervals=[(0.4, 2.2), (3.4, 5.1)],
    )
    delay_samples = int(0.110 * sr)
    echo_copy = np.zeros_like(user_in_video)
    echo_copy[delay_samples:] = 0.58 * user_in_video[:-delay_samples]
    doubled_user = user_in_video + echo_copy

    music = synthesize_music_track(duration, sr) * 0.45
    game = synthesize_game_sfx(duration, sr)
    t = np.arange(int(duration * sr), dtype=np.float32) / sr
    rng = np.random.default_rng(7)
    noise = (0.04 * np.sin(2.0 * np.pi * 50.0 * t) + rng.normal(0, 0.025, len(t))).astype(np.float32)

    mixed_mono = doubled_user + music + game + noise
    mixed_mono = np.clip(mixed_mono, -0.95, 0.95).astype(np.float32)
    mixed_stereo = np.stack([mixed_mono, mixed_mono], axis=1)

    mixed_wav = tmp_path / "mixed_video_audio.wav"
    sf.write(str(mixed_wav), mixed_stereo, sr, subtype="PCM_16")

    # 3. Buat frame video dengan palet biru/oranye bergerak + kotak webcam di kanan bawah
    silent_avi = tmp_path / "silent_video.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(silent_avi), fourcc, float(fps), (w, h))

    total_frames = int(duration * fps)
    for i in range(total_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # Latar gameplay biru gelap gradasi
        frame[:, :] = (115, 52, 22)  # BGR
        # Scene switch di detik ke-3 agar scene_cut terdeteksi
        if i >= total_frames // 2:
            frame[:, :] = (45, 95, 130)

        # Objek game bergerak cepat
        cx = int(80 + ((i * 9) % (w - 160)))
        cy = int(120 + 60 * np.sin(i * 0.25))
        cv2.circle(frame, (cx, cy), 34, (30, 190, 245), -1)
        cv2.rectangle(frame, (40, 20), (200, 48), (220, 220, 220), -1)

        # Kotak webcam overlay di kanan bawah
        cv2.rectangle(frame, (470, 230), (625, 345), (35, 35, 42), -1)
        cv2.rectangle(frame, (470, 230), (625, 345), (240, 180, 60), 2)
        # Wajah sintetis kecil bergerak di dalam webcam
        fx = 548 + int(4 * np.sin(i * 0.3))
        fy = 285
        cv2.circle(frame, (fx, fy), 24, (140, 175, 215), -1)
        cv2.circle(frame, (fx - 8, fy - 5), 3, (30, 30, 30), -1)
        cv2.circle(frame, (fx + 8, fy - 5), 3, (30, 30, 30), -1)
        cv2.ellipse(frame, (fx, fy + 8), (8, 4), 0, 0, 180, (60, 60, 120), 2)
        writer.write(frame)
    writer.release()

    final_mp4 = tmp_path / "sample_gameplay_with_user.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(silent_avi),
            "-i",
            str(mixed_wav),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(final_mp4),
        ],
        capture_output=True,
        check=True,
    )

    return {
        "video": final_mp4,
        "user_audio": user_ref_wav,
    }
