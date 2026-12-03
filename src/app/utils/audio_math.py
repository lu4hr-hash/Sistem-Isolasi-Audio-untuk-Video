"""Fungsi matematika sinyal audio (DSP) untuk VAD, SNR, korelasi, dan masking."""

from __future__ import annotations

import numpy as np
from scipy import signal


EPS = 1e-9


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Mengkonversi array audio (N,) atau (N, C) menjadi mono (N,)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.shape[1] == 1:
        return arr[:, 0]
    return np.mean(arr, axis=1, dtype=np.float32)


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Memastikan audio berbentuk 2D (N, 2)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    return arr[:, :2]


def db_from_amp(amp: float) -> float:
    return float(20.0 * np.log10(max(amp, 1e-7)))


def compute_rms_dbfs(mono: np.ndarray) -> float:
    if mono.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(mono)) + EPS))
    return db_from_amp(rms)


def compute_peak_dbfs(mono: np.ndarray) -> float:
    if mono.size == 0:
        return -120.0
    peak = float(np.max(np.abs(mono)))
    return db_from_amp(peak)


def estimate_noise_floor_and_snr(
    mono: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
) -> tuple[float, float]:
    """Memperkirakan noise floor (dBFS) dan SNR (dB) berbasis persentil energi frame."""
    if mono.size == 0:
        return -120.0, 0.0
    hop = max(1, int(sr * frame_ms / 1000.0))
    n_frames = max(1, len(mono) // hop)
    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    frame_rms = np.sqrt(np.mean(np.square(trimmed), axis=1) + EPS)

    noise_rms = float(np.percentile(frame_rms, 12))
    signal_rms = float(np.percentile(frame_rms, 88))
    noise_dbfs = db_from_amp(noise_rms)
    snr_db = max(0.0, db_from_amp(signal_rms) - noise_dbfs)
    return round(noise_dbfs, 2), round(snr_db, 2)


def detect_speech_segments_energy(
    mono: np.ndarray,
    sr: int,
    frame_ms: float = 30.0,
    min_speech_ms: float = 180.0,
    min_silence_ms: float = 200.0,
) -> list[tuple[float, float]]:
    """VAD adaptif berbasis energi band ucapan (100-4000 Hz) + smoothing."""
    if mono.size == 0:
        return []

    # Bandpass fokus pada pita frekuensi suara manusia (90 Hz - 4200 Hz)
    nyq = sr * 0.5
    low = min(90.0 / nyq, 0.45)
    high = min(4200.0 / nyq, 0.95)
    if high > low:
        sos = signal.butter(4, [low, high], btype="bandpass", output="sos")
        filtered = signal.sosfilt(sos, mono)
    else:
        filtered = mono

    hop = max(1, int(sr * frame_ms / 1000.0))
    n_frames = max(1, len(filtered) // hop)
    frames = filtered[: n_frames * hop].reshape(n_frames, hop)
    energies = np.sqrt(np.mean(np.square(frames), axis=1) + EPS)

    floor = float(np.percentile(energies, 15))
    peak = float(np.percentile(energies, 95))
    threshold = max(floor * 2.2, floor + 0.12 * max(0.0, peak - floor), 0.004)

    raw_mask = energies > threshold
    # Morphological closing untuk menjembatani jeda singkat antar kata
    min_sil_frames = max(1, int(min_silence_ms / frame_ms))
    min_sp_frames = max(1, int(min_speech_ms / frame_ms))

    mask = raw_mask.copy()
    # Isi celah silence pendek
    i = 0
    while i < len(mask):
        if not mask[i]:
            j = i
            while j < len(mask) and not mask[j]:
                j += 1
            if i > 0 and j < len(mask) and (j - i) < min_sil_frames:
                mask[i:j] = True
            i = j
        else:
            i += 1

    # Ekstrak segmen dan buang segmen terlalu pendek
    segments: list[tuple[float, float]] = []
    i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            if (j - i) >= min_sp_frames:
                segments.append(
                    (round(i * frame_ms / 1000.0, 3), round(j * frame_ms / 1000.0, 3))
                )
            i = j
        else:
            i += 1
    return segments


def normalize_audio_lufs(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -16.0,
    max_peak_dbfs: float = -1.0,
) -> np.ndarray:
    """Normalisasi loudness berbasis ITU-R BS.1770-4 (pyloudnorm) dengan peak limiter."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or float(np.max(np.abs(arr))) < 1e-6:
        return arr

    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        # pyloudnorm butuh minimal 0.4s
        if len(arr) >= int(0.45 * sr):
            loudness = meter.integrated_loudness(arr)
            if np.isfinite(loudness) and loudness > -70.0:
                gain_db = np.clip(target_lufs - loudness, -18.0, 24.0)
                arr = arr * (10.0 ** (gain_db / 20.0))
    except Exception:
        rms = float(np.sqrt(np.mean(np.square(arr)) + EPS))
        target_rms = 10.0 ** (target_lufs / 20.0)
        gain = np.clip(target_rms / max(rms, 1e-6), 0.1, 10.0)
        arr = arr * gain

    max_amp = 10.0 ** (max_peak_dbfs / 20.0)
    peak = float(np.max(np.abs(arr)))
    if peak > max_amp:
        arr = arr * (max_amp / peak)
    return arr.astype(np.float32)


def match_length(audio: np.ndarray, target_len: int) -> np.ndarray:
    """Menyamakan panjang array audio (pad nol atau trim)."""
    if len(audio) == target_len:
        return audio
    if len(audio) > target_len:
        return audio[:target_len]
    pad_width = target_len - len(audio)
    if audio.ndim == 1:
        return np.pad(audio, (0, pad_width), mode="constant")
    return np.pad(audio, ((0, pad_width), (0, 0)), mode="constant")


def bandpass_filter(
    audio: np.ndarray,
    sr: int,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 4,
) -> np.ndarray:
    """Filter high-pass, low-pass, atau band-pass zero-phase (sosfiltfilt)."""
    if audio.size == 0:
        return audio
    nyq = sr * 0.5
    if low_hz and high_hz:
        wn = [max(1e-4, low_hz / nyq), min(0.98, high_hz / nyq)]
        if wn[0] >= wn[1]:
            return audio
        sos = signal.butter(order, wn, btype="bandpass", output="sos")
    elif low_hz:
        wn = min(0.98, max(1e-4, low_hz / nyq))
        sos = signal.butter(order, wn, btype="highpass", output="sos")
    elif high_hz:
        wn = min(0.98, max(1e-4, high_hz / nyq))
        sos = signal.butter(order, wn, btype="lowpass", output="sos")
    else:
        return audio

    if audio.ndim == 1:
        return signal.sosfiltfilt(sos, audio).astype(np.float32)
    cols = [
        signal.sosfiltfilt(sos, audio[:, c]).astype(np.float32)
        for c in range(audio.shape[1])
    ]
    return np.stack(cols, axis=1)


def normalized_cross_correlation_delay(
    ref_mono: np.ndarray,
    target_mono: np.ndarray,
    sr: int,
    max_search_seconds: float = 30.0,
) -> tuple[float, float]:
    """Menghitung puncak korelasi silang ter-normalisasi dan offset waktu (detik)."""
    if ref_mono.size < int(0.2 * sr) or target_mono.size < int(0.2 * sr):
        return 0.0, 0.0

    # Gunakan envelope RMS 10ms agar robust terhadap perbedaan fase/EQ kecil
    hop = max(1, int(0.01 * sr))
    n_ref = len(ref_mono) // hop
    n_tgt = len(target_mono) // hop
    if n_ref < 10 or n_tgt < 10:
        return 0.0, 0.0

    env_ref = np.sqrt(np.mean(ref_mono[: n_ref * hop].reshape(n_ref, hop) ** 2, axis=1) + EPS)
    env_tgt = np.sqrt(np.mean(target_mono[: n_tgt * hop].reshape(n_tgt, hop) ** 2, axis=1) + EPS)

    max_len = int(max_search_seconds * 100)
    env_ref = env_ref[:max_len]
    env_tgt = env_tgt[:max_len]

    env_ref = (env_ref - np.mean(env_ref)) / (np.std(env_ref) + EPS)
    env_tgt = (env_tgt - np.mean(env_tgt)) / (np.std(env_tgt) + EPS)

    corr = signal.correlate(env_tgt, env_ref, mode="full", method="fft")
    lags = signal.correlation_lags(len(env_tgt), len(env_ref), mode="full")
    denom = float(min(len(env_ref), len(env_tgt)))
    norm_corr = corr / max(denom, 1.0)

    idx = int(np.argmax(norm_corr))
    best_corr = float(np.clip(norm_corr[idx], 0.0, 1.0))
    offset_sec = float(lags[idx] * (hop / sr))
    return round(best_corr, 4), round(offset_sec, 4)
