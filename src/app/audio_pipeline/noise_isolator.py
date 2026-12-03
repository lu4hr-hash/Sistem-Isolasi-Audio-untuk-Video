"""Kriteria 4b: Isolasi noise (hum listrik, hiss, broadband noise) agar suara video jernih."""

from __future__ import annotations

from dataclasses import dataclass

import noisereduce as nr
import numpy as np
from scipy import signal

from app.utils.audio_math import (
    EPS,
    bandpass_filter,
    ensure_stereo,
    estimate_noise_floor_and_snr,
    normalize_audio_lufs,
    to_mono,
)


@dataclass
class NoiseIsolationResult:
    clean_user_voice: np.ndarray
    clean_music: np.ndarray
    clean_game: np.ndarray
    clean_other: np.ndarray
    clean_video_mix: np.ndarray
    isolated_noise_stem: np.ndarray
    hum_frequencies_removed_hz: list[float]
    snr_before_db: float
    snr_after_db: float
    snr_improvement_db: float
    noise_floor_before_dbfs: float
    noise_floor_after_dbfs: float
    noise_reduction_db: float
    summary: str


def _remove_electrical_hum(
    stereo: np.ndarray,
    sr: int,
    candidates_hz: tuple[float, ...] = (50.0, 60.0, 100.0, 120.0, 150.0, 180.0),
) -> tuple[np.ndarray, list[float]]:
    """Mendeteksi dan memotong dengung listrik (50/60 Hz beserta harmoniknya) secara adaptif."""
    mono = to_mono(stereo)
    if mono.size < 4096:
        return stereo, []

    freqs, psd = signal.welch(mono, fs=sr, nperseg=min(16384, len(mono)))
    psd_db = 10.0 * np.log10(psd + 1e-12)

    removed: list[float] = []
    out = stereo.copy()

    for f_hum in candidates_hz:
        if f_hum >= sr * 0.45:
            continue
        idx = int(np.argmin(np.abs(freqs - f_hum)))
        # Bandingkan puncak di +-2 Hz dengan median tetangga +-10 Hz
        lo = max(0, idx - 8)
        hi = min(len(psd_db), idx + 9)
        peak_local = float(np.max(psd_db[max(0, idx - 1) : min(len(psd_db), idx + 2)]))
        neigh_med = float(np.median(psd_db[lo:hi]))
        if peak_local - neigh_med > 8.5:
            b, a = signal.iirnotch(w0=f_hum / (sr * 0.5), Q=24.0)
            for ch in range(out.shape[1]):
                out[:, ch] = signal.filtfilt(b, a, out[:, ch]).astype(np.float32)
            removed.append(f_hum)

    return out.astype(np.float32), removed


def _extract_noise_profile_clip(mono: np.ndarray, sr: int) -> np.ndarray | None:
    """Mengambil segmen frame paling tenang (noise floor) sebagai profil referensi."""
    hop = max(1, int(0.03 * sr))
    n_frames = len(mono) // hop
    if n_frames < 8:
        return None
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + EPS)
    cutoff = float(np.percentile(rms, 18))
    quiet_frames = frames[rms <= max(cutoff, 1e-6)]
    if quiet_frames.size < int(0.15 * sr):
        return None
    return quiet_frames.reshape(-1).astype(np.float32)


def _apply_presence_eq(stereo: np.ndarray, sr: int) -> np.ndarray:
    """Memberikan sedikit kejelasan vokal di pita artikulasi 2.5-4.2 kHz."""
    if sr < 12000 or len(stereo) < 1024:
        return stereo
    sos = signal.butter(2, [2400.0 / (sr * 0.5), min(0.95, 4200.0 / (sr * 0.5))], btype="bandpass", output="sos")
    out = stereo.copy()
    for ch in range(stereo.shape[1]):
        band = signal.sosfiltfilt(sos, stereo[:, ch]).astype(np.float32)
        out[:, ch] = stereo[:, ch] + 0.18 * band
    return out.astype(np.float32)


def _denoise_stereo_signal(
    stereo: np.ndarray,
    sr: int,
    strength: float,
    nonstationary_pass: bool = True,
) -> np.ndarray:
    if stereo.size == 0 or float(np.max(np.abs(stereo))) < 1e-6:
        return stereo

    mono = to_mono(stereo)
    noise_clip = _extract_noise_profile_clip(mono, sr)
    out = np.zeros_like(stereo)

    for ch in range(stereo.shape[1]):
        sig = stereo[:, ch]
        if noise_clip is not None and len(noise_clip) >= 512:
            cleaned = nr.reduce_noise(
                y=sig,
                sr=sr,
                y_noise=noise_clip,
                stationary=True,
                prop_decrease=float(np.clip(strength, 0.1, 0.98)),
                n_fft=1024,
                win_length=1024,
                hop_length=256,
            )
        else:
            cleaned = nr.reduce_noise(
                y=sig,
                sr=sr,
                stationary=True,
                prop_decrease=float(np.clip(strength, 0.1, 0.98)),
                n_fft=1024,
            )
        if nonstationary_pass:
            cleaned = nr.reduce_noise(
                y=cleaned,
                sr=sr,
                stationary=False,
                prop_decrease=float(np.clip(strength * 0.45, 0.1, 0.60)),
                time_constant_s=1.2,
                n_fft=1024,
            )
        out[:, ch] = cleaned.astype(np.float32)
    return out


def isolate_noise_and_enhance(
    original_video_audio: np.ndarray,
    isolated_user_audio: np.ndarray,
    music_audio: np.ndarray,
    game_audio: np.ndarray,
    other_audio: np.ndarray,
    sr: int,
    noise_reduction_strength: float = 0.85,
    target_lufs: float = -16.0,
    max_peak_dbfs: float = -1.0,
) -> NoiseIsolationResult:
    """Kriteria 4b: Mengisolasi noise dari suara pengguna & seluruh audio video agar terdengar jelas."""
    orig_st = ensure_stereo(original_video_audio)
    user_st = ensure_stereo(isolated_user_audio)
    music_st = ensure_stereo(music_audio)
    game_st = ensure_stereo(game_audio)
    other_st = ensure_stereo(other_audio)

    nf_before, snr_before = estimate_noise_floor_and_snr(to_mono(orig_st), sr)

    # 1. Bersihkan suara pengguna: high-pass rumble <75Hz + notch hum + spectral gating 2-pass + presence EQ
    user_hp = bandpass_filter(user_st, sr, low_hz=75.0)
    user_dehum, hum_freqs = _remove_electrical_hum(user_hp, sr)
    user_denoised = _denoise_stereo_signal(
        user_dehum, sr, strength=noise_reduction_strength, nonstationary_pass=True
    )
    user_enhanced = _apply_presence_eq(user_denoised, sr)

    # 2. Bersihkan latar (musik, game, lainnya) secara proporsional tanpa merusak detail
    music_clean = _denoise_stereo_signal(music_st, sr, strength=0.35, nonstationary_pass=False)
    game_clean = _denoise_stereo_signal(game_st, sr, strength=0.40, nonstationary_pass=False)
    other_dehum, hum_other = _remove_electrical_hum(other_st, sr)
    other_clean = _denoise_stereo_signal(
        other_dehum, sr, strength=min(0.92, noise_reduction_strength), nonstationary_pass=True
    )

    all_hums = sorted(set(hum_freqs + hum_other))

    # 3. Susun ulang campuran audio video yang jernih tanpa noise & suara ganda
    raw_clean_mix = (user_denoised + music_clean + game_clean + other_clean).astype(np.float32)

    # Hitung stem noise yang diisolasi = sinyal asli dikurangi campuran bersih sebelum normalisasi gain
    isolated_noise = (orig_st - raw_clean_mix).astype(np.float32)

    # Normalisasi loudness agar hasil akhir jelas tanpa clipping
    user_final = normalize_audio_lufs(user_enhanced, sr, target_lufs=target_lufs, max_peak_dbfs=max_peak_dbfs)
    mix_final = normalize_audio_lufs(
        (user_enhanced * 1.05 + music_clean + game_clean + other_clean * 0.75).astype(np.float32),
        sr,
        target_lufs=target_lufs,
        max_peak_dbfs=max_peak_dbfs,
    )

    nf_after, snr_after = estimate_noise_floor_and_snr(to_mono(raw_clean_mix), sr)
    snr_gain = round(snr_after - snr_before, 2)
    nf_drop = round(nf_before - nf_after, 2)

    hum_desc = (
        f"Frekuensi dengung listrik {', '.join(f'{h:.0f} Hz' for h in all_hums)} dipotong. "
        if all_hums
        else ""
    )
    summary = (
        f"Isolasi noise selesai. {hum_desc}"
        f"Noise floor turun {nf_drop:+.2f} dB (dari {nf_before:.1f} dBFS ke {nf_after:.1f} dBFS) "
        f"dan SNR meningkat {snr_gain:+.2f} dB (dari {snr_before:.1f} dB menjadi {snr_after:.1f} dB). "
        f"Audio video dan suara pengguna telah dinormalisasi ke {target_lufs:.0f} LUFS agar jernih tanpa clipping."
    )

    return NoiseIsolationResult(
        clean_user_voice=user_final,
        clean_music=music_clean,
        clean_game=game_clean,
        clean_other=other_clean,
        clean_video_mix=mix_final,
        isolated_noise_stem=isolated_noise,
        hum_frequencies_removed_hz=all_hums,
        snr_before_db=snr_before,
        snr_after_db=snr_after,
        snr_improvement_db=snr_gain,
        noise_floor_before_dbfs=nf_before,
        noise_floor_after_dbfs=nf_after,
        noise_reduction_db=nf_drop,
        summary=summary,
    )
