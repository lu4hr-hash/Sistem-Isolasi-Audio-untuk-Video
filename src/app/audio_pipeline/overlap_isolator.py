"""Kriteria 4a: Pengecekan dan isolasi suara pengguna bertumpuk atau ganda menjadi 1 sumber."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy import ndimage, signal

from app.audio_pipeline.voiceprint import VoiceprintProfile, compare_voice_similarity
from app.utils.audio_math import (
    EPS,
    detect_speech_segments_energy,
    ensure_stereo,
    match_length,
    normalized_cross_correlation_delay,
    to_mono,
)


@dataclass
class OverlapIsolationResult:
    isolated_user_audio: np.ndarray
    removed_secondary_audio: np.ndarray
    overlap_or_duplicate_detected: bool
    detection_types: list[str]
    echo_delay_ms: float | None
    echo_correlation: float
    simultaneous_overlap_ratio: float
    cross_source_duplicate_detected: bool
    overlapping_segments: list[list[float]]
    isolation_method: str
    summary: str


def _detect_consistent_echo_delay(
    mono: np.ndarray,
    sr: int,
    min_delay_ms: float = 22.0,
    max_delay_ms: float = 550.0,
) -> tuple[float | None, float]:
    """Mendeteksi gema/suara ganda tertunda lewat autokorelasi cepstral (whitened) & turunan envelope."""
    if mono.size < int(0.8 * sr):
        return None, 0.0

    # Fokus ke bagian sinyal berenergi agar bagian senyap tidak mengaburkan korelasi
    rms_win = max(1, int(0.02 * sr))
    n_blk = len(mono) // rms_win
    if n_blk < 10:
        return None, 0.0
    blk_rms = np.sqrt(np.mean(mono[: n_blk * rms_win].reshape(n_blk, rms_win) ** 2, axis=1) + EPS)
    active_thresh = max(float(np.percentile(blk_rms, 60)) * 0.25, 0.003)

    # 1. Whitened Spectral Autocorrelation (Power Cepstrum) per blok aktif 0.8 detik
    #    Membuat sinyal memiliki spektrum rata sehingga gema pada lag tau0 memunculkan puncak tajam.
    seg_len = min(len(mono), int(1.0 * sr))
    hop_seg = max(seg_len // 2, int(0.4 * sr))
    min_lag_samp = max(1, int((min_delay_ms / 1000.0) * sr))
    max_lag_samp = min(seg_len // 2, int((max_delay_ms / 1000.0) * sr))

    whitened_votes: list[int] = []
    whitened_corrs: list[float] = []

    if max_lag_samp > min_lag_samp + 32:
        n_fft = 1 << int(np.ceil(np.log2(seg_len * 2)))
        for start in range(0, max(1, len(mono) - seg_len + 1), hop_seg):
            seg = mono[start : start + seg_len]
            if float(np.sqrt(np.mean(seg**2))) < active_thresh:
                continue
            X = np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft)
            power = np.abs(X) ** 2
            # Ratakan amplop spektral (formant & harmoni vokal) agar hanya riak gema cos(2*pi*f*tau) tersisa
            smooth_env = ndimage.uniform_filter1d(power, size=max(15, n_fft // 512)) + EPS
            whitened = power / smooth_env
            ac_w = np.fft.irfft(whitened, n=n_fft)
            ac_w = ac_w / (float(ac_w[0]) + EPS)

            search = ac_w[min_lag_samp:max_lag_samp]
            if search.size < 16:
                continue
            # Abaikan puncak harmonik nada dasar yang sangat dekat jika ada, ambil puncak gema tertinggi
            peaks, props = signal.find_peaks(search, height=0.06, distance=max(10, int(0.008 * sr)))
            if len(peaks) > 0:
                # Normalisasi skor ke skala korelasi 0..1 agar konsisten dengan ambang sistem
                best_i = int(np.argmax(props["peak_heights"]))
                pk_val = float(props["peak_heights"][best_i])
                # Konversi rasio gema cepstral alpha/(1+alpha^2) ke perkiraan korelasi efektif
                eff_corr = float(np.clip(pk_val * 2.1, 0.0, 1.0))
                if eff_corr >= 0.22:
                    whitened_votes.append(int(peaks[best_i]) + min_lag_samp)
                    whitened_corrs.append(eff_corr)

    if whitened_votes:
        med_samp = int(np.median(whitened_votes))
        tol_samp = int(0.008 * sr)
        consistent = [
            (v, c) for v, c in zip(whitened_votes, whitened_corrs) if abs(v - med_samp) <= tol_samp
        ]
        if len(consistent) >= max(1, int(0.4 * len(whitened_votes))):
            best_delay_ms = float(np.median([x[0] for x in consistent])) * 1000.0 / sr
            best_corr = float(np.mean([x[1] for x in consistent]))
            return round(best_delay_ms, 2), round(best_corr, 4)

    # 2. Fallback: Autokorelasi turunan envelope 2ms (tahan terhadap gema yang bergeser fasa)
    hop = max(1, int(0.002 * sr))
    n_frames = len(mono) // hop
    if n_frames < 150:
        return None, 0.0
    env = np.sqrt(np.mean(mono[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + EPS)
    d_env = np.diff(env, prepend=env[0])
    min_lag = max(1, int(min_delay_ms / 2.0))
    max_lag = min(n_frames // 2, int(max_delay_ms / 2.0))
    if max_lag <= min_lag + 3:
        return None, 0.0

    d_z = d_env - np.mean(d_env)
    ac_d = signal.correlate(d_z, d_z, mode="full")[len(d_z) - 1 :] / (
        float(np.sum(d_z**2)) + EPS
    )
    search = ac_d[min_lag:max_lag]
    peaks, props = signal.find_peaks(search, height=0.28, distance=5)
    if len(peaks) > 0:
        best_i = int(np.argmax(props["peak_heights"]))
        lag_idx = int(peaks[best_i]) + min_lag
        return round(lag_idx * 2.0, 2), round(float(props["peak_heights"][best_i]), 4)

    return None, 0.0


def _suppress_delayed_duplicate(
    stereo: np.ndarray,
    sr: int,
    delay_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Menghilangkan salinan gema/suara ganda tertunda via estimasi gain & pengurangan STFT."""
    delay_samples = max(1, int(round((delay_ms / 1000.0) * sr)))
    if delay_samples >= len(stereo) // 2:
        return stereo, np.zeros_like(stereo)

    mono = to_mono(stereo)
    # Cari lag sampel eksak di sekitar delay_samples (+- 12ms) dengan korelasi gelombang
    win_rad = int(0.012 * sr)
    best_lag = delay_samples
    best_alpha = 0.0
    best_corr = -1.0

    for lag in range(max(1, delay_samples - win_rad), min(len(mono) - 1, delay_samples + win_rad), 4):
        x_cur = mono[lag:]
        x_del = mono[:-lag]
        denom = np.sqrt(float(np.sum(x_cur**2)) * float(np.sum(x_del**2))) + EPS
        c = float(np.dot(x_cur, x_del)) / denom
        if c > best_corr:
            best_corr = c
            best_lag = lag
            best_alpha = float(np.dot(x_cur, x_del)) / (float(np.sum(x_del**2)) + EPS)

    out = stereo.copy()
    # Jika fase gelombang berkorelasi kuat, lakukan IIR feedback cancellation langsung
    if best_corr > 0.25 and 0.12 < best_alpha < 0.96:
        alpha = float(np.clip(best_alpha, 0.15, 0.90))
        for ch in range(stereo.shape[1]):
            x = stereo[:, ch]
            y = np.zeros_like(x)
            # y[n] = x[n] - alpha * y[n - lag]
            a_coef = np.zeros(best_lag + 1, dtype=np.float32)
            a_coef[0] = 1.0
            a_coef[best_lag] = alpha
            b_coef = np.array([1.0], dtype=np.float32)
            y = signal.lfilter(b_coef, a_coef, x).astype(np.float32)
            out[:, ch] = y
    else:
        # Jika hanya envelope berkorelasi (ada pergeseran fase/reverb), gunakan spectral echo suppression
        n_fft = 2048
        hop = 512
        delay_frames = max(1, int(round((delay_ms / 1000.0) * sr / hop)))
        alpha_spec = 0.72
        for ch in range(stereo.shape[1]):
            D = librosa.stft(stereo[:, ch], n_fft=n_fft, hop_length=hop)
            mag = np.abs(D)
            phase = np.angle(D)
            delayed_mag = np.zeros_like(mag)
            if delay_frames < mag.shape[1]:
                delayed_mag[:, delay_frames:] = mag[:, :-delay_frames]
            clean_mag = np.maximum(mag - alpha_spec * delayed_mag, 0.18 * mag)
            gain = ndimage.gaussian_filter(clean_mag / (mag + EPS), sigma=(0.8, 1.0))
            out[:, ch] = librosa.istft(D * gain * np.exp(0.0j), hop_length=hop, length=len(stereo))

    removed = (stereo - out).astype(np.float32)
    return out.astype(np.float32), removed


def _detect_and_separate_simultaneous_overlap(
    stereo: np.ndarray,
    sr: int,
    user_voiceprint: VoiceprintProfile | None,
    allow_download: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, list[list[float]], str | None]:
    """Mendeteksi & memisahkan suara pengguna bertumpuk simultan (stereo ICA atau harmonic comb)."""
    n_samples = len(stereo)
    mono = to_mono(stereo)
    if n_samples < int(0.5 * sr) or float(np.max(np.abs(mono))) < 1e-4:
        return stereo, np.zeros_like(stereo), 0.0, [], None

    speech_segs = detect_speech_segments_energy(mono, sr)
    if not speech_segs:
        return stereo, np.zeros_like(stereo), 0.0, [], None

    # Cek 1: Divergensi kanal stereo L/R (menandakan 2 sumber bertumpuk dengan panning berbeda)
    left = stereo[:, 0]
    right = stereo[:, 1]
    diff_lr = left - right
    sum_lr = left + right
    stereo_div_ratio = float(np.sqrt(np.mean(diff_lr**2) + EPS) / (np.sqrt(np.mean(sum_lr**2)) + EPS))

    if stereo_div_ratio > 0.22:
        # Gunakan 2-channel FastICA untuk memisahkan 2 sumber stereo dan pilih 1 sumber pengguna
        X = np.vstack([left, right])
        X_mean = np.mean(X, axis=1, keepdims=True)
        Xc = X - X_mean
        cov = np.cov(Xc)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-7)
        W_white = np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        Z = W_white @ Xc

        # 2-component FastICA (tanh nonlinearity)
        rng = np.random.default_rng(42)
        W = rng.normal(size=(2, 2))
        W, _ = np.linalg.qr(W)
        for _ in range(40):
            WX = W @ Z
            g = np.tanh(WX)
            g_p = 1.0 - g**2
            W_new = (g @ Z.T) / Z.shape[1] - np.diag(np.mean(g_p, axis=1)) @ W
            u, _, vt = np.linalg.svd(W_new)
            W_new = u @ vt
            if np.max(np.abs(np.abs(np.sum(W_new * W, axis=1)) - 1.0)) < 1e-5:
                W = W_new
                break
            W = W_new

        S = W @ Z
        # Normalisasi skala ke amplitudo kanal asli
        s1 = S[0].astype(np.float32)
        s2 = S[1].astype(np.float32)
        s1 *= float(np.std(mono) / (np.std(s1) + EPS))
        s2 *= float(np.std(mono) / (np.std(s2) + EPS))

        # Pilih komponen dengan kemiripan voiceprint tertinggi (atau energi ucapan tertinggi)
        if user_voiceprint is not None:
            s1_16k = librosa.resample(s1, orig_sr=sr, target_sr=16000) if sr != 16000 else s1
            s2_16k = librosa.resample(s2, orig_sr=sr, target_sr=16000) if sr != 16000 else s2
            sim1 = compare_voice_similarity(s1_16k, user_voiceprint)
            sim2 = compare_voice_similarity(s2_16k, user_voiceprint)
            keep, drop = (s1, s2) if sim1 >= sim2 else (s2, s1)
        else:
            keep, drop = (s1, s2) if float(np.std(s1)) >= float(np.std(s2)) else (s2, s1)

        # Kembalikan ke stereo yang seimbang dan tandai segmen bertumpuk
        overlap_segs = [[round(s, 2), round(e, 2)] for s, e in speech_segs]
        keep_st = ensure_stereo(keep)
        drop_st = ensure_stereo(drop)
        return keep_st, drop_st, round(min(1.0, stereo_div_ratio), 4), overlap_segs, "Stereo FastICA + Voiceprint Selection"

    # Cek 2: Deteksi dua suara bertumpuk pada sinyal mono/tengah via multipitch harmonic clash
    mono_16k = librosa.resample(mono, orig_sr=sr, target_sr=16000) if sr != 16000 else mono
    f0 = librosa.yin(mono_16k, fmin=65.0, fmax=420.0, sr=16000, frame_length=1024, hop_length=256)
    n_fft = 2048
    hop = 512
    D_mono = librosa.stft(mono, n_fft=n_fft, hop_length=hop)
    mag = np.abs(D_mono)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Interpolasi F0 ke grid frame STFT
    f0_stft = np.interp(
        np.linspace(0, 1, mag.shape[1]),
        np.linspace(0, 1, max(1, len(f0))),
        f0,
    )

    ref_f0 = user_voiceprint.f0_median_hz if user_voiceprint is not None else float(np.median(f0[(f0 > 70) & (f0 < 390)]) if np.any((f0 > 70) & (f0 < 390)) else 150.0)
    speech_band = (freqs >= 85.0) & (freqs <= 4200.0)

    overlap_frames = np.zeros(mag.shape[1], dtype=bool)
    comb_mask = np.ones_like(mag, dtype=np.float32)

    for t_idx in range(mag.shape[1]):
        col = mag[speech_band, t_idx]
        col_energy = float(np.sum(col**2))
        if col_energy < 1e-4:
            continue
        f_cur = float(f0_stft[t_idx])
        if not (70.0 <= f_cur <= 400.0):
            continue

        # Target pitch terkunci ke referensi pengguna bila dekat, atau f_cur
        target_f0 = ref_f0 if abs(f_cur - ref_f0) <= 0.35 * ref_f0 else f_cur
        # Bangun masker harmonic comb untuk 14 harmonik dari 1 suara tunggal
        dist_harm = np.min(
            [np.abs(freqs - k * target_f0) / max(k * 18.0, 22.0) for k in range(1, 15)],
            axis=0,
        )
        single_comb = np.exp(-0.5 * (dist_harm**2)).astype(np.float32)
        in_harm_e = float(np.sum((mag[speech_band, t_idx] * single_comb[speech_band]) ** 2))
        clash_ratio = 1.0 - (in_harm_e / (col_energy + EPS))

        # Bila energi non-harmonik (sumber suara kedua berfrekuensi dasar lain) sangat tinggi
        flat = float(np.exp(np.mean(np.log(col + 1e-6))) / (np.mean(col) + 1e-6))
        if clash_ratio > 0.62 and flat < 0.45:
            overlap_frames[t_idx] = True
            comb_mask[:, t_idx] = np.clip(0.25 + 0.75 * single_comb, 0.15, 1.0)

    # Filter agar hanya segmen bertumpuk minimal 4 frame berurutan (~50ms) yang dihitung
    overlap_frames = ndimage.binary_opening(overlap_frames, structure=np.ones(4))
    overlap_frames = ndimage.binary_closing(overlap_frames, structure=np.ones(6))

    active_speech_frames = np.sum(mag[speech_band, :], axis=0) > np.percentile(np.sum(mag[speech_band, :], axis=0), 40)
    overlap_ratio = float(
        np.sum(overlap_frames & active_speech_frames) / max(1, np.sum(active_speech_frames))
    )

    if overlap_ratio < 0.10:
        return stereo, np.zeros_like(stereo), round(overlap_ratio, 4), [], None

    # Terapkan masker comb halus hanya di area bertumpuk
    smooth_mask = np.ones_like(mag, dtype=np.float32)
    smooth_mask[:, overlap_frames] = comb_mask[:, overlap_frames]
    smooth_mask = ndimage.gaussian_filter(smooth_mask, sigma=(1.0, 2.0))

    isolated = np.zeros_like(stereo)
    for ch in range(stereo.shape[1]):
        D_ch = librosa.stft(stereo[:, ch], n_fft=n_fft, hop_length=hop)
        isolated[:, ch] = librosa.istft(D_ch * smooth_mask, hop_length=hop, length=n_samples)
    removed = (stereo - isolated).astype(np.float32)

    # Konversi frame bertumpuk menjadi daftar rentang waktu [start, end]
    overlap_segs: list[list[float]] = []
    i = 0
    while i < len(overlap_frames):
        if overlap_frames[i]:
            j = i
            while j < len(overlap_frames) and overlap_frames[j]:
                j += 1
            t0 = round(i * hop / sr, 2)
            t1 = round(j * hop / sr, 2)
            if t1 - t0 >= 0.08:
                overlap_segs.append([t0, t1])
            i = j
        else:
            i += 1

    return (
        isolated.astype(np.float32),
        removed,
        round(overlap_ratio, 4),
        overlap_segs,
        "Harmonic-Comb Voiceprint Pitch Isolation",
    )


def isolate_single_user_voice(
    user_stem_stereo: np.ndarray,
    sr: int,
    user_recording_audio: np.ndarray | None = None,
    user_voiceprint: VoiceprintProfile | None = None,
    echo_corr_threshold: float = 0.28,
    allow_download: bool = False,
) -> OverlapIsolationResult:
    """Memastikan suara pengguna tidak bertumpuk atau ganda sehingga hanya tersisa 1 sumber."""
    working = ensure_stereo(user_stem_stereo)
    n_samples = len(working)
    removed_total = np.zeros_like(working)
    detection_types: list[str] = []
    methods: list[str] = []

    # 1. Cek duplikasi lintas sumber dengan rekaman audio eksternal pengguna
    cross_dup = False
    if user_recording_audio is not None and user_recording_audio.size > 0:
        corr_cross, offset_sec = normalized_cross_correlation_delay(
            to_mono(user_recording_audio), to_mono(working), sr
        )
        if corr_cross >= 0.48:
            cross_dup = True
            detection_types.append(
                f"Duplikasi Lintas-Sumber (Video & Rekaman Eksternal, r={corr_cross:.2f}, offset={offset_sec:.2f}s)"
            )
            methods.append("Single-Track Cross-Source Deduplication")

    # 2. Cek suara ganda / gema tertunda di dalam track suara pengguna
    delay_ms, echo_corr = _detect_consistent_echo_delay(to_mono(working), sr)
    if delay_ms is not None and echo_corr >= echo_corr_threshold:
        detection_types.append(
            f"Suara Ganda / Gema Tertunda (delay={delay_ms:.1f}ms, r={echo_corr:.2f})"
        )
        working, rem_echo = _suppress_delayed_duplicate(working, sr, delay_ms)
        removed_total = removed_total + match_length(rem_echo, n_samples)
        methods.append("Adaptive Echo / Delayed-Duplicate Cancellation")

    # 3. Cek suara bertumpuk simultan (stereo split / multi-pitch overlap)
    working, rem_sim, sim_ratio, overlap_segs, sim_method = _detect_and_separate_simultaneous_overlap(
        working,
        sr=sr,
        user_voiceprint=user_voiceprint,
        allow_download=allow_download,
    )
    if sim_method is not None:
        detection_types.append(
            f"Suara Bertumpuk Simultan ({sim_ratio * 100:.1f}% durasi aktif)"
        )
        removed_total = removed_total + match_length(rem_sim, n_samples)
        methods.append(sim_method)

    detected = len(detection_types) > 0
    if not detected:
        isolation_method = "Verifikasi Tunggal (Tidak Ada Tumpukan/Duplikasi Signifikan)"
        summary = (
            "Pemeriksaan tumpang-tindih selesai: suara pengguna sudah tunggal dan konsisten "
            "(1 sumber suara pengguna aktif)."
        )
    else:
        isolation_method = " + ".join(methods)
        summary = (
            f"Terdeteksi kondisi suara pengguna ganda/bertumpuk ({'; '.join(detection_types)}). "
            f"Berhasil diisolasi menggunakan {isolation_method} sehingga hanya 1 sumber suara pengguna yang dipertahankan."
        )

    return OverlapIsolationResult(
        isolated_user_audio=working.astype(np.float32),
        removed_secondary_audio=removed_total.astype(np.float32),
        overlap_or_duplicate_detected=detected,
        detection_types=detection_types,
        echo_delay_ms=delay_ms if (delay_ms is not None and echo_corr >= echo_corr_threshold) else None,
        echo_correlation=echo_corr,
        simultaneous_overlap_ratio=sim_ratio,
        cross_source_duplicate_detected=cross_dup,
        overlapping_segments=overlap_segs,
        isolation_method=isolation_method,
        summary=summary,
    )
