"""Kriteria 1g & 2: Inspeksi teknis akustik audio video dan rekaman suara pengguna."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from app.analyzers.discussion import transcribe_audio_file
from app.audio_pipeline.voiceprint import VoiceprintProfile, build_voiceprint, compare_voice_similarity
from app.schemas import (
    AudioProfileMetrics,
    UserAudioRecordingReport,
    VideoAudioAnalysisReport,
)
from app.utils.audio_math import (
    EPS,
    compute_peak_dbfs,
    compute_rms_dbfs,
    detect_speech_segments_energy,
    estimate_noise_floor_and_snr,
    normalized_cross_correlation_delay,
    to_mono,
)


def _detect_speech_segments_vad(
    mono_16k: np.ndarray,
    allow_download: bool = True,
) -> list[tuple[float, float]]:
    """Deteksi aktivitas ucapan dengan Silero VAD atau fallback VAD energi bandpass."""
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        # silero_vad v5 menyertakan model ONNX/JIT langsung dalam paketnya
        model = load_silero_vad(onnx=False)
        wav_tensor = torch.from_numpy(mono_16k).float()
        ts_list = get_speech_timestamps(
            wav_tensor,
            model,
            sampling_rate=16000,
            min_speech_duration_ms=200,
            min_silence_duration_ms=200,
        )
        if ts_list:
            return [
                (round(item["start"] / 16000.0, 3), round(item["end"] / 16000.0, 3))
                for item in ts_list
            ]
    except Exception:
        pass
    return detect_speech_segments_energy(mono_16k, 16000)


def analyze_audio_profile(
    audio: np.ndarray,
    sr: int,
    allow_download: bool = True,
) -> AudioProfileMetrics:
    """Menghitung profil metrik akustik komprehensif suatu sinyal audio."""
    arr = np.asarray(audio, dtype=np.float32)
    channels = 1 if arr.ndim == 1 else arr.shape[1]
    mono = to_mono(arr)
    duration = round(len(mono) / max(sr, 1), 4)

    rms_dbfs = compute_rms_dbfs(mono)
    peak_dbfs = compute_peak_dbfs(mono)
    crest_db = round(max(0.0, peak_dbfs - rms_dbfs), 2)
    noise_floor_db, snr_db = estimate_noise_floor_and_snr(mono, sr)

    lufs = rms_dbfs
    try:
        import pyloudnorm as pyln

        if len(mono) >= int(0.45 * sr):
            meter = pyln.Meter(sr)
            measured = float(meter.integrated_loudness(arr))
            if np.isfinite(measured) and measured > -100.0:
                lufs = round(measured, 2)
    except Exception:
        lufs = round(rms_dbfs, 2)

    if sr != 16000:
        mono_16k = librosa.resample(mono, orig_sr=sr, target_sr=16000)
    else:
        mono_16k = mono

    centroid = float(
        np.mean(librosa.feature.spectral_centroid(y=mono_16k, sr=16000))
    ) if mono_16k.size > 0 else 0.0
    rolloff = float(
        np.mean(librosa.feature.spectral_rolloff(y=mono_16k, sr=16000))
    ) if mono_16k.size > 0 else 0.0
    zcr = float(
        np.mean(librosa.feature.zero_crossing_rate(y=mono_16k))
    ) if mono_16k.size > 0 else 0.0
    clipping_count = int(np.sum(np.abs(arr) >= 0.995))

    speech_segs = _detect_speech_segments_vad(mono_16k, allow_download=allow_download)
    speech_dur = sum(e - s for s, e in speech_segs)
    speech_ratio = round(min(1.0, speech_dur / max(duration, 1e-4)), 4)

    return AudioProfileMetrics(
        duration_seconds=duration,
        sample_rate_hz=sr,
        channels=channels,
        lufs_integrated=round(lufs, 2),
        rms_dbfs=round(rms_dbfs, 2),
        peak_dbfs=round(peak_dbfs, 2),
        crest_factor_db=crest_db,
        noise_floor_dbfs=noise_floor_db,
        estimated_snr_db=snr_db,
        spectral_centroid_hz=round(centroid, 2),
        spectral_rolloff_hz=round(rolloff, 2),
        zero_crossing_rate=round(zcr, 5),
        clipping_samples=clipping_count,
        speech_activity_ratio=speech_ratio,
        speech_segments=[[s, e] for s, e in speech_segs],
    )


def analyze_video_audio(
    video_audio: np.ndarray,
    sr: int,
    category_distribution: dict[str, float],
    allow_download: bool = True,
) -> VideoAudioAnalysisReport:
    """Kriteria 1g: Analisis menyeluruh suara di dalam video."""
    metrics = analyze_audio_profile(video_audio, sr, allow_download=allow_download)
    notes: list[str] = []

    if metrics.clipping_samples > 25:
        notes.append(f"Terdeteksi {metrics.clipping_samples} sampel audio clipping (distorsi puncak).")
    if metrics.estimated_snr_db < 15.0:
        notes.append(
            f"SNR cukup rendah ({metrics.estimated_snr_db} dB), terdapat noise latar signifikan yang perlu diisolasi."
        )
    else:
        notes.append(f"Rasio sinyal terhadap noise awal {metrics.estimated_snr_db} dB.")

    if metrics.lufs_integrated < -26.0:
        notes.append("Volume audio video terlalu pelan; perlu normalisasi loudness.")
    elif metrics.lufs_integrated > -10.0:
        notes.append("Volume audio video sangat keras / padat.")

    verdict = (
        "Jernih"
        if metrics.estimated_snr_db >= 22.0 and metrics.clipping_samples <= 10
        else ("Cukup Jelas (Terdapat Noise Ringan)" if metrics.estimated_snr_db >= 14.0 else "Berisik / Butuh Isolasi Noise")
    )

    return VideoAudioAnalysisReport(
        metrics=metrics,
        estimated_category_distribution=category_distribution,
        audio_quality_verdict=verdict,
        notes=notes,
    )


def analyze_user_recording(
    user_audio_path: Path,
    user_audio: np.ndarray,
    sr: int,
    video_audio: np.ndarray,
    speaker_backend: str = "auto",
    whisper_backend: str = "auto",
    whisper_model: str = "auto",
    allow_download: bool = True,
) -> tuple[UserAudioRecordingReport, VoiceprintProfile]:
    """Kriteria 2: Analisis suara pengguna dari rekaman audio terpisah + ekstraksi voiceprint."""
    metrics = analyze_audio_profile(user_audio, sr, allow_download=allow_download)
    vp = build_voiceprint(
        user_audio,
        sr=sr,
        backend=speaker_backend,
        allow_download=allow_download,
    )

    mono = to_mono(user_audio)
    mono_16k = (
        librosa.resample(mono, orig_sr=sr, target_sr=16000) if sr != 16000 else mono
    )
    try:
        f0 = librosa.yin(mono_16k, fmin=65.0, fmax=420.0, sr=16000, frame_length=1024, hop_length=256)
        valid_f0 = f0[(f0 > 68.0) & (f0 < 410.0)]
        f0_med = float(np.median(valid_f0)) if valid_f0.size > 0 else vp.f0_median_hz
        f0_min = float(np.percentile(valid_f0, 10)) if valid_f0.size > 0 else max(70.0, f0_med - 25.0)
        f0_max = float(np.percentile(valid_f0, 90)) if valid_f0.size > 0 else f0_med + 35.0
    except Exception:
        f0_med, f0_min, f0_max = vp.f0_median_hz, max(70.0, vp.f0_median_hz - 20.0), vp.f0_median_hz + 30.0

    if f0_med < 130.0:
        register = "Rendah / Bass-Baritone"
    elif f0_med < 185.0:
        register = "Menengah / Tenor-Alto"
    else:
        register = "Tinggi / Soprano-Cerah"

    seg_count = len(metrics.speech_segments)
    dur_min = max(metrics.duration_seconds / 60.0, 1e-3)
    rate_spm = round(seg_count / dur_min, 2)

    # Bandingkan voiceprint & korelasi dengan audio video
    vid_mono = to_mono(video_audio)
    vid_16k = (
        librosa.resample(vid_mono, orig_sr=sr, target_sr=16000)
        if sr != 16000
        else vid_mono
    )
    sim_to_video = round(compare_voice_similarity(vid_16k, vp), 4)
    corr_score, offset_sec = normalized_cross_correlation_delay(mono_16k, vid_16k, 16000)

    _, _, transcript, _ = transcribe_audio_file(
        user_audio_path,
        backend=whisper_backend,
        model_name=whisper_model,
        allow_download=allow_download,
    )

    if metrics.estimated_snr_db >= 22.0 and metrics.clipping_samples <= 5:
        q_verdict = "Bersih & Jelas (Referensi Voiceprint Sangat Baik)"
    elif metrics.estimated_snr_db >= 14.0:
        q_verdict = "Cukup Baik (Terdapat Sedikit Noise Latar)"
    else:
        q_verdict = "Berisik / Noise Latar Tinggi"

    report = UserAudioRecordingReport(
        file_name=user_audio_path.name,
        metrics=metrics,
        fundamental_freq_median_hz=round(f0_med, 2),
        fundamental_freq_min_hz=round(f0_min, 2),
        fundamental_freq_max_hz=round(f0_max, 2),
        voice_register=register,
        speaking_rate_segments_per_min=rate_spm,
        transcript=transcript,
        voiceprint_dimension=int(vp.embedding.shape[0]),
        quality_verdict=q_verdict,
        similarity_to_video_speech=sim_to_video,
        sync_offset_seconds=offset_sec if corr_score >= 0.25 else None,
    )
    return report, vp
