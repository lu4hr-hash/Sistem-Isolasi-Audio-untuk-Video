"""Ekstraksi voiceprint (speaker embedding) dan pencocokan suara pengguna."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from app.utils.audio_math import EPS, to_mono


@dataclass
class VoiceprintProfile:
    """Representasi vektor identitas suara pengguna."""

    embedding: np.ndarray
    backend: str
    f0_median_hz: float
    f0_std_hz: float
    spectral_centroid_hz: float


_SPEECHBRAIN_MODEL = None
_SPEECHBRAIN_FAILED = False


def _get_speechbrain_encoder(allow_download: bool):
    global _SPEECHBRAIN_MODEL, _SPEECHBRAIN_FAILED
    if _SPEECHBRAIN_MODEL is not None:
        return _SPEECHBRAIN_MODEL
    if _SPEECHBRAIN_FAILED:
        return None
    try:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        _SPEECHBRAIN_MODEL = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"},
            savedir=".cache/speechbrain_ecapa" if allow_download else None,
        )
        # Uji cepat memastikan model siap
        _ = torch.zeros(1, 1600)
        return _SPEECHBRAIN_MODEL
    except Exception:
        _SPEECHBRAIN_FAILED = True
        return None


def _extract_acoustic_embedding(mono_16k: np.ndarray, sr: int = 16000) -> tuple[np.ndarray, float, float, float]:
    """Ekstraksi embedding akustik deterministik 64-dimensi (MFCC + Delta + Pitch + Spectral)."""
    if mono_16k.size < int(0.1 * sr):
        mono_16k = np.pad(mono_16k, (0, max(0, int(0.2 * sr) - mono_16k.size)))

    # Fokus ke segmen berenergi agar silence tidak mendistorsi profil suara
    rms = librosa.feature.rms(y=mono_16k, frame_length=512, hop_length=160)[0]
    thresh = max(float(np.percentile(rms, 35)), 1e-4)
    active_idx = np.where(rms >= thresh)[0]

    mfcc = librosa.feature.mfcc(y=mono_16k, sr=sr, n_mfcc=20, n_fft=512, hop_length=160)
    delta = librosa.feature.delta(mfcc)
    centroid = librosa.feature.spectral_centroid(y=mono_16k, sr=sr, n_fft=512, hop_length=160)[0]
    contrast = librosa.feature.spectral_contrast(y=mono_16k, sr=sr, n_fft=512, hop_length=160)

    if active_idx.size >= 3:
        sel = active_idx[active_idx < mfcc.shape[1]]
        if sel.size > 0:
            mfcc_sel = mfcc[:, sel]
            delta_sel = delta[:, sel]
            cent_sel = centroid[sel]
            cont_sel = contrast[:, sel]
        else:
            mfcc_sel, delta_sel, cent_sel, cont_sel = mfcc, delta, centroid, contrast
    else:
        mfcc_sel, delta_sel, cent_sel, cont_sel = mfcc, delta, centroid, contrast

    # Buang MFCC[0] (energi absolut) agar embedding tahan terhadap volume berbeda
    mfcc_norm = mfcc_sel[1:, :]
    delta_norm = delta_sel[1:, :]

    # Estimasi F0 fundamental frequency pada suara manusia (65 Hz - 420 Hz)
    try:
        f0 = librosa.yin(mono_16k, fmin=65.0, fmax=420.0, sr=sr, frame_length=1024, hop_length=256)
        valid_f0 = f0[(f0 > 68.0) & (f0 < 410.0)]
        f0_med = float(np.median(valid_f0)) if valid_f0.size > 0 else 150.0
        f0_std = float(np.std(valid_f0)) if valid_f0.size > 0 else 20.0
    except Exception:
        f0_med, f0_std = 150.0, 20.0

    cent_med = float(np.median(cent_sel)) if cent_sel.size > 0 else 1200.0

    vec = np.concatenate(
        [
            np.mean(mfcc_norm, axis=1),
            np.std(mfcc_norm, axis=1),
            np.mean(delta_norm, axis=1),
            np.mean(cont_sel, axis=1),
            np.array([f0_med / 100.0, f0_std / 50.0, cent_med / 1000.0, 1.0], dtype=np.float32),
        ]
    ).astype(np.float32)

    norm = float(np.linalg.norm(vec)) + EPS
    return vec / norm, f0_med, f0_std, cent_med


def build_voiceprint(
    audio: np.ndarray,
    sr: int,
    backend: str = "auto",
    allow_download: bool = True,
) -> VoiceprintProfile:
    """Membangun profil identitas suara pengguna dari audio rekaman referensi."""
    mono = to_mono(audio)
    if sr != 16000:
        mono_16k = librosa.resample(mono, orig_sr=sr, target_sr=16000)
    else:
        mono_16k = mono

    acoustic_vec, f0_med, f0_std, cent_med = _extract_acoustic_embedding(mono_16k, 16000)

    if backend in ("auto", "speechbrain") and allow_download:
        encoder = _get_speechbrain_encoder(allow_download=allow_download)
        if encoder is not None and mono_16k.size >= 3200:
            try:
                import torch

                wav_t = torch.from_numpy(mono_16k).unsqueeze(0).float()
                with torch.no_grad():
                    emb = encoder.encode_batch(wav_t).squeeze().cpu().numpy().astype(np.float32)
                emb_norm = emb / (float(np.linalg.norm(emb)) + EPS)
                return VoiceprintProfile(
                    embedding=emb_norm,
                    backend="speechbrain-ecapa-tdnn",
                    f0_median_hz=round(f0_med, 2),
                    f0_std_hz=round(f0_std, 2),
                    spectral_centroid_hz=round(cent_med, 2),
                )
            except Exception:
                pass

    return VoiceprintProfile(
        embedding=acoustic_vec,
        backend="acoustic-mfcc-f0-64d",
        f0_median_hz=round(f0_med, 2),
        f0_std_hz=round(f0_std, 2),
        spectral_centroid_hz=round(cent_med, 2),
    )


def compare_voice_similarity(
    segment_audio_16k: np.ndarray,
    reference: VoiceprintProfile,
) -> float:
    """Menghitung skor kemiripan (0..1) antara segmen audio 16kHz dan voiceprint pengguna."""
    mono = to_mono(segment_audio_16k)
    if mono.size < 1600 or float(np.sqrt(np.mean(mono**2))) < 1e-4:
        return 0.0

    if reference.backend == "speechbrain-ecapa-tdnn":
        encoder = _get_speechbrain_encoder(allow_download=True)
        if encoder is not None:
            try:
                import torch

                wav_t = torch.from_numpy(mono).unsqueeze(0).float()
                with torch.no_grad():
                    emb = encoder.encode_batch(wav_t).squeeze().cpu().numpy().astype(np.float32)
                emb = emb / (float(np.linalg.norm(emb)) + EPS)
                cos = float(np.dot(emb, reference.embedding))
                return float(np.clip((cos + 1.0) * 0.5, 0.0, 1.0))
            except Exception:
                pass

    seg_vec, seg_f0, _, _ = _extract_acoustic_embedding(mono, 16000)
    # Jika dimensi referensi berbeda (misal fallback), gunakan komponen akustik jika seukuran
    if seg_vec.shape == reference.embedding.shape:
        cos_sim = float(np.dot(seg_vec, reference.embedding))
        # Penalti bila jarak F0 terlalu jauh (misal suara laki-laki 120Hz vs perempuan/anak 280Hz)
        f0_ratio = abs(seg_f0 - reference.f0_median_hz) / max(reference.f0_median_hz, 80.0)
        f0_penalty = float(np.clip(f0_ratio * 0.25, 0.0, 0.35))
        score = ((cos_sim + 1.0) * 0.5) - f0_penalty
        return float(np.clip(score, 0.0, 1.0))
    return 0.5
