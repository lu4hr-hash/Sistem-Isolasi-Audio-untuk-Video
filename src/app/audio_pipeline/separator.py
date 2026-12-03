"""Kriteria 3: Pemisahan suara dari video ke 4 kategori (Pengguna, Musik, Game, Lainnya)."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy import ndimage, signal

from app.audio_pipeline.voiceprint import (
    VoiceprintProfile,
    build_voiceprint,
    compare_voice_similarity,
)
from app.utils.audio_math import EPS, ensure_stereo, match_length, to_mono


@dataclass
class SeparatedStems:
    suara_pengguna: np.ndarray
    suara_musik: np.ndarray
    suara_game: np.ndarray
    suara_lainnya: np.ndarray
    backend_used: str
    categories_energy_percent: dict[str, float]
    notes: list[str]


_DEMUCS_MODEL = None
_DEMUCS_FAILED = False
_AST_PIPELINE = None
_AST_FAILED = False


def _get_demucs_model(model_name: str, allow_download: bool):
    global _DEMUCS_MODEL, _DEMUCS_FAILED
    if _DEMUCS_MODEL is not None:
        return _DEMUCS_MODEL
    if _DEMUCS_FAILED or not allow_download:
        return None
    try:
        from demucs.pretrained import get_model

        model = get_model(model_name)
        model.cpu()
        model.eval()
        _DEMUCS_MODEL = model
        return _DEMUCS_MODEL
    except Exception:
        _DEMUCS_FAILED = True
        return None


def _get_ast_classifier(allow_download: bool):
    global _AST_PIPELINE, _AST_FAILED
    if _AST_PIPELINE is not None:
        return _AST_PIPELINE
    if _AST_FAILED or not allow_download:
        return None
    try:
        from transformers import pipeline

        _AST_PIPELINE = pipeline(
            "audio-classification",
            model="MIT/ast-finetuned-audioset-10-10-0.4593",
            device=-1,
        )
        return _AST_PIPELINE
    except Exception:
        _AST_FAILED = True
        return None


def _separate_with_demucs(
    stereo_44k: np.ndarray,
    sr: int,
    model,
) -> dict[str, np.ndarray]:
    """Menjalankan Demucs htdemucs pada audio stereo -> vocals, drums, bass, other."""
    import torch
    from demucs.apply import apply_model

    # stereo_44k shape: (N, 2) -> (1, 2, N)
    wav = torch.from_numpy(stereo_44k.T).unsqueeze(0).float()
    ref_mean = wav.mean(dim=(1, 2), keepdim=True)
    ref_std = wav.std(dim=(1, 2), keepdim=True) + 1e-6
    wav_norm = (wav - ref_mean) / ref_std

    with torch.no_grad():
        sources = apply_model(model, wav_norm, device="cpu", split=True, overlap=0.25, progress=False)
    sources = sources * ref_std + ref_mean
    sources_np = sources.squeeze(0).cpu().numpy()  # (S, 2, N)

    out: dict[str, np.ndarray] = {}
    for idx, name in enumerate(model.sources):
        out[name] = match_length(sources_np[idx].T.astype(np.float32), len(stereo_44k))
    return out


def _separate_vocals_dsp(stereo: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Pemisahan vokal/ucapan dari latar instrumen/SFX dengan STFT HPSS + Speech-Band Masking."""
    n_fft = 2048
    hop = 512
    mono = to_mono(stereo)
    D = librosa.stft(mono, n_fft=n_fft, hop_length=hop)
    mag = np.abs(D)

    # HPSS memisahkan harmonik kontinu (musik pad/chord) vs perkusif tajam (drum/tembakan)
    H, P = librosa.decompose.hpss(mag, margin=(2.0, 2.5))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Ucapan manusia memiliki energi dominan 110..4200 Hz dan struktur formant dinamis
    speech_band = ((freqs >= 100.0) & (freqs <= 4300.0)).astype(np.float32)[:, None]
    low_band = (freqs < 95.0).astype(np.float32)[:, None]
    high_sfx = (freqs > 5200.0).astype(np.float32)[:, None]

    # Hitung rasio fluktuasi temporal (ucapan berubah tiap 80-250ms, nada musik lebih stabil)
    local_smooth = ndimage.uniform_filter(mag, size=(1, 25))
    flux_ratio = np.abs(mag - local_smooth) / (local_smooth + EPS)
    vocal_cue = np.clip(flux_ratio * 1.15, 0.0, 1.0) * speech_band

    # Kurangi bobot bila sangat perkusif (P jauh lebih besar dari H) atau dominan sub-bass
    perc_dominance = P / (H + P + EPS)
    non_perc = np.clip(1.25 - perc_dominance * 0.9, 0.0, 1.0)
    vocal_mask = np.clip(vocal_cue * non_perc * (1.0 - 0.85 * low_band) * (1.0 - 0.7 * high_sfx), 0.0, 1.0)
    vocal_mask = ndimage.gaussian_filter(vocal_mask, sigma=(1.2, 2.0))
    vocal_mask = np.clip(vocal_mask, 0.0, 1.0)

    out_vocal = np.zeros_like(stereo)
    out_bg = np.zeros_like(stereo)
    for ch in range(stereo.shape[1]):
        D_ch = librosa.stft(stereo[:, ch], n_fft=n_fft, hop_length=hop)
        v_ch = librosa.istft(D_ch * vocal_mask, hop_length=hop, length=len(stereo))
        b_ch = librosa.istft(D_ch * (1.0 - vocal_mask), hop_length=hop, length=len(stereo))
        out_vocal[:, ch] = v_ch
        out_bg[:, ch] = b_ch
    return out_vocal.astype(np.float32), out_bg.astype(np.float32)


def _classify_music_game_other_masks(
    non_user_stereo: np.ndarray,
    drums_stereo: np.ndarray | None,
    bass_stereo: np.ndarray | None,
    sr: int,
    allow_download: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Memisahkan sinyal non-pengguna menjadi Musik, Game, dan Lainnya lewat STFT + AST/Akustik."""
    notes: list[str] = []
    mono = to_mono(non_user_stereo)
    n_samples = len(non_user_stereo)
    if float(np.max(np.abs(mono))) < 1e-5:
        zeros = np.zeros_like(non_user_stereo)
        return zeros, zeros, zeros, ["Sinyal non-pengguna hampir senyap."]

    n_fft = 2048
    hop = 512
    D_mono = librosa.stft(mono, n_fft=n_fft, hop_length=hop)
    mag = np.abs(D_mono)
    n_freqs, n_frames = mag.shape
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Fitur spektral dan temporal per frame STFT
    H_mag, P_mag = librosa.decompose.hpss(mag, margin=(2.0, 2.0))
    chroma = librosa.feature.chroma_stft(S=mag**2, sr=sr)
    chroma_flux = np.mean(np.abs(np.diff(chroma, axis=1, prepend=chroma[:, :1])), axis=0)
    flatness = librosa.feature.spectral_flatness(S=mag + EPS)[0]
    onset_env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(mag + EPS), sr=sr)

    # Kekuatan tempo/ketukan berulang (ciri khas musik dibanding suara tembakan/UI game)
    tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, win_length=min(128, max(16, n_frames)))
    beat_periodicity = np.max(tempogram[4:], axis=0) if tempogram.shape[0] > 5 else np.zeros(n_frames)
    beat_periodicity = beat_periodicity / (np.max(beat_periodicity) + EPS)

    # Energi band frekuensi
    low_band = (freqs < 250.0)[:, None]
    mid_band = ((freqs >= 250.0) & (freqs <= 3800.0))[:, None]
    high_sfx_band = (freqs > 3800.0)[:, None]

    # Probabilitas per window 0.8 detik
    win_frames = max(4, int(0.8 * sr / hop))
    ast = _get_ast_classifier(allow_download=allow_download)
    ast_music_curve = np.zeros(n_frames, dtype=np.float32)
    ast_game_curve = np.zeros(n_frames, dtype=np.float32)
    ast_other_curve = np.zeros(n_frames, dtype=np.float32)
    ast_used = False

    if ast is not None:
        try:
            mono_16k = librosa.resample(mono, orig_sr=sr, target_sr=16000) if sr != 16000 else mono
            step_sec = 1.0
            win_sec = 1.6
            t = 0.0
            dur = len(mono_16k) / 16000.0
            while t < dur:
                s_idx = int(t * 16000)
                e_idx = min(len(mono_16k), int((t + win_sec) * 16000))
                chunk = mono_16k[s_idx:e_idx]
                if len(chunk) >= 3200 and float(np.sqrt(np.mean(chunk**2))) > 1e-4:
                    preds = ast({"raw": chunk, "sampling_rate": 16000}, top_k=6)
                    pm, pg, po = 0.0, 0.0, 0.0
                    for p in preds:
                        lbl = str(p["label"]).lower()
                        sc = float(p["score"])
                        if any(k in lbl for k in ("music", "singing", "guitar", "piano", "drum", "synth", "orchestra", "pop", "rock", "electronic")):
                            pm += sc
                        elif any(k in lbl for k in ("video game", "gunshot", "explosion", "laser", "beep", "footsteps", "siren", "engine", "crash", "whoosh", "sword", "scream", "speech")):
                            pg += sc
                        else:
                            po += sc
                    f0 = int((t * sr) / hop)
                    f1 = min(n_frames, int(((t + step_sec) * sr) / hop))
                    if f1 > f0:
                        ast_music_curve[f0:f1] = pm
                        ast_game_curve[f0:f1] = pg
                        ast_other_curve[f0:f1] = po
                t += step_sec
            ast_used = True
            notes.append("Klasifikasi Musik/Game/Lainnya diperkuat dengan AudioSet AST.")
        except Exception:
            ast_used = False

    # Hitung rasio harmonik vs perkusif dan kestabilan chroma per frame
    h_energy = np.sum(H_mag, axis=0)
    p_energy = np.sum(P_mag, axis=0)
    total_e = h_energy + p_energy + EPS
    harm_ratio = h_energy / total_e
    perc_ratio = p_energy / total_e

    # Skor berbasis sinyal:
    # 1. Musik: harmonik tinggi, chroma stabil (flux rendah), ketukan periodik, atau stem Demucs drums+bass
    music_score_t = (
        0.42 * ndimage.uniform_filter1d(harm_ratio, size=win_frames)
        + 0.35 * ndimage.uniform_filter1d(beat_periodicity, size=win_frames)
        + 0.23 * np.clip(1.0 - ndimage.uniform_filter1d(chroma_flux, size=win_frames) * 2.2, 0.0, 1.0)
    )
    if drums_stereo is not None and bass_stereo is not None:
        db_mono = to_mono(drums_stereo + bass_stereo)
        db_mag = np.abs(librosa.stft(db_mono, n_fft=n_fft, hop_length=hop))
        db_ratio = np.sum(db_mag, axis=0) / (np.sum(mag, axis=0) + EPS)
        music_score_t = 0.65 * music_score_t + 0.35 * ndimage.uniform_filter1d(np.clip(db_ratio, 0.0, 1.0), size=win_frames)

    # 2. Game: serangan transien tajam (onset/crest tinggi) namun tidak periodik seperti musik, ditambah energi SFX
    onset_norm = onset_env / (np.percentile(onset_env, 95) + EPS)
    transient_burst = np.clip(onset_norm * (1.1 - 0.55 * beat_periodicity), 0.0, 1.0)
    game_score_t = (
        0.52 * ndimage.uniform_filter1d(transient_burst, size=max(3, win_frames // 2))
        + 0.30 * ndimage.uniform_filter1d(perc_ratio * (1.0 - beat_periodicity * 0.6), size=max(3, win_frames // 2))
        + 0.18 * ndimage.uniform_filter1d(np.clip(chroma_flux * 2.0, 0.0, 1.0), size=max(3, win_frames // 2))
    )

    # 3. Lainnya: sinyal broadband/stasioner ber-flatness tinggi (angin, ruangan, noise ringan, ambient non-tonal)
    other_score_t = (
        0.55 * ndimage.uniform_filter1d(np.clip(flatness * 3.0, 0.0, 1.0), size=win_frames)
        + 0.45 * np.clip(1.0 - np.maximum(music_score_t, game_score_t), 0.0, 1.0)
    )

    if ast_used:
        music_score_t = 0.55 * music_score_t + 0.45 * ast_music_curve
        game_score_t = 0.55 * game_score_t + 0.45 * ast_game_curve
        other_score_t = 0.55 * other_score_t + 0.45 * ast_other_curve

    # Bangun Wiener time-frequency mask 2D (n_freqs, n_frames)
    harm_tf = H_mag / (H_mag + P_mag + EPS)
    perc_tf = P_mag / (H_mag + P_mag + EPS)

    w_music = music_score_t[None, :] * (0.55 * harm_tf + 0.35 * (low_band + mid_band) + 0.10)
    w_game = game_score_t[None, :] * (0.55 * perc_tf + 0.30 * (mid_band + high_sfx_band) + 0.15)
    w_other = other_score_t[None, :] * (0.45 + 0.55 * np.clip(flatness[None, :] * 2.5, 0.0, 1.0))

    # Pangkatkan (Wiener power ratio) lalu normalisasi agar total mask == 1
    p = 1.6
    m_pow = np.power(np.maximum(w_music, 1e-4), p)
    g_pow = np.power(np.maximum(w_game, 1e-4), p)
    o_pow = np.power(np.maximum(w_other, 1e-4), p)
    denom = m_pow + g_pow + o_pow + EPS

    mask_music = ndimage.gaussian_filter(m_pow / denom, sigma=(1.0, 1.5))
    mask_game = ndimage.gaussian_filter(g_pow / denom, sigma=(1.0, 1.5))
    mask_other = ndimage.gaussian_filter(o_pow / denom, sigma=(1.0, 1.5))
    mask_sum = mask_music + mask_game + mask_other + EPS
    mask_music /= mask_sum
    mask_game /= mask_sum
    mask_other /= mask_sum

    st_music = np.zeros_like(non_user_stereo)
    st_game = np.zeros_like(non_user_stereo)
    st_other = np.zeros_like(non_user_stereo)

    for ch in range(non_user_stereo.shape[1]):
        D_ch = librosa.stft(non_user_stereo[:, ch], n_fft=n_fft, hop_length=hop)
        st_music[:, ch] = librosa.istft(D_ch * mask_music, hop_length=hop, length=n_samples)
        st_game[:, ch] = librosa.istft(D_ch * mask_game, hop_length=hop, length=n_samples)
        st_other[:, ch] = librosa.istft(D_ch * mask_other, hop_length=hop, length=n_samples)

    return (
        st_music.astype(np.float32),
        st_game.astype(np.float32),
        st_other.astype(np.float32),
        notes,
    )


def separate_video_audio_categories(
    video_audio: np.ndarray,
    sr: int,
    user_voiceprint: VoiceprintProfile | None = None,
    separation_backend: str = "auto",
    demucs_model_name: str = "htdemucs",
    user_match_threshold: float = 0.56,
    allow_download: bool = True,
) -> SeparatedStems:
    """Kriteria 3: Memisahkan audio video menjadi suara_pengguna, suara_musik, suara_game, dan suara_lainnya."""
    stereo = ensure_stereo(video_audio)
    n_samples = len(stereo)
    notes: list[str] = []

    demucs_model = None
    if separation_backend in ("auto", "demucs"):
        demucs_model = _get_demucs_model(demucs_model_name, allow_download=allow_download)

    drums_stem = None
    bass_stem = None
    if demucs_model is not None:
        stems = _separate_with_demucs(stereo, sr, demucs_model)
        vocals_stem = stems.get("vocals", np.zeros_like(stereo))
        drums_stem = stems.get("drums")
        bass_stem = stems.get("bass")
        other_bg = (
            stems.get("drums", np.zeros_like(stereo))
            + stems.get("bass", np.zeros_like(stereo))
            + stems.get("other", np.zeros_like(stereo))
        )
        backend_used = f"Demucs ({demucs_model_name}) + Voiceprint + Wiener-AST"
        notes.append("Pemisahan neural Demucs berhasil mengekstrak vokal dan instrumen.")
    else:
        vocals_stem, other_bg = _separate_vocals_dsp(stereo, sr)
        backend_used = "DSP STFT-HPSS + Voiceprint + Wiener Soft-Mask"
        notes.append("Menggunakan pemisah sinyal STFT-HPSS + Wiener Soft-Mask.")

    # Ekstrak suara pengguna dari vocals_stem dengan pencocokan voiceprint per window 0.5s
    vocal_mono = to_mono(vocals_stem)
    vocal_16k = librosa.resample(vocal_mono, orig_sr=sr, target_sr=16000) if sr != 16000 else vocal_mono

    if user_voiceprint is None:
        # Jika pengguna tidak memberi file audio referensi, bangun voiceprint dari segmen ucapan paling dominan
        user_voiceprint = build_voiceprint(vocals_stem, sr=sr, backend="acoustic", allow_download=False)
        notes.append("Voiceprint dibangun otomatis dari ucapan dominan dalam video.")

    win_sec = 0.60
    hop_sec = 0.20
    win_n = int(win_sec * sr)
    hop_n = int(hop_sec * sr)
    win_16k = int(win_sec * 16000)

    user_gate = np.zeros(n_samples, dtype=np.float32)
    weight_acc = np.zeros(n_samples, dtype=np.float32)
    hann = np.hanning(win_n).astype(np.float32)

    rms_global = float(np.sqrt(np.mean(vocal_mono**2) + EPS))
    pos = 0
    while pos < n_samples:
        end = min(n_samples, pos + win_n)
        seg = vocal_mono[pos:end]
        seg_rms = float(np.sqrt(np.mean(seg**2) + EPS))
        w = hann[: end - pos]

        if seg_rms < max(rms_global * 0.12, 0.0025):
            prob_user = 0.0
        else:
            p16 = int(pos * 16000 / sr)
            seg_16k = vocal_16k[p16 : min(len(vocal_16k), p16 + win_16k)]
            sim = compare_voice_similarity(seg_16k, user_voiceprint)
            # Soft sigmoid ramp sekitar threshold agar tidak menimbulkan bunyi klik
            prob_user = float(1.0 / (1.0 + np.exp(-14.0 * (sim - (user_match_threshold - 0.06)))))
            if sim >= user_match_threshold:
                prob_user = max(prob_user, 0.85)
            elif sim < user_match_threshold - 0.14:
                prob_user = min(prob_user, 0.10)

        user_gate[pos:end] += prob_user * w
        weight_acc[pos:end] += w
        pos += hop_n

    user_gate = np.clip(user_gate / np.maximum(weight_acc, 1e-4), 0.0, 1.0)[:, None]
    suara_pengguna = (vocals_stem * user_gate).astype(np.float32)
    non_user_vocals = (vocals_stem * (1.0 - user_gate)).astype(np.float32)

    non_user_total = (other_bg + non_user_vocals).astype(np.float32)
    suara_musik, suara_game, suara_lainnya, cat_notes = _classify_music_game_other_masks(
        non_user_stereo=non_user_total,
        drums_stereo=drums_stem,
        bass_stereo=bass_stem,
        sr=sr,
        allow_download=allow_download,
    )
    notes.extend(cat_notes)

    energies = {
        "suara_pengguna": float(np.sum(np.square(suara_pengguna))),
        "suara_musik": float(np.sum(np.square(suara_musik))),
        "suara_game": float(np.sum(np.square(suara_game))),
        "suara_lainnya": float(np.sum(np.square(suara_lainnya))),
    }
    total_energy = sum(energies.values()) + EPS
    energy_pct = {k: round((v / total_energy) * 100.0, 2) for k, v in energies.items()}

    return SeparatedStems(
        suara_pengguna=suara_pengguna,
        suara_musik=suara_musik,
        suara_game=suara_game,
        suara_lainnya=suara_lainnya,
        backend_used=backend_used,
        categories_energy_percent=energy_pct,
        notes=notes,
    )
