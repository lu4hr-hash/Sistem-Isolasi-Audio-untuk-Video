"""Pengujian pemisahan 4 kategori audio, deduplikasi suara bertumpuk/ganda, dan isolasi noise."""

from __future__ import annotations

import numpy as np

from app.audio_pipeline.noise_isolator import isolate_noise_and_enhance
from app.audio_pipeline.overlap_isolator import isolate_single_user_voice
from app.audio_pipeline.separator import separate_video_audio_categories
from app.audio_pipeline.voiceprint import build_voiceprint
from app.utils.audio_math import ensure_stereo, estimate_noise_floor_and_snr, to_mono
from tests.conftest import (
    synthesize_game_sfx,
    synthesize_harmonic_voice,
    synthesize_music_track,
)


def test_four_category_separation_energy_balance() -> None:
    sr = 44100
    dur = 4.5
    user_ref = synthesize_harmonic_voice(2.0, sr, f0_hz=138.0, active_intervals=[(0.1, 1.8)])
    vp = build_voiceprint(user_ref, sr, backend="acoustic", allow_download=False)

    user_track = synthesize_harmonic_voice(dur, sr, f0_hz=138.0, active_intervals=[(0.3, 1.9), (2.6, 4.0)])
    music_track = synthesize_music_track(dur, sr) * 0.45
    game_track = synthesize_game_sfx(dur, sr)
    mix = ensure_stereo(user_track + music_track + game_track)

    stems = separate_video_audio_categories(
        mix,
        sr=sr,
        user_voiceprint=vp,
        separation_backend="dsp",
        allow_download=False,
    )
    total_pct = sum(stems.categories_energy_percent.values())
    assert 99.0 <= total_pct <= 101.0
    assert set(stems.categories_energy_percent.keys()) == {
        "suara_pengguna",
        "suara_musik",
        "suara_game",
        "suara_lainnya",
    }
    assert stems.categories_energy_percent["suara_pengguna"] > 5.0
    assert stems.categories_energy_percent["suara_musik"] > 5.0


def test_overlap_delayed_duplicate_isolation() -> None:
    sr = 44100
    dur = 4.0
    clean_user = synthesize_harmonic_voice(dur, sr, f0_hz=142.0, active_intervals=[(0.2, 3.6)])
    vp = build_voiceprint(clean_user, sr, backend="acoustic", allow_download=False)

    # Tambahkan gema/suara ganda tertunda 110ms
    lag = int(0.110 * sr)
    doubled = clean_user.copy()
    doubled[lag:] += 0.65 * clean_user[:-lag]

    res = isolate_single_user_voice(
        ensure_stereo(doubled),
        sr=sr,
        user_voiceprint=vp,
        echo_corr_threshold=0.25,
        allow_download=False,
    )
    assert res.overlap_or_duplicate_detected is True
    assert res.echo_delay_ms is not None
    assert 90.0 <= res.echo_delay_ms <= 130.0
    assert float(np.sqrt(np.mean(res.removed_secondary_audio**2))) > 0.005


def test_overlap_simultaneous_stereo_voices_isolation() -> None:
    sr = 44100
    dur = 3.5
    user_primary = synthesize_harmonic_voice(dur, sr, f0_hz=130.0, active_intervals=[(0.2, 3.2)])
    other_speaker = synthesize_harmonic_voice(dur, sr, f0_hz=260.0, syllable_rate_hz=4.7, active_intervals=[(0.2, 3.2)])
    vp = build_voiceprint(user_primary, sr, backend="acoustic", allow_download=False)

    # Dua pembicara bertumpuk simultan di kanal L & R berbeda panning
    ch_left = 0.85 * user_primary + 0.30 * other_speaker
    ch_right = 0.25 * user_primary + 0.85 * other_speaker
    stereo_overlap = np.stack([ch_left, ch_right], axis=1).astype(np.float32)

    res = isolate_single_user_voice(
        stereo_overlap,
        sr=sr,
        user_voiceprint=vp,
        allow_download=False,
    )
    assert res.overlap_or_duplicate_detected is True
    assert any("Bertumpuk" in d for d in res.detection_types)
    assert float(np.max(np.abs(res.isolated_user_audio))) > 0.05
    assert float(np.max(np.abs(res.removed_secondary_audio))) > 0.05


def test_noise_isolation_improves_snr_and_removes_hum() -> None:
    sr = 44100
    dur = 4.0
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    rng = np.random.default_rng(99)

    clean_voice = synthesize_harmonic_voice(dur, sr, f0_hz=140.0, active_intervals=[(0.8, 2.8)])
    hum_50 = 0.055 * np.sin(2.0 * np.pi * 50.0 * t)
    hiss = rng.normal(0, 0.035, len(t)).astype(np.float32)
    noisy_voice = ensure_stereo(clean_voice + hum_50 + hiss)
    zeros = np.zeros_like(noisy_voice)

    nf_before, snr_before = estimate_noise_floor_and_snr(to_mono(noisy_voice), sr)

    res = isolate_noise_and_enhance(
        original_video_audio=noisy_voice,
        isolated_user_audio=noisy_voice,
        music_audio=zeros,
        game_audio=zeros,
        other_audio=zeros,
        sr=sr,
        noise_reduction_strength=0.88,
    )

    assert 50.0 in res.hum_frequencies_removed_hz
    assert res.snr_after_db > snr_before
    assert res.noise_floor_after_dbfs < nf_before
    assert float(np.max(np.abs(res.isolated_noise_stem))) > 0.01
