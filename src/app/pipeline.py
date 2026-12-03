"""Orkestrator utama end-to-end untuk analisis video, pemisahan suara 4 kategori, dan isolasi."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import numpy as np

from app.analyzers.audio_inspector import (
    analyze_audio_profile,
    analyze_user_recording,
    analyze_video_audio,
)
from app.analyzers.discussion import analyze_video_discussion
from app.analyzers.video_color import analyze_video_color
from app.analyzers.video_quality import analyze_video_quality
from app.analyzers.video_technical import analyze_video_technical, sample_video_frames
from app.analyzers.video_user import analyze_user_visual_behavior
from app.audio_pipeline.noise_isolator import isolate_noise_and_enhance
from app.audio_pipeline.overlap_isolator import isolate_single_user_voice
from app.audio_pipeline.separator import separate_video_audio_categories
from app.config import Settings, default_settings
from app.schemas import (
    CategorySeparationReport,
    NoiseIsolationReport,
    OverlapIsolationReport,
    SystemProcessingReport,
)
from app.utils.media import (
    extract_audio_to_wav,
    load_audio_array,
    remux_video_with_clean_audio,
    save_audio_wav,
)


ProgressCallback = Callable[[float, str], None]


def run_full_pipeline(
    video_path: Path,
    user_audio_path: Path | None = None,
    output_dir: Path | None = None,
    job_id: str | None = None,
    settings: Settings | None = None,
    on_progress: ProgressCallback | None = None,
) -> SystemProcessingReport:
    """Menjalankan seluruh alur kerja analisis video dan isolasi suara."""
    cfg = settings or default_settings
    cfg.ensure_dirs()

    jid = job_id or uuid4().hex[:10]
    out_dir = output_dir or (cfg.outputs_dir / jid)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    def _emit(pct: float, stage: str) -> None:
        if on_progress is not None:
            on_progress(pct, stage)

    _emit(5.0, "Memeriksa metadata & mengambil sampel frame video")
    sampled = sample_video_frames(
        video_path,
        sample_fps=cfg.video_sample_fps,
        max_frames=cfg.max_video_sample_frames,
    )

    _emit(15.0, "Menganalisis teknis video, durasi, kualitas, dan palet warna")
    video_tech = analyze_video_technical(sampled)
    video_qual = analyze_video_quality(sampled)
    video_color = analyze_video_color(sampled)

    sr = cfg.full_sample_rate
    raw_video_wav = work_dir / "video_audio_raw.wav"
    if sampled.metadata.has_audio_stream:
        _emit(25.0, "Mengekstrak audio dari file video")
        extract_audio_to_wav(video_path, raw_video_wav, sample_rate=sr, channels=2)
        video_audio, sr = load_audio_array(raw_video_wav, target_sr=sr, mono=False)
    else:
        n_silent = max(sr, int(round(sampled.metadata.duration_seconds * sr)))
        video_audio = np.zeros((n_silent, 2), dtype=np.float32)
        save_audio_wav(raw_video_wav, video_audio, sr)

    user_audio_report = None
    user_voiceprint = None
    user_audio_arr = None
    if user_audio_path is not None and user_audio_path.exists():
        _emit(35.0, "Menganalisis rekaman suara pengguna & membangun voiceprint")
        user_wav_norm = work_dir / "user_recording_norm.wav"
        extract_audio_to_wav(user_audio_path, user_wav_norm, sample_rate=sr, channels=2)
        user_audio_arr, _ = load_audio_array(user_wav_norm, target_sr=sr, mono=False)
        user_audio_report, user_voiceprint = analyze_user_recording(
            user_audio_path=user_audio_path,
            user_audio=user_audio_arr,
            sr=sr,
            video_audio=video_audio,
            speaker_backend=cfg.speaker_backend,
            whisper_backend=cfg.whisper_backend,
            whisper_model=cfg.whisper_model,
            allow_download=cfg.allow_model_download,
        )

    _emit(48.0, "Memisahkan audio video menjadi 4 kategori (Pengguna, Musik, Game, Lainnya)")
    stems = separate_video_audio_categories(
        video_audio=video_audio,
        sr=sr,
        user_voiceprint=user_voiceprint,
        separation_backend=cfg.separation_backend,
        demucs_model_name=cfg.demucs_model,
        user_match_threshold=cfg.user_match_threshold,
        allow_download=cfg.allow_model_download,
    )

    _emit(62.0, "Memeriksa & mengisolasi suara pengguna yang bertumpuk / ganda")
    overlap_res = isolate_single_user_voice(
        user_stem_stereo=stems.suara_pengguna,
        sr=sr,
        user_recording_audio=user_audio_arr,
        user_voiceprint=user_voiceprint,
        echo_corr_threshold=cfg.echo_correlation_threshold,
        allow_download=cfg.allow_model_download,
    )

    _emit(74.0, "Mengisolasi noise & menjernihkan suara video")
    noise_res = isolate_noise_and_enhance(
        original_video_audio=video_audio,
        isolated_user_audio=overlap_res.isolated_user_audio,
        music_audio=stems.suara_musik,
        game_audio=stems.suara_game,
        other_audio=stems.suara_lainnya,
        sr=sr,
        noise_reduction_strength=cfg.noise_reduction_strength,
        target_lufs=cfg.target_lufs,
        max_peak_dbfs=cfg.max_peak_dbfs,
    )

    # Simpan seluruh file output audio & video bersih
    f_user_raw = out_dir / "01a_suara_pengguna_raw.wav"
    f_user_single = out_dir / "01b_suara_pengguna_tunggal.wav"
    f_user_clean = out_dir / "01_suara_pengguna_bersih.wav"
    f_music = out_dir / "02_suara_musik.wav"
    f_game = out_dir / "03_suara_game.wav"
    f_other = out_dir / "04_suara_lainnya.wav"
    f_noise = out_dir / "05_suara_noise_terisolasi.wav"
    f_mix_clean = out_dir / "06_audio_video_bersih_tanpa_noise.wav"
    f_video_clean = out_dir / "07_video_hasil_bersih.mp4"

    save_audio_wav(f_user_raw, stems.suara_pengguna, sr)
    save_audio_wav(f_user_single, overlap_res.isolated_user_audio, sr)
    save_audio_wav(f_user_clean, noise_res.clean_user_voice, sr)
    save_audio_wav(f_music, noise_res.clean_music, sr)
    save_audio_wav(f_game, noise_res.clean_game, sr)
    save_audio_wav(f_other, noise_res.clean_other, sr)
    save_audio_wav(f_noise, noise_res.isolated_noise_stem, sr)
    save_audio_wav(f_mix_clean, noise_res.clean_video_mix, sr)

    f_removed_dup = None
    if overlap_res.overlap_or_duplicate_detected and float(np.max(np.abs(overlap_res.removed_secondary_audio))) > 1e-4:
        p_dup = out_dir / "01c_suara_pengguna_sekunder_dibuang.wav"
        save_audio_wav(p_dup, overlap_res.removed_secondary_audio, sr)
        f_removed_dup = p_dup.name

    remux_video_with_clean_audio(video_path, f_mix_clean, f_video_clean)

    _emit(84.0, "Menganalisis kualitas suara dalam video & membahas transkripsi isi video")
    video_audio_report = analyze_video_audio(
        video_audio=video_audio,
        sr=sr,
        category_distribution=stems.categories_energy_percent,
        allow_download=cfg.allow_model_download,
    )

    # Gunakan suara pengguna bersih untuk analisis pembahasan agar akurasi transkrip maksimal
    speech_for_discussion = (
        f_user_clean
        if float(np.max(np.abs(noise_res.clean_user_voice))) > 0.005
        else f_mix_clean
    )
    discussion_report = analyze_video_discussion(
        clean_speech_audio=speech_for_discussion,
        whisper_backend=cfg.whisper_backend,
        whisper_model=cfg.whisper_model,
        allow_download=cfg.allow_model_download,
    )

    _emit(94.0, "Menganalisis perilaku visual dan aktivitas pengguna di dalam video")
    clean_user_profile = analyze_audio_profile(
        noise_res.clean_user_voice,
        sr=sr,
        allow_download=cfg.allow_model_download,
    )
    user_speech_segs = (
        clean_user_profile.speech_segments
        if clean_user_profile.speech_segments
        else video_audio_report.metrics.speech_segments
    )
    user_behavior = analyze_user_visual_behavior(
        source=sampled,
        user_speech_segments=user_speech_segs,
        audio_category_shares=stems.categories_energy_percent,
        motion_timeline=video_tech.motion_timeline,
    )

    # Sinkronkan kembali konteks layar bila pembahasan video kosong
    if not discussion_report.full_transcript.strip():
        discussion_report = analyze_video_discussion(
            clean_speech_audio=speech_for_discussion,
            whisper_backend="off",
            allow_download=False,
            screen_context_hint=user_behavior.primary_user_activity,
        )

    cat_report = CategorySeparationReport(
        backend_used=stems.backend_used,
        categories_energy_percent=stems.categories_energy_percent,
        stem_files={
            "suara_pengguna": f_user_clean.name,
            "suara_musik": f_music.name,
            "suara_game": f_game.name,
            "suara_lainnya": f_other.name,
        },
        notes=stems.notes,
    )

    overlap_report = OverlapIsolationReport(
        overlap_or_duplicate_detected=overlap_res.overlap_or_duplicate_detected,
        detection_types=overlap_res.detection_types,
        echo_delay_ms=overlap_res.echo_delay_ms,
        echo_correlation=overlap_res.echo_correlation,
        simultaneous_overlap_ratio=overlap_res.simultaneous_overlap_ratio,
        cross_source_duplicate_detected=overlap_res.cross_source_duplicate_detected,
        overlapping_segments=overlap_res.overlapping_segments,
        isolation_method=overlap_res.isolation_method,
        final_user_voice_sources_count=1,
        isolated_primary_file=f_user_single.name,
        removed_secondary_file=f_removed_dup,
        summary=overlap_res.summary,
    )

    noise_report = NoiseIsolationReport(
        hum_frequencies_removed_hz=noise_res.hum_frequencies_removed_hz,
        snr_before_db=noise_res.snr_before_db,
        snr_after_db=noise_res.snr_after_db,
        snr_improvement_db=noise_res.snr_improvement_db,
        noise_floor_before_dbfs=noise_res.noise_floor_before_dbfs,
        noise_floor_after_dbfs=noise_res.noise_floor_after_dbfs,
        noise_reduction_db=noise_res.noise_reduction_db,
        clean_user_voice_file=f_user_clean.name,
        isolated_noise_file=f_noise.name,
        clean_video_audio_file=f_mix_clean.name,
        clean_video_file=f_video_clean.name,
        summary=noise_res.summary,
    )

    report = SystemProcessingReport(
        job_id=jid,
        video_technical=video_tech,
        video_quality=video_qual,
        video_color=video_color,
        discussion=discussion_report,
        user_behavior=user_behavior,
        video_audio=video_audio_report,
        user_recording=user_audio_report,
        category_separation=cat_report,
        overlap_isolation=overlap_report,
        noise_isolation=noise_report,
        output_directory=str(out_dir),
    )

    (out_dir / "report.json").write_text(
        json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _emit(100.0, "Selesai")
    return report
