"""Pengujian seluruh analyzer video (teknis, durasi, kualitas, warna, perilaku pengguna, pembahasan)."""

from __future__ import annotations

from pathlib import Path

from app.analyzers.discussion import _build_chapters, _extract_keywords, analyze_video_discussion
from app.analyzers.video_color import analyze_video_color
from app.analyzers.video_quality import analyze_video_quality
from app.analyzers.video_technical import analyze_video_technical, sample_video_frames
from app.analyzers.video_user import analyze_user_visual_behavior
from app.schemas import TranscriptSegment


def test_video_technical_quality_color_and_user(synthetic_media_bundle: dict[str, Path]) -> None:
    video_path = synthetic_media_bundle["video"]
    sampled = sample_video_frames(video_path, sample_fps=4.0, max_frames=30)

    tech = analyze_video_technical(sampled)
    assert tech.width == 640
    assert tech.height == 360
    assert 5.5 <= tech.duration_seconds <= 6.5
    assert tech.has_audio_stream is True
    assert tech.active_visual_seconds > 0.5
    assert len(tech.scene_cut_timestamps) >= 1

    qual = analyze_video_quality(sampled)
    assert 0.0 <= qual.overall_score <= 100.0
    assert qual.quality_grade in {"Sangat Baik", "Baik", "Cukup", "Perlu Perbaikan"}
    assert qual.sharpness_score > 0.0
    assert len(qual.diagnostics) >= 1

    color = analyze_video_color(sampled)
    assert len(color.dominant_colors) >= 2
    total_pct = sum(c.percentage for c in color.dominant_colors)
    assert 98.0 <= total_pct <= 102.0
    assert all(c.hex_code.startswith("#") and len(c.hex_code) == 7 for c in color.dominant_colors)

    behavior = analyze_user_visual_behavior(
        sampled,
        user_speech_segments=[[0.4, 2.2], [3.4, 5.1]],
        audio_category_shares={"suara_pengguna": 40.0, "suara_musik": 30.0, "suara_game": 22.0, "suara_lainnya": 8.0},
        motion_timeline=tech.motion_timeline,
    )
    assert behavior.primary_user_activity
    assert len(behavior.activity_timeline) >= 2
    assert "Pengguna" in behavior.narrative_summary or "Wajah" in behavior.narrative_summary


def test_discussion_keyword_and_chapter_logic(tmp_path: Path) -> None:
    text = (
        "Hari ini kita membahas isolasi suara game dan musik latar di Python. "
        "Isolasi suara membantu memisahkan noise listrik agar suara game tetap jelas."
    )
    kws = _extract_keywords(text, top_k=5)
    assert "isolasi" in kws or "isolasi suara" in kws
    assert "suara" in kws

    segs = [
        TranscriptSegment(start=0.0, end=2.5, text="Pembukaan membahas sistem isolasi suara."),
        TranscriptSegment(start=8.0, end=12.0, text="Bagian kedua menjelaskan pemisahan musik dan suara game."),
    ]
    chapters = _build_chapters(segs)
    assert len(chapters) == 2

    dummy_wav = tmp_path / "empty.wav"
    dummy_wav.write_bytes(b"")
    rep = analyze_video_discussion(
        dummy_wav,
        whisper_backend="off",
        allow_download=False,
        screen_context_hint="Gameplay Interaktif",
    )
    assert "gameplay interaktif" in rep.discussion_summary.lower()
