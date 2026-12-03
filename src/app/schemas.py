"""Skema data Pydantic untuk seluruh hasil analisis video dan isolasi suara."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class VideoTechnicalReport(BaseModel):
    """Kriteria 1a & 1c: Analisis teknis video dan analisis durasi video."""

    file_name: str
    container_format: str
    file_size_mb: float
    width: int
    height: int
    aspect_ratio: str
    fps: float
    total_frames: int
    video_codec: str
    pixel_format: str
    video_bitrate_kbps: float
    has_audio_stream: bool
    audio_codec: str | None = None
    audio_sample_rate_hz: int | None = None
    audio_channels: int | None = None

    # Analisis durasi
    duration_seconds: float
    duration_formatted: str
    active_visual_seconds: float
    static_visual_seconds: float
    active_visual_ratio: float
    scene_cut_timestamps: list[float] = Field(default_factory=list)
    motion_timeline: list[dict[str, float]] = Field(default_factory=list)
    mean_motion_score: float


class VideoQualityReport(BaseModel):
    """Kriteria 1b: Analisis kualitas video."""

    overall_score: float
    quality_grade: str
    sharpness_score: float
    blur_ratio: float
    brightness_mean: float
    underexposed_ratio: float
    overexposed_ratio: float
    contrast_rms: float
    dynamic_range: float
    visual_noise_sigma: float
    compression_blockiness: float
    bits_per_pixel_per_frame: float
    diagnostics: list[str] = Field(default_factory=list)


class DominantColorItem(BaseModel):
    hex_code: str
    rgb: list[int]
    percentage: float
    color_name: str


class VideoColorReport(BaseModel):
    """Kriteria 1d: Analisis warna video."""

    dominant_colors: list[DominantColorItem] = Field(default_factory=list)
    mean_rgb: list[float]
    mean_hsv: list[float]
    color_temperature: str
    saturation_level: str
    brightness_mood: str
    color_timeline: list[dict[str, float | str]] = Field(default_factory=list)
    summary: str


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str
    speaker: str = "Pengguna"


class DiscussionTopicChapter(BaseModel):
    start: float
    end: float
    topic_label: str
    summary: str


class DiscussionAnalysisReport(BaseModel):
    """Kriteria 1e: Analisis pembahasan dalam video."""

    detected_language: str
    transcription_backend: str
    full_transcript: str
    segments: list[TranscriptSegment] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    chapters: list[DiscussionTopicChapter] = Field(default_factory=list)
    tone_or_emotion: str
    discussion_summary: str


class UserActivitySegment(BaseModel):
    start: float
    end: float
    activity: str
    details: str


class UserVisualBehaviorReport(BaseModel):
    """Kriteria 1f: Analisis pengguna, dan apa yang pengguna lakukan."""

    user_visible_in_video: bool
    user_presence_ratio: float
    max_faces_detected: int
    camera_layout_mode: str
    webcam_region: str | None = None
    screen_content_type: str
    head_motion_level: str
    hand_gesture_activity: str
    gaze_focus: str
    primary_user_activity: str
    activity_timeline: list[UserActivitySegment] = Field(default_factory=list)
    narrative_summary: str


class AudioProfileMetrics(BaseModel):
    """Metrik akustik dan kualitas suara."""

    duration_seconds: float
    sample_rate_hz: int
    channels: int
    lufs_integrated: float
    rms_dbfs: float
    peak_dbfs: float
    crest_factor_db: float
    noise_floor_dbfs: float
    estimated_snr_db: float
    spectral_centroid_hz: float
    spectral_rolloff_hz: float
    zero_crossing_rate: float
    clipping_samples: int
    speech_activity_ratio: float
    speech_segments: list[list[float]] = Field(default_factory=list)


class UserAudioRecordingReport(BaseModel):
    """Kriteria 2: Analisis rekaman audio dari pengguna."""

    file_name: str
    metrics: AudioProfileMetrics
    fundamental_freq_median_hz: float
    fundamental_freq_min_hz: float
    fundamental_freq_max_hz: float
    voice_register: str
    speaking_rate_segments_per_min: float
    transcript: str
    voiceprint_dimension: int
    quality_verdict: str
    similarity_to_video_speech: float
    sync_offset_seconds: float | None = None


class VideoAudioAnalysisReport(BaseModel):
    """Kriteria 1g: Analisis suara dalam video."""

    metrics: AudioProfileMetrics
    estimated_category_distribution: dict[str, float]
    audio_quality_verdict: str
    notes: list[str] = Field(default_factory=list)


class CategorySeparationReport(BaseModel):
    """Kriteria 3: Pemisahan suara dari video berdasarkan 4 kategori."""

    backend_used: str
    categories_energy_percent: dict[str, float]
    stem_files: dict[str, str]
    notes: list[str] = Field(default_factory=list)


class OverlapIsolationReport(BaseModel):
    """Kriteria 4a: Pengecekan & isolasi suara pengguna bertumpuk/ganda."""

    overlap_or_duplicate_detected: bool
    detection_types: list[str] = Field(default_factory=list)
    echo_delay_ms: float | None = None
    echo_correlation: float
    simultaneous_overlap_ratio: float
    cross_source_duplicate_detected: bool
    overlapping_segments: list[list[float]] = Field(default_factory=list)
    isolation_method: str
    final_user_voice_sources_count: int = 1
    isolated_primary_file: str
    removed_secondary_file: str | None = None
    summary: str


class NoiseIsolationReport(BaseModel):
    """Kriteria 4b: Isolasi suara noise agar suara video terdengar jelas."""

    hum_frequencies_removed_hz: list[float] = Field(default_factory=list)
    snr_before_db: float
    snr_after_db: float
    snr_improvement_db: float
    noise_floor_before_dbfs: float
    noise_floor_after_dbfs: float
    noise_reduction_db: float
    clean_user_voice_file: str
    isolated_noise_file: str
    clean_video_audio_file: str
    clean_video_file: str
    summary: str


class SystemProcessingReport(BaseModel):
    """Laporan lengkap sistem analisis video dan isolasi suara."""

    job_id: str
    programming_language: str = "Python 3.12 (FastAPI + PyTorch + OpenCV + MediaPipe + Whisper + FFmpeg)"
    video_technical: VideoTechnicalReport
    video_quality: VideoQualityReport
    video_color: VideoColorReport
    discussion: DiscussionAnalysisReport
    user_behavior: UserVisualBehaviorReport
    video_audio: VideoAudioAnalysisReport
    user_recording: UserAudioRecordingReport | None = None
    category_separation: CategorySeparationReport
    overlap_isolation: OverlapIsolationReport
    noise_isolation: NoiseIsolationReport
    output_directory: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: float = 0.0
    stage: str = "Menunggu"
    error: str | None = None
    report: SystemProcessingReport | None = None
