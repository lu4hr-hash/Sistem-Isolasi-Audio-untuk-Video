"""Konfigurasi sistem untuk analisis video, isolasi suara, dan web server."""

import os
from pathlib import Path
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _configure_local_caches(project_root: Path) -> None:
    """Mengarahkan cache runtime (seperti matplotlib) ke direktori proyek agar aman."""
    mpl_dir = project_root / "data" / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))


class Settings(BaseSettings):
    """Pengaturan global aplikasi."""

    model_config = SettingsConfigDict(
        env_prefix="SVI_",
        env_file=".env",
        extra="ignore",
    )

    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )
    data_dir: Path | None = None

    # Sample rates standar pipeline
    full_sample_rate: int = 44100
    speech_sample_rate: int = 16000
    target_lufs: float = -16.0
    max_peak_dbfs: float = -1.0

    # Video sampling
    max_video_sample_frames: int = 120
    video_sample_fps: float = 2.0

    # Backend model AI/ML
    separation_backend: Literal["auto", "demucs", "dsp"] = "auto"
    demucs_model: str = "htdemucs"
    whisper_backend: Literal["auto", "faster-whisper", "openai-whisper", "off"] = "auto"
    whisper_model: str = "auto"
    speaker_backend: Literal["auto", "speechbrain", "acoustic"] = "auto"
    allow_model_download: bool = True

    # Thresholds analisis & isolasi suara
    user_match_threshold: float = 0.56
    echo_correlation_threshold: float = 0.28
    overlap_energy_threshold: float = 0.22
    noise_reduction_strength: float = 0.85

    @property
    def resolved_data_dir(self) -> Path:
        return self.data_dir if self.data_dir is not None else self.project_root / "data"

    @property
    def uploads_dir(self) -> Path:
        return self.resolved_data_dir / "uploads"

    @property
    def outputs_dir(self) -> Path:
        return self.resolved_data_dir / "outputs"

    @property
    def jobs_dir(self) -> Path:
        return self.resolved_data_dir / "jobs"

    def ensure_dirs(self) -> None:
        _configure_local_caches(self.project_root)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)


default_settings = Settings()
_configure_local_caches(default_settings.project_root)
