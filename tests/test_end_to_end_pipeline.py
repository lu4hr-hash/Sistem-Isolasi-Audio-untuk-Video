"""Pengujian integrasi end-to-end (pipeline lengkap, CLI, dan server FastAPI)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.cli import main as cli_main
from app.config import Settings
from app.pipeline import run_full_pipeline
from app.utils.media import probe_media
from app.web.server import create_app


def test_end_to_end_pipeline_and_outputs(
    synthetic_media_bundle: dict[str, Path],
    tmp_path: Path,
) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        separation_backend="dsp",
        whisper_backend="off",
        speaker_backend="acoustic",
        allow_model_download=False,
        max_video_sample_frames=36,
    )
    out_dir = tmp_path / "out_job"
    report = run_full_pipeline(
        video_path=synthetic_media_bundle["video"],
        user_audio_path=synthetic_media_bundle["user_audio"],
        output_dir=out_dir,
        job_id="testjob1",
        settings=cfg,
    )

    assert "Python" in report.programming_language
    assert report.video_technical.width == 640
    assert report.user_recording is not None
    assert report.overlap_isolation.final_user_voice_sources_count == 1
    assert report.overlap_isolation.overlap_or_duplicate_detected is True
    assert report.noise_isolation.snr_improvement_db > 0.0

    expected_files = [
        "report.json",
        "01_suara_pengguna_bersih.wav",
        "02_suara_musik.wav",
        "03_suara_game.wav",
        "04_suara_lainnya.wav",
        "05_suara_noise_terisolasi.wav",
        "06_audio_video_bersih_tanpa_noise.wav",
        "07_video_hasil_bersih.mp4",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Output hilang/kosong: {fname}"

    clean_meta = probe_media(out_dir / "07_video_hasil_bersih.mp4")
    assert clean_meta.width == 640
    assert clean_meta.has_audio_stream is True

    loaded_json = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert loaded_json["job_id"] == "testjob1"


def test_fastapi_endpoints_and_upload(
    synthetic_media_bundle: dict[str, Path],
    tmp_path: Path,
) -> None:
    cfg = Settings(
        data_dir=tmp_path / "web_data",
        separation_backend="dsp",
        whisper_backend="off",
        speaker_backend="acoustic",
        allow_model_download=False,
        max_video_sample_frames=24,
    )
    app = create_app(cfg)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"

    with (
        synthetic_media_bundle["video"].open("rb") as vf,
        synthetic_media_bundle["user_audio"].open("rb") as uf,
    ):
        resp = client.post(
            "/api/jobs",
            files={
                "video_file": ("test.mp4", vf, "video/mp4"),
                "user_audio_file": ("user.wav", uf, "audio/wav"),
            },
            data={
                "separation_backend": "dsp",
                "whisper_backend": "off",
                "noise_reduction_strength": "0.85",
            },
        )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    # TestClient menjalankan BackgroundTasks secara sinkron sebelum response, namun tetap poll aman
    final_data = None
    for _ in range(20):
        st = client.get(f"/api/jobs/{job_id}")
        assert st.status_code == 200
        payload = st.json()
        if payload["status"] in ("completed", "failed"):
            final_data = payload
            break
        time.sleep(0.1)

    assert final_data is not None
    assert final_data["status"] == "completed"
    assert final_data["report"]["overlap_isolation"]["final_user_voice_sources_count"] == 1

    dl = client.get(f"/api/jobs/{job_id}/files/01_suara_pengguna_bersih.wav")
    assert dl.status_code == 200
    assert len(dl.content) > 1000

    # Uji proteksi path traversal
    bad = client.get(f"/api/jobs/{job_id}/files/..%2F..%2Fpyproject.toml")
    assert bad.status_code == 404


def test_cli_analyze_command(
    synthetic_media_bundle: dict[str, Path],
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "cli_out"
    rc = cli_main(
        [
            "analyze",
            "--video",
            str(synthetic_media_bundle["video"]),
            "--user-audio",
            str(synthetic_media_bundle["user_audio"]),
            "--out",
            str(out_dir),
            "--separation",
            "dsp",
            "--whisper",
            "off",
            "--offline",
        ]
    )
    assert rc == 0
    assert (out_dir / "report.json").is_file()
    assert (out_dir / "07_video_hasil_bersih.mp4").is_file()
