"""API FastAPI untuk upload media, proses analisis & isolasi suara, dan streaming hasil."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import Settings, default_settings
from app.pipeline import run_full_pipeline
from app.schemas import JobStatusResponse, SystemProcessingReport

STATIC_DIR = Path(__file__).resolve().parent / "static"


class LocalJobRequest(BaseModel):
    video_path: str
    user_audio_path: str | None = None
    separation_backend: Literal["auto", "demucs", "dsp"] = "auto"
    whisper_backend: Literal["auto", "faster-whisper", "openai-whisper", "off"] = "auto"
    noise_reduction_strength: float = 0.85
    allow_model_download: bool = True


class _JobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobStatusResponse] = {}

    def create(self, job_id: str) -> JobStatusResponse:
        with self._lock:
            job = JobStatusResponse(
                job_id=job_id,
                status="queued",
                progress=0.0,
                stage="Menunggu antrean pemrosesan",
            )
            self._jobs[job_id] = job
            return job

    def update(
        self,
        job_id: str,
        *,
        status: Literal["queued", "running", "completed", "failed"] | None = None,
        progress: float | None = None,
        stage: str | None = None,
        error: str | None = None,
        report: SystemProcessingReport | None = None,
    ) -> None:
        with self._lock:
            cur = self._jobs.get(job_id)
            if cur is None:
                cur = JobStatusResponse(job_id=job_id, status="queued")
                self._jobs[job_id] = cur
            if status is not None:
                cur.status = status
            if progress is not None:
                cur.progress = progress
            if stage is not None:
                cur.stage = stage
            if error is not None:
                cur.error = error
            if report is not None:
                cur.report = report

    def get(self, job_id: str, outputs_dir: Path) -> JobStatusResponse | None:
        with self._lock:
            if job_id in self._jobs:
                return self._jobs[job_id]
        report_file = outputs_dir / job_id / "report.json"
        if report_file.exists():
            data = json.loads(report_file.read_text(encoding="utf-8"))
            rep = SystemProcessingReport.model_validate(data)
            return JobStatusResponse(
                job_id=job_id,
                status="completed",
                progress=100.0,
                stage="Selesai",
                report=rep,
            )
        return None

    def list_all(self, outputs_dir: Path) -> list[JobStatusResponse]:
        items: dict[str, JobStatusResponse] = {}
        with self._lock:
            for k, v in self._jobs.items():
                items[k] = v
        if outputs_dir.exists():
            for d in sorted(outputs_dir.iterdir(), reverse=True):
                rf = d / "report.json"
                if d.is_dir() and rf.exists() and d.name not in items:
                    try:
                        rep = SystemProcessingReport.model_validate(
                            json.loads(rf.read_text(encoding="utf-8"))
                        )
                        items[d.name] = JobStatusResponse(
                            job_id=d.name,
                            status="completed",
                            progress=100.0,
                            stage="Selesai",
                            report=rep,
                        )
                    except Exception:
                        pass
        return list(items.values())


def _safe_filename(name: str | None, fallback: str) -> str:
    base = Path(name or fallback).name
    cleaned = "".join(c if c.isalnum() or c in "._-" else "_" for c in base)
    return cleaned or fallback


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or default_settings
    cfg.ensure_dirs()
    store = _JobStore()

    app = FastAPI(
        title="Sistem Analisis Video & Isolasi Suara",
        version="0.1.0",
        description="Analisis video multimodal, pemisahan suara 4 kategori, deduplikasi suara bertumpuk, dan isolasi noise.",
    )
    app.state.settings = cfg
    app.state.store = store

    def _run_job(
        job_id: str,
        video_path: Path,
        user_audio_path: Path | None,
        job_settings: Settings,
    ) -> None:
        store.update(job_id, status="running", progress=1.0, stage="Memulai pipeline analisis...")
        try:
            report = run_full_pipeline(
                video_path=video_path,
                user_audio_path=user_audio_path,
                job_id=job_id,
                settings=job_settings,
                on_progress=lambda pct, st: store.update(job_id, progress=pct, stage=st),
            )
            store.update(
                job_id,
                status="completed",
                progress=100.0,
                stage="Selesai",
                report=report,
            )
        except Exception as exc:
            store.update(
                job_id,
                status="failed",
                stage="Gagal diproses",
                error=str(exc),
            )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "language": "Python 3.12"}

    @app.post("/api/jobs", response_model=JobStatusResponse)
    async def submit_upload_job(
        background_tasks: BackgroundTasks,
        video_file: UploadFile = File(...),
        user_audio_file: UploadFile | None = File(None),
        separation_backend: Literal["auto", "demucs", "dsp"] = Form("auto"),
        whisper_backend: Literal["auto", "faster-whisper", "openai-whisper", "off"] = Form("auto"),
        noise_reduction_strength: float = Form(0.85),
    ) -> JobStatusResponse:
        job_id = uuid4().hex[:10]
        job_up_dir = cfg.uploads_dir / job_id
        job_up_dir.mkdir(parents=True, exist_ok=True)

        v_name = _safe_filename(video_file.filename, "input_video.mp4")
        v_path = job_up_dir / v_name
        with v_path.open("wb") as f:
            shutil.copyfileobj(video_file.file, f)

        ua_path: Path | None = None
        if user_audio_file is not None and user_audio_file.filename:
            ua_name = _safe_filename(user_audio_file.filename, "rekaman_pengguna.wav")
            ua_path = job_up_dir / ua_name
            with ua_path.open("wb") as f:
                shutil.copyfileobj(user_audio_file.file, f)

        job_cfg = cfg.model_copy(
            update={
                "separation_backend": separation_backend,
                "whisper_backend": whisper_backend,
                "noise_reduction_strength": float(max(0.1, min(0.98, noise_reduction_strength))),
            }
        )
        job = store.create(job_id)
        background_tasks.add_task(_run_job, job_id, v_path, ua_path, job_cfg)
        return job

    @app.post("/api/jobs/local", response_model=JobStatusResponse)
    def submit_local_job(
        req: LocalJobRequest,
        background_tasks: BackgroundTasks,
    ) -> JobStatusResponse:
        v_path = Path(req.video_path).expanduser()
        if not v_path.is_file():
            raise HTTPException(status_code=400, detail=f"File video tidak ditemukan: {v_path}")

        ua_path: Path | None = None
        if req.user_audio_path:
            ua_path = Path(req.user_audio_path).expanduser()
            if not ua_path.is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"File rekaman audio pengguna tidak ditemukan: {ua_path}",
                )

        job_id = uuid4().hex[:10]
        job_cfg = cfg.model_copy(
            update={
                "separation_backend": req.separation_backend,
                "whisper_backend": req.whisper_backend,
                "noise_reduction_strength": float(max(0.1, min(0.98, req.noise_reduction_strength))),
                "allow_model_download": req.allow_model_download,
            }
        )
        job = store.create(job_id)
        background_tasks.add_task(_run_job, job_id, v_path, ua_path, job_cfg)
        return job

    @app.get("/api/jobs", response_model=list[JobStatusResponse])
    def list_jobs() -> list[JobStatusResponse]:
        return store.list_all(cfg.outputs_dir)

    @app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str) -> JobStatusResponse:
        job = store.get(job_id, cfg.outputs_dir)
        if job is None:
            raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
        return job

    @app.get("/api/jobs/{job_id}/files/{filename}")
    def download_job_file(job_id: str, filename: str) -> FileResponse:
        base_dir = (cfg.outputs_dir / job_id).resolve()
        target = (base_dir / filename).resolve()
        if not str(target).startswith(str(base_dir)) or not target.is_file():
            raise HTTPException(status_code=404, detail="File output tidak ditemukan.")
        return FileResponse(path=str(target), filename=target.name)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
