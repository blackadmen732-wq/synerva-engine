"""
HTTP server for the Synerva web app.

Meant to run on your own machine: there are no accounts. It listens on localhost by default,
rejects other Host names (DNS rebinding), and requires a custom header on every POST so other
websites open in your browser cannot submit jobs.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import pipeline
from .studio_bridge import MAX_STUDIO_CHARS, studio_frames

log = logging.getLogger("synerva.webapp")

MAX_MEDIA_BYTES = 80 * 1024 * 1024
MAX_VOICE_BYTES = 20 * 1024 * 1024
MAX_BODY_BYTES = MAX_MEDIA_BYTES + MAX_VOICE_BYTES + 64 * 1024
MAX_PENDING_JOBS = 4
KEEP_JOBS = 20

STATIC_DIR = Path(__file__).resolve().parent / "static"
STUDIO_DIR = Path(__file__).resolve().parents[2] / "studio"


@dataclass
class Job:
    id: str
    directory: Path
    state: str = "queued"  # queued | running | done | failed
    progress: float = 0.0
    error: Optional[str] = None
    report: Dict[str, object] = field(default_factory=dict)

    @property
    def output(self) -> Path:
        return self.directory / "result.mp4"

    def public(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "state": self.state,
            "progress": round(self.progress, 3),
            "error": self.error,
            "report": self.report,
            "video": f"/api/jobs/{self.id}/video" if self.state == "done" else None,
        }


class JobRunner:
    """Renders one job at a time and keeps the most recent results."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.jobs: Dict[str, Job] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="synerva-render")

    def new_job(self) -> Job:
        with self.lock:
            if sum(j.state in ("queued", "running") for j in self.jobs.values()) >= MAX_PENDING_JOBS:
                raise HTTPException(429, "Several videos are already waiting. Try again shortly.")
            finished = [j for j in self.jobs.values() if j.state in ("done", "failed")]
            for old in finished[: max(0, len(self.jobs) + 1 - KEEP_JOBS)]:
                shutil.rmtree(old.directory, ignore_errors=True)
                del self.jobs[old.id]
            job_id = uuid.uuid4().hex
            job = Job(job_id, self.work_dir / job_id)
            job.directory.mkdir(parents=True)
            self.jobs[job_id] = job
            return job

    def discard(self, job: Job) -> None:
        with self.lock:
            self.jobs.pop(job.id, None)
        shutil.rmtree(job.directory, ignore_errors=True)

    def submit(self, job: Job, media: Path, kind: str, fmt: str, voice: Optional[Path], text: str, language: str) -> None:
        self.pool.submit(self._run, job, media, kind, fmt, voice, text, language)

    def _run(self, job: Job, media: Path, kind: str, fmt: str, voice: Optional[Path], text: str, language: str) -> None:
        job.state = "running"

        def progress(fraction: float) -> None:
            job.progress = fraction

        try:
            wav = pipeline.prepare_audio(text, language, voice, job.directory)
            if kind == "image":
                job.report = pipeline.animate_photo(media, wav, text, language, job.output, progress)
            else:
                video = pipeline.prepare_video(media, fmt, job.directory)
                job.report = pipeline.dub(video, wav, text, language, job.output, progress)
            job.progress = 1.0
            job.state = "done"
        except pipeline.UserError as exc:
            job.error, job.state = str(exc), "failed"
        except Exception:
            log.exception("Render job %s failed", job.id)
            job.error, job.state = "Rendering failed. The server log has the details.", "failed"
        finally:
            # Only the result is kept; uploads and intermediates are removed.
            for path in job.directory.iterdir():
                if path != job.output:
                    path.unlink(missing_ok=True)


def _save_upload(upload: UploadFile, target: Path, limit: int) -> None:
    written = 0
    with open(target, "wb") as fh:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                raise HTTPException(413, f"File is larger than {limit // (1024 * 1024)} MB.")
            fh.write(chunk)


class SimulateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_STUDIO_CHARS)


def create_app(work_dir: Optional[Path] = None, allowed_hosts: Sequence[str] = ("localhost", "127.0.0.1")) -> FastAPI:
    owns_work_dir = work_dir is None
    runner = JobRunner(Path(work_dir or tempfile.mkdtemp(prefix="synerva_app_")))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        runner.pool.shutdown(wait=False, cancel_futures=True)
        if owns_work_dir:
            shutil.rmtree(runner.work_dir, ignore_errors=True)

    app = FastAPI(title="Synerva", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard_posts(request: Request, call_next):
        if request.method == "POST":
            if request.headers.get("x-synerva") != "1":
                return JSONResponse({"detail": "Missing X-Synerva header."}, status_code=403)
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return JSONResponse({"detail": "Content-Length is required."}, status_code=411)
            if int(length) > MAX_BODY_BYTES:
                return JSONResponse({"detail": "Upload is too large."}, status_code=413)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def status() -> Dict[str, object]:
        missing = pipeline.missing_requirements()
        return {
            "ready": not missing,
            "missing": missing,
            "languages": pipeline.LANGUAGES,
            "max_seconds": pipeline.MAX_SECONDS,
            "max_text_chars": pipeline.MAX_TEXT_CHARS,
            "studio": "/studio/mila_nfd_anatomy_inspector.html" if STUDIO_DIR.is_dir() else None,
        }

    @app.post("/api/jobs", status_code=202)
    def create_job(
        media: UploadFile = File(...),
        text: str = Form(""),
        language: str = Form("en"),
        voice: Optional[UploadFile] = File(None),
    ) -> Dict[str, object]:
        text = text.strip()
        has_voice = voice is not None and bool(voice.filename)
        if language not in pipeline.LANGUAGES:
            raise HTTPException(400, "Unsupported language.")
        if len(text) > pipeline.MAX_TEXT_CHARS:
            raise HTTPException(400, f"Text is longer than {pipeline.MAX_TEXT_CHARS} characters.")
        if not text and not has_voice:
            raise HTTPException(400, "Type what they should say, or add a voice recording.")

        job = runner.new_job()
        try:
            media_path = job.directory / "media"
            _save_upload(media, media_path, MAX_MEDIA_BYTES)
            found = pipeline.sniff_file(media_path)
            if found is None or found[0] == "audio":
                raise HTTPException(400, "Upload a JPEG, PNG or WebP photo, or an MP4, MOV or WebM video.")
            voice_path = None
            if has_voice:
                voice_path = job.directory / "voice"
                _save_upload(voice, voice_path, MAX_VOICE_BYTES)
        except BaseException:
            runner.discard(job)
            raise
        runner.submit(job, media_path, found[0], found[1], voice_path, text, language)
        return job.public()

    def _job_or_404(job_id: str) -> Job:
        job = runner.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job.")
        return job

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> Dict[str, object]:
        return _job_or_404(job_id).public()

    @app.get("/api/jobs/{job_id}/video")
    def job_video(job_id: str) -> FileResponse:
        job = _job_or_404(job_id)
        if job.state != "done":
            raise HTTPException(404, "The video is not ready.")
        return FileResponse(job.output, media_type="video/mp4", filename="synerva.mp4",
                            content_disposition_type="inline")

    @app.post("/api/simulate")
    def simulate(body: SimulateRequest) -> Dict[str, object]:
        return studio_frames(body.text)

    if STUDIO_DIR.is_dir():
        app.mount("/studio", StaticFiles(directory=STUDIO_DIR), name="studio")

        @app.get("/studio")
        def studio_home() -> RedirectResponse:
            return RedirectResponse("/studio/mila_nfd_anatomy_inspector.html")

    return app
