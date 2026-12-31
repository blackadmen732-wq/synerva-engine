"""The web app, driven over HTTP the way the browser drives it."""

import subprocess
import time
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("cv2")

from fastapi.testclient import TestClient  # noqa: E402

from mercelo_face.webapp import pipeline, server  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PORTRAIT = ROOT / "assets" / "portraits" / "mila_studio_portrait.jpg"
HEADERS = {"X-Synerva": "1"}


@pytest.fixture
def client(tmp_path):
    with TestClient(server.create_app(work_dir=tmp_path, allowed_hosts=["testserver"])) as c:
        yield c


def _submit(client, media: bytes, **data):
    return client.post("/api/jobs", headers=HEADERS, files={"media": ("upload.bin", media)}, data=data)


def _finish(client, response, timeout_s: float = 240):
    assert response.status_code == 202, response.text
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{response.json()['id']}").json()
        if job["state"] in ("done", "failed"):
            return job
        time.sleep(0.2)
    pytest.fail("job did not finish")


def _streams(data: bytes, tmp_path: Path) -> str:
    clip = tmp_path / "out.mp4"
    clip.write_bytes(data)
    return subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(clip)],
        capture_output=True, text=True, check=True,
    ).stdout


def test_post_from_another_website_is_refused(client):
    response = client.post("/api/jobs", files={"media": ("a.jpg", PORTRAIT.read_bytes())}, data={"text": "hi"})
    assert response.status_code == 403
    assert client.post("/api/simulate", json={"text": "hi"}).status_code == 403


def test_unknown_host_name_is_refused(client):
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("payload", [b"#EXTM3U\nfile:///etc/passwd\n", b"just some text", b"RIFF0000WAVE" + b"0" * 32])
def test_only_real_photos_and_videos_are_accepted(client, payload):
    assert _submit(client, payload, text="hi").status_code == 400


def test_request_needs_words_or_a_voice(client):
    assert _submit(client, PORTRAIT.read_bytes()).status_code == 400
    assert _submit(client, PORTRAIT.read_bytes(), text="hi", language="xx").status_code == 400


def test_oversized_upload_is_refused(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_MEDIA_BYTES", 1000)
    assert _submit(client, PORTRAIT.read_bytes(), text="hi").status_code == 413


def test_playlist_disguised_as_video_is_not_followed(tmp_path):
    fake = tmp_path / "media"
    fake.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"#EXTM3U\n#EXTINF:1,\n/etc/hostname\n")
    with pytest.raises(pipeline.UserError):
        pipeline.prepare_video(fake, "mov", tmp_path)


def test_photo_without_a_face_says_so(client, media_tools):
    import cv2
    import numpy as np

    blank = cv2.imencode(".png", np.full((240, 240, 3), 90, np.uint8))[1].tobytes()
    job = _finish(client, _submit(client, blank, text="hello"))
    assert job["state"] == "failed"
    assert "No face" in job["error"]


def test_photo_to_talking_video(client, media_tools, tmp_path):
    job = _finish(client, _submit(client, PORTRAIT.read_bytes(), text="Hello mom, please bring my map."))
    assert job["state"] == "done", job["error"]
    assert job["report"]["frames_without_face"] == 0
    assert job["report"]["bilabial_events_checked"] >= 2
    video = client.get(job["video"])
    assert video.headers["content-type"] == "video/mp4"
    streams = _streams(video.content, tmp_path)
    assert "h264" in streams and "aac" in streams


def test_video_redub_with_an_odd_sized_source_and_uploaded_voice(client, media_tools, tmp_path):
    source, voice = tmp_path / "source.mp4", tmp_path / "voice.mp3"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(PORTRAIT), "-t", "1", "-r", "30",
         "-vf", "scale=401:401", "-c:v", "libx264", "-pix_fmt", "yuv444p", str(source)], check=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=1", str(voice)], check=True,
    )
    response = client.post(
        "/api/jobs", headers=HEADERS, data={"text": "Hola mamá", "language": "es"},
        files={"media": ("clip.mp4", source.read_bytes()), "voice": ("voice.mp3", voice.read_bytes())},
    )
    job = _finish(client, response)
    assert job["state"] == "done", job["error"]
    assert "upper_face_delta_rgb" in job["report"]
    assert not {"source_video", "output_video"} & set(job["report"])
    streams = _streams(client.get(job["video"]).content, tmp_path)
    assert "h264" in streams and "aac" in streams
    assert [p.name for p in (tmp_path / job["id"]).iterdir()] == ["result.mp4"], "uploads are deleted"


def test_studio_gets_frames_from_the_real_engine(client):
    body = client.post("/api/simulate", headers=HEADERS, json={"text": "Mama"}).json()
    assert body["fps"] == 60 and len(body["frames"]) > 20
    assert any(f["ph"] == "M" for f in body["frames"])
    assert max(f["muscles"]["jaw_open"] for f in body["frames"]) > 0.1
    assert client.post("/api/simulate", headers=HEADERS, json={"text": "x" * 201}).status_code == 422
    assert client.get("/studio/mila_nfd_anatomy_inspector.html").status_code == 200
    assert client.get("/studio/%2e%2e/pyproject.toml").status_code == 404
