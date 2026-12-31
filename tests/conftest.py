"""Shared helpers. With SYNERVA_STRICT_TESTS=1 (set in CI) a missing tool fails instead of skipping."""

import os
import shutil

import pytest


def _unavailable(reason: str) -> None:
    if os.environ.get("SYNERVA_STRICT_TESTS") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture
def face_detector() -> None:
    """Skips (or fails in strict mode) when MediaPipe cannot run here."""
    try:
        from mercelo_face.photo_portrait import MediaPipeAnatomicalDetector

        MediaPipeAnatomicalDetector().close()
    except Exception as exc:
        _unavailable(f"face detector unavailable: {exc}")


@pytest.fixture
def media_tools(face_detector) -> None:
    for tool in ("ffmpeg", "espeak-ng"):
        if not shutil.which(tool):
            _unavailable(f"{tool} is not installed")
