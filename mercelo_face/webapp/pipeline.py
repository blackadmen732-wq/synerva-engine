"""
Turns an uploaded photo or video plus a script (or voice recording) into a finished MP4.

Uploaded files are untrusted. The format is decided from the file's first bytes and passed
to ffmpeg explicitly, with only local-file access allowed, so a disguised playlist cannot
make ffmpeg read other files or fetch URLs.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from ..audio_dubbing import AcousticDubbingAligner, MultilingualIPAPhonemizer, lip_closure_schedule
from ..dubbing_metrics import bilabial_closure, mouth_audio_sync, mouth_opening_ratio
from ..photo_portrait import FaceDetectorUnavailableError, MediaPipeAnatomicalDetector, SynervaPhotoPortraitEngine
from ..protocol import AudioProsodyFrame, CognitiveState, ConversationalIntent, QualityTier
from ..runtime import MerceloNFDEngine
from ..video_dubbing import SynervaVideoDubbingEngine

FPS = 24
MAX_SECONDS = 30
MAX_SIDE = 720
MAX_TEXT_CHARS = 600
MAX_PIXELS = 40_000_000

LANGUAGES: Dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "zh": "Chinese (Mandarin)",
}

Progress = Optional[Callable[[float], None]]


class UserError(ValueError):
    """A problem with the request whose message is safe to show to the person using the app."""


def missing_requirements() -> List[str]:
    """Human-readable list of anything that stops the app from rendering."""
    missing = [f"{tool} is not installed" for tool in ("ffmpeg", "espeak-ng") if not shutil.which(tool)]
    try:
        MediaPipeAnatomicalDetector().close()
    except FaceDetectorUnavailableError as exc:
        missing.append(str(exc))
    return missing


def sniff(head: bytes) -> Optional[Tuple[str, str]]:
    """Returns `(kind, ffmpeg_format)` from a file's first bytes, or None if unsupported."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image", "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image", "webp"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio", "wav"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"heic", b"heix", b"mif1", b"avif"):
            return None
        return ("audio", "mov") if brand in (b"M4A ", b"M4B ") else ("video", "mov")
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video", "matroska"
    if head.startswith(b"OggS"):
        return "audio", "ogg"
    if head.startswith(b"fLaC"):
        return "audio", "flac"
    if head.startswith(b"ID3") or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "audio", "mp3"
    return None


def sniff_file(path: Path) -> Optional[Tuple[str, str]]:
    with open(path, "rb") as fh:
        return sniff(fh.read(16))


def _ffmpeg(args: List[str]) -> bool:
    res = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *args], capture_output=True, timeout=600)
    return res.returncode == 0


def _local_input(path: Path, fmt: str) -> List[str]:
    return ["-protocol_whitelist", "file", "-f", fmt, "-t", str(MAX_SECONDS), "-i", str(path)]


def prepare_audio(text: str, language: str, voice_path: Optional[Path], workdir: Path) -> Path:
    """Returns a mono 22 kHz WAV: the uploaded recording if given, else synthesized from `text`."""
    if voice_path is not None:
        found = sniff_file(voice_path)
        # A phone's .mp4/.webm recording is a fine voice track too.
        if found is None or found[0] == "image":
            raise UserError("The voice file must be WAV, MP3, M4A, OGG, FLAC, MP4 or WebM audio.")
        source, fmt = voice_path, found[1]
    else:
        source = workdir / "speech_raw.wav"
        fmt = "wav"
        MultilingualIPAPhonemizer.synthesize_speech_wav(text, str(source), language=language)

    out = workdir / "speech.wav"
    ok = _ffmpeg([*_local_input(source, fmt), "-vn", "-af", "adelay=300:all=1,apad=pad_dur=0.4",
                  "-ar", "22050", "-ac", "1", str(out)])
    if not ok:
        raise UserError("That audio file could not be read.")
    return out


def prepare_video(source: Path, fmt: str, workdir: Path) -> Path:
    """Normalizes a video to H.264, 24 fps, at most 720 px on the long side and 30 seconds."""
    out = workdir / "source.mp4"
    scale = f"fps={FPS},scale='min({MAX_SIDE},iw)':'min({MAX_SIDE},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
    ok = _ffmpeg([*_local_input(source, fmt), "-map", "0:v:0", "-an", "-vf", scale,
                  "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", str(out)])
    if not ok:
        raise UserError("That video file could not be read.")
    return out


def _load_photo(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as probe:
            width, height = probe.size
    except Exception as exc:
        raise UserError("That image file could not be read.") from exc
    if width * height > MAX_PIXELS:
        raise UserError("That image is too large. Use one under 40 megapixels.")
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise UserError("That image file could not be read.")
    return img


def animate_photo(
    photo_path: Path,
    wav_path: Path,
    transcript: str,
    language: str,
    out_path: Path,
    on_progress: Progress = None,
) -> Dict[str, object]:
    """Animates a single photo to speak `wav_path` and returns measured quality numbers."""
    try:
        portrait = SynervaPhotoPortraitEngine(_load_photo(photo_path), work_size=768)
    except ValueError as exc:
        if isinstance(exc, UserError):
            raise
        raise UserError("No face was found in that photo. Use a clear, front-facing picture.") from exc

    track = AcousticDubbingAligner.align_wav(str(wav_path), transcript=transcript, language=language, fps=FPS)
    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP, sample_rate_hz=FPS)
    detector = MediaPipeAnatomicalDetector()
    raw = out_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (portrait.w, portrait.h))
    total = len(track.acoustic_frames)
    openings = np.full(total, np.nan)
    closure = lip_closure_schedule(track.phoneme_events, total, FPS)
    try:
        for i, ac in enumerate(track.acoustic_frames):
            frame = engine.step(
                t=ac.timestamp_s,
                dt_s=1.0 / FPS,
                intent=ConversationalIntent(
                    state=CognitiveState.WARM,
                    valence=0.35,
                    is_speaking=ac.in_speech_island or ac.voiced or ac.rms > 0.08,
                    attention_target_xyz=(0.0, 0.0, 1.2),
                ),
                phoneme_events=track.phoneme_events,
                prosody=AudioProsodyFrame(
                    timestamp_s=ac.timestamp_s,
                    rms_energy=ac.rms,
                    pitch_hz=ac.f0_hz if ac.f0_hz > 50.0 else 210.0,
                    spectral_centroid_hz=900.0 + ac.sibilance * 4200.0,
                    plosive_burst=ac.plosive_burst,
                ),
                speech_intensity=ac.vocal_intensity,
            )
            image, _ = portrait.render_frame(frame, lip_closure=float(closure[i]))
            writer.write(image)
            rig = detector.detect_bgr(image)
            if rig is not None:
                openings[i] = mouth_opening_ratio(rig.landmarks_px, rig.interpupillary_px)
            if on_progress:
                on_progress((i + 1) / total)
    finally:
        writer.release()
        detector.close()

    ok = _ffmpeg(["-i", str(raw), "-i", str(wav_path), "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                  "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                  "-map", "0:v:0", "-map", "1:a:0", "-shortest", "-movflags", "+faststart", str(out_path)])
    raw.unlink(missing_ok=True)
    if not ok:
        raise RuntimeError("ffmpeg failed to encode the animated photo")

    correlation, lag_ms = mouth_audio_sync(openings, [ac.rms for ac in track.acoustic_frames], FPS)
    checked, closed_pct = bilabial_closure(
        openings, [(e.start_s, e.end_s) for e in track.phoneme_events if e.phoneme in {"M", "B", "P"}], FPS
    )
    return {
        "frames_processed": total,
        "duration_s": round(total / FPS, 2),
        "frames_without_face": int(np.isnan(openings).sum()),
        "mouth_audio_correlation": correlation,
        "mouth_audio_lag_ms": lag_ms,
        "bilabial_events_checked": checked,
        "bilabial_closure_pct": closed_pct,
    }


def dub(
    video_path: Path,
    wav_path: Path,
    transcript: str,
    language: str,
    out_path: Path,
    on_progress: Progress = None,
) -> Dict[str, object]:
    """Re-dubs a prepared video with `wav_path` and returns measured quality numbers."""
    try:
        report = SynervaVideoDubbingEngine().dub_video(
            source_video_path=str(video_path),
            target_wav_path=str(wav_path),
            output_video_path=str(out_path),
            transcript=transcript or None,
            language=language,
            on_progress=(lambda done, total: on_progress(done / total)) if on_progress else None,
        )
    except ValueError as exc:
        if "No face" in str(exc):
            raise UserError("No face was found in that video.") from exc
        raise
    if not report.audio_muxed:
        raise RuntimeError("ffmpeg failed to add the audio track")
    result = report.to_dict()
    for private in ("source_video", "target_audio", "output_video"):
        result.pop(private)
    return result
