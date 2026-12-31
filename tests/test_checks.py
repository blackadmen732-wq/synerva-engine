"""The quality checks must be able to fail, and a missing detector must be loud."""

import numpy as np
import pytest

from mercelo_face.dubbing_metrics import bilabial_closure, mouth_audio_sync, mouth_opening_ratio

FPS = 24.0


def _speech_like(n: int = 96, seed: int = 3) -> np.ndarray:
    return np.convolve(np.random.default_rng(seed).random(n + 4), np.ones(5) / 5, mode="valid")


@pytest.mark.parametrize("delay_frames", [-3, 0, 4])
def test_sync_check_recovers_a_known_delay(delay_frames):
    loudness = _speech_like()
    mouth = np.roll(loudness, delay_frames)
    correlation, lag_ms = mouth_audio_sync(mouth, loudness, FPS)
    assert lag_ms == pytest.approx(delay_frames * 1000 / FPS, abs=0.1)
    assert correlation > 0.9


def test_sync_check_reports_nothing_rather_than_guessing():
    still_mouth = np.zeros(96)
    assert mouth_audio_sync(still_mouth, _speech_like(), FPS) == (None, None)
    assert mouth_audio_sync(_speech_like(5), _speech_like(5), FPS) == (None, None)


def test_unrelated_mouth_scores_low():
    correlation, _ = mouth_audio_sync(_speech_like(seed=1), _speech_like(seed=2), FPS)
    assert correlation < 0.6


def test_bilabial_check_fails_when_lips_stay_open():
    open_mouth = np.full(48, 0.2)
    assert bilabial_closure(open_mouth, [(0.5, 0.6)], FPS) == (1, 0.0)
    closing = open_mouth.copy()
    closing[13] = 0.001
    assert bilabial_closure(closing, [(0.5, 0.6), (1.5, 1.6)], FPS) == (2, 50.0)
    assert bilabial_closure(open_mouth, [], FPS) == (0, None)


def test_mouth_opening_is_relative_to_face_size():
    landmarks = np.zeros((478, 2), dtype=np.float32)
    landmarks[14] = [0.0, 10.0]
    assert mouth_opening_ratio(landmarks, 100.0) == pytest.approx(0.1)


def test_short_bilabials_get_a_closed_frame():
    from mercelo_face.audio_dubbing import lip_closure_schedule
    from mercelo_face.protocol import PhonemeEvent

    events = [PhonemeEvent("M", 0.541, 0.595), PhonemeEvent("AA", 0.6, 0.9), PhonemeEvent("P", 1.0, 1.01)]
    closure = lip_closure_schedule(events, 40, FPS)
    assert closure[13] == 1.0 and closure[12] == pytest.approx(0.45) and closure[15] == pytest.approx(0.45)
    assert closure[24] == 1.0, "a 10 ms P still closes one frame"
    assert closure[18] == 0.0, "vowels are left alone"


def test_lip_closure_closes_an_open_mouth_in_the_picture(face_detector):
    from pathlib import Path

    from mercelo_face import ConversationalIntent, MerceloNFDEngine, SynervaPhotoPortraitEngine
    from mercelo_face.dubbing_metrics import CLOSED_LIP_RATIO
    from mercelo_face.photo_portrait import MediaPipeAnatomicalDetector

    portrait_path = Path(__file__).resolve().parents[1] / "assets" / "portraits" / "mila_studio_portrait.jpg"
    portrait = SynervaPhotoPortraitEngine.from_file(str(portrait_path), work_size=640)
    frames = MerceloNFDEngine(sample_rate_hz=30).simulate_utterance(
        "ah ah ah", intent=ConversationalIntent(is_speaking=True), fps=30
    )
    open_frame = max(frames, key=lambda f: f.jaw.open_deg)
    with MediaPipeAnatomicalDetector() as detector:
        def opening(closure: float) -> float:
            rig = detector.detect_bgr(portrait.render_frame(open_frame, lip_closure=closure)[0])
            return mouth_opening_ratio(rig.landmarks_px, rig.interpupillary_px)

        assert opening(0.0) > CLOSED_LIP_RATIO
        assert opening(1.0) <= CLOSED_LIP_RATIO


def test_missing_mediapipe_raises_instead_of_inventing_a_face(monkeypatch):
    pytest.importorskip("cv2")
    from mercelo_face import photo_portrait

    monkeypatch.setattr(photo_portrait, "_MEDIAPIPE_ERROR", ImportError("no mediapipe"))
    with pytest.raises(photo_portrait.FaceDetectorUnavailableError, match="needs MediaPipe"):
        photo_portrait.SynervaPhotoPortraitEngine(np.zeros((64, 64, 3), dtype=np.uint8))


def test_text_starting_with_a_dash_is_spoken_not_parsed(tmp_path):
    import shutil

    if not shutil.which("espeak-ng"):
        pytest.skip("espeak-ng is not installed")
    from mercelo_face.audio_dubbing import MultilingualIPAPhonemizer, load_wav_mono

    out = MultilingualIPAPhonemizer.synthesize_speech_wav("--help me", str(tmp_path / "a.wav"))
    samples, rate = load_wav_mono(out)
    assert len(samples) / rate > 0.3
    assert MultilingualIPAPhonemizer.text_to_phonemes("-v hello")
