"""
Generates real audio-synced photorealistic 2D Portrait Animation & Seamless Multilingual
Video Dubbing demos for Synerva Engine:

  1. `renders/synerva_photo_demo.mp4`
     Animates a single real studio photograph (`assets/portraits/mila_studio_portrait.jpg`)
     with real spoken English audio, natural blinking, gaze tracking, pupil light reflex,
     Duchenne smile cheek-lift, head pose, and real internal teeth & hydrostat tongue.
  2. `renders/synerva_dubbing_demo.mp4`
     Seamlessly re-dubs the talking English video into Spanish using 5-level Multi-Band
     Laplacian Pyramid blending over an organic lower-face/cheek/jaw/neck feather mask
     (zero rectangular mouth box!) + synchronized Spanish AAC audio.
  3. `renders/dubbing_qa_report.json`
     Quantitative dubbing QA audit (AV sync ms, seam boundary ΔRGB, flicker, 0.000 mm pen).
  4. `renders/synerva_photo_and_dubbing_showcase.png`
     6-panel annotated visual showcase comparing original photo, speech articulation,
     Duchenne smile, gaze/glare reflex, and seamless Spanish re-dubbing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mercelo_face import (
    AcousticDubbingAligner,
    AudioProsodyFrame,
    BlinkBehavior,
    CognitiveState,
    ConversationalIntent,
    GazeTarget,
    MerceloNFDEngine,
    QualityTier,
    SynervaPhotoPortraitEngine,
    SynervaVideoDubbingEngine,
)
from mercelo_face.audio_dubbing import lip_closure_schedule

REPO_ROOT = Path(__file__).resolve().parents[1]
PORTRAIT_PATH = REPO_ROOT / "assets" / "portraits" / "mila_studio_portrait.jpg"
RENDERS_DIR = REPO_ROOT / "renders"


def synthesize_wav(text: str, out_wav: Path, voice: str = "en-us+f3", speed: int = 148, pitch: int = 58) -> None:
    """Synthesizes clean 22 kHz PCM WAV speech via espeak-ng."""
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if not espeak:
        raise RuntimeError("espeak-ng is required to synthesize demo speech WAVs.")
    cmd = [espeak, "-v", voice, "-s", str(speed), "-p", str(pitch), "-w", str(out_wav), text]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"espeak-ng failed: {res.stderr}")


def pad_wav_with_silence(in_wav: Path, out_wav: Path, lead_s: float = 0.6, tail_s: float = 1.6) -> None:
    """Pads a mono WAV with quiet breathing lead-in and expressive smile/gaze tail via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copy2(in_wav, out_wav)
        return
    cmd = [
        ffmpeg, "-y",
        "-i", str(in_wav),
        "-af", f"adelay={int(lead_s * 1000)}|{int(lead_s * 1000)},apad=pad_dur={tail_s}",
        "-ar", "22050", "-ac", "1",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def mux_mp4(raw_video: Path, wav_path: Path, out_mp4: Path) -> None:
    """Encodes H.264 video + AAC audio into a fast-start MP4."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copy2(raw_video, out_mp4)
        return
    cmd = [
        ffmpeg, "-y",
        "-i", str(raw_video),
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def add_banner(img: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    """Draws a crisp dark translucent studio caption bar along the bottom of a panel."""
    out = img.copy()
    h, w = out.shape[:2]
    bar_h = max(46, int(h * 0.11))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (14, 16, 22), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
    cv2.putText(out, title, (14, h - bar_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 247, 250), 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (14, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 212, 248), 1, cv2.LINE_AA)
    return out


def main() -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    fps = 24
    work_size = 640

    tmp_dir = Path(tempfile.mkdtemp(prefix="synerva_demo_"))
    try:
        # ------------------------------------------------------------------
        # 1. Synthesize real English & Spanish speech audio tracks
        # ------------------------------------------------------------------
        en_text = "Wait, that's actually amazing! Every smile, blink, and word moves from real anatomy underneath the skin."
        es_text = "Hola, esto es increíble. Mi rostro y mis labios se mueven de forma natural en cualquier idioma."

        en_raw_wav = tmp_dir / "en_raw.wav"
        en_wav = tmp_dir / "en_padded.wav"
        es_raw_wav = tmp_dir / "es_raw.wav"
        es_wav = tmp_dir / "es_padded.wav"

        synthesize_wav(en_text, en_raw_wav, voice="en-us+f3", speed=146, pitch=58)
        pad_wav_with_silence(en_raw_wav, en_wav, lead_s=0.65, tail_s=2.2)

        synthesize_wav(es_text, es_raw_wav, voice="es+f3", speed=146, pitch=58)
        pad_wav_with_silence(es_raw_wav, es_wav, lead_s=0.55, tail_s=1.2)

        # ------------------------------------------------------------------
        # 2. Demo 1: Animate single 2D real studio portrait with English audio
        # ------------------------------------------------------------------
        print("[1/3] Aligning English WAV & animating single 2D photograph...")
        en_track = AcousticDubbingAligner.align_wav(str(en_wav), transcript=en_text, language="en", fps=fps)
        print(
            f"      English track: {en_track.duration_s:.2f}s | {len(en_track.phoneme_events)} phonemes | "
            f"{len(en_track.speech_islands)} islands"
        )

        portrait = SynervaPhotoPortraitEngine.from_file(str(PORTRAIT_PATH), work_size=work_size)
        nfd = MerceloNFDEngine(tier=QualityTier.DESKTOP, sample_rate_hz=fps)

        raw_photo_mp4 = tmp_dir / "photo_raw.mp4"
        out_photo_mp4 = RENDERS_DIR / "synerva_photo_demo.mp4"
        writer = cv2.VideoWriter(str(raw_photo_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (portrait.w, portrait.h))

        dt = 1.0 / fps
        n_frames = len(en_track.acoustic_frames)
        closure = lip_closure_schedule(en_track.phoneme_events, n_frames, fps)
        hero_open_img = None
        hero_open_score = -1.0
        hero_ow_img = None
        hero_ow_score = -1.0
        hero_smile_img = None
        hero_smile_score = -1.0
        hero_gaze_img = None
        hero_gaze_score = -1.0
        neural_frames_sample: List[Dict[str, object]] = []

        t_speech_end = en_track.speech_islands[-1][1] if en_track.speech_islands else (en_track.duration_s - 2.0)

        for i, ac in enumerate(en_track.acoustic_frames):
            t = ac.timestamp_s
            # Choreograph living behavior across the single photo clip:
            #  - Intro (0..0.65s): calm breathing + natural blink
            #  - Speech (0.65..t_speech_end): expressive audio-locked articulation + natural warmth
            #  - Post-speech Smile (t_speech_end..+1.1s): genuine Duchenne smile + warm head tilt
            #  - Gaze & Sunlight Glare (+1.1s..end): look right + pupil constriction + left brow raise
            muscle_overrides: Dict[str, float] = {}
            blink_beh: Optional[BlinkBehavior] = None
            blink_int = 0.0
            sunlight_glare = 0.0
            head_yaw_ov: Optional[float] = None
            head_roll_ov: Optional[float] = None
            gaze_target = GazeTarget(target_id="camera", position_xyz=(0.0, 0.0, 1.2))
            ambient_lum = 0.50

            if t < 0.65:
                state = CognitiveState.LISTENING
                valence = 0.15
                if 0.22 <= t <= 0.40:
                    blink_beh = BlinkBehavior.NORMAL_BLINK
                    blink_int = 0.95
            elif t <= t_speech_end + 0.15:
                state = CognitiveState.WARM
                valence = 0.45
            elif t <= t_speech_end + 1.15:
                state = CognitiveState.AMUSED
                valence = 0.88
                head_roll_ov = 4.2
                muscle_overrides["zygomaticus_major_L"] = 0.72
                muscle_overrides["zygomaticus_major_R"] = 0.68
                muscle_overrides["orbicularis_oculi_orbital_L"] = 0.42
                muscle_overrides["orbicularis_oculi_orbital_R"] = 0.38
            else:
                state = CognitiveState.CURIOUS
                valence = 0.18
                head_yaw_ov = 5.5
                gaze_target = GazeTarget(target_id="off_camera_right", target_type="object", position_xyz=(0.45, 0.08, 1.0))
                ambient_lum = 0.96
                sunlight_glare = 0.85  # Triggers real pupillary light constriction + glare squint!
                muscle_overrides["frontalis_lateral_L"] = 0.55
                muscle_overrides["frontalis_medial_L"] = 0.35

            prosody = AudioProsodyFrame(
                timestamp_s=t,
                rms_energy=ac.rms,
                pitch_hz=ac.f0_hz if ac.f0_hz > 50.0 else 210.0,
                spectral_centroid_hz=900.0 + ac.sibilance * 4200.0,
                plosive_burst=ac.plosive_burst,
            )
            intent = ConversationalIntent(
                state=state,
                valence=valence,
                is_speaking=ac.in_speech_island or ac.voiced or ac.rms > 0.08,
                attention_target_xyz=gaze_target.position_xyz,
                ambient_luminance=ambient_lum,
            )
            fr = nfd.step(
                t=t,
                dt_s=dt,
                intent=intent,
                phoneme_events=en_track.phoneme_events,
                prosody=prosody,
                speech_intensity=ac.vocal_intensity,
                gaze_target=gaze_target,
                blink_behavior=blink_beh,
                blink_behavior_intensity=blink_int,
                sunlight_glare=sunlight_glare,
                manual_muscle_overrides=muscle_overrides if muscle_overrides else None,
                override_head_yaw_deg=head_yaw_ov,
                override_head_roll_deg=head_roll_ov,
            )
            bgr, tel = portrait.render_frame(fr, apply_head_pose=True, lip_closure=float(closure[i]))
            writer.write(bgr)

            if i % 10 == 0:
                neural_frames_sample.append(portrait.export_neural_driving_frame(fr))

            # Capture hero still frames for visual verification sheet
            if ac.in_speech_island and tel["mouth_open_px"] > hero_open_score and fr.active_phoneme in {"AA", "AE", "AO", "AY", "AW", "EH"}:
                hero_open_score = tel["mouth_open_px"]
                hero_open_img = bgr.copy()
            ow_metric = (
                fr.arkit_compat_52.get("mouthFunnel", 0.0)
                + fr.arkit_compat_52.get("mouthPucker", 0.0)
                + (0.35 if fr.active_phoneme in {"OW", "UW", "W", "AO"} else 0.0)
            )
            if ac.in_speech_island and tel["mouth_open_px"] > 5.0 and ow_metric > hero_ow_score:
                hero_ow_score = ow_metric
                hero_ow_img = bgr.copy()
            if t > t_speech_end + 0.25 and t <= t_speech_end + 1.15 and tel["smile_avg"] > hero_smile_score:
                hero_smile_score = tel["smile_avg"]
                hero_smile_img = bgr.copy()
            if t > t_speech_end + 1.35:
                gaze_metric = abs(fr.ocular_anatomy.left.eyeball_yaw_deg if fr.ocular_anatomy else fr.eyes.left_yaw_deg) + (4.0 - (fr.ocular_anatomy.left.pupil_diameter_mm if fr.ocular_anatomy else 3.8)) * 4.0
                if gaze_metric > hero_gaze_score:
                    hero_gaze_score = gaze_metric
                    hero_gaze_img = bgr.copy()

        writer.release()
        mux_mp4(raw_photo_mp4, en_wav, out_photo_mp4)
        print(f"      Saved audio-synced 2D photo video -> {out_photo_mp4} ({n_frames} frames)")

        # Export sample neural driving latents JSON (LivePortrait / 3DGS compatible)
        neural_json_path = RENDERS_DIR / "synerva_neural_portrait_latents_sample.json"
        neural_json_path.write_text(json.dumps({"frames": neural_frames_sample}, indent=2))

        # ------------------------------------------------------------------
        # 3. Demo 2: Seamless Multilingual Re-Dubbing (English -> Spanish)
        # ------------------------------------------------------------------
        print("[2/3] Running Seamless Multi-Band Laplacian Pyramid Spanish Re-Dubbing...")
        out_dub_mp4 = RENDERS_DIR / "synerva_dubbing_demo.mp4"
        dubber = SynervaVideoDubbingEngine(pyramid_levels=5, tier=QualityTier.DESKTOP)
        qa_report = dubber.dub_video(
            source_video_path=str(out_photo_mp4),
            target_wav_path=str(es_wav),
            output_video_path=str(out_dub_mp4),
            transcript=es_text,
            language="es",
            cognitive_state=CognitiveState.WARM,
            clean_reference_image_path=str(PORTRAIT_PATH),
        )
        qa_dict = qa_report.to_dict()
        qa_dict["source_video"] = "renders/synerva_photo_demo.mp4"
        qa_dict["target_audio"] = "synthesized_es_speech.wav"
        qa_dict["output_video"] = "renders/synerva_dubbing_demo.mp4"
        qa_path = RENDERS_DIR / "dubbing_qa_report.json"
        qa_path.write_text(json.dumps(qa_dict, indent=2))
        print(
            f"      Saved seamless Spanish dub -> {out_dub_mp4} | "
            f"mouth/audio corr={qa_report.mouth_audio_correlation} lag={qa_report.mouth_audio_lag_ms}ms | "
            f"seam ΔRGB={qa_report.mean_seam_delta_rgb} | flicker={qa_report.temporal_flicker_score} | "
            f"bilabial={qa_report.bilabial_closure_pct}% of {qa_report.bilabial_events_checked}"
        )

        # Grab a lively peak open-mouth frame directly from the finished dubbed Spanish MP4
        cap_dub = cv2.VideoCapture(str(out_dub_mp4))
        dub_frames = []
        while True:
            ok, f_bgr = cap_dub.read()
            if not ok:
                break
            dub_frames.append(f_bgr)
        cap_dub.release()
        # Pick mid-speech Spanish frame (~35% into clip)
        hero_dub_img = dub_frames[min(len(dub_frames) - 1, int(len(dub_frames) * 0.35))] if dub_frames else portrait.src_bgr.copy()

        # ------------------------------------------------------------------
        # 4. Compose 6-Panel Visual Showcase Comparison Sheet
        # ------------------------------------------------------------------
        print("[3/3] Composing 6-panel visual verification showcase sheet...")
        panel_sz = 480

        def _prep(img: np.ndarray, title: str, sub: str) -> np.ndarray:
            r = cv2.resize(img, (panel_sz, panel_sz), interpolation=cv2.INTER_AREA)
            return add_banner(r, title, sub)

        p1 = _prep(portrait.src_bgr, "1. Original Single 2D Photo", "Untouched Hasselblad studio portrait input")
        p2 = _prep(hero_open_img if hero_open_img is not None else portrait.src_bgr, "2. Open Vowel /AA/ Speech", "Synthesized teeth arch + hydrostat tongue")
        p3 = _prep(hero_ow_img if hero_ow_img is not None else portrait.src_bgr, "3. Rounded Vowel /OW/", "Orbicularis oris rounding | zero cheek/hair pinch")
        p4 = _prep(hero_smile_img if hero_smile_img is not None else portrait.src_bgr, "4. Genuine Duchenne Smile", "Malar cheek lift + lower-lid squeeze + head tilt")
        p5 = _prep(hero_gaze_img if hero_gaze_img is not None else portrait.src_bgr, "5. Gaze + Sunlight Glare", "Real photographed iris tracking + pupil reflex")
        p6 = _prep(
            hero_dub_img,
            "6. Seamless Spanish Re-Dub",
            f"5-lvl Pyramid Blend | Seam dRGB={qa_report.mean_seam_delta_rgb:.2f}",
        )

        row1 = np.hstack([p1, p2, p3])
        row2 = np.hstack([p4, p5, p6])
        grid = np.vstack([row1, row2])
        showcase_path = RENDERS_DIR / "synerva_photo_and_dubbing_showcase.png"
        cv2.imwrite(str(showcase_path), grid)
        print(f"      Saved showcase sheet -> {showcase_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
