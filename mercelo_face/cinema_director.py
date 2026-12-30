"""
Cinematic Video Production Director Engine & Offline Cinema Pipeline.

Turns mercelo.'s NFD anatomical engine into a reusable filmmaking & video
production performance system supporting:
  1. Three Production Modes (all backed by the exact same physics solver):
       - AUTOMATIC: performance generated from dialogue/audio/scene instructions
       - DIRECTOR_CONTROLLED: layered Speech, Gaze, Blinking, Expression,
         Head & Neck, and Lighting tracks with smooth conflict resolution
       - ANATOMICAL_EDITING: director tracks + per-muscle & tissue manual
         overrides for frame-accurate artistic control
  2. Two Render Pipelines:
       - INTERACTIVE_PREVIEW: 60 FPS target, adaptive region compute savings
       - OFFLINE_CINEMA: 240 Hz internal substepping per 24/60 FPS cinema frame,
         all 9 anatomical regions locked to HIGH resolution, shutter-interval
         motion-blur velocity vectors, and PBR shader/tear-film telemetry export
  3. Character-Agnostic Execution:
       Run the exact same director timeline on Mila, Marcus, Elena, or any
       compatible digital human asset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import json
import numpy as np

from .articulatory import text_to_phoneme_timeline
from .character_profile import CharacterAssetProfile, CharacterRegistry
from .corrective import SpeakingStyle
from .motor_cortex import SpeechIntensity
from .ocular_anatomy import BlinkBehavior, GazeTarget
from .protocol import (
    CognitiveState,
    ConversationalIntent,
    FacialFrame,
    PhonemeEvent,
    QualityTier,
)


class ProductionMode(str, Enum):
    """Three production modes running on the same anatomical simulation."""

    AUTOMATIC = "automatic"
    DIRECTOR_CONTROLLED = "director_controlled"
    ANATOMICAL_EDITING = "anatomical_editing"


class RenderPipelineMode(str, Enum):
    """Preview vs. final offline cinema simulation fidelity."""

    INTERACTIVE_PREVIEW = "interactive_preview"  # 60 FPS target, adaptive region resolution
    OFFLINE_CINEMA = "offline_cinema"            # 240 Hz physics, all 9 regions HIGH, motion blur


@dataclass
class SpeechTrackClip:
    start_s: float
    text: str
    speaking_style: Optional[SpeakingStyle] = None
    speech_intensity: SpeechIntensity = SpeechIntensity.NORMAL
    phonemes: List[PhonemeEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.phonemes:
            self.phonemes = text_to_phoneme_timeline(self.text, start_s=self.start_s)

    @property
    def end_s(self) -> float:
        return self.phonemes[-1].end_s if self.phonemes else self.start_s


@dataclass
class GazeTrackClip:
    start_s: float
    end_s: float
    target: GazeTarget


@dataclass
class BlinkTrackClip:
    start_s: float
    end_s: float
    behavior: BlinkBehavior
    intensity: float = 1.0
    ease_s: float = 0.12


@dataclass
class ExpressionTrackClip:
    start_s: float
    end_s: float
    state: CognitiveState
    valence: float = 0.0
    arousal: float = 0.25
    restraint_level: float = 0.0
    ease_s: float = 0.45


@dataclass
class HeadNeckTrackClip:
    start_s: float
    end_s: float
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    ease_s: float = 0.50


@dataclass
class LightingTrackClip:
    start_s: float
    end_s: float
    ambient_luminance: float = 0.5
    sunlight_glare: float = 0.0
    ease_s: float = 0.35


@dataclass
class AnatomicalOverrideClip:
    """Manual per-muscle override clip for Anatomical Editing or artistic shot fixes."""

    start_s: float
    end_s: float
    muscle_overrides: Dict[str, float]
    ease_s: float = 0.25


def _smooth_envelope(t: float, start_s: float, end_s: float, ease_s: float) -> float:
    if t < start_s or t > end_s:
        return 0.0
    e = max(min(ease_s, 0.5 * (end_s - start_s)), 1e-4)
    if t < start_s + e:
        u = (t - start_s) / e
        return float(u * u * (3.0 - 2.0 * u))
    if t > end_s - e:
        u = (end_s - t) / e
        return float(u * u * (3.0 - 2.0 * u))
    return 1.0


@dataclass
class CinematicTimeline:
    """
    Multi-track filmmaking timeline (Speech, Gaze, Blinking, Expression,
    Head & Neck, Lighting, Anatomical Overrides). Character-agnostic.
    """

    name: str = "Untitled Shot"
    duration_s: float = 10.0
    speech_clips: List[SpeechTrackClip] = field(default_factory=list)
    gaze_clips: List[GazeTrackClip] = field(default_factory=list)
    blink_clips: List[BlinkTrackClip] = field(default_factory=list)
    expression_clips: List[ExpressionTrackClip] = field(default_factory=list)
    head_clips: List[HeadNeckTrackClip] = field(default_factory=list)
    lighting_clips: List[LightingTrackClip] = field(default_factory=list)
    anatomical_override_clips: List[AnatomicalOverrideClip] = field(default_factory=list)

    def all_phoneme_events(self) -> List[PhonemeEvent]:
        events: List[PhonemeEvent] = []
        for clip in self.speech_clips:
            events.extend(clip.phonemes)
        return sorted(events, key=lambda p: p.start_s)

    def sample(self, t: float, mode: ProductionMode) -> Dict[str, object]:
        """Evaluates active director instructions at time `t` according to ProductionMode."""
        # Speech track is active in all three modes
        active_speech: Optional[SpeechTrackClip] = None
        for sc in self.speech_clips:
            if sc.start_s - 0.20 <= t <= sc.end_s + 0.10:
                active_speech = sc
                break

        # Default automatic scene state
        gaze_target = GazeTarget(target_id="camera", target_type="camera", position_xyz=(0.0, 0.0, 1.4))
        blink_behavior = BlinkBehavior.NONE
        blink_intensity = 0.0
        state = CognitiveState.WARM if active_speech is not None else CognitiveState.LISTENING
        valence = 0.25 if active_speech is not None else 0.10
        arousal = 0.35 if active_speech is not None else 0.18
        restraint_level = 0.0
        head_yaw: Optional[float] = None
        head_pitch: Optional[float] = None
        head_roll: Optional[float] = None
        ambient_lum = 0.50
        sunlight_glare = 0.0
        muscle_overrides: Dict[str, float] = {}

        # Lighting applies in all modes (scene environment)
        for lc in self.lighting_clips:
            w = _smooth_envelope(t, lc.start_s, lc.end_s, lc.ease_s)
            if w > 0.0:
                ambient_lum = float((1.0 - w) * ambient_lum + w * lc.ambient_luminance)
                sunlight_glare = max(sunlight_glare, float(w * lc.sunlight_glare))

        if mode in (ProductionMode.DIRECTOR_CONTROLLED, ProductionMode.ANATOMICAL_EDITING):
            for gc in self.gaze_clips:
                if gc.start_s <= t <= gc.end_s:
                    gaze_target = gc.target
                    break

            for bc in self.blink_clips:
                w = _smooth_envelope(t, bc.start_s, bc.end_s, bc.ease_s)
                if w * bc.intensity > blink_intensity:
                    blink_behavior = bc.behavior
                    blink_intensity = float(w * bc.intensity)

            for ec in self.expression_clips:
                w = _smooth_envelope(t, ec.start_s, ec.end_s, ec.ease_s)
                if w > 0.0:
                    state = ec.state
                    valence = float((1.0 - w) * valence + w * ec.valence)
                    arousal = float((1.0 - w) * arousal + w * ec.arousal)
                    restraint_level = max(restraint_level, float(w * ec.restraint_level))

            for hc in self.head_clips:
                w = _smooth_envelope(t, hc.start_s, hc.end_s, hc.ease_s)
                if w > 0.0:
                    head_yaw = float(w * hc.yaw_deg)
                    head_pitch = float(w * hc.pitch_deg)
                    head_roll = float(w * hc.roll_deg)

        if mode == ProductionMode.ANATOMICAL_EDITING:
            for ac in self.anatomical_override_clips:
                w = _smooth_envelope(t, ac.start_s, ac.end_s, ac.ease_s)
                if w > 0.0:
                    for m_name, val in ac.muscle_overrides.items():
                        muscle_overrides[m_name] = max(muscle_overrides.get(m_name, 0.0), float(w * val))

        return {
            "is_speaking": active_speech is not None and active_speech.start_s <= t <= active_speech.end_s,
            "speaking_style": active_speech.speaking_style if active_speech is not None else None,
            "speech_intensity": active_speech.speech_intensity if active_speech is not None else SpeechIntensity.NORMAL,
            "gaze_target": gaze_target,
            "blink_behavior": blink_behavior,
            "blink_intensity": blink_intensity,
            "state": state,
            "valence": valence,
            "arousal": arousal,
            "restraint_level": restraint_level,
            "head_yaw_deg": head_yaw,
            "head_pitch_deg": head_pitch,
            "head_roll_deg": head_roll,
            "ambient_luminance": ambient_lum,
            "sunlight_glare": sunlight_glare,
            "muscle_overrides": muscle_overrides if muscle_overrides else None,
        }


def build_example_director_scene() -> CinematicTimeline:
    """
    Reference 10-second filmmaking shot matching the director specification:
      - Look toward the camera
      - Speak provided dialogue
      - Gradually develop a restrained smile
      - Turn toward another character
      - Squint slightly in bright sunlight
      - Raise the left eyebrow while continuing to speak
    """
    return CinematicTimeline(
        name="Director Demo Shot — Sunlight & Co-Star Turn",
        duration_s=10.0,
        speech_clips=[
            SpeechTrackClip(
                start_s=0.4,
                text="Wait, that's actually amazing!",
                speaking_style=SpeakingStyle.REASSURING,
                speech_intensity=SpeechIntensity.NORMAL,
            ),
            SpeechTrackClip(
                start_s=5.6,
                text="Oh, that's beautiful!",
                speaking_style=SpeakingStyle.PROFESSIONAL,
                speech_intensity=SpeechIntensity.NORMAL,
            ),
        ],
        gaze_clips=[
            GazeTrackClip(0.0, 4.0, GazeTarget("camera", "camera", (0.0, 0.0, 1.4))),
            GazeTrackClip(4.0, 7.2, GazeTarget("co_star_marcus", "character", (0.95, 0.02, 1.35))),
            GazeTrackClip(7.2, 10.0, GazeTarget("camera", "camera", (0.0, 0.0, 1.4))),
        ],
        blink_clips=[
            BlinkTrackClip(2.4, 2.7, BlinkBehavior.NORMAL_BLINK, intensity=1.0, ease_s=0.09),
            BlinkTrackClip(6.2, 8.6, BlinkBehavior.SQUINT, intensity=0.72, ease_s=0.35),
        ],
        expression_clips=[
            ExpressionTrackClip(1.4, 4.4, CognitiveState.AMUSED, valence=0.78, arousal=0.52, restraint_level=0.55, ease_s=0.80),
            ExpressionTrackClip(7.0, 9.5, CognitiveState.CURIOUS, valence=0.35, arousal=0.45, restraint_level=0.10, ease_s=0.45),
        ],
        head_clips=[
            HeadNeckTrackClip(4.0, 7.2, yaw_deg=32.0, pitch_deg=2.0, roll_deg=-3.0, ease_s=0.65),
        ],
        lighting_clips=[
            LightingTrackClip(6.0, 8.8, ambient_luminance=0.95, sunlight_glare=0.85, ease_s=0.40),
        ],
        anatomical_override_clips=[
            # Director precision artistic override: raise ONLY left eyebrow while speaking
            AnatomicalOverrideClip(
                start_s=7.2,
                end_s=9.4,
                muscle_overrides={"frontalis_medial_L": 0.72, "frontalis_lateral_L": 0.78},
                ease_s=0.30,
            ),
        ],
    )


@dataclass
class CinematicBakeResult:
    """Output of a preview or offline cinema production render."""

    timeline_name: str
    character_id: str
    character_name: str
    production_mode: ProductionMode
    pipeline_mode: RenderPipelineMode
    output_fps: int
    physics_hz: int
    frames: List[FacialFrame]
    motion_blur_shutter_vel: List[Dict[str, float]]  # Per-frame shutter velocity for cinema motion blur
    max_lip_penetration_mm: float
    max_tongue_penetration_mm: float
    all_regions_high_res: bool
    mean_frame_compute_ms: float

    def summary(self) -> Dict[str, object]:
        return {
            "timeline_name": self.timeline_name,
            "character_id": self.character_id,
            "character_name": self.character_name,
            "production_mode": self.production_mode.value,
            "pipeline_mode": self.pipeline_mode.value,
            "output_fps": self.output_fps,
            "physics_hz": self.physics_hz,
            "total_output_frames": len(self.frames),
            "max_lip_penetration_mm": round(self.max_lip_penetration_mm, 5),
            "max_tongue_penetration_mm": round(self.max_tongue_penetration_mm, 5),
            "all_regions_high_res": self.all_regions_high_res,
            "mean_frame_compute_ms": round(self.mean_frame_compute_ms, 3),
        }

    def export_bake_json(self, filepath: str) -> None:
        payload = {
            "metadata": self.summary(),
            "frames": [
                {
                    **f.to_compact_dict(),
                    "motion_blur_velocity": v,
                }
                for f, v in zip(self.frames, self.motion_blur_shutter_vel)
            ],
        }
        with open(filepath, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)


class CinematicPerformanceRenderer:
    """
    Executes a `CinematicTimeline` on ANY `CharacterAssetProfile` in either
    INTERACTIVE_PREVIEW (60 FPS target) or OFFLINE_CINEMA (240 Hz high-res
    physics + motion blur shutter velocities).
    """

    def render(
        self,
        timeline: CinematicTimeline,
        character: Optional[CharacterAssetProfile] = None,
        production_mode: ProductionMode = ProductionMode.ANATOMICAL_EDITING,
        pipeline_mode: RenderPipelineMode = RenderPipelineMode.INTERACTIVE_PREVIEW,
        output_fps: Optional[int] = None,
    ) -> CinematicBakeResult:
        from .runtime import MerceloNFDEngine

        prof = character or CharacterRegistry.mila()
        if pipeline_mode == RenderPipelineMode.OFFLINE_CINEMA:
            fps = output_fps or 24
            physics_hz = 240
            substeps_per_frame = max(1, physics_hz // fps)
            tier = QualityTier.CINEMATIC
            force_high_res = True
        else:
            fps = output_fps or 60
            physics_hz = fps
            substeps_per_frame = 1
            tier = QualityTier.DESKTOP
            force_high_res = False

        engine = MerceloNFDEngine.from_character_profile(prof, tier=tier, sample_rate_hz=physics_hz)
        all_phonemes = timeline.all_phoneme_events()

        n_out = int(np.ceil(timeline.duration_s * fps))
        dt_out = 1.0 / fps
        dt_sub = dt_out / substeps_per_frame

        frames: List[FacialFrame] = []
        blur_vels: List[Dict[str, float]] = []
        max_lip_pen = 0.0
        max_tongue_pen = 0.0
        all_high = True
        prev_jaw = 0.0
        prev_yaw = 0.0
        prev_blink_L = 0.0

        for idx_f in range(n_out):
            last_frame: Optional[FacialFrame] = None
            for s in range(substeps_per_frame):
                t = idx_f * dt_out + (s + 1) * dt_sub
                cue = timeline.sample(t, production_mode)
                intent = ConversationalIntent(
                    state=cue["state"],
                    valence=cue["valence"],
                    arousal=cue["arousal"],
                    is_speaking=cue["is_speaking"],
                    is_listening=not cue["is_speaking"],
                    attention_target_xyz=cue["gaze_target"].position_xyz,
                    ambient_luminance=cue["ambient_luminance"],
                )
                last_frame = engine.step(
                    t=t,
                    dt_s=dt_sub,
                    intent=intent,
                    phoneme_events=all_phonemes,
                    manual_muscle_overrides=cue["muscle_overrides"],
                    override_head_yaw_deg=cue["head_yaw_deg"],
                    override_head_pitch_deg=cue["head_pitch_deg"],
                    override_head_roll_deg=cue["head_roll_deg"],
                    speaking_style=cue["speaking_style"],
                    speech_intensity=cue["speech_intensity"],
                    restraint_level=cue["restraint_level"],
                    gaze_target=cue["gaze_target"],
                    blink_behavior=cue["blink_behavior"],
                    blink_behavior_intensity=cue["blink_intensity"],
                    sunlight_glare=cue["sunlight_glare"],
                    force_all_regions_high_res=force_high_res,
                )
                max_lip_pen = max(max_lip_pen, last_frame.lip_contact.max_penetration_mm)
                if last_frame.speech_anatomy is not None:
                    max_tongue_pen = max(max_tongue_pen, last_frame.speech_anatomy.tongue_teeth_penetration_mm)

            assert last_frame is not None
            frames.append(last_frame)

            if last_frame.adaptive_resolution is not None:
                if any(lvl != "HIGH" for lvl in last_frame.adaptive_resolution.region_levels.values()):
                    all_high = False

            # Shutter-angle (180-deg cinema shutter) motion-blur velocity vector
            jaw_vel = (last_frame.jaw.open_deg - prev_jaw) / dt_out
            head_yaw_vel = (last_frame.autonomic.head_yaw_deg - prev_yaw) / dt_out
            blink_vel = (last_frame.eyes.left_blink - prev_blink_L) / dt_out
            blur_vels.append({
                "jaw_deg_per_s": round(float(jaw_vel), 3),
                "head_yaw_deg_per_s": round(float(head_yaw_vel), 3),
                "eyelid_per_s": round(float(blink_vel), 3),
            })
            prev_jaw = last_frame.jaw.open_deg
            prev_yaw = last_frame.autonomic.head_yaw_deg
            prev_blink_L = last_frame.eyes.left_blink

        mean_ms = float(np.mean([f.compute_time_ms for f in frames])) if frames else 0.0
        return CinematicBakeResult(
            timeline_name=timeline.name,
            character_id=prof.character_id,
            character_name=prof.display_name,
            production_mode=production_mode,
            pipeline_mode=pipeline_mode,
            output_fps=fps,
            physics_hz=physics_hz,
            frames=frames,
            motion_blur_shutter_vel=blur_vels,
            max_lip_penetration_mm=max_lip_pen,
            max_tongue_penetration_mm=max_tongue_pen,
            all_regions_high_res=all_high,
            mean_frame_compute_ms=mean_ms,
        )
