"""
LLM-agnostic input/output contracts for the mercelo. Facial Animation Engine.

Design principle:
The animation engine is completely decoupled from any specific LLM (Mila AI or
third-party licensees). External agents supply structured conversational intent,
personality traits, and streaming audio / TTS timing metadata (e.g. ElevenLabs),
and receive renderer-agnostic 60-120 Hz facial rig frames for WebGPU, Unreal
Engine 5 (MetaHuman / RigLogic), or Blender.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np


class QualityTier(str, Enum):
    """Runtime quality & compute tiers for cross-device deployment."""

    MOBILE = "mobile"        # Analytical muscle coupling + fast lip clamp (WebGPU / mobile)
    DESKTOP = "desktop"      # 60-120 Hz viscoelastic ODE + 16-node XPBD lip contact (TensorRT/CPU)
    CINEMATIC = "cinematic"  # Warp-ready GPU XPBD soft-tissue skin-sliding + strain wrinkle maps


class CognitiveState(str, Enum):
    """High-level conversational / cognitive states driven by character intent."""

    NEUTRAL = "neutral"
    WARM = "warm"
    CURIOUS = "curious"
    HESITANT = "hesitant"
    CONCENTRATING = "concentrating"
    AMUSED = "amused"
    EMPATHETIC = "empathetic"
    SKEPTICAL = "skeptical"
    SURPRISED = "surprised"
    LISTENING = "listening"


@dataclass
class CharacterPersonality:
    """
    Persistent baseline character traits (LLM-agnostic).
    Mila uses a dedicated preset; licensees configure their own digital humans.
    """

    name: str = "Mila"
    expressiveness: float = 0.78       # Global muscle activation gain [0.2, 1.5]
    asymmetry_bias: float = 0.14       # Subtle organic L/R asymmetry (real faces are never symmetric)
    warmth_baseline: float = 0.35      # Resting Duchenne/periorbital softness
    blink_rate_hz: float = 0.28        # ~17 blinks/min baseline
    gaze_hold_tendency: float = 0.72   # Eye contact stability vs. natural gaze breaks
    micro_expression_sensitivity: float = 0.80
    lip_precision_weight: float = 1.0  # Weight of articulatory contact enforcement

    @classmethod
    def mila_default(cls) -> "CharacterPersonality":
        """Canonical personality tuning for mercelo.'s flagship character Mila."""
        return cls(
            name="Mila",
            expressiveness=0.82,
            asymmetry_bias=0.12,
            warmth_baseline=0.38,
            blink_rate_hz=0.27,
            gaze_hold_tendency=0.76,
            micro_expression_sensitivity=0.85,
            lip_precision_weight=1.0,
        )


@dataclass
class ConversationalIntent:
    """
    Structured intent & affect signal from an upstream AI agent (e.g., Mila AI)
    or TTS expression metadata (e.g., ElevenLabs).

    Addresses the core limitation that audio acoustics alone cannot determine
    true micro-expressions or cognitive intent.
    """

    state: CognitiveState = CognitiveState.NEUTRAL
    valence: float = 0.0          # [-1.0 negative, +1.0 positive]
    arousal: float = 0.2          # [0.0 calm, 1.0 highly activated]
    dominance: float = 0.5        # [0.0 hesitant/deferential, 1.0 assertive]
    cognitive_load: float = 0.15  # [0.0 effortless, 1.0 deep thinking -> gaze aversion + pupil dilation]
    certainty: float = 0.85       # [0.0 uncertain/hesitant, 1.0 certain]
    emphasis: float = 0.0         # [0.0, 1.0] beat/word emphasis impulse
    is_speaking: bool = False
    is_listening: bool = True
    attention_target_xyz: Tuple[float, float, float] = (0.0, 0.0, 1.2)  # Meters in head-local frame
    ambient_luminance: float = 0.5  # [0.0 dark, 1.0 bright] for pupil light reflex
    micro_cue: Optional[str] = None  # Optional explicit cue: "inhale", "smirk", "brow_flash", "lip_bite"


@dataclass
class PhonemeEvent:
    """Timed phoneme token (ARPAbet / IPA) from ElevenLabs alignment or forced aligner."""

    phoneme: str           # e.g. "M", "IY", "L", "AH", "P", "F", "TH", "SIL"
    start_s: float
    end_s: float
    stress: float = 0.5    # [0.0 unstressed, 1.0 primary stressed]
    intensity: float = 1.0


@dataclass
class AudioProsodyFrame:
    """Per-frame acoustic features extracted from 16 kHz audio or ElevenLabs stream."""

    timestamp_s: float
    rms_energy: float = 0.0          # Normalized [0, 1]
    pitch_hz: float = 210.0          # F0 fundamental frequency (Hz)
    pitch_slope: float = 0.0         # Normalized rising/falling inflection [-1, 1]
    spectral_centroid_hz: float = 1200.0  # High for fricatives /s, sh, f/
    zero_crossing_rate: float = 0.05
    plosive_burst: float = 0.0       # Transient burst energy [0, 1]
    breath_intake: float = 0.0       # Pre-speech inhalation probability [0, 1]


@dataclass
class JawPose:
    """6-DoF temporomandibular joint (TMJ) state."""

    open_deg: float = 0.0        # Hinge opening angle [0, 32] deg
    protrusion_mm: float = 0.0   # Anterior-posterior translation [-2, +6] mm
    lateral_mm: float = 0.0      # Left-right shift [-4, +4] mm
    pitch_mm: float = 0.0        # Vertical drop derived from hinge + condyle slide


@dataclass
class TongueState:
    """6-zone anatomical tongue posture for internal mouth precision."""

    tip_elevation: float = 0.0    # /t, d, n, l/ alveolar ridge contact [0, 1]
    tip_protrusion: float = 0.0   # /th, dh/ interdental protrusion [0, 1]
    blade_elevation: float = 0.0  # /s, z, sh, ch/ groove & palatal arch [0, 1]
    dorsum_elevation: float = 0.0 # /k, g, ng, iy/ velar/palatal raise [0, 1]
    root_retraction: float = 0.0  # /aa, ao, ow/ pharyngeal backing [0, 1]
    lateral_narrowing: float = 0.0 # /r, uw, l/ tongue-edge curl/narrow [0, 1]


@dataclass
class LipContactTelemetry:
    """
    Physical verification telemetry for lip closure and interpenetration.
    Used both at runtime and in controlled A/B benchmarks against NVIDIA A2F.
    """

    upper_lip_z_mm: np.ndarray        # 16-node upper vermilion vertical coordinates (mm)
    lower_lip_z_mm: np.ndarray        # 16-node lower vermilion vertical coordinates (mm)
    min_gap_mm: float                 # Minimum lip separation (>= 0 when non-penetrating)
    mean_gap_mm: float                # Mean aperture across lip width
    max_penetration_mm: float         # Target: 0.000 mm
    bilabial_seal_strength: float     # [0, 1] physical contact compression ratio
    labiodental_contact: float        # [0, 1] upper incisor to lower lip contact
    zipper_adhesion: float            # [0, 1] sticky wet-lip adhesion state


@dataclass
class EyeState:
    """Complete physiological eye intelligence output."""

    left_yaw_deg: float = 0.0
    left_pitch_deg: float = 0.0
    left_torsion_deg: float = 0.0
    right_yaw_deg: float = 0.0
    right_pitch_deg: float = 0.0
    right_torsion_deg: float = 0.0
    vergence_deg: float = 2.0
    left_blink: float = 0.0           # [0 open, 1 closed]
    right_blink: float = 0.0
    upper_lid_follow: float = 0.0     # Eyelid pitch coupling [-1, 1]
    pupil_diameter_mm: float = 3.8    # Physiological [2.2, 6.8] mm
    saccade_velocity_deg_s: float = 0.0
    is_in_saccade: bool = False
    is_averting_gaze: bool = False


@dataclass
class AutonomicState:
    """Subtle breathing & cervical micro-motion coupled to speech."""

    breath_phase: float = 0.0         # [0, 1] chest/shoulder inhalation cycle
    nostril_flare: float = 0.0
    head_pitch_deg: float = 0.0
    head_yaw_deg: float = 0.0
    head_roll_deg: float = 0.0


@dataclass
class FacialFrame:
    """
    Unified output frame emitted at 60-120 Hz.
    Consumable by Unreal Engine 5 (MetaHuman/RigLogic), Blender, and WebGPU.
    """

    timestamp_s: float
    frame_index: int
    tier: QualityTier
    muscle_activations: Dict[str, float]     # 43 named human facial muscles [0, 1]
    rig_controls: Dict[str, float]           # 212 fine-grained FACS / RigLogic controls
    arkit_compat_52: Dict[str, float]        # Backward-compatible 52 ARKit projection
    wrinkle_strain_maps: Dict[str, float]    # Regional dynamic skin compression weights [0, 1]
    jaw: JawPose
    tongue: TongueState
    lip_contact: LipContactTelemetry
    eyes: EyeState
    autonomic: AutonomicState
    fat_displacements: Dict[str, float] = field(default_factory=dict)  # Layer 5 fat pad bulge/lift [0, 1]
    tissue_strain_energy: float = 0.0                                  # Layer 6 dermal strain scalar
    upper_body: Optional[object] = None                                # Phase 2-3 FullUpperBodyFrame
    speech_anatomy: Optional[object] = None                            # InternalSpeechAnatomyState (velum, tongue, teeth)
    hydrostat_tongue: Optional[object] = None                          # HydrostatTongueTelemetry (volume ≈ 1.0)
    sagittal_lips: Optional[object] = None                             # SagittalLipMechanicsTelemetry (J-curl, red-line, philtrum)
    regional_skin_stress_kpa: Dict[str, float] = field(default_factory=dict)  # 6 anisotropic skin zones
    muscle_identities: Dict[str, object] = field(default_factory=dict)        # 52 proprioceptive muscle states
    continuum_dynamics: Optional[object] = None                        # ContinuumDynamicsTelemetry (M*x_dd + C*x_d + f_int)
    sensory_touch: Optional[object] = None                             # TactileSensoryFrame (8 touch/proprioception signals)
    effort_cocontraction: Optional[object] = None                      # CoContractionAndEffortState (internal effort vs visible)
    adaptive_resolution: Optional[object] = None                       # AdaptiveResolutionAllocation (9-region compute tiers)
    renderer_coupling: Optional[object] = None                         # RendererPhysicsCoupling (Cupid's bow, tear trough, SSS)
    ocular_anatomy: Optional[object] = None                            # CompleteOcularAnatomyState (14 structures/eye, 7 blink modes)
    ear_scalp_graph: Optional[object] = None                           # EarScalpCouplingState (auricular, occipitalis, galea, active vs passive)
    character_id: str = "mila_mercelo_v1"                              # Active character asset identifier (character-agnostic runtime)
    corrective_deltas: Dict[str, float] = field(default_factory=dict)  # Bounded neural corrective residuals
    active_phoneme: str = "SIL"
    active_state: CognitiveState = CognitiveState.NEUTRAL
    compute_time_ms: float = 0.0

    def to_compact_dict(self) -> Dict[str, object]:
        """Serialize frame for WebGPU / UE5 LiveLink / Blender JSON streaming."""
        data: Dict[str, object] = {
            "t": round(self.timestamp_s, 5),
            "frame": self.frame_index,
            "character_id": self.character_id,
            "tier": self.tier.value,
            "phoneme": self.active_phoneme,
            "state": self.active_state.value,
            "compute_ms": round(self.compute_time_ms, 4),
            "muscles": {k: round(float(v), 4) for k, v in self.muscle_activations.items()},
            "fat_pads": {k: round(float(v), 4) for k, v in self.fat_displacements.items()},
            "tissue_strain": round(float(self.tissue_strain_energy), 4),
            "rig_control_count": len(self.rig_controls),
            "arkit_52": {k: round(float(v), 4) for k, v in self.arkit_compat_52.items()},
            "wrinkles": {k: round(float(v), 4) for k, v in self.wrinkle_strain_maps.items()},
            "jaw": {
                "open_deg": round(self.jaw.open_deg, 3),
                "protrusion_mm": round(self.jaw.protrusion_mm, 3),
                "lateral_mm": round(self.jaw.lateral_mm, 3),
            },
            "tongue": {
                "tip_elevation": round(self.tongue.tip_elevation, 3),
                "tip_protrusion": round(self.tongue.tip_protrusion, 3),
                "blade_elevation": round(self.tongue.blade_elevation, 3),
                "dorsum_elevation": round(self.tongue.dorsum_elevation, 3),
                "root_retraction": round(self.tongue.root_retraction, 3),
                "lateral_narrowing": round(self.tongue.lateral_narrowing, 3),
            },
            "lip_contact": {
                "min_gap_mm": round(self.lip_contact.min_gap_mm, 4),
                "mean_gap_mm": round(self.lip_contact.mean_gap_mm, 4),
                "max_penetration_mm": round(self.lip_contact.max_penetration_mm, 4),
                "bilabial_seal": round(self.lip_contact.bilabial_seal_strength, 3),
                "labiodental_contact": round(self.lip_contact.labiodental_contact, 3),
            },
            "eyes": {
                "left_yaw": round(self.eyes.left_yaw_deg, 3),
                "left_pitch": round(self.eyes.left_pitch_deg, 3),
                "right_yaw": round(self.eyes.right_yaw_deg, 3),
                "right_pitch": round(self.eyes.right_pitch_deg, 3),
                "left_blink": round(self.eyes.left_blink, 3),
                "right_blink": round(self.eyes.right_blink, 3),
                "pupil_mm": round(self.eyes.pupil_diameter_mm, 3),
            },
            "autonomic": {
                "breath_phase": round(self.autonomic.breath_phase, 3),
                "head_pitch": round(self.autonomic.head_pitch_deg, 3),
                "head_yaw": round(self.autonomic.head_yaw_deg, 3),
                "head_roll": round(self.autonomic.head_roll_deg, 3),
            },
        }
        if self.upper_body is not None:
            ub = self.upper_body
            data["cervical"] = {
                "total_yaw_deg": round(ub.cervical.total_yaw_deg, 3),
                "c1_c7_yaw_deg": ub.cervical.vertebra_yaw_deg,
                "scm_left_contract": round(ub.cervical.scm_left_contract, 3),
                "scm_right_contract": round(ub.cervical.scm_right_contract, 3),
                "larynx_height_mm": round(ub.cervical.larynx_height_mm, 3),
                "swallow_phase": round(ub.cervical.swallow_phase, 3),
            }
            data["respiratory_upper_body"] = {
                "rib_expansion_mm": round(ub.upper_body.rib_cage_expansion_mm, 3),
                "shoulder_yaw_deg": round(ub.upper_body.shoulder_yaw_deg, 3),
                "trapezius_L": round(ub.upper_body.trapezius_upper_L, 3),
                "trapezius_R": round(ub.upper_body.trapezius_upper_R, 3),
            }
            data["micro_realism"] = {
                "cheek_blush": round(ub.micro_realism.cheek_blush_perfusion, 3),
                "tear_glint": round(ub.micro_realism.tear_meniscus_glint, 3),
                "lip_wetness": round(ub.micro_realism.lip_wetness_sheen, 3),
                "orbicularis_8zones": {k: round(v, 3) for k, v in ub.micro_realism.orbicularis_oris_8zones.items()},
            }
            data["vcns_channels"] = {k: round(v, 3) for k, v in ub.vcns_channels.items()}
        if self.ocular_anatomy is not None:
            data["ocular_anatomy"] = self.ocular_anatomy.to_dict()
        if self.ear_scalp_graph is not None:
            data["ear_scalp_graph"] = self.ear_scalp_graph.to_dict()
        return data
