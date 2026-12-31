"""
Feeds the browser anatomy studio with frames from the real engine, using the studio's own
control names, so it draws what Synerva computes instead of its built-in JavaScript preview.
"""

from __future__ import annotations

from typing import Dict, List

from ..protocol import CognitiveState, ConversationalIntent, FacialFrame
from ..runtime import MerceloNFDEngine

STUDIO_FPS = 60
MAX_STUDIO_CHARS = 200

# Studio slider id -> engine muscles it shows (averaged, except where noted).
_STUDIO_MUSCLES: Dict[str, List[str]] = {
    "zyg_L": ["zygomaticus_major_L"],
    "zyg_R": ["zygomaticus_major_R"],
    "orb_oc_L": ["orbicularis_oculi_orbital_L"],
    "orb_oc_R": ["orbicularis_oculi_orbital_R"],
    "front_med": ["frontalis_medial_L", "frontalis_medial_R"],
    "front_lat_L": ["frontalis_lateral_L"],
    "front_lat_R": ["frontalis_lateral_R"],
    "corrugator": ["corrugator_supercilii_L", "corrugator_supercilii_R"],
    "lev_labii": ["levator_labii_superioris_L", "levator_labii_superioris_R"],
    "buccinator": ["buccinator_L", "buccinator_R"],
    "dao": ["depressor_anguli_oris_L", "depressor_anguli_oris_R"],
    "mentalis": ["mentalis"],
    "jaw_open": ["digastric_jaw_open"],
}
_LIP_RING = [
    "orbicularis_oris_upper_L", "orbicularis_oris_upper_R",
    "orbicularis_oris_lower_L", "orbicularis_oris_lower_R",
    "orbicularis_oris_marginal_upper", "orbicularis_oris_marginal_lower",
]


def _studio_frame(frame: FacialFrame) -> Dict[str, object]:
    activations = frame.muscle_activations
    muscles = {
        name: round(sum(float(activations[m]) for m in parts) / len(parts), 4)
        for name, parts in _STUDIO_MUSCLES.items()
    }
    muscles["orb_oris"] = round(max(float(activations[m]) for m in _LIP_RING), 4)
    lips, eyes, tongue = frame.lip_contact, frame.eyes, frame.tongue
    middle = len(lips.upper_lip_z_mm) // 2
    return {
        "ph": frame.active_phoneme,
        "muscles": muscles,
        "jaw_deg": round(float(frame.jaw.open_deg), 3),
        "lips": {
            "upper": round(float(lips.upper_lip_z_mm[middle]), 3),
            "lower": round(float(lips.lower_lip_z_mm[middle]), 3),
            "penetration": round(float(lips.max_penetration_mm), 4),
            "seal": round(float(lips.bilabial_seal_strength), 3),
            "labiodental": round(float(lips.labiodental_contact), 3),
        },
        "tongue": {
            "tip": round(float(tongue.tip_elevation), 3),
            "out": round(float(tongue.tip_protrusion), 3),
            "blade": round(float(tongue.blade_elevation), 3),
            "dorsum": round(float(tongue.dorsum_elevation), 3),
        },
        "eyes": {
            "yaw": round(float(eyes.left_yaw_deg + eyes.right_yaw_deg) / 2, 3),
            "pitch": round(float(eyes.left_pitch_deg + eyes.right_pitch_deg) / 2, 3),
            "blink": round(float(eyes.left_blink + eyes.right_blink) / 2, 3),
            "pupil": round(float(eyes.pupil_diameter_mm), 3),
            "vergence": round(float(eyes.vergence_deg), 3),
        },
    }


def studio_frames(text: str) -> Dict[str, object]:
    """Simulates `text` with the engine's English grapheme rules and returns drawable frames."""
    engine = MerceloNFDEngine(sample_rate_hz=STUDIO_FPS)
    frames = engine.simulate_utterance(
        text,
        intent=ConversationalIntent(state=CognitiveState.WARM, valence=0.4, is_speaking=True),
        fps=STUDIO_FPS,
    )
    return {"fps": STUDIO_FPS, "frames": [_studio_frame(f) for f in frames]}
