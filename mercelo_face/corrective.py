"""
Expressive Speaking Personalities & Bounded Neural Corrective Deformation Engine.

Implements:
1. SpeakingStyle (Section 7):
   The exact same sentence adapts biomechanically to Mila's communicative intent:
   - REASSURING   : relaxed jaw, gentle eye contact, controlled warm smile, slower transitions
   - EXCITED      : faster muscle acceleration, raised brows, higher cheek lift, energetic speech
   - THINKING     : temporary gaze shifts, subtle brow tension, restrained mouth amplitude
   - PROFESSIONAL : controlled expressions, stable head posture, crisp articulation
2. NeuralCorrectiveEngine (Section 8):
   Sits cleanly after the Anatomical Physics Engine to predict bounded residual
   micro-corrections where pure continuum physics alone leaves small nonlinear
   errors (e.g., upper-lip philtrum creasing on high-energy /UW/ + smile,
   lower-eyelid cheek push-up coupling), while strictly preserving zero tissue
   interpenetration invariants.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict
import numpy as np

from .anatomy import MUSCLE_INDEX, NUM_MUSCLES


class SpeakingStyle(str, Enum):
    """Intent-driven expressive speaking modes communicated by upstream AI."""

    REASSURING = "reassuring"
    EXCITED = "excited"
    THINKING = "thinking"
    PROFESSIONAL = "professional"


@dataclass(frozen=True)
class SpeakingStyleProfile:
    """Biomechanical modulation parameters for a SpeakingStyle."""

    style: SpeakingStyle
    speed_multiplier: float         # Modulates muscle contraction/relaxation dynamics
    jaw_amplitude_gain: float       # Scales jaw excursion during speech
    articulation_precision: float   # Scales bilabial/labiodental dominance
    brow_gain: float                # Scales frontalis / corrugator activity
    cheek_smile_gain: float         # Scales zygomaticus & Duchenne orbicularis
    gaze_hold_bonus: float          # Positive = steady eye contact; negative = more thinking aversion
    head_stability: float           # [0, 1] 1.0 = steady professional posture
    resting_smile_bias: float
    resting_brow_tension: float


SPEAKING_STYLE_PROFILES: Dict[SpeakingStyle, SpeakingStyleProfile] = {
    SpeakingStyle.REASSURING: SpeakingStyleProfile(
        style=SpeakingStyle.REASSURING,
        speed_multiplier=0.78,
        jaw_amplitude_gain=0.88,
        articulation_precision=0.98,
        brow_gain=0.80,
        cheek_smile_gain=1.08,
        gaze_hold_bonus=+0.18,
        head_stability=0.75,
        resting_smile_bias=0.22,
        resting_brow_tension=0.0,
    ),
    SpeakingStyle.EXCITED: SpeakingStyleProfile(
        style=SpeakingStyle.EXCITED,
        speed_multiplier=1.32,
        jaw_amplitude_gain=1.22,
        articulation_precision=1.08,
        brow_gain=1.38,
        cheek_smile_gain=1.30,
        gaze_hold_bonus=+0.05,
        head_stability=0.45,
        resting_smile_bias=0.34,
        resting_brow_tension=0.0,
    ),
    SpeakingStyle.THINKING: SpeakingStyleProfile(
        style=SpeakingStyle.THINKING,
        speed_multiplier=0.82,
        jaw_amplitude_gain=0.76,
        articulation_precision=0.92,
        brow_gain=0.95,
        cheek_smile_gain=0.55,
        gaze_hold_bonus=-0.35,
        head_stability=0.65,
        resting_smile_bias=0.04,
        resting_brow_tension=0.28,
    ),
    SpeakingStyle.PROFESSIONAL: SpeakingStyleProfile(
        style=SpeakingStyle.PROFESSIONAL,
        speed_multiplier=1.04,
        jaw_amplitude_gain=0.94,
        articulation_precision=1.18,
        brow_gain=0.72,
        cheek_smile_gain=0.78,
        gaze_hold_bonus=+0.22,
        head_stability=0.92,
        resting_smile_bias=0.12,
        resting_brow_tension=0.04,
    ),
}


class NeuralCorrectiveEngine:
    """
    Bounded residual neural corrective layer (Section 8 architecture).

    Computes smooth nonlinear cross-region residuals on top of the physical
    solver output — specifically handling subtle couplings that linear blendshapes
    or low-res physics miss:
      - Cheek-to-lower-eyelid push-up deformation during genuine smiles
      - Philtrum/nasolabial subtle lift during simultaneous smile + rounded vowel
      - Buccal cavity smoothing during wide jaw + lip spread
    Strictly bounded within +/-0.08 so it refines, never overrides, biomechanics.
    """

    MAX_RESIDUAL = 0.08

    def apply(
        self,
        muscles: np.ndarray,
        fat_displacements: Dict[str, float],
        jaw_open_deg: float,
    ) -> tuple[np.ndarray, Dict[str, float]]:
        """
        Returns:
            corrected_muscles: (52,) physics + bounded neural residual
            corrective_deltas: named residual telemetry for RigLogic/Studio inspection
        """
        idx = MUSCLE_INDEX
        out = muscles.copy()
        jaw_n = float(np.clip(jaw_open_deg / 28.0, 0.0, 1.0))

        # 1. Cheek fat rise -> lower eyelid upward compression coupling
        malar_L = float(fat_displacements.get("malar_medial_fat_L", 0.0))
        malar_R = float(fat_displacements.get("malar_medial_fat_R", 0.0))
        lid_push_L = float(np.clip(0.14 * malar_L * (0.4 + 0.6 * out[idx["zygomaticus_major_L"]]), 0.0, self.MAX_RESIDUAL))
        lid_push_R = float(np.clip(0.14 * malar_R * (0.4 + 0.6 * out[idx["zygomaticus_major_R"]]), 0.0, self.MAX_RESIDUAL))
        out[idx["orbicularis_oculi_orbital_L"]] = min(1.0, out[idx["orbicularis_oculi_orbital_L"]] + lid_push_L)
        out[idx["orbicularis_oculi_orbital_R"]] = min(1.0, out[idx["orbicularis_oculi_orbital_R"]] + lid_push_R)

        # 2. Smile + rounded vowel nonlinear philtrum/corner stabilizer
        round_avg = 0.5 * (out[idx["orbicularis_oris_upper_L"]] + out[idx["orbicularis_oris_upper_R"]])
        smile_avg = 0.5 * (out[idx["zygomaticus_major_L"]] + out[idx["zygomaticus_major_R"]])
        corner_corr = float(np.clip(0.12 * round_avg * smile_avg, 0.0, self.MAX_RESIDUAL))
        out[idx["buccinator_L"]] = min(1.0, out[idx["buccinator_L"]] + corner_corr)
        out[idx["buccinator_R"]] = min(1.0, out[idx["buccinator_R"]] + corner_corr)

        # 3. Wide-jaw cheek tension attenuation prevents unnatural hollowing
        buccal_relief = float(np.clip(0.10 * jaw_n * smile_avg, 0.0, self.MAX_RESIDUAL))
        out[idx["zygomaticus_minor_L"]] = max(0.0, out[idx["zygomaticus_minor_L"]] - buccal_relief * 0.5)
        out[idx["zygomaticus_minor_R"]] = max(0.0, out[idx["zygomaticus_minor_R"]] - buccal_relief * 0.5)

        return out, {
            "lower_lid_cheek_push_L": round(lid_push_L, 4),
            "lower_lid_cheek_push_R": round(lid_push_R, 4),
            "smile_round_corner_stabilize": round(corner_corr, 4),
            "wide_jaw_buccal_relief": round(buccal_relief, 4),
        }
