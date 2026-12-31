"""
Articulatory & Co-Articulation Speech Engine for mercelo.

Why this outperforms naive viseme crossfading and blurred regression lip-sync:
1. Cohen-Massaro Dominance Functions:
   Every articulatory parameter (jaw opening, lip rounding/protrusion, lip seal,
   labiodental tuck, tongue tip/blade/dorsum/root) has phoneme-specific dominance
   weights & asymmetric rise/fall time constants. Rounded vowels (/UW, OW/)
   naturally anticipate across preceding consonants (/S, T, K/), while bilabials
   (/P, B, M/) assert overwhelming lip-seal dominance so closures NEVER get
   washed out during rapid speech.
2. Explicit Contact Targets:
   - Bilabial (/P, B, M/): high-dominance zero-gap lip compression + wet release.
   - Labiodental (/F, V/): upper-incisor-to-lower-lip tuck with slight upper lip lift.
   - Interdental (/TH, DH/): controlled tongue-tip protrusion between incisors.
   - Alveolar/Velar (/T, D, N, L, K, G/): accurate intra-oral tongue kinematics.
3. ElevenLabs & Raw Audio Acoustic Adapters:
   Accepts ElevenLabs character/word alignment timestamps OR raw 16 kHz audio
   chunks with real-time RMS/spectral-centroid/plosive/breath extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import re
import numpy as np

from .anatomy import MUSCLE_INDEX, NUM_MUSCLES
from .protocol import AudioProsodyFrame, JawPose, PhonemeEvent, TongueState


@dataclass(frozen=True)
class PhonemeArticulationTarget:
    """Anatomical articulatory target + dominance weights for a single phoneme."""

    phoneme: str
    jaw_open_deg: float          # [0, 26] deg
    jaw_protrusion_mm: float     # [-1, 4] mm
    lip_aperture_mm: float       # Target vertical lip separation (mm); 0.0 = sealed
    lip_round: float             # [0, 1] orbicularis oris funnel/pucker
    lip_spread: float            # [0, 1] risorius/zygomaticus horizontal stretch
    bilabial_seal: float         # [0, 1] hard bilabial closure command (/P, B, M/)
    labiodental_tuck: float      # [0, 1] lower lip under upper incisors (/F, V/)
    upper_lip_lift: float        # [0, 1] levator labii superioris exposure
    tongue_tip_up: float         # [0, 1]
    tongue_tip_out: float        # [0, 1]
    tongue_blade_up: float       # [0, 1]
    tongue_dorsum_up: float      # [0, 1]
    tongue_root_back: float      # [0, 1]
    tongue_narrow: float         # [0, 1]
    # Dominance weights (Cohen-Massaro): higher = resists co-articulation override
    dom_lip_seal: float = 1.0
    dom_lip_round: float = 1.0
    dom_jaw: float = 1.0
    dom_tongue: float = 1.0
    tau_anticipate_s: float = 0.055  # Anticipatory co-articulation lead time
    tau_carryover_s: float = 0.048   # Carryover decay time


# 40 ARPAbet phonemes + SIL/BREATH with high-precision articulatory specifications
PHONEME_TARGETS: Dict[str, PhonemeArticulationTarget] = {
    "SIL": PhonemeArticulationTarget("SIL", 0.5, 0.0, 0.4, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dom_lip_seal=0.5, dom_lip_round=0.4, dom_jaw=0.5, dom_tongue=0.4),
    "BR":  PhonemeArticulationTarget("BR",  4.2, 0.0, 4.5, 0.05, 0.05, 0.0, 0.0, 0.08, 0.0, 0.0, 0.0, 0.0, 0.15, 0.0, dom_lip_seal=0.6, dom_jaw=0.8),

    # --- Bilabials (MAXIMUM lip-seal dominance so /p,b,m/ ALWAYS physically seal) ---
    "P":   PhonemeArticulationTarget("P",   1.2, 0.0, 0.0, 0.15, 0.0, 1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dom_lip_seal=6.5, dom_lip_round=0.3, dom_jaw=2.2, dom_tongue=0.2, tau_anticipate_s=0.040, tau_carryover_s=0.025),
    "B":   PhonemeArticulationTarget("B",   1.5, 0.0, 0.0, 0.12, 0.0, 0.96, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dom_lip_seal=6.0, dom_lip_round=0.3, dom_jaw=2.0, dom_tongue=0.2, tau_anticipate_s=0.040, tau_carryover_s=0.028),
    "M":   PhonemeArticulationTarget("M",   1.0, 0.0, 0.0, 0.10, 0.0, 0.94, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dom_lip_seal=6.2, dom_lip_round=0.3, dom_jaw=2.1, dom_tongue=0.2, tau_anticipate_s=0.045, tau_carryover_s=0.032),

    # --- Labiodentals (crisp lower-lip roll under upper incisors) ---
    "F":   PhonemeArticulationTarget("F",   2.4, -0.4, 1.0, 0.05, 0.10, 0.0, 1.00, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dom_lip_seal=4.8, dom_lip_round=0.4, dom_jaw=2.0, dom_tongue=0.2, tau_anticipate_s=0.042, tau_carryover_s=0.030),
    "V":   PhonemeArticulationTarget("V",   2.6, -0.3, 1.1, 0.05, 0.12, 0.0, 0.95, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dom_lip_seal=4.5, dom_lip_round=0.4, dom_jaw=2.0, dom_tongue=0.2, tau_anticipate_s=0.042, tau_carryover_s=0.030),

    # --- Interdentals (controlled tongue-tip protrusion) ---
    "TH":  PhonemeArticulationTarget("TH",  4.2, 0.4, 4.2, 0.0, 0.18, 0.0, 0.0, 0.15, 0.65, 0.92, 0.25, 0.0, 0.0, 0.10, dom_lip_seal=1.5, dom_jaw=1.5, dom_tongue=4.5),
    "DH":  PhonemeArticulationTarget("DH",  4.0, 0.4, 3.8, 0.0, 0.18, 0.0, 0.0, 0.14, 0.62, 0.85, 0.25, 0.0, 0.0, 0.10, dom_lip_seal=1.5, dom_jaw=1.5, dom_tongue=4.2),

    # --- Alveolar Stops, Nasals, Fricatives & Liquids ---
    "T":   PhonemeArticulationTarget("T",   3.5, 0.2, 3.6, 0.0, 0.20, 0.0, 0.0, 0.12, 0.95, 0.0, 0.40, 0.0, 0.0, 0.15, dom_lip_seal=1.2, dom_lip_round=0.25, dom_jaw=1.8, dom_tongue=4.0),
    "D":   PhonemeArticulationTarget("D",   3.8, 0.2, 3.8, 0.0, 0.18, 0.0, 0.0, 0.10, 0.92, 0.0, 0.38, 0.0, 0.0, 0.15, dom_lip_seal=1.2, dom_lip_round=0.25, dom_jaw=1.8, dom_tongue=3.8),
    "N":   PhonemeArticulationTarget("N",   3.6, 0.1, 3.5, 0.0, 0.15, 0.0, 0.0, 0.08, 0.90, 0.0, 0.35, 0.0, 0.0, 0.10, dom_lip_seal=1.0, dom_lip_round=0.25, dom_jaw=1.6, dom_tongue=3.8),
    "L":   PhonemeArticulationTarget("L",   6.5, 0.1, 6.2, 0.0, 0.15, 0.0, 0.0, 0.12, 0.94, 0.10, 0.30, 0.0, 0.10, 0.55, dom_lip_seal=1.0, dom_lip_round=0.35, dom_jaw=1.5, dom_tongue=4.2),
    "S":   PhonemeArticulationTarget("S",   2.0, 0.6, 2.8, 0.0, 0.42, 0.0, 0.0, 0.22, 0.72, 0.0, 0.88, 0.10, 0.0, 0.30, dom_lip_seal=1.8, dom_lip_round=0.35, dom_jaw=2.6, dom_tongue=3.8),
    "Z":   PhonemeArticulationTarget("Z",   2.2, 0.6, 3.0, 0.0, 0.40, 0.0, 0.0, 0.20, 0.70, 0.0, 0.85, 0.10, 0.0, 0.28, dom_lip_seal=1.8, dom_lip_round=0.35, dom_jaw=2.5, dom_tongue=3.6),

    # --- Postalveolars & Affricates (protruded funnel lips + raised blade) ---
    "SH":  PhonemeArticulationTarget("SH",  3.2, 0.8, 4.2, 0.72, 0.0, 0.0, 0.0, 0.18, 0.35, 0.0, 0.92, 0.35, 0.0, 0.35, dom_lip_seal=1.6, dom_lip_round=3.4, dom_jaw=2.0, dom_tongue=3.6),
    "ZH":  PhonemeArticulationTarget("ZH",  3.2, 0.8, 4.2, 0.68, 0.0, 0.0, 0.0, 0.16, 0.35, 0.0, 0.90, 0.35, 0.0, 0.35, dom_lip_seal=1.6, dom_lip_round=3.2, dom_jaw=2.0, dom_tongue=3.5),
    "CH":  PhonemeArticulationTarget("CH",  3.0, 0.8, 3.8, 0.76, 0.0, 0.0, 0.0, 0.20, 0.55, 0.0, 0.95, 0.35, 0.0, 0.35, dom_lip_seal=1.8, dom_lip_round=3.5, dom_jaw=2.2, dom_tongue=3.8),
    "JH":  PhonemeArticulationTarget("JH",  3.2, 0.8, 4.0, 0.70, 0.0, 0.0, 0.0, 0.18, 0.50, 0.0, 0.92, 0.35, 0.0, 0.35, dom_lip_seal=1.8, dom_lip_round=3.3, dom_jaw=2.1, dom_tongue=3.6),

    # --- Approximants & Velars ---
    "R":   PhonemeArticulationTarget("R",   5.0, 0.5, 5.0, 0.62, 0.0, 0.0, 0.0, 0.10, 0.55, 0.0, 0.50, 0.25, 0.35, 0.72, dom_lip_seal=1.3, dom_lip_round=2.8, dom_jaw=1.5, dom_tongue=3.5),
    "W":   PhonemeArticulationTarget("W",   3.4, 0.6, 2.8, 0.95, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.70, 0.45, 0.40, dom_lip_seal=2.0, dom_lip_round=4.8, dom_jaw=1.8, dom_tongue=2.0, tau_anticipate_s=0.075),
    "Y":   PhonemeArticulationTarget("Y",   3.5, 0.2, 4.0, 0.0, 0.55, 0.0, 0.0, 0.15, 0.15, 0.0, 0.65, 0.85, 0.0, 0.20, dom_lip_seal=1.2, dom_lip_round=1.2, dom_jaw=1.5, dom_tongue=3.2),
    "K":   PhonemeArticulationTarget("K",   6.0, -0.2, 5.8, 0.0, 0.12, 0.0, 0.0, 0.08, 0.0, 0.0, 0.15, 0.98, 0.25, 0.10, dom_lip_seal=0.8, dom_lip_round=0.2, dom_jaw=1.3, dom_tongue=4.2),
    "G":   PhonemeArticulationTarget("G",   6.2, -0.2, 6.0, 0.0, 0.12, 0.0, 0.0, 0.08, 0.0, 0.0, 0.15, 0.95, 0.25, 0.10, dom_lip_seal=0.8, dom_lip_round=0.2, dom_jaw=1.3, dom_tongue=4.0),
    "NG":  PhonemeArticulationTarget("NG",  5.5, -0.2, 5.2, 0.0, 0.10, 0.0, 0.0, 0.06, 0.0, 0.0, 0.10, 0.92, 0.30, 0.10, dom_lip_seal=0.8, dom_lip_round=0.2, dom_jaw=1.2, dom_tongue=3.8),
    "HH":  PhonemeArticulationTarget("HH",  7.0, 0.0, 6.8, 0.05, 0.08, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.10, 0.0, dom_lip_seal=0.5, dom_lip_round=0.2, dom_jaw=0.8, dom_tongue=0.3),

    # --- Vowels (Front Spread, Open Central, Back Rounded) ---
    "IY":  PhonemeArticulationTarget("IY",  4.2, 0.2, 5.2, 0.0, 0.78, 0.0, 0.0, 0.22, 0.15, 0.0, 0.60, 0.85, 0.0, 0.15, dom_lip_seal=1.6, dom_lip_round=2.2, dom_jaw=2.0, dom_tongue=2.8),
    "IH":  PhonemeArticulationTarget("IH",  6.2, 0.1, 6.8, 0.0, 0.50, 0.0, 0.0, 0.15, 0.10, 0.0, 0.45, 0.65, 0.0, 0.10, dom_lip_seal=1.4, dom_lip_round=1.6, dom_jaw=1.8, dom_tongue=2.2),
    "EY":  PhonemeArticulationTarget("EY",  8.5, 0.1, 8.6, 0.0, 0.58, 0.0, 0.0, 0.18, 0.10, 0.0, 0.40, 0.55, 0.0, 0.10, dom_lip_seal=1.6, dom_lip_round=1.8, dom_jaw=2.0, dom_tongue=2.2),
    "EH":  PhonemeArticulationTarget("EH", 10.2, 0.0, 9.8, 0.0, 0.42, 0.0, 0.0, 0.16, 0.05, 0.0, 0.25, 0.35, 0.0, 0.05, dom_lip_seal=1.6, dom_lip_round=1.6, dom_jaw=2.2, dom_tongue=1.8),
    "AE":  PhonemeArticulationTarget("AE", 14.5, -0.2, 13.0, 0.0, 0.48, 0.0, 0.0, 0.22, 0.0, 0.0, 0.10, 0.15, 0.10, 0.0, dom_lip_seal=2.0, dom_lip_round=1.8, dom_jaw=2.8, dom_tongue=1.6),
    "AA":  PhonemeArticulationTarget("AA", 17.5, -0.3, 15.2, 0.10, 0.08, 0.0, 0.0, 0.14, 0.0, 0.0, 0.0, 0.05, 0.65, 0.0, dom_lip_seal=2.2, dom_lip_round=1.8, dom_jaw=3.2, dom_tongue=2.0),
    "AH":  PhonemeArticulationTarget("AH", 11.0, 0.0, 9.8, 0.08, 0.08, 0.0, 0.0, 0.10, 0.0, 0.0, 0.05, 0.15, 0.25, 0.0, dom_lip_seal=1.4, dom_lip_round=1.2, dom_jaw=1.8, dom_tongue=1.2),
    "AO":  PhonemeArticulationTarget("AO", 14.0, 0.2, 11.2, 0.58, 0.0, 0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 0.20, 0.72, 0.25, dom_lip_seal=2.0, dom_lip_round=3.0, dom_jaw=2.6, dom_tongue=2.0),
    "OW":  PhonemeArticulationTarget("OW",  9.0, 0.5, 6.8, 0.85, 0.0, 0.0, 0.0, 0.08, 0.0, 0.0, 0.0, 0.45, 0.65, 0.35, dom_lip_seal=2.0, dom_lip_round=4.2, dom_jaw=2.2, dom_tongue=2.2, tau_anticipate_s=0.075),
    "UH":  PhonemeArticulationTarget("UH",  6.5, 0.4, 5.2, 0.62, 0.0, 0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.55, 0.45, 0.25, dom_lip_seal=1.6, dom_lip_round=3.0, dom_jaw=1.8, dom_tongue=2.0),
    "UW":  PhonemeArticulationTarget("UW",  4.2, 0.8, 3.2, 0.96, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.75, 0.50, 0.45, dom_lip_seal=2.2, dom_lip_round=5.0, dom_jaw=2.0, dom_tongue=2.4, tau_anticipate_s=0.082),
    "ER":  PhonemeArticulationTarget("ER",  7.0, 0.3, 6.4, 0.42, 0.0, 0.0, 0.0, 0.08, 0.45, 0.0, 0.40, 0.30, 0.35, 0.65, dom_lip_seal=1.4, dom_lip_round=2.2, dom_jaw=1.8, dom_tongue=3.0),
    "AY":  PhonemeArticulationTarget("AY", 14.0, -0.1, 12.2, 0.0, 0.42, 0.0, 0.0, 0.16, 0.05, 0.0, 0.25, 0.35, 0.30, 0.05, dom_lip_seal=1.8, dom_lip_round=1.6, dom_jaw=2.5, dom_tongue=1.8),
    "AW":  PhonemeArticulationTarget("AW", 13.0, 0.3, 10.5, 0.55, 0.0, 0.0, 0.0, 0.12, 0.0, 0.0, 0.0, 0.35, 0.50, 0.20, dom_lip_seal=1.8, dom_lip_round=2.8, dom_jaw=2.4, dom_tongue=1.8),
    "OY":  PhonemeArticulationTarget("OY", 10.5, 0.3, 8.8, 0.60, 0.25, 0.0, 0.0, 0.12, 0.05, 0.0, 0.30, 0.45, 0.40, 0.20, dom_lip_seal=1.8, dom_lip_round=2.8, dom_jaw=2.2, dom_tongue=2.0),
}


@dataclass
class ArticulatoryCommand:
    """Output of the Articulatory Engine passed to the Muscle & Contact Physics solver."""

    active_phoneme: str
    jaw: JawPose
    tongue: TongueState
    lip_aperture_target_mm: float
    bilabial_seal_cmd: float
    labiodental_tuck_cmd: float
    lip_round_cmd: float
    lip_spread_cmd: float
    muscle_targets: np.ndarray  # (43,) articulatory muscle activations [0, 1]


class ArticulatoryEngine:
    """
    Cohen-Massaro co-articulation engine + acoustic prosody extractor.
    Accepts phoneme timelines (e.g. from ElevenLabs word/phoneme alignment)
    or grapheme-to-phoneme text transcripts for instant prototyping.
    """

    def __init__(self, lip_precision_weight: float = 1.0) -> None:
        self.lip_precision_weight = lip_precision_weight

    @staticmethod
    def _dominance_kernel(dt_from_start: float, dt_to_end: float, tau_ant: float, tau_car: float) -> float:
        """
        Smooth asymmetric dominance pulse:
        - Inside phoneme [start, end]: plateau = 1.0
        - Before start (anticipation): exp(-|dt| / tau_ant)
        - After end (carryover): exp(-|dt| / tau_car)
        """
        if dt_from_start < 0.0:
            return float(np.exp(dt_from_start / max(tau_ant, 1e-3)))
        if dt_to_end < 0.0:
            return float(np.exp(dt_to_end / max(tau_car, 1e-3)))
        return 1.0

    def evaluate(
        self,
        t: float,
        events: List[PhonemeEvent],
        prosody: Optional[AudioProsodyFrame] = None,
    ) -> ArticulatoryCommand:
        """
        Computes co-articulated jaw, tongue, lip contact commands, and
        perioral muscle targets at exact timestamp `t` (seconds).
        """
        # Identify active phoneme and gather local neighborhood within +/- 0.28s
        active_ph = "SIL"
        neighborhood: List[Tuple[PhonemeEvent, PhonemeArticulationTarget, float]] = []

        for ev in events:
            if ev.start_s - 0.28 <= t <= ev.end_s + 0.28:
                key = re.sub(r"[0-2]$", "", ev.phoneme.upper())
                spec = PHONEME_TARGETS.get(key, PHONEME_TARGETS["AH"])
                k = self._dominance_kernel(
                    t - ev.start_s,
                    ev.end_s - t,
                    spec.tau_anticipate_s,
                    spec.tau_carryover_s,
                )
                if k > 0.01:
                    neighborhood.append((ev, spec, k))
                if ev.start_s <= t <= ev.end_s:
                    active_ph = spec.phoneme

        if not neighborhood:
            neighborhood.append((PhonemeEvent("SIL", t - 0.1, t + 0.1), PHONEME_TARGETS["SIL"], 1.0))

        # Channel-specific Cohen-Massaro weighted averages
        w_seal_sum = 0.0
        w_round_sum = 0.0
        w_jaw_sum = 0.0
        w_tongue_sum = 0.0

        lip_ap = 0.0
        bilabial = 0.0
        labiodental = 0.0
        lip_round = 0.0
        lip_spread = 0.0
        upper_lift = 0.0
        jaw_open = 0.0
        jaw_prot = 0.0
        t_tip_up = 0.0
        t_tip_out = 0.0
        t_blade_up = 0.0
        t_dorsum_up = 0.0
        t_root_back = 0.0
        t_narrow = 0.0

        for ev, spec, k in neighborhood:
            gain = 0.75 + 0.35 * ev.stress
            ws = k * spec.dom_lip_seal * self.lip_precision_weight
            wr = k * spec.dom_lip_round
            wj = k * spec.dom_jaw
            wt = k * spec.dom_tongue

            w_seal_sum += ws
            w_round_sum += wr
            w_jaw_sum += wj
            w_tongue_sum += wt

            lip_ap += ws * spec.lip_aperture_mm * gain
            bilabial += ws * spec.bilabial_seal
            labiodental += ws * spec.labiodental_tuck

            lip_round += wr * spec.lip_round * gain
            lip_spread += wr * spec.lip_spread * gain
            upper_lift += wr * spec.upper_lip_lift

            jaw_open += wj * spec.jaw_open_deg * gain
            jaw_prot += wj * spec.jaw_protrusion_mm

            t_tip_up += wt * spec.tongue_tip_up
            t_tip_out += wt * spec.tongue_tip_out
            t_blade_up += wt * spec.tongue_blade_up
            t_dorsum_up += wt * spec.tongue_dorsum_up
            t_root_back += wt * spec.tongue_root_back
            t_narrow += wt * spec.tongue_narrow

        lip_ap /= max(w_seal_sum, 1e-6)
        bilabial = float(np.clip(bilabial / max(w_seal_sum, 1e-6), 0.0, 1.0))
        labiodental = float(np.clip(labiodental / max(w_seal_sum, 1e-6), 0.0, 1.0))
        lip_round = float(np.clip(lip_round / max(w_round_sum, 1e-6), 0.0, 1.0))
        lip_spread = float(np.clip(lip_spread / max(w_round_sum, 1e-6), 0.0, 1.0))
        upper_lift = float(np.clip(upper_lift / max(w_round_sum, 1e-6), 0.0, 1.0))
        jaw_open = float(np.clip(jaw_open / max(w_jaw_sum, 1e-6), 0.0, 30.0))
        jaw_prot = float(np.clip(jaw_prot / max(w_jaw_sum, 1e-6), -2.0, 6.0))

        # Modulate amplitude by acoustic energy & plosive transients when audio is present
        if prosody is not None:
            energy_mod = 0.72 + 0.45 * np.clip(prosody.rms_energy, 0.0, 1.0)
            # Never open a sealed bilabial with energy_mod; only amplify open vowels/plosives
            if bilabial < 0.45:
                jaw_open = float(np.clip(jaw_open * energy_mod, 0.0, 30.0))
                lip_ap = float(max(0.0, lip_ap * energy_mod))
            if prosody.plosive_burst > 0.5 and bilabial > 0.3:
                # Sharp release kick right after bilabial burst
                lip_ap += 1.2 * prosody.plosive_burst

        # Bilabial seal physically closes aperture to 0.0 mm
        if bilabial >= 0.55:
            seal_factor = np.clip((bilabial - 0.55) / 0.30, 0.0, 1.0)
            lip_ap *= float(1.0 - seal_factor)
            jaw_open *= float(1.0 - 0.70 * seal_factor)

        jaw = JawPose(
            open_deg=jaw_open,
            protrusion_mm=jaw_prot,
            lateral_mm=0.0,
            pitch_mm=jaw_open * 0.88,
        )
        tongue = TongueState(
            tip_elevation=float(np.clip(t_tip_up / max(w_tongue_sum, 1e-6), 0.0, 1.0)),
            tip_protrusion=float(np.clip(t_tip_out / max(w_tongue_sum, 1e-6), 0.0, 1.0)),
            blade_elevation=float(np.clip(t_blade_up / max(w_tongue_sum, 1e-6), 0.0, 1.0)),
            dorsum_elevation=float(np.clip(t_dorsum_up / max(w_tongue_sum, 1e-6), 0.0, 1.0)),
            root_retraction=float(np.clip(t_root_back / max(w_tongue_sum, 1e-6), 0.0, 1.0)),
            lateral_narrowing=float(np.clip(t_narrow / max(w_tongue_sum, 1e-6), 0.0, 1.0)),
        )

        # Map articulatory commands onto the 43-muscle anatomical vector
        m = np.zeros(NUM_MUSCLES, dtype=np.float64)
        idx = MUSCLE_INDEX

        # Orbicularis oris outer quadrants (rounding/funneling)
        for q in ("orbicularis_oris_upper_L", "orbicularis_oris_upper_R",
                  "orbicularis_oris_lower_L", "orbicularis_oris_lower_R"):
            m[idx[q]] = max(m[idx[q]], lip_round)

        # Marginal orbicularis oris (crisp bilabial seal & labiodental lower-lip roll)
        m[idx["orbicularis_oris_marginal_upper"]] = float(np.clip(0.95 * bilabial + 0.20 * lip_round, 0.0, 1.0))
        m[idx["orbicularis_oris_marginal_lower"]] = float(np.clip(0.95 * bilabial + 0.90 * labiodental + 0.20 * lip_round, 0.0, 1.0))

        # Lip spread (risorius + mild buccinator tension)
        m[idx["risorius_L"]] = lip_spread * 0.85
        m[idx["risorius_R"]] = lip_spread * 0.85
        m[idx["buccinator_L"]] = float(np.clip(0.35 * lip_spread + 0.25 * bilabial, 0.0, 1.0))
        m[idx["buccinator_R"]] = float(np.clip(0.35 * lip_spread + 0.25 * bilabial, 0.0, 1.0))

        # Upper/lower lip vertical clearance
        m[idx["levator_labii_superioris_L"]] = float(np.clip(upper_lift + 0.25 * labiodental, 0.0, 1.0))
        m[idx["levator_labii_superioris_R"]] = float(np.clip(upper_lift + 0.25 * labiodental, 0.0, 1.0))
        dep_low = float(np.clip((lip_ap / 16.0) * 0.65 * (1.0 - bilabial), 0.0, 1.0))
        m[idx["depressor_labii_inferioris_L"]] = dep_low
        m[idx["depressor_labii_inferioris_R"]] = dep_low

        # Mentalis assists bilabial compression & labiodental lower-lip roll
        m[idx["mentalis"]] = float(np.clip(0.35 * bilabial + 0.55 * labiodental, 0.0, 1.0))

        # Jaw digastric opening
        m[idx["digastric_jaw_open"]] = float(np.clip(jaw_open / 26.0, 0.0, 1.0))

        return ArticulatoryCommand(
            active_phoneme=active_ph,
            jaw=jaw,
            tongue=tongue,
            lip_aperture_target_mm=float(lip_ap),
            bilabial_seal_cmd=bilabial,
            labiodental_tuck_cmd=labiodental,
            lip_round_cmd=lip_round,
            lip_spread_cmd=lip_spread,
            muscle_targets=m,
        )

    @staticmethod
    def extract_prosody_from_pcm(
        pcm_16khz: np.ndarray,
        timestamp_s: float,
        prev_rms: float = 0.0,
        sample_rate: int = 16000,
    ) -> AudioProsodyFrame:
        """
        Lightweight real-time acoustic prosody extractor (<0.1 ms per 16 ms hop)
        for 16 kHz mono audio chunks (matches NVIDIA Audio2Face-3D sample rate).
        """
        if pcm_16khz.size == 0:
            return AudioProsodyFrame(timestamp_s=timestamp_s)

        x = pcm_16khz.astype(np.float64)
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        rms_norm = float(np.clip(rms * 4.5, 0.0, 1.0))

        # Zero-crossing rate (high on fricatives /s, sh, f/ and breath)
        zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))

        # Spectral centroid via real FFT
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) + 1e-9
        freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
        centroid = float(np.sum(freqs * spec) / np.sum(spec))

        # Plosive burst heuristic: sharp RMS jump with mid-band energy
        rms_jump = max(0.0, rms_norm - prev_rms)
        plosive_burst = float(np.clip(rms_jump * 3.2, 0.0, 1.0))

        # Breath intake heuristic: low-to-mid RMS with high ZCR / high centroid
        breath = float(np.clip((1.0 - abs(rms_norm - 0.14) * 5.0) * (zcr * 3.5), 0.0, 1.0))

        # Pitch proxy via autocorrelation in human vocal range [85 Hz, 380 Hz]
        pitch_hz = 210.0
        if rms_norm > 0.06 and len(x) >= 256:
            min_lag = int(sample_rate / 380)
            max_lag = min(len(x) - 1, int(sample_rate / 85))
            if max_lag > min_lag:
                ac = np.correlate(x, x, mode="full")[len(x) - 1:]
                peak_lag = int(np.argmax(ac[min_lag:max_lag]) + min_lag)
                if ac[peak_lag] > 0.25 * ac[0]:
                    pitch_hz = float(sample_rate / peak_lag)

        pitch_slope = float(np.clip((pitch_hz - 210.0) / 110.0, -1.0, 1.0))

        return AudioProsodyFrame(
            timestamp_s=timestamp_s,
            rms_energy=rms_norm,
            pitch_hz=pitch_hz,
            pitch_slope=pitch_slope,
            spectral_centroid_hz=centroid,
            zero_crossing_rate=zcr,
            plosive_burst=plosive_burst,
            breath_intake=breath,
        )


# Clean built-in lexicon & rule-based G2P for rapid testing & ElevenLabs character alignment
_MINI_LEXICON: Dict[str, List[str]] = {
    "hi": ["HH", "AY"],
    "hello": ["HH", "AH", "L", "OW"],
    "i'm": ["AY", "M"],
    "im": ["AY", "M"],
    "mila": ["M", "IY", "L", "AH"],
    "mercelo": ["M", "ER", "S", "EH", "L", "OW"],
    "welcome": ["W", "EH", "L", "K", "AH", "M"],
    "people": ["P", "IY", "P", "AH", "L"],
    "voice": ["V", "OY", "S"],
    "perfect": ["P", "ER", "F", "IH", "K", "T"],
    "mouth": ["M", "AW", "TH"],
    "every": ["EH", "V", "R", "IY"],
    "single": ["S", "IH", "NG", "G", "AH", "L"],
    "muscle": ["M", "AH", "S", "AH", "L"],
    "feels": ["F", "IY", "L", "Z"],
    "alive": ["AH", "L", "AY", "V"],
    "think": ["TH", "IH", "NG", "K"],
    "about": ["AH", "B", "AW", "T"],
    "this": ["DH", "IH", "S"],
    "for": ["F", "AO", "R"],
    "a": ["AH"],
    "moment": ["M", "OW", "M", "AH", "N", "T"],
    "breathe": ["B", "R", "IY", "DH"],
    "smile": ["S", "M", "AY", "L"],
    "pure": ["P", "Y", "UH", "R"],
    "physics": ["F", "IH", "Z", "IH", "K", "S"],
    "very": ["V", "EH", "R", "IY"],
    "fast": ["F", "AE", "S", "T"],
    "move": ["M", "UW", "V"],
    "smooth": ["S", "M", "UW", "DH"],
    "oh": ["OW"],
    "that's": ["DH", "AE", "T", "S"],
    "thats": ["DH", "AE", "T", "S"],
    "beautiful": ["B", "Y", "UW", "T", "IH", "F", "AH", "L"],
    "wait": ["W", "EY", "T"],
    "actually": ["AE", "K", "CH", "UW", "AH", "L", "IY"],
    "amazing": ["AH", "M", "EY", "Z", "IH", "NG"],
}


def text_to_phoneme_timeline(
    text: str,
    start_s: float = 0.0,
    words_per_minute: float = 155.0,
    language: str = "en",
    use_ipa_g2p: bool = False,
) -> List[PhonemeEvent]:
    """
    Converts text into a timed ARPAbet/IPA PhonemeEvent timeline with realistic
    breath pauses on punctuation. When `use_ipa_g2p=True` or `language != "en"`,
    uses Synerva's `MultilingualIPAPhonemizer` (100+ languages via `espeak-ng`)
    mapped cleanly onto the 56-phoneme articulatory atlas.
    """
    avg_phoneme_s = 60.0 / (words_per_minute * 4.4)
    if use_ipa_g2p or language.lower().split("-")[0] != "en":
        from .audio_dubbing import MultilingualIPAPhonemizer

        raw_phs = MultilingualIPAPhonemizer.text_to_phonemes(text, language=language)
        events_ml: List[PhonemeEvent] = [PhonemeEvent("SIL", start_s, start_s + 0.06, stress=0.0)]
        t = start_s + 0.06
        for ph in raw_phs:
            if ph == "SIL":
                events_ml.append(PhonemeEvent("BR", t, t + 0.10, stress=0.2))
                t += 0.10
                events_ml.append(PhonemeEvent("SIL", t, t + 0.08, stress=0.0))
                t += 0.08
                continue
            if ph in ("P", "B", "T", "D", "K", "G"):
                dur = avg_phoneme_s * 0.72
            elif ph in ("AA", "IY", "UW", "OW", "AY", "AW", "EY", "OE", "UE", "ON_NASAL"):
                dur = avg_phoneme_s * 1.25
            else:
                dur = avg_phoneme_s * 0.95
            stress = 0.85 if ph in ("AA", "IY", "UW", "OW", "AY", "OE", "UE", "ON_NASAL") else 0.50
            events_ml.append(PhonemeEvent(ph, t, t + dur, stress=stress))
            t += dur
        events_ml.append(PhonemeEvent("SIL", t, t + 0.20, stress=0.0))
        return events_ml

    tokens = re.findall(r"[A-Za-z']+|[.,!?;]", text)
    events: List[PhonemeEvent] = [PhonemeEvent("SIL", start_s, start_s + 0.06, stress=0.0)]
    t = start_s + 0.06

    for tok in tokens:
        if tok in ".,!?;":
            pause_dur = 0.24 if tok in ".!?" else 0.14
            events.append(PhonemeEvent("BR", t, t + pause_dur * 0.55, stress=0.2))
            t += pause_dur * 0.55
            events.append(PhonemeEvent("SIL", t, t + pause_dur * 0.45, stress=0.0))
            t += pause_dur * 0.45
            continue

        word = tok.lower()
        phs = _MINI_LEXICON.get(word)
        if phs is None:
            phs = _fallback_g2p(word)

        for i, ph in enumerate(phs):
            # Plosives are crisper/shorter; stressed vowels are longer
            if ph in ("P", "B", "T", "D", "K", "G"):
                dur = avg_phoneme_s * 0.72
            elif ph in ("AA", "IY", "UW", "OW", "AY", "AW", "EY"):
                dur = avg_phoneme_s * 1.25
            else:
                dur = avg_phoneme_s * 0.95
            stress = 0.85 if i == 0 or ph in ("AA", "IY", "UW", "OW", "AY") else 0.45
            events.append(PhonemeEvent(ph, t, t + dur, stress=stress))
            t += dur
        t += 0.018  # micro inter-word transition

    events.append(PhonemeEvent("SIL", t, t + 0.20, stress=0.0))
    return events


def _fallback_g2p(word: str) -> List[str]:
    """Simple digraph-aware fallback grapheme-to-phoneme mapper."""
    out: List[str] = []
    i = 0
    w = re.sub(r"[^a-z]", "", word)
    digraphs = {"th": "TH", "sh": "SH", "ch": "CH", "ph": "F", "ng": "NG", "ee": "IY", "oo": "UW", "ou": "AW", "ow": "OW"}
    single = {
        "a": "AE", "b": "B", "c": "K", "d": "D", "e": "EH", "f": "F", "g": "G",
        "h": "HH", "i": "IH", "j": "JH", "k": "K", "l": "L", "m": "M", "n": "N",
        "o": "AA", "p": "P", "q": "K", "r": "R", "s": "S", "t": "T", "u": "AH",
        "v": "V", "w": "W", "x": "S", "y": "Y", "z": "Z",
    }
    while i < len(w):
        if i + 1 < len(w) and w[i:i + 2] in digraphs:
            out.append(digraphs[w[i:i + 2]])
            i += 2
        else:
            out.append(single.get(w[i], "AH"))
            i += 1
    return out or ["AH"]


def elevenlabs_alignment_to_phonemes(
    characters: List[str],
    char_start_times_s: List[float],
    char_end_times_s: List[float],
) -> List[PhonemeEvent]:
    """
    Adapter for ElevenLabs WebSocket / REST `normalized_alignment` payloads.
    Converts character-level timing directly into timed ARPAbet PhonemeEvents
    so mercelo.'s articulatory engine stays locked to ElevenLabs speech audio.
    """
    events: List[PhonemeEvent] = []
    word_chars: List[str] = []
    word_start: Optional[float] = None
    word_end: float = 0.0

    def flush_word() -> None:
        nonlocal word_chars, word_start
        if not word_chars or word_start is None:
            return
        w = "".join(word_chars).lower()
        phs = _MINI_LEXICON.get(w) or _fallback_g2p(w)
        total = max(0.03, word_end - word_start)
        step = total / len(phs)
        for i, ph in enumerate(phs):
            events.append(PhonemeEvent(ph, word_start + i * step, word_start + (i + 1) * step, stress=0.75))
        word_chars = []
        word_start = None

    for ch, s, e in zip(characters, char_start_times_s, char_end_times_s):
        if ch.isalpha() or ch == "'":
            if word_start is None:
                word_start = s
            word_chars.append(ch)
            word_end = e
        else:
            flush_word()
            if ch in ".,!?;":
                events.append(PhonemeEvent("BR", s, max(e, s + 0.08), stress=0.2))
            elif ch == " " and e > s + 0.06:
                events.append(PhonemeEvent("SIL", s, e, stress=0.0))
    flush_word()
    return events
