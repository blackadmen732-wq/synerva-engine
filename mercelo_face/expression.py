"""
Virtual Facial Nervous System — Dual-Pathway Expression & Micro-Expression Engine.

Reflects human neuroanatomy (separated voluntary cortical pathway vs.
spontaneous-affective subcortical pathway) without needing to simulate a whole brain:
1. Voluntary Motor Pathway:
   Conversational intent, deliberate social smiles, intentional brow emphasis,
   and cognitive expressions (hesitation, curiosity, concentration, skepticism).
2. Spontaneous-Affective & Micro-Expression Pathway:
   Sub-second involuntary contractions (40-300 ms), organic L/R asymmetry,
   breath-intake nasalis flares, pitch-inflection brow pulses, vocal-stress
   corrugator micro-furrows, and genuine Duchenne orbicularis oculi recruitment.

Crucially, expressions are NEVER played from preset animation clips—they emerge
continuously from motor neuron signals driving the 52-muscle NFD network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from .anatomy import MUSCLE_INDEX, NUM_MUSCLES
from .protocol import AudioProsodyFrame, CharacterPersonality, CognitiveState, ConversationalIntent


@dataclass
class _MicroPulse:
    """Transient involuntary neuromuscular impulse (40-300 ms)."""

    muscle_weights: Dict[str, float]
    start_s: float
    attack_s: float
    hold_s: float
    decay_s: float
    amplitude: float

    def evaluate(self, t: float) -> float:
        dt = t - self.start_s
        if dt < 0.0:
            return 0.0
        if dt < self.attack_s:
            return self.amplitude * (dt / max(self.attack_s, 1e-4))
        dt -= self.attack_s
        if dt < self.hold_s:
            return self.amplitude
        dt -= self.hold_s
        if dt < self.decay_s:
            return self.amplitude * (1.0 - dt / max(self.decay_s, 1e-4))
        return 0.0

    def is_expired(self, t: float) -> bool:
        return t > (self.start_s + self.attack_s + self.hold_s + self.decay_s)


# Neuromuscular recruitment templates (base motor-neuron drive patterns;
# intensity, asymmetry, onset/recovery, and mechanical chain reactions vary continuously)
_STATE_MOTOR_PATTERNS: Dict[CognitiveState, Dict[str, float]] = {
    CognitiveState.NEUTRAL: {
        "zygomaticus_major_L": 0.05, "zygomaticus_major_R": 0.05,
    },
    CognitiveState.WARM: {
        "zygomaticus_major_L": 0.44, "zygomaticus_major_R": 0.40,
        "orbicularis_oculi_orbital_L": 0.28, "orbicularis_oculi_orbital_R": 0.26,
        "frontalis_medial_L": 0.08, "frontalis_medial_R": 0.08,
    },
    CognitiveState.AMUSED: {
        "zygomaticus_major_L": 0.72, "zygomaticus_major_R": 0.66,
        "orbicularis_oculi_orbital_L": 0.56, "orbicularis_oculi_orbital_R": 0.52,
        "zygomaticus_minor_L": 0.24, "zygomaticus_minor_R": 0.22,
        "nasalis_alar_L": 0.14, "nasalis_alar_R": 0.14,
    },
    CognitiveState.CURIOUS: {
        "frontalis_medial_L": 0.36, "frontalis_medial_R": 0.24,
        "frontalis_lateral_L": 0.44, "frontalis_lateral_R": 0.22,
        "levator_palpebrae_L": 0.22, "levator_palpebrae_R": 0.18,
        "zygomaticus_major_L": 0.14, "zygomaticus_major_R": 0.10,
    },
    CognitiveState.HESITANT: {
        "corrugator_supercilii_L": 0.28, "corrugator_supercilii_R": 0.16,
        "frontalis_medial_L": 0.24, "frontalis_medial_R": 0.20,
        "mentalis": 0.32,
        "depressor_anguli_oris_L": 0.16, "depressor_anguli_oris_R": 0.10,
        "orbicularis_oris_marginal_lower": 0.22,
    },
    CognitiveState.CONCENTRATING: {
        "corrugator_supercilii_L": 0.46, "corrugator_supercilii_R": 0.42,
        "depressor_supercilii_L": 0.30, "depressor_supercilii_R": 0.28,
        "procerus": 0.22,
        "orbicularis_oculi_palpebral_L": 0.24, "orbicularis_oculi_palpebral_R": 0.24,
        "masseter_clench": 0.18,
    },
    CognitiveState.EMPATHETIC: {
        "frontalis_medial_L": 0.38, "frontalis_medial_R": 0.36,
        "corrugator_supercilii_L": 0.18, "corrugator_supercilii_R": 0.18,
        "zygomaticus_major_L": 0.20, "zygomaticus_major_R": 0.18,
        "orbicularis_oculi_orbital_L": 0.22, "orbicularis_oculi_orbital_R": 0.22,
    },
    CognitiveState.SKEPTICAL: {
        "frontalis_lateral_L": 0.50, "frontalis_lateral_R": 0.06,
        "corrugator_supercilii_R": 0.44, "corrugator_supercilii_L": 0.12,
        "orbicularis_oculi_palpebral_R": 0.28,
        "buccinator_L": 0.26, "mentalis": 0.22,
    },
    CognitiveState.SURPRISED: {
        "frontalis_medial_L": 0.72, "frontalis_medial_R": 0.70,
        "frontalis_lateral_L": 0.68, "frontalis_lateral_R": 0.66,
        "levator_palpebrae_L": 0.62, "levator_palpebrae_R": 0.62,
        "digastric_jaw_open": 0.36,
    },
    CognitiveState.LISTENING: {
        "zygomaticus_major_L": 0.14, "zygomaticus_major_R": 0.12,
        "frontalis_medial_L": 0.10, "frontalis_medial_R": 0.10,
        "orbicularis_oculi_orbital_L": 0.10, "orbicularis_oculi_orbital_R": 0.10,
    },
}


class ExpressionEngine:
    """
    Virtual Nervous System motor-neuron coordinator.
    Fuses ConversationalIntent + CharacterPersonality + AudioProsody into
    continuous 52-muscle activation signals (voluntary + spontaneous pathways).
    """

    def __init__(self, personality: CharacterPersonality, seed: int = 7) -> None:
        self.personality = personality
        self._rng = np.random.default_rng(seed)
        self._active_pulses: List[_MicroPulse] = []
        self._last_micro_s: float = -10.0
        self._smoothed_drive = np.zeros(NUM_MUSCLES, dtype=np.float64)

    def reset(self) -> None:
        self._active_pulses.clear()
        self._last_micro_s = -10.0
        self._smoothed_drive.fill(0.0)

    def trigger_micro_cue(self, cue: str, t: float) -> None:
        """Schedules an explicit sub-second micro-expression (40-300 ms)."""
        cue = cue.lower().strip()
        if cue == "brow_flash":
            self._active_pulses.append(_MicroPulse(
                {"frontalis_medial_L": 0.52, "frontalis_medial_R": 0.48,
                 "frontalis_lateral_L": 0.40, "frontalis_lateral_R": 0.36},
                start_s=t, attack_s=0.055, hold_s=0.085, decay_s=0.140, amplitude=0.85,
            ))
        elif cue == "inhale":
            self._active_pulses.append(_MicroPulse(
                {"nasalis_alar_L": 0.48, "nasalis_alar_R": 0.48, "depressor_septi_nasi": 0.25,
                 "frontalis_medial_L": 0.12, "frontalis_medial_R": 0.12},
                start_s=t, attack_s=0.080, hold_s=0.060, decay_s=0.160, amplitude=0.80,
            ))
        elif cue == "smirk":
            self._active_pulses.append(_MicroPulse(
                {"zygomaticus_major_L": 0.45, "buccinator_L": 0.35, "orbicularis_oculi_orbital_L": 0.22},
                start_s=t, attack_s=0.070, hold_s=0.110, decay_s=0.180, amplitude=0.80,
            ))
        elif cue == "lip_bite":
            self._active_pulses.append(_MicroPulse(
                {"orbicularis_oris_marginal_lower": 0.65, "mentalis": 0.42, "corrugator_supercilii_L": 0.18},
                start_s=t, attack_s=0.065, hold_s=0.120, decay_s=0.150, amplitude=0.85,
            ))
        elif cue == "disgust_flash":
            self._active_pulses.append(_MicroPulse(
                {"levator_labii_alaeque_nasi_L": 0.55, "levator_labii_alaeque_nasi_R": 0.50,
                 "procerus": 0.38, "levator_labii_superioris_L": 0.35, "levator_labii_superioris_R": 0.32},
                start_s=t, attack_s=0.050, hold_s=0.075, decay_s=0.130, amplitude=0.85,
            ))

    def step(
        self,
        t: float,
        dt_s: float,
        intent: ConversationalIntent,
        prosody: Optional[AudioProsodyFrame] = None,
    ) -> np.ndarray:
        """
        Computes the continuous 52-muscle motor-neuron expression drive by
        combining voluntary intent, continuous VAD affect, audio prosody,
        and spontaneous micro-expressions.
        """
        idx = MUSCLE_INDEX
        raw = np.zeros(NUM_MUSCLES, dtype=np.float64)
        p = self.personality

        # 1. Voluntary pathway: CognitiveState recruitment + personality warmth baseline
        pattern = _STATE_MOTOR_PATTERNS.get(intent.state, _STATE_MOTOR_PATTERNS[CognitiveState.NEUTRAL])
        for m_name, val in pattern.items():
            raw[idx[m_name]] += val * p.expressiveness

        # Resting baseline warmth (keeps Mila alive even in neutral/listening state)
        warmth = p.warmth_baseline * max(0.0, 0.5 + 0.5 * intent.valence)
        raw[idx["zygomaticus_major_L"]] += 0.16 * warmth
        raw[idx["zygomaticus_major_R"]] += 0.14 * warmth
        raw[idx["orbicularis_oculi_orbital_L"]] += 0.10 * warmth
        raw[idx["orbicularis_oculi_orbital_R"]] += 0.10 * warmth

        # Continuous Valence / Arousal / Dominance / Certainty modulation
        if intent.valence > 0.0:
            v = intent.valence * p.expressiveness
            raw[idx["zygomaticus_major_L"]] += 0.32 * v
            raw[idx["zygomaticus_major_R"]] += 0.30 * v
            raw[idx["orbicularis_oculi_orbital_L"]] += 0.24 * v * (0.4 + 0.6 * intent.arousal)
            raw[idx["orbicularis_oculi_orbital_R"]] += 0.22 * v * (0.4 + 0.6 * intent.arousal)
        elif intent.valence < 0.0:
            nv = -intent.valence * p.expressiveness
            raw[idx["corrugator_supercilii_L"]] += 0.34 * nv
            raw[idx["corrugator_supercilii_R"]] += 0.32 * nv
            raw[idx["depressor_anguli_oris_L"]] += 0.28 * nv
            raw[idx["depressor_anguli_oris_R"]] += 0.26 * nv
            if intent.arousal > 0.5:
                raw[idx["masseter_clench"]] += 0.35 * nv * intent.arousal

        # Uncertainty / Cognitive load drives subtle asymmetric brow & mentalis tension
        uncertainty = max(0.0, 1.0 - intent.certainty)
        raw[idx["corrugator_supercilii_L"]] += 0.22 * intent.cognitive_load
        raw[idx["corrugator_supercilii_R"]] += 0.18 * intent.cognitive_load
        raw[idx["mentalis"]] += 0.20 * uncertainty
        raw[idx["frontalis_medial_L"]] += 0.16 * uncertainty

        # Word/beat emphasis drives coordinated brow lift
        if intent.emphasis > 0.05:
            e = intent.emphasis * p.expressiveness
            raw[idx["frontalis_medial_L"]] += 0.32 * e
            raw[idx["frontalis_medial_R"]] += 0.28 * e
            raw[idx["frontalis_lateral_L"]] += 0.22 * e
            raw[idx["frontalis_lateral_R"]] += 0.18 * e

        # 2. Acoustic prosody coupling (pitch slope -> brow; breath -> nasalis; stress -> glabella)
        if prosody is not None:
            if prosody.pitch_slope > 0.12:
                lift = prosody.pitch_slope * 0.28 * p.expressiveness
                raw[idx["frontalis_medial_L"]] += lift
                raw[idx["frontalis_medial_R"]] += lift * 0.92
                raw[idx["frontalis_lateral_L"]] += lift * 0.70
                raw[idx["frontalis_lateral_R"]] += lift * 0.65
            if prosody.breath_intake > 0.35:
                flare = prosody.breath_intake * 0.42
                raw[idx["nasalis_alar_L"]] += flare
                raw[idx["nasalis_alar_R"]] += flare
                raw[idx["depressor_septi_nasi"]] += flare * 0.4
            if prosody.rms_energy > 0.65 and intent.valence < 0.2:
                raw[idx["corrugator_supercilii_L"]] += 0.18 * (prosody.rms_energy - 0.65)
                raw[idx["corrugator_supercilii_R"]] += 0.16 * (prosody.rms_energy - 0.65)

        # 3. Spontaneous-affective pathway: explicit & emergent micro-expressions (40-300 ms)
        if intent.micro_cue:
            self.trigger_micro_cue(intent.micro_cue, t)

        if t - self._last_micro_s > 1.8 and p.micro_expression_sensitivity > 0.2:
            # Probabilistic organic micro-twitch modulated by cognitive load & state
            prob = dt_s * (0.28 + 0.45 * intent.cognitive_load + 0.35 * uncertainty) * p.micro_expression_sensitivity
            if self._rng.random() < prob:
                self._last_micro_s = t
                if uncertainty > 0.35 or intent.state == CognitiveState.HESITANT:
                    self.trigger_micro_cue("lip_bite", t)
                elif intent.valence > 0.25:
                    self.trigger_micro_cue("smirk", t)
                else:
                    self.trigger_micro_cue("brow_flash", t)

        # Evaluate and prune active micro-expression impulses
        alive: List[_MicroPulse] = []
        for pulse in self._active_pulses:
            w = pulse.evaluate(t)
            if w > 0.0:
                for m_name, m_gain in pulse.muscle_weights.items():
                    raw[idx[m_name]] += w * m_gain
            if not pulse.is_expired(t):
                alive.append(pulse)
        self._active_pulses = alive

        # 4. Subtle organic L/R asymmetry (human faces are never mathematically mirrored)
        if p.asymmetry_bias > 0.0:
            asym = p.asymmetry_bias * 0.5
            for name, i in idx.items():
                if name.endswith("_L"):
                    raw[i] *= (1.0 + asym)
                elif name.endswith("_R"):
                    raw[i] *= (1.0 - asym * 0.55)

        # Smooth slow emotional transitions while keeping micro-pulses snappy
        alpha = 1.0 - np.exp(-dt_s / 0.055)
        self._smoothed_drive += alpha * (np.clip(raw, 0.0, 1.0) - self._smoothed_drive)
        return np.clip(self._smoothed_drive, 0.0, 1.0)
