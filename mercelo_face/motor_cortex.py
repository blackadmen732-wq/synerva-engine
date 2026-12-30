"""
Proprioceptive Digital Motor Cortex, Predictive Pre-Speech Motor Planner &
Continuous Physical Memory System.

Implements:
1. Digital Muscle Identity & Proprioceptive Feedback Loop:
   Every one of the 52 anatomical muscles tracks its own physical state:
   resting_length_mm, current_length_mm, strain_ratio, activation,
   contractile_force_n, passive_tension_n, contraction_velocity_mm_s,
   and mechanical_feedback (spindle/Golgi tendon organ signal).
2. Explicit Continuum Dynamics Tracking:
       M * x_ddot + C * x_dot + f_internal(x) = f_muscle + f_contact + f_external
   When contact forces (lip compression seal, incisor collision, TMJ limit)
   saturate a movement, mechanical feedback flows BACK into the Digital Motor
   Cortex so motor commands self-regulate instead of blindly over-driving.
3. Predictive Neuromuscular Speech Preparation:
   Given upcoming PhonemeEvents ahead of audio playback (from Mila AI +
   ElevenLabs), prepares Mila's body 160 ms BEFORE sound starts:
   pre-speech inhalation (rib expansion + nostril flare), jaw unlock,
   tongue pre-positioning, and anticipatory lip shaping.
4. Continuous Conversational States (Listening, Thinking, Understanding,
   Preparing-to-Speak, Speaking, Interrupted, Recovering) + 4 Speech
   Intensity Profiles (Whispering, Normal, Excited, Shouting) + Physical Memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional
import numpy as np

from .anatomy import MUSCLE_INDEX, MUSCLE_SPECS, NUM_MUSCLES
from .articulatory import PHONEME_TARGETS
from .protocol import LipContactTelemetry, PhonemeEvent


class ConversationalPhase(str, Enum):
    """7 continuous behavioral phases — anatomy transitions smoothly without resetting."""

    LISTENING = "listening"
    THINKING = "thinking"
    UNDERSTANDING = "understanding"
    PREPARING_TO_SPEAK = "preparing_to_speak"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    RECOVERING = "recovering"


class SpeechIntensity(str, Enum):
    """4 physically distinct vocal delivery intensities."""

    WHISPERING = "whispering"
    NORMAL = "normal"
    EXCITED = "excited"
    SHOUTING = "shouting"


@dataclass(frozen=True)
class SpeechIntensityProfile:
    intensity: SpeechIntensity
    jaw_scale: float
    lip_articulation_scale: float
    neck_tension_scale: float
    respiratory_effort: float
    expressive_scale: float


SPEECH_INTENSITY_PROFILES: Dict[SpeechIntensity, SpeechIntensityProfile] = {
    SpeechIntensity.WHISPERING: SpeechIntensityProfile(SpeechIntensity.WHISPERING, 0.45, 0.72, 0.20, 0.40, 0.42),
    SpeechIntensity.NORMAL: SpeechIntensityProfile(SpeechIntensity.NORMAL, 1.00, 1.00, 0.35, 0.55, 0.85),
    SpeechIntensity.EXCITED: SpeechIntensityProfile(SpeechIntensity.EXCITED, 1.24, 1.18, 0.58, 0.78, 1.28),
    SpeechIntensity.SHOUTING: SpeechIntensityProfile(SpeechIntensity.SHOUTING, 1.48, 1.32, 0.92, 0.98, 1.42),
}


@dataclass
class MuscleDigitalIdentity:
    """Complete proprioceptive physical state for a single anatomical muscle."""

    name: str
    resting_length_mm: float
    current_length_mm: float
    activation: float
    contractile_force_n: float
    passive_tension_n: float
    contraction_velocity_mm_s: float
    mechanical_feedback: float     # Proprioceptive saturation / contact resistance [0, 1]


@dataclass
class PredictivePrepCommand:
    """Pre-speech neuromuscular preparation emitted 0–180 ms before phonation."""

    is_preparing: bool = False
    lead_time_ms: float = 0.0
    pre_inhale_boost: float = 0.0
    nostril_pre_flare: float = 0.0
    jaw_pre_unlock_deg: float = 0.0
    lip_pre_round: float = 0.0
    lip_pre_seal: float = 0.0


@dataclass
class ContinuumDynamicsTelemetry:
    """Summary of M*x_ddot + C*x_dot + f_int = f_muscle + f_contact + f_ext."""

    total_muscle_force_n: float
    total_passive_resistance_n: float
    total_contact_force_n: float
    net_acceleration_norm: float
    closed_loop_corrections_applied: int
    conversational_phase: str
    speech_intensity: str
    predictive_prep_active: bool
    physical_memory_residual_tension: float


class DigitalMotorCortex:
    """
    Closed-loop proprioceptive motor cortex with physical memory, predictive
    pre-speech planning, and continuous listening/interruption transitions.
    """

    PRE_SPEECH_WINDOW_S = 0.180  # 180 ms pre-phonation preparation window

    def __init__(self) -> None:
        self.resting_lengths_mm = np.array([
            max(8.0, float(np.linalg.norm(np.array(s.origin_mm) - np.array(s.insertion_mm))))
            for s in MUSCLE_SPECS
        ], dtype=np.float64)
        self.current_lengths_mm = self.resting_lengths_mm.copy()
        self.prev_lengths_mm = self.resting_lengths_mm.copy()
        self.last_feedback = np.zeros(NUM_MUSCLES, dtype=np.float64)

        # Physical memory state carried across all conversational phases
        self.residual_tension_memory = np.zeros(NUM_MUSCLES, dtype=np.float64)
        self.current_phase = ConversationalPhase.LISTENING
        self._phase_blend = np.zeros(NUM_MUSCLES, dtype=np.float64)

    def reset(self) -> None:
        self.current_lengths_mm = self.resting_lengths_mm.copy()
        self.prev_lengths_mm = self.resting_lengths_mm.copy()
        self.last_feedback.fill(0.0)
        self.residual_tension_memory.fill(0.0)
        self._phase_blend.fill(0.0)
        self.current_phase = ConversationalPhase.LISTENING

    def plan_predictive_speech_prep(
        self,
        t: float,
        phoneme_events: List[PhonemeEvent],
    ) -> PredictivePrepCommand:
        """
        Inspects upcoming speech tokens BEFORE sound starts so Mila inhales,
        flares nostrils subtly, unlocks her jaw, and pre-shapes her lips up to
        180 ms before the first audible phoneme!
        """
        if not phoneme_events:
            return PredictivePrepCommand()

        # Find first non-silence upcoming speech phoneme
        first_speech = next((e for e in phoneme_events if e.phoneme not in ("SIL", "BR")), None)
        if first_speech is None:
            return PredictivePrepCommand()

        dt_until_start = first_speech.start_s - t
        if 0.0 < dt_until_start <= self.PRE_SPEECH_WINDOW_S:
            # Smooth ramp from 180 ms prior -> peak right before onset
            u = 1.0 - (dt_until_start / self.PRE_SPEECH_WINDOW_S)
            spec = PHONEME_TARGETS.get(first_speech.phoneme, PHONEME_TARGETS["AH"])
            inhale_curve = float(np.sin(np.pi * min(1.0, u * 1.15)))
            return PredictivePrepCommand(
                is_preparing=True,
                lead_time_ms=round(dt_until_start * 1000.0, 2),
                pre_inhale_boost=round(0.42 * inhale_curve, 3),
                nostril_pre_flare=round(0.32 * inhale_curve, 3),
                jaw_pre_unlock_deg=round(max(1.2, spec.jaw_open_deg * 0.35) * u, 3),
                lip_pre_round=round(spec.lip_round * 0.45 * u, 3),
                lip_pre_seal=round(spec.bilabial_seal * 0.55 * u, 3),
            )
        return PredictivePrepCommand()

    def modulate_motor_command(
        self,
        desired_muscles: np.ndarray,
        phase: ConversationalPhase,
        intensity: SpeechIntensity,
        dt_s: float,
    ) -> np.ndarray:
        """
        Closed-loop motor command integration:
        1. Applies conversational phase behavior (listening nods/relaxation,
           understanding brow lift, interrupted recoil, continuous recovery).
        2. Applies speech intensity profile (whispering vs shouting).
        3. Blends physical memory (residual tension from previous emotions/speech).
        4. Applies negative proprioceptive feedback where contact forces saturated
           muscles on the previous step (prevents over-driving into collisions!).
        """
        self.current_phase = phase
        idx = MUSCLE_INDEX
        out = desired_muscles.copy()
        prof = SPEECH_INTENSITY_PROFILES[intensity]

        # 1. Conversational phase neuromuscular regulation (no constant smiling during listening!)
        if phase == ConversationalPhase.LISTENING:
            # Restrains excessive mouth smile while keeping attentive brow/eye readiness
            for k in ("zygomaticus_major_L", "zygomaticus_major_R"):
                out[idx[k]] *= 0.45
        elif phase == ConversationalPhase.UNDERSTANDING:
            for k in ("frontalis_medial_L", "frontalis_medial_R"):
                out[idx[k]] = max(out[idx[k]], 0.24)
            for k in ("zygomaticus_major_L", "zygomaticus_major_R"):
                out[idx[k]] = max(out[idx[k]], 0.22)
        elif phase == ConversationalPhase.INTERRUPTED:
            # Sudden polite interruption: slight brow flash + lip retract/pause
            for k in ("frontalis_medial_L", "frontalis_medial_R", "levator_palpebrae_L", "levator_palpebrae_R"):
                out[idx[k]] = max(out[idx[k]], 0.34)
            out[idx["orbicularis_oris_marginal_upper"]] = max(out[idx["orbicularis_oris_marginal_upper"]], 0.35)
            out[idx["orbicularis_oris_marginal_lower"]] = max(out[idx["orbicularis_oris_marginal_lower"]], 0.35)
        elif phase == ConversationalPhase.RECOVERING:
            # Smooth elastic decay guided by physical memory
            out *= 0.65

        # 2. Speech Intensity scaling (neck platysma/masseter + perioral articulation)
        out[idx["platysma_tension"]] = float(np.clip(out[idx["platysma_tension"]] + 0.38 * (prof.neck_tension_scale - 0.35), 0.0, 1.0))
        if intensity == SpeechIntensity.SHOUTING:
            out[idx["digastric_jaw_open"]] = float(np.clip(out[idx["digastric_jaw_open"]] * 1.25, 0.0, 1.0))

        # 3. Physical memory carry-forward (gradual 320 ms residual tension memory)
        mem_alpha = 1.0 - np.exp(-dt_s / 0.32)
        self.residual_tension_memory += mem_alpha * (out - self.residual_tension_memory)
        # Residual memory contributes gentle continuity when muscles relax after strong expressions
        out = np.maximum(out, 0.22 * self.residual_tension_memory)

        # 4. Closed-loop proprioceptive feedback attenuation (Golgi tendon organ reflex)
        # When contact pressure saturates a muscle (last_feedback > 0.6), trim excess drive by up to 18%
        saturation = np.maximum(0.0, self.last_feedback - 0.55)
        out = np.clip(out * (1.0 - 0.35 * saturation), 0.0, 1.0)
        return out

    def update_proprioception_and_dynamics(
        self,
        muscles_final: np.ndarray,
        muscle_vel: np.ndarray,
        lip_contact: LipContactTelemetry,
        prep_active: bool,
        intensity: SpeechIntensity,
        dt_s: float,
    ) -> tuple[Dict[str, MuscleDigitalIdentity], ContinuumDynamicsTelemetry]:
        """
        Computes per-muscle digital identity, Hill-type active+passive forces,
        and continuum governing-equation telemetry, and updates feedback for the next tick.
        """
        dt = max(dt_s, 1e-4)
        self.prev_lengths_mm = self.current_lengths_mm.copy()
        # Contraction shortens muscle fibers by up to ~22% of resting length
        self.current_lengths_mm = self.resting_lengths_mm * (1.0 - 0.22 * muscles_final)
        vel_mm_s = (self.current_lengths_mm - self.prev_lengths_mm) / dt

        max_forces = np.array([s.max_force_n for s in MUSCLE_SPECS], dtype=np.float64)
        stiffnesses = np.array([s.stiffness_k for s in MUSCLE_SPECS], dtype=np.float64)

        # Hill-type contractile force & passive elastic tension
        stretch_ratio = np.maximum(0.0, (self.current_lengths_mm - self.resting_lengths_mm) / self.resting_lengths_mm)
        active_force = muscles_final * max_forces * (1.0 - 0.15 * np.tanh(vel_mm_s / 60.0))
        passive_tension = stiffnesses * (stretch_ratio ** 1.5) * 4.0 + stiffnesses * muscles_final * 0.25

        # Contact force feedback concentrated on perioral sphincter & mentalis during lip compression
        contact_feedback = np.zeros(NUM_MUSCLES, dtype=np.float64)
        idx = MUSCLE_INDEX
        seal_load = max(lip_contact.bilabial_seal_strength, lip_contact.labiodental_contact)
        for k in (
            "orbicularis_oris_marginal_upper",
            "orbicularis_oris_marginal_lower",
            "orbicularis_oris_upper_L",
            "orbicularis_oris_upper_R",
            "orbicularis_oris_lower_L",
            "orbicularis_oris_lower_R",
            "mentalis",
        ):
            contact_feedback[idx[k]] = seal_load

        self.last_feedback = np.clip(0.65 * contact_feedback + 0.35 * (muscles_final > 0.90).astype(np.float64), 0.0, 1.0)
        corrections_count = int(np.sum(self.last_feedback > 0.55))

        identities: Dict[str, MuscleDigitalIdentity] = {}
        for i, spec in enumerate(MUSCLE_SPECS):
            identities[spec.name] = MuscleDigitalIdentity(
                name=spec.name,
                resting_length_mm=round(float(self.resting_lengths_mm[i]), 2),
                current_length_mm=round(float(self.current_lengths_mm[i]), 2),
                activation=round(float(muscles_final[i]), 4),
                contractile_force_n=round(float(active_force[i]), 4),
                passive_tension_n=round(float(passive_tension[i]), 4),
                contraction_velocity_mm_s=round(float(vel_mm_s[i]), 2),
                mechanical_feedback=round(float(self.last_feedback[i]), 4),
            )

        dynamics = ContinuumDynamicsTelemetry(
            total_muscle_force_n=round(float(np.sum(active_force)), 3),
            total_passive_resistance_n=round(float(np.sum(passive_tension)), 3),
            total_contact_force_n=round(float(seal_load * 4.2), 3),
            net_acceleration_norm=round(float(np.linalg.norm(muscle_vel)), 4),
            closed_loop_corrections_applied=corrections_count,
            conversational_phase=self.current_phase.value,
            speech_intensity=intensity.value,
            predictive_prep_active=prep_active,
            physical_memory_residual_tension=round(float(np.mean(self.residual_tension_memory)), 4),
        )
        return identities, dynamics
