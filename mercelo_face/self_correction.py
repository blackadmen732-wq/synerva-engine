"""
Self-Correcting Tactile Sensory Feedback, Opposing-Muscle Co-Contraction,
Adaptive Simulation Resolution, Fine Micro-Details & Renderer-Physics Coupling.

Implements:
1. Digital Sense of Touch (`TactileSensoryFrame`):
   Reports 8 continuous proprioceptive/contact signals (lip pressure, tongue-
   palate-teeth contact, muscle length/tension, jaw TMJ resistance, skin
   stretch/compression, head accel, neck/shoulder tension, eyelid contact).
2. Self-Correcting Speech Controller (`SelfCorrectingFeedbackController`):
   Detects unclosed bilabial gaps on /P, B, M/ or excessive dermal strain and
   computes closed-loop corrective muscle adjustments on subsequent ticks.
3. Opposing-Muscle Co-Contraction & Internal-Effort Separation:
   Stabilizes jaw/lip trajectories via controlled agonist+antagonist stiffness
   and exposes `internal_muscle_effort` separately from `visible_motion_norm`
   (supporting restrained smiles, suppressed laughs, and focused tension).
4. Adaptive Simulation Resolution Allocator:
   Assigns HIGH / MEDIUM / LOW compute budgets dynamically across the 9 regions
   based on live motion (speech -> lips/jaw; smile -> cheeks/eyelids; head turn
   -> neck/temples), reporting exact compute savings vs. uniform full-res.
5. Micro-Anatomical Details & Renderer-Physics Coupling Payload:
   Cupid's bow, tear trough, nasal valve, temporalis temple bulge, auricular
   ear shift, SSS skin-thickness modulation, microgeometry strain, tear IOR,
   and intra-oral enamel AO.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np

from .anatomy import MUSCLE_INDEX, NUM_MUSCLES
from .protocol import EyeState, JawPose, LipContactTelemetry, TongueState


@dataclass
class TactileSensoryFrame:
    """Computational equivalent of biological touch & proprioception (8 signals)."""

    lip_contact_pressure: float
    tongue_palate_teeth_contact: float
    muscle_length_tension_norm: float
    jaw_tmj_resistance: float
    skin_stretch_compression_max: float
    head_orient_accel_norm: float
    neck_shoulder_tension: float
    eyelid_contact: float


@dataclass
class CoContractionAndEffortState:
    """Separates internal isometric muscle effort from visible net movement."""

    jaw_opener_activation: float
    jaw_closer_cocontraction: float
    cocontraction_stability_index: float
    internal_muscle_effort: float
    visible_motion_norm: float
    restrained_tension_ratio: float      # High when holding back a smile/laugh/clench


@dataclass
class AdaptiveResolutionAllocation:
    """Dynamic HIGH / MEDIUM / LOW simulation budget across the 9 regions."""

    region_levels: Dict[str, str]        # "HIGH" | "MEDIUM" | "LOW"
    estimated_compute_fraction: float    # Fraction of uniform-HIGH cost (e.g. 0.48 = 52% saved)
    compute_savings_pct: float


@dataclass
class RendererPhysicsCoupling:
    """Physical deformation signals fed directly into UE5 / Blender / WebGPU shaders."""

    cupids_bow_sharpness: float
    tear_trough_depth_L: float
    tear_trough_depth_R: float
    nasal_valve_dilation: float
    temple_temporalis_bulge: float
    auricular_ear_micro_shift: float
    sss_skin_compression_shift: float    # Modulates subsurface scattering thickness
    dynamic_microgeometry_strain: float  # Drives procedural pore stretch & fine folds
    corneal_tear_meniscus_glint: float
    oral_enamel_ao_shadow: float


class SelfCorrectingTactileController:
    """
    Maintains real-time closed-loop self-correction, opposing-muscle jaw
    co-contraction, adaptive regional simulation resolution, and shader coupling.
    """

    def __init__(self) -> None:
        self._bilabial_gap_integral = 0.0
        self._last_correction_boost = 0.0
        self._correction_events = 0

    def reset(self) -> None:
        self._bilabial_gap_integral = 0.0
        self._last_correction_boost = 0.0
        self._correction_events = 0

    def apply_self_correction_and_cocontraction(
        self,
        desired_muscles: np.ndarray,
        active_phoneme: str,
        bilabial_cmd: float,
        prev_lip_gap_mm: float,
        prev_tissue_strain: float,
        restraint_level: float = 0.0,
    ) -> tuple[np.ndarray, CoContractionAndEffortState]:
        """
        1. If /P, B, M/ is active and previous frame still showed gap > 0.15 mm,
           applies closed-loop PI corrective boost to lip marginal & mentalis fibers.
        2. Adds physiologically realistic jaw co-contraction (masseter/temporalis
           stabilizing digastric jaw opening) without freezing speech.
        3. Caps excessive strain (> 0.88) softly to protect skin integrity.
        """
        idx = MUSCLE_INDEX
        out = desired_muscles.copy()

        # Closed-loop bilabial gap self-correction
        if active_phoneme in ("P", "B", "M") or bilabial_cmd >= 0.60:
            if prev_lip_gap_mm > 0.15:
                self._bilabial_gap_integral = min(0.35, self._bilabial_gap_integral + 0.08 * prev_lip_gap_mm)
                boost = float(np.clip(0.18 * prev_lip_gap_mm + self._bilabial_gap_integral, 0.0, 0.35))
                out[idx["orbicularis_oris_marginal_upper"]] = min(1.0, out[idx["orbicularis_oris_marginal_upper"]] + boost)
                out[idx["orbicularis_oris_marginal_lower"]] = min(1.0, out[idx["orbicularis_oris_marginal_lower"]] + boost)
                out[idx["mentalis"]] = min(1.0, out[idx["mentalis"]] + 0.5 * boost)
                self._last_correction_boost = boost
                self._correction_events += 1
            else:
                self._bilabial_gap_integral *= 0.7
                self._last_correction_boost = 0.0
        else:
            self._bilabial_gap_integral *= 0.5
            self._last_correction_boost = 0.0

        # Strain safety limiter
        if prev_tissue_strain > 0.88:
            scale = float(np.clip(1.0 - 0.25 * (prev_tissue_strain - 0.88), 0.85, 1.0))
            out *= scale

        # Opposing-muscle jaw co-contraction for trajectory stability (Section 5)
        jaw_opener = float(out[idx["digastric_jaw_open"]])
        # Gentle stabilizing masseter/temporalis co-contraction proportional to opening & restraint
        target_cocontract = float(np.clip(0.16 * jaw_opener + 0.35 * restraint_level, 0.0, 0.55))
        out[idx["masseter_clench"]] = max(float(out[idx["masseter_clench"]]), target_cocontract)
        out[idx["temporalis_clench"]] = max(float(out[idx["temporalis_clench"]]), target_cocontract * 0.82)

        closer = float(out[idx["masseter_clench"]])
        co_index = float(min(jaw_opener, closer))
        internal_effort = float(np.sqrt(np.mean(out * out)))
        # Visible net motion is reduced by opposing antagonist co-contraction & restraint
        visible_motion = float(max(0.0, internal_effort * (1.0 - 0.45 * restraint_level - 0.25 * co_index)))
        restrained_ratio = float(np.clip((internal_effort - visible_motion) / max(internal_effort, 1e-4), 0.0, 1.0))

        effort_state = CoContractionAndEffortState(
            jaw_opener_activation=round(jaw_opener, 4),
            jaw_closer_cocontraction=round(closer, 4),
            cocontraction_stability_index=round(co_index, 4),
            internal_muscle_effort=round(internal_effort, 4),
            visible_motion_norm=round(visible_motion, 4),
            restrained_tension_ratio=round(restrained_ratio, 4),
        )
        return out, effort_state

    def compute_sensory_adaptive_and_rendering(
        self,
        muscles: Dict[str, float],
        jaw: JawPose,
        tongue: TongueState,
        lip: LipContactTelemetry,
        eyes: EyeState,
        fat: Dict[str, float],
        wrinkles: Dict[str, float],
        tissue_strain: float,
        head_yaw_deg: float,
        head_accel_norm: float,
        neck_tension: float,
        tear_glint: float,
        oral_ao: float,
    ) -> tuple[TactileSensoryFrame, AdaptiveResolutionAllocation, RendererPhysicsCoupling]:
        """Produces tactile sensory frame, adaptive 9-region compute allocation, and shader coupling."""
        g = lambda k: float(muscles.get(k, 0.0))

        # 1. Digital Sense of Touch (8 sensory modalities)
        sensory = TactileSensoryFrame(
            lip_contact_pressure=round(max(lip.bilabial_seal_strength, lip.labiodental_contact), 4),
            tongue_palate_teeth_contact=round(max(tongue.tip_elevation, tongue.dorsum_elevation, tongue.tip_protrusion), 4),
            muscle_length_tension_norm=round(float(np.mean(list(muscles.values()))), 4),
            jaw_tmj_resistance=round(float(np.clip((jaw.open_deg / 30.0) ** 1.6 + 0.4 * g("masseter_clench"), 0.0, 1.0)), 4),
            skin_stretch_compression_max=round(float(max(wrinkles.values(), default=0.0)), 4),
            head_orient_accel_norm=round(float(np.clip(head_accel_norm / 250.0, 0.0, 1.0)), 4),
            neck_shoulder_tension=round(float(np.clip(neck_tension, 0.0, 1.0)), 4),
            eyelid_contact=round(max(eyes.left_blink, eyes.right_blink), 4),
        )

        # 2. Adaptive Simulation Resolution across 9 regions (Section 4)
        speech_active = jaw.open_deg > 1.8 or lip.bilabial_seal_strength > 0.35 or lip.labiodental_contact > 0.25
        smile_active = max(g("zygomaticus_major_L"), g("zygomaticus_major_R")) > 0.25
        neck_active = abs(head_yaw_deg) > 8.0 or neck_tension > 0.28
        brow_active = max(g("frontalis_medial_L"), g("corrugator_supercilii_L")) > 0.20

        levels = {
            "lips": "HIGH" if speech_active else "MEDIUM",
            "eyelids": "HIGH" if (eyes.left_blink > 0.1 or smile_active or eyes.is_in_saccade) else "MEDIUM",
            "cheeks": "HIGH" if smile_active else ("MEDIUM" if speech_active else "LOW"),
            "chin": "HIGH" if (speech_active or g("mentalis") > 0.25) else "LOW",
            "jawline": "HIGH" if (speech_active or g("masseter_clench") > 0.25) else "LOW",
            "forehead": "HIGH" if brow_active else "LOW",
            "nose": "MEDIUM" if (g("nasalis_alar_L") > 0.20 or g("levator_labii_alaeque_nasi_L") > 0.20) else "LOW",
            "temples": "MEDIUM" if (g("temporalis_clench") > 0.22 or neck_active) else "LOW",
            "neck": "HIGH" if neck_active else "LOW",
        }
        cost_map = {"HIGH": 1.0, "MEDIUM": 0.45, "LOW": 0.15}
        frac = float(np.mean([cost_map[v] for v in levels.values()]))
        adaptive = AdaptiveResolutionAllocation(
            region_levels=levels,
            estimated_compute_fraction=round(frac, 3),
            compute_savings_pct=round((1.0 - frac) * 100.0, 1),
        )

        # 3. Fine Micro-Details & Renderer-Physics Coupling (Section 7 & 8)
        oo_round = 0.5 * (g("orbicularis_oris_upper_L") + g("orbicularis_oris_upper_R"))
        smile_avg = 0.5 * (g("zygomaticus_major_L") + g("zygomaticus_major_R"))
        rendering = RendererPhysicsCoupling(
            cupids_bow_sharpness=round(float(np.clip(0.70 + 0.25 * oo_round - 0.30 * smile_avg, 0.15, 1.0)), 3),
            tear_trough_depth_L=round(float(np.clip(0.35 * fat.get("infraorbital_fat_L", 0.0) + 0.25 * g("orbicularis_oculi_orbital_L"), 0.0, 1.0)), 3),
            tear_trough_depth_R=round(float(np.clip(0.35 * fat.get("infraorbital_fat_R", 0.0) + 0.25 * g("orbicularis_oculi_orbital_R"), 0.0, 1.0)), 3),
            nasal_valve_dilation=round(float(np.clip(0.5 * (g("nasalis_alar_L") + g("nasalis_alar_R")), 0.0, 1.0)), 3),
            temple_temporalis_bulge=round(float(np.clip(g("temporalis_clench") * 0.85, 0.0, 1.0)), 3),
            auricular_ear_micro_shift=round(float(np.clip(0.25 * smile_avg + 0.15 * g("frontalis_lateral_L"), 0.0, 1.0)), 3),
            sss_skin_compression_shift=round(float(np.clip(0.5 + 0.4 * tissue_strain, 0.0, 1.0)), 3),
            dynamic_microgeometry_strain=round(tissue_strain, 4),
            corneal_tear_meniscus_glint=round(tear_glint, 3),
            oral_enamel_ao_shadow=round(oral_ao, 3),
        )
        return sensory, adaptive, rendering
