"""
Phases 2 & 3 — Unified Neuromusculoskeletal Upper-Body & Micro-Realism Engine.

Expands mercelo. NFD beyond the face into a single interconnected physical
system covering:
  - Phase 2: Neck, Throat & Cervical Spine (C1–C7 vertebral rotation distribution,
    bilateral Sternocleidomastoid [SCM], Splenius Capitis, Scalenes, Hyoid/Larynx
    swallowing wave, neck skin compression/stretch, Vestibulo-Ocular Reflex VOR)
  - Phase 3: Shoulders, Chest, Back & Respiratory Controller (Diaphragm,
    Intercostals, Rib-Cage expansion, Trapezius, Deltoid, Pectoralis, Clavicle/
    Scapular posture coupling to head rotation and deep speech inhalation)
  - Distributed Contractile Muscle Fiber Regions (e.g., 8-zone Orbicularis Oris,
    sternal/clavicular SCM heads, upper/mid/lower Trapezius)
  - Tunable Biomechanical Tissue Materials (Skin Elasticity, Fat Volume Factor,
    Fascia Stiffness) for the Studio Material Editor
  - Micro-Realism Outputs: Subsurface Blood Perfusion (cheek/neck blush),
    Saliva & Tear Film Moisture Optics, and Head/Shoulder Acceleration Vectors
    for downstream hair & clothing physics.

Architected with clean Phase 4–6 extension slots (arms/hands, full-body
locomotion, cloth/environment interaction).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from .protocol import AudioProsodyFrame, CognitiveState, ConversationalIntent


@dataclass
class TissueMaterialParams:
    """Live-tunable physical properties for the Studio Material Editor."""

    skin_elasticity: float = 0.62        # [0.1, 1.0] dermal recovery & stretch compliance
    fat_volume_factor: float = 0.50      # [0.1, 1.0] malar/buccal/neck fat volume & bulge
    fascia_stiffness: float = 0.68       # [0.1, 1.0] force transmission across SMAS/ligaments
    muscle_stiffness: float = 0.72       # [0.1, 1.0] passive contractile resistance
    lip_moisture: float = 0.65           # [0.0, 1.0] wet-lip optical sheen & zipper peel


@dataclass
class CervicalSpineState:
    """Anatomical C1–C7 cervical vertebral chain & neck musculature."""

    # Per-vertebra axial yaw (deg): C1-C2 (atlanto-axial) carries ~50% of total yaw
    vertebra_yaw_deg: List[float]        # Length 7: [C1, C2, C3, C4, C5, C6, C7]
    vertebra_pitch_deg: List[float]      # Length 7
    vertebra_roll_deg: List[float]       # Length 7
    total_yaw_deg: float = 0.0           # Positive = turning head RIGHT
    total_pitch_deg: float = 0.0         # Positive = looking UP
    total_roll_deg: float = 0.0          # Positive = tilting RIGHT ear down

    # Bilateral cervical muscle activations (contraction vs. contralateral stretch)
    scm_left_contract: float = 0.0       # Left SCM contracts when turning head RIGHT
    scm_right_contract: float = 0.0      # Right SCM contracts when turning head LEFT
    scm_left_stretch: float = 0.0        # Passive contralateral stretch
    scm_right_stretch: float = 0.0
    splenius_left: float = 0.0           # Ipsilateral rotator (left turns left, right turns right)
    splenius_right: float = 0.0
    scalene_left: float = 0.0
    scalene_right: float = 0.0

    # Throat, Hyoid & Swallowing
    hyoid_elevation_mm: float = 0.0      # Rises during swallowing & high pitch
    larynx_height_mm: float = 0.0
    swallow_phase: float = 0.0           # [0, 1] active swallowing wave
    neck_skin_compress_L: float = 0.0    # Skin fold compression on turning side
    neck_skin_compress_R: float = 0.0
    neck_skin_stretch_L: float = 0.0
    neck_skin_stretch_R: float = 0.0


@dataclass
class UpperBodyAndRespiratoryState:
    """Phase 3: Shoulders, rib cage, chest, back, and speech-coupled breathing."""

    diaphragm_contract: float = 0.0      # [0, 1]
    intercostal_expand: float = 0.0      # [0, 1]
    rib_cage_expansion_mm: float = 0.0   # Anterior-posterior + lateral chest expansion
    clavicle_elevation_mm: float = 0.0   # Subtle upper chest rise on deep inhale
    shoulder_yaw_deg: float = 0.0        # Automatic torso follow on large head turns (>20 deg)
    shoulder_lift_L_mm: float = 0.0
    shoulder_lift_R_mm: float = 0.0
    trapezius_upper_L: float = 0.0
    trapezius_upper_R: float = 0.0
    deltoid_L: float = 0.0
    deltoid_R: float = 0.0
    pectoralis_tension: float = 0.0
    thoracic_pitch_deg: float = 0.0      # Subtle upright/lean posture


@dataclass
class MicroRealismState:
    """Optical, vascular, moisture, distributed fiber, and secondary physics outputs."""

    # Distributed contractile regions for Orbicularis Oris (8 clock zones around mouth)
    orbicularis_oris_8zones: Dict[str, float]
    # Subsurface blood perfusion / coloration shifts [0, 1]
    cheek_blush_perfusion: float = 0.15
    ear_neck_flush: float = 0.08
    lip_vascular_tone: float = 0.55
    # Saliva & tear film optics [0, 1]
    tear_meniscus_glint: float = 0.45
    lip_wetness_sheen: float = 0.65
    # Head angular & linear acceleration for downstream hair & clothing physics
    head_angular_accel_deg_s2: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Vestibulo-Ocular Reflex (VOR) counter-rotation applied to eyes (deg)
    vor_eye_comp_yaw_deg: float = 0.0
    vor_eye_comp_pitch_deg: float = 0.0


@dataclass
class FullUpperBodyFrame:
    """Unified Phase 2 + Phase 3 + Micro-Realism telemetry attached to each NFD tick."""

    cervical: CervicalSpineState
    upper_body: UpperBodyAndRespiratoryState
    micro_realism: MicroRealismState
    materials: TissueMaterialParams
    # Virtual CNS channel activity trace for the Studio Neural Inspector [0, 1]
    vcns_channels: Dict[str, float] = field(default_factory=dict)


class NeuromusculoskeletalEngine:
    """
    Solves coupled cervical spine (C1–C7), neck/shoulder musculature,
    speech-coordinated respiration, swallowing reflexes, VOR gaze stabilization,
    distributed muscle fiber zones, and vascular/moisture micro-realism.
    """

    # Anatomical distribution weights across C1–C7 (sum = 1.0)
    # C1-C2 (atlanto-axial joint) carries ~50% of axial head rotation in humans
    _YAW_WEIGHTS = np.array([0.26, 0.24, 0.13, 0.12, 0.10, 0.09, 0.06], dtype=np.float64)
    # C0-C1 (atlanto-occipital) & lower cervical carry flexion/extension pitch
    _PITCH_WEIGHTS = np.array([0.28, 0.12, 0.11, 0.13, 0.14, 0.13, 0.09], dtype=np.float64)
    _ROLL_WEIGHTS = np.array([0.14, 0.14, 0.15, 0.16, 0.15, 0.14, 0.12], dtype=np.float64)

    def __init__(self, materials: Optional[TissueMaterialParams] = None) -> None:
        self.materials = materials or TissueMaterialParams()
        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.roll_deg = 0.0
        self.yaw_vel = 0.0
        self.pitch_vel = 0.0
        self.roll_vel = 0.0
        self.shoulder_yaw_deg = 0.0

        # Respiratory phase & speech breath planner
        self._breath_rad = 0.0
        self.breath_depth = 0.30
        self.rib_expansion = 0.0

        # Swallowing reflex state machine (~0.85 s coordinated hyoid/larynx wave)
        self._swallow_timer = -1.0
        self._next_auto_swallow_s = 14.0

        # Vascular perfusion integrator (slower thermal/autonomic blush response ~1.5s)
        self._blush = 0.15
        self._tear_glint = 0.45

    def reset(self) -> None:
        self.yaw_deg = self.pitch_deg = self.roll_deg = 0.0
        self.yaw_vel = self.pitch_vel = self.roll_vel = 0.0
        self.shoulder_yaw_deg = 0.0
        self._breath_rad = 0.0
        self.breath_depth = 0.30
        self.rib_expansion = 0.0
        self._swallow_timer = -1.0
        self._next_auto_swallow_s = 14.0
        self._blush = 0.15
        self._tear_glint = 0.45

    def trigger_swallow(self) -> None:
        """Triggers a physiological 0.85 s swallowing wave across hyoid & larynx."""
        if self._swallow_timer < 0.0:
            self._swallow_timer = 0.0

    def step(
        self,
        t: float,
        dt_s: float,
        intent: ConversationalIntent,
        active_phoneme: str,
        bilabial_seal: float,
        lip_round: float,
        lip_spread: float,
        jaw_open_deg: float,
        eye_blink: float,
        prosody: Optional[AudioProsodyFrame] = None,
        override_head_yaw_deg: Optional[float] = None,
        override_head_pitch_deg: Optional[float] = None,
        override_head_roll_deg: Optional[float] = None,
        override_breath_expansion: Optional[float] = None,
    ) -> FullUpperBodyFrame:
        """Advances cervical, shoulder, respiratory, and micro-realism physics by `dt_s`."""
        dt = float(np.clip(dt_s, 1e-4, 0.05))
        mat = self.materials

        # ---------------------------------------------------------------------
        # 1. Target Head Orientation (from attention target, cognitive state, or manual override)
        # ---------------------------------------------------------------------
        tx, ty, tz = intent.attention_target_xyz
        tz = max(tz, 0.25)
        target_gaze_yaw = float(np.degrees(np.arctan2(tx, tz)))
        target_gaze_pitch = float(np.degrees(np.arctan2(ty, np.hypot(tx, tz))))

        # Natural head-eye coordination: head covers ~45% of sustained gaze angle
        if override_head_yaw_deg is not None:
            tgt_yaw = float(np.clip(override_head_yaw_deg, -70.0, 70.0))
        else:
            tgt_yaw = float(np.clip(0.45 * target_gaze_yaw + 1.2 * np.sin(0.32 * t), -65.0, 65.0))

        if override_head_pitch_deg is not None:
            tgt_pitch = float(np.clip(override_head_pitch_deg, -35.0, 35.0))
        else:
            tgt_pitch = float(np.clip(
                0.35 * target_gaze_pitch + 2.2 * intent.emphasis + 0.6 * np.sin(0.45 * t),
                -30.0, 30.0,
            ))

        if override_head_roll_deg is not None:
            tgt_roll = float(np.clip(override_head_roll_deg, -30.0, 30.0))
        else:
            state_roll = 4.2 if intent.state in (CognitiveState.CURIOUS, CognitiveState.EMPATHETIC) else (
                -3.0 if intent.state == CognitiveState.SKEPTICAL else 0.0
            )
            tgt_roll = float(np.clip(state_roll + 0.6 * np.sin(0.26 * t), -25.0, 25.0))

        # 2nd-order cervical spring-damper (stiffness modulated by muscle_stiffness)
        omega_neck = 5.5 + 3.5 * mat.muscle_stiffness
        zeta_neck = 0.88
        prev_yv, prev_pv, prev_rv = self.yaw_vel, self.pitch_vel, self.roll_vel

        ay = (omega_neck ** 2) * (tgt_yaw - self.yaw_deg) - 2.0 * zeta_neck * omega_neck * self.yaw_vel
        ap = (omega_neck ** 2) * (tgt_pitch - self.pitch_deg) - 2.0 * zeta_neck * omega_neck * self.pitch_vel
        ar = (omega_neck ** 2) * (tgt_roll - self.roll_deg) - 2.0 * zeta_neck * omega_neck * self.roll_vel

        self.yaw_vel += ay * dt
        self.pitch_vel += ap * dt
        self.roll_vel += ar * dt
        self.yaw_deg += self.yaw_vel * dt
        self.pitch_deg += self.pitch_vel * dt
        self.roll_deg += self.roll_vel * dt

        # Head angular acceleration vector (for downstream hair/cloth dynamics)
        head_ang_accel = (
            float((self.pitch_vel - prev_pv) / dt),
            float((self.yaw_vel - prev_yv) / dt),
            float((self.roll_vel - prev_rv) / dt),
        )

        # ---------------------------------------------------------------------
        # 2. Automatic Shoulder & Upper-Torso Follow on Large Head Turns (> 18 deg)
        # ---------------------------------------------------------------------
        excess_yaw = np.sign(self.yaw_deg) * max(0.0, abs(self.yaw_deg) - 18.0)
        tgt_shoulder_yaw = float(np.clip(excess_yaw * 0.42, -25.0, 25.0))
        self.shoulder_yaw_deg += (1.0 - np.exp(-dt / 0.24)) * (tgt_shoulder_yaw - self.shoulder_yaw_deg)

        # Relative cervical rotation = head minus shoulder contribution
        neck_rel_yaw = self.yaw_deg - self.shoulder_yaw_deg
        neck_rel_pitch = self.pitch_deg
        neck_rel_roll = self.roll_deg

        # Distribute rotation anatomically across C1–C7 vertebrae
        v_yaw = (self._YAW_WEIGHTS * neck_rel_yaw).tolist()
        v_pitch = (self._PITCH_WEIGHTS * neck_rel_pitch).tolist()
        v_roll = (self._ROLL_WEIGHTS * neck_rel_roll).tolist()

        # ---------------------------------------------------------------------
        # 3. Cervical Muscle Recruitment (Contralateral SCM + Ipsilateral Splenius!)
        # Turning head RIGHT (+yaw) actively contracts LEFT SCM & RIGHT Splenius,
        # while passively stretching RIGHT SCM and compressing RIGHT neck skin.
        # ---------------------------------------------------------------------
        yaw_norm = neck_rel_yaw / 55.0
        roll_norm = neck_rel_roll / 28.0
        pitch_flex = max(0.0, -neck_rel_pitch / 30.0)

        scm_L_act = float(np.clip(max(0.0, yaw_norm) * 0.85 + max(0.0, -roll_norm) * 0.45 + pitch_flex * 0.30, 0.0, 1.0))
        scm_R_act = float(np.clip(max(0.0, -yaw_norm) * 0.85 + max(0.0, roll_norm) * 0.45 + pitch_flex * 0.30, 0.0, 1.0))
        scm_L_str = float(np.clip(max(0.0, -yaw_norm) * 0.80 + max(0.0, roll_norm) * 0.40, 0.0, 1.0))
        scm_R_str = float(np.clip(max(0.0, yaw_norm) * 0.80 + max(0.0, -roll_norm) * 0.40, 0.0, 1.0))

        splenius_R = float(np.clip(max(0.0, yaw_norm) * 0.72 + max(0.0, neck_rel_pitch / 30.0) * 0.40, 0.0, 1.0))
        splenius_L = float(np.clip(max(0.0, -yaw_norm) * 0.72 + max(0.0, neck_rel_pitch / 30.0) * 0.40, 0.0, 1.0))
        scalene_L = float(np.clip(max(0.0, -roll_norm) * 0.65 + 0.18 * self.rib_expansion, 0.0, 1.0))
        scalene_R = float(np.clip(max(0.0, roll_norm) * 0.65 + 0.18 * self.rib_expansion, 0.0, 1.0))

        # Neck skin compression/stretch modulated by skin elasticity
        skin_comp_gain = 1.15 - 0.35 * mat.skin_elasticity
        neck_comp_R = float(np.clip((max(0.0, yaw_norm) * 0.65 + max(0.0, roll_norm) * 0.55) * skin_comp_gain, 0.0, 1.0))
        neck_comp_L = float(np.clip((max(0.0, -yaw_norm) * 0.65 + max(0.0, -roll_norm) * 0.55) * skin_comp_gain, 0.0, 1.0))
        neck_str_L = float(np.clip((max(0.0, yaw_norm) * 0.70 + max(0.0, roll_norm) * 0.45), 0.0, 1.0))
        neck_str_R = float(np.clip((max(0.0, -yaw_norm) * 0.70 + max(0.0, -roll_norm) * 0.45), 0.0, 1.0))

        # ---------------------------------------------------------------------
        # 4. Throat, Hyoid, Larynx & Swallowing Wave
        # ---------------------------------------------------------------------
        if not intent.is_speaking and t >= self._next_auto_swallow_s and self._swallow_timer < 0.0:
            self._swallow_timer = 0.0
            self._next_auto_swallow_s = t + 16.0

        swallow_phase = 0.0
        hyoid_mm = 0.0
        larynx_mm = 0.0
        if self._swallow_timer >= 0.0:
            swallow_dur = 0.85
            u = self._swallow_timer / swallow_dur
            if u >= 1.0:
                self._swallow_timer = -1.0
            else:
                self._swallow_timer += dt
                # Smooth bell-shaped pharyngeal elevation (up ~14 mm, then settle)
                swallow_phase = float(np.sin(np.pi * u) ** 1.6)
                hyoid_mm += 14.5 * swallow_phase
                larynx_mm += 12.0 * swallow_phase

        # Pitch-coupled laryngeal elevation during speech
        if prosody is not None and intent.is_speaking:
            larynx_mm += float(np.clip(prosody.pitch_slope * 4.2, -3.5, 4.5))
        hyoid_mm += float(np.clip(jaw_open_deg * 0.14, 0.0, 3.5))

        cervical = CervicalSpineState(
            vertebra_yaw_deg=[round(x, 3) for x in v_yaw],
            vertebra_pitch_deg=[round(x, 3) for x in v_pitch],
            vertebra_roll_deg=[round(x, 3) for x in v_roll],
            total_yaw_deg=float(self.yaw_deg),
            total_pitch_deg=float(self.pitch_deg),
            total_roll_deg=float(self.roll_deg),
            scm_left_contract=scm_L_act,
            scm_right_contract=scm_R_act,
            scm_left_stretch=scm_L_str,
            scm_right_stretch=scm_R_str,
            splenius_left=splenius_L,
            splenius_right=splenius_R,
            scalene_left=scalene_L,
            scalene_right=scalene_R,
            hyoid_elevation_mm=float(hyoid_mm),
            larynx_height_mm=float(larynx_mm),
            swallow_phase=swallow_phase,
            neck_skin_compress_L=neck_comp_L,
            neck_skin_compress_R=neck_comp_R,
            neck_skin_stretch_L=neck_str_L,
            neck_skin_stretch_R=neck_str_R,
        )

        # ---------------------------------------------------------------------
        # 5. Respiratory Controller & Shoulder/Chest Coupling (Phase 3)
        # ---------------------------------------------------------------------
        if override_breath_expansion is not None:
            tgt_breath = float(np.clip(override_breath_expansion, 0.0, 1.0))
        else:
            breath_hz = 0.22 + 0.08 * intent.arousal
            self._breath_rad += 2.0 * np.pi * breath_hz * dt
            idle_wave = 0.25 + 0.35 * (0.5 * (1.0 - np.cos(self._breath_rad)))
            # Pre-speech breath intake rapidly inflates rib cage; active speech exhales steadily
            if active_phoneme == "BR" or (prosody is not None and prosody.breath_intake > 0.4):
                tgt_breath = min(1.0, idle_wave + 0.48)
            elif intent.is_speaking and active_phoneme != "SIL":
                tgt_breath = max(0.12, idle_wave * 0.72)
            else:
                tgt_breath = idle_wave

        self.rib_expansion += (1.0 - np.exp(-dt / 0.14)) * (tgt_breath - self.rib_expansion)
        diaphragm = float(np.clip(self.rib_expansion * 0.95, 0.0, 1.0))
        intercostal = float(np.clip(self.rib_expansion * 0.88, 0.0, 1.0))
        rib_mm = float(self.rib_expansion * 16.0)       # Up to 16 mm thoracic circumference/AP expansion
        clavicle_mm = float(max(0.0, self.rib_expansion - 0.35) * 7.5)

        # Trapezius & shoulder recruitment from breathing + head turn + emotional tension
        em_tension = 0.28 * intent.arousal * max(0.0, -intent.valence) + 0.18 * intent.cognitive_load
        trap_L = float(np.clip(0.22 * self.rib_expansion + 0.32 * scm_L_act + em_tension, 0.0, 1.0))
        trap_R = float(np.clip(0.22 * self.rib_expansion + 0.32 * scm_R_act + em_tension, 0.0, 1.0))
        sh_lift_L = float(clavicle_mm * 0.8 + trap_L * 6.5)
        sh_lift_R = float(clavicle_mm * 0.8 + trap_R * 6.5)

        upper_body = UpperBodyAndRespiratoryState(
            diaphragm_contract=diaphragm,
            intercostal_expand=intercostal,
            rib_cage_expansion_mm=rib_mm,
            clavicle_elevation_mm=clavicle_mm,
            shoulder_yaw_deg=float(self.shoulder_yaw_deg),
            shoulder_lift_L_mm=sh_lift_L,
            shoulder_lift_R_mm=sh_lift_R,
            trapezius_upper_L=trap_L,
            trapezius_upper_R=trap_R,
            deltoid_L=float(np.clip(abs(self.shoulder_yaw_deg) / 35.0 * 0.45, 0.0, 1.0)),
            deltoid_R=float(np.clip(abs(self.shoulder_yaw_deg) / 35.0 * 0.45, 0.0, 1.0)),
            pectoralis_tension=float(np.clip(0.35 * intercostal + abs(self.shoulder_yaw_deg) / 45.0 * 0.25, 0.0, 1.0)),
            thoracic_pitch_deg=float(1.8 * self.rib_expansion - 1.2 * intent.cognitive_load),
        )

        # ---------------------------------------------------------------------
        # 6. Distributed Fiber Regions (8-zone Orbicularis Oris) + Vascular/Moisture + VOR
        # ---------------------------------------------------------------------
        asym = 0.08 * (1.0 if intent.state in (CognitiveState.SKEPTICAL, CognitiveState.CURIOUS) else 0.3)
        orb_8 = {
            "upper_center": float(np.clip(0.95 * lip_round + 0.90 * bilabial_seal, 0.0, 1.0)),
            "upper_left": float(np.clip(0.88 * lip_round + 0.78 * bilabial_seal + asym, 0.0, 1.0)),
            "upper_right": float(np.clip(0.88 * lip_round + 0.78 * bilabial_seal, 0.0, 1.0)),
            "commissure_left": float(np.clip(0.55 * lip_round + 0.85 * lip_spread + asym, 0.0, 1.0)),
            "commissure_right": float(np.clip(0.55 * lip_round + 0.85 * lip_spread, 0.0, 1.0)),
            "lower_left": float(np.clip(0.88 * lip_round + 0.82 * bilabial_seal, 0.0, 1.0)),
            "lower_right": float(np.clip(0.88 * lip_round + 0.82 * bilabial_seal, 0.0, 1.0)),
            "lower_center": float(np.clip(0.95 * lip_round + 0.94 * bilabial_seal, 0.0, 1.0)),
        }

        # Subsurface vascular perfusion (gradual physiological response)
        blush_tgt = float(np.clip(
            0.14 + 0.32 * intent.arousal + 0.22 * max(0.0, intent.valence)
            + (0.24 if intent.state in (CognitiveState.AMUSED, CognitiveState.HESITANT, CognitiveState.EMPATHETIC) else 0.0),
            0.05, 0.95,
        ))
        self._blush += (1.0 - np.exp(-dt / 1.4)) * (blush_tgt - self._blush)

        # Tear film optical meniscus refreshes after every blink & rises on empathy/amusement
        tear_tgt = float(np.clip(
            0.40 + 0.30 * eye_blink
            + (0.22 if intent.state in (CognitiveState.AMUSED, CognitiveState.EMPATHETIC) else 0.0),
            0.20, 1.0,
        ))
        self._tear_glint += (1.0 - np.exp(-dt / 0.22)) * (tear_tgt - self._tear_glint)

        # Vestibulo-Ocular Reflex (VOR): eyes counter-rotate opposite fast head velocity
        vor_yaw = float(np.clip(-0.78 * self.yaw_vel * 0.045, -14.0, 14.0))
        vor_pitch = float(np.clip(-0.78 * self.pitch_vel * 0.045, -10.0, 10.0))

        micro = MicroRealismState(
            orbicularis_oris_8zones=orb_8,
            cheek_blush_perfusion=float(self._blush),
            ear_neck_flush=float(self._blush * 0.62),
            lip_vascular_tone=float(np.clip(0.50 + 0.25 * self._blush + 0.15 * bilabial_seal, 0.0, 1.0)),
            tear_meniscus_glint=float(self._tear_glint),
            lip_wetness_sheen=float(np.clip(mat.lip_moisture * (0.85 + 0.15 * bilabial_seal), 0.0, 1.0)),
            head_angular_accel_deg_s2=head_ang_accel,
            vor_eye_comp_yaw_deg=vor_yaw,
            vor_eye_comp_pitch_deg=vor_pitch,
        )

        # Virtual CNS 4-Channel Motor Activity Trace (for Studio Neural Inspector)
        vcns_channels = {
            "cranial_speech": float(np.clip(0.45 * (jaw_open_deg / 22.0) + 0.55 * max(bilabial_seal, lip_round, lip_spread), 0.0, 1.0)),
            "cranial_affect": float(np.clip(0.5 * abs(intent.valence) + 0.5 * intent.arousal, 0.0, 1.0)),
            "cervical_motor": float(np.clip(max(scm_L_act, scm_R_act, splenius_L, splenius_R, swallow_phase), 0.0, 1.0)),
            "spinal_respiratory": float(np.clip(0.65 * self.rib_expansion + 0.35 * max(trap_L, trap_R), 0.0, 1.0)),
        }

        return FullUpperBodyFrame(
            cervical=cervical,
            upper_body=upper_body,
            micro_realism=micro,
            materials=mat,
            vcns_channels=vcns_channels,
        )
