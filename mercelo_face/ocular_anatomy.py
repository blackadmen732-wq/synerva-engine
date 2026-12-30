"""
Complete Ocular & Orbital Anatomy Engine (Character-Agnostic).

Models all 14 anatomical eye & orbital structures independently per eye while
maintaining binocular neural coordination (Hering's Law & Sherrington's Law):
  - 6 Extraocular muscles per eye (12 total):
      Superior Rectus, Inferior Rectus, Medial Rectus, Lateral Rectus,
      Superior Oblique, Inferior Oblique
  - Eyelid & orbital motor/structural elements per eye:
      Orbicularis Oculi (palpebral + orbital), Levator Palpebrae Superioris,
      Superior Tarsal Muscle (Muller's sympathetic muscle), Tarsal Plates,
      Medial & Lateral Canthal Tendons, Orbital Fat Pad displacement
  - Coordinated brow/periorbital muscles: Corrugator Supercilii, Frontalis

Implements 7 distinct, muscle-driven physical blinking & eye-closure behaviors:
  1. NORMAL_BLINK          — rapid palpebral upper-lid sweep + subtle lower-lid glide
  2. FORCEFUL_CLOSURE      — orbital + palpebral squeeze, brow/cheek/nose/temple/ear cascade
  3. SQUINT                — narrowed palpebral aperture + cheek/brow contraction (e.g. bright sun)
  4. WINK_LEFT/WINK_RIGHT  — asymmetric unilateral closure + ipsilateral cheek lift
  5. LAUGHING_NARROW       — cheek-driven passive lid compression + Duchenne orbital contraction
  6. DOWNWARD_GAZE_FOLLOW  — eyelids physically track vertical eyeball pitch
  7. STARTLE_RESPONSE      — rapid protective slam OR wide-eyed sympathetic lid retraction

Implements full oculomotor dynamics:
  - Saccades, Smooth Pursuit, Binocular Vergence, Microsaccades,
    Vestibulo-Ocular Reflex (VOR), Pupillary Light/Cognitive Reflex,
    Eyelid Tracking, and Tear Film optics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple
import math
import numpy as np


class BlinkBehavior(str, Enum):
    """Seven distinct physical blinking & eye-closure behaviors."""

    NONE = "none"
    NORMAL_BLINK = "normal_blink"
    FORCEFUL_CLOSURE = "forceful_closure"
    SQUINT = "squint"
    WINK_LEFT = "wink_left"
    WINK_RIGHT = "wink_right"
    LAUGHING_NARROW = "laughing_narrow"
    DOWNWARD_GAZE_FOLLOW = "downward_gaze_follow"
    STARTLE_PROTECTIVE = "startle_protective"
    STARTLE_WIDE = "startle_wide"


@dataclass
class GazeTarget:
    """Selectable scene gaze target (camera, another character, or moving prop)."""

    target_id: str = "camera"
    target_type: str = "camera"  # "camera" | "character" | "object"
    position_xyz: Tuple[float, float, float] = (0.0, 0.0, 1.4)
    velocity_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class ExtraocularEyeAnatomy:
    """Complete 14-structure anatomical state for one eye (Left or Right)."""

    side: str  # "L" or "R"
    # 6 Extraocular Muscles (Sherrington reciprocal innervation, [0, 1])
    superior_rectus: float = 0.25
    inferior_rectus: float = 0.25
    medial_rectus: float = 0.25
    lateral_rectus: float = 0.25
    superior_oblique: float = 0.20
    inferior_oblique: float = 0.20
    # Eyelid & Orbital Motor / Structural Anatomy
    orbicularis_oculi_palpebral: float = 0.0
    orbicularis_oculi_orbital: float = 0.0
    levator_palpebrae_superioris: float = 0.55
    superior_tarsal_muscle: float = 0.45  # Muller's sympathetic tone
    tarsal_plate_tension: float = 0.20
    medial_canthal_tension: float = 0.15
    lateral_canthal_tension: float = 0.15
    orbital_fat_compression_mm: float = 0.0
    # Resulting Eyelid & Eyeball Kinematics
    upper_lid_closure: float = 0.0  # [0 open, 1 closed]
    lower_lid_elevation: float = 0.0  # [0 neutral, 1 raised]
    palpebral_aperture_mm: float = 10.5  # Typical open aperture ~10-11 mm
    eyeball_yaw_deg: float = 0.0
    eyeball_pitch_deg: float = 0.0
    eyeball_torsion_deg: float = 0.0
    # Optics & Moisture
    pupil_diameter_mm: float = 3.8
    tear_film_thickness_um: float = 7.0  # Normal precorneal tear film 6-9 um
    tear_meniscus_glint: float = 0.55

    def to_dict(self) -> Dict[str, object]:
        return {
            "side": self.side,
            "extraocular_muscles": {
                "superior_rectus": round(self.superior_rectus, 4),
                "inferior_rectus": round(self.inferior_rectus, 4),
                "medial_rectus": round(self.medial_rectus, 4),
                "lateral_rectus": round(self.lateral_rectus, 4),
                "superior_oblique": round(self.superior_oblique, 4),
                "inferior_oblique": round(self.inferior_oblique, 4),
            },
            "eyelid_and_orbital": {
                "orbicularis_oculi_palpebral": round(self.orbicularis_oculi_palpebral, 4),
                "orbicularis_oculi_orbital": round(self.orbicularis_oculi_orbital, 4),
                "levator_palpebrae_superioris": round(self.levator_palpebrae_superioris, 4),
                "superior_tarsal_muscle": round(self.superior_tarsal_muscle, 4),
                "tarsal_plate_tension": round(self.tarsal_plate_tension, 4),
                "medial_canthal_tension": round(self.medial_canthal_tension, 4),
                "lateral_canthal_tension": round(self.lateral_canthal_tension, 4),
                "orbital_fat_compression_mm": round(self.orbital_fat_compression_mm, 4),
            },
            "kinematics": {
                "upper_lid_closure": round(self.upper_lid_closure, 4),
                "lower_lid_elevation": round(self.lower_lid_elevation, 4),
                "palpebral_aperture_mm": round(self.palpebral_aperture_mm, 3),
                "eyeball_yaw_deg": round(self.eyeball_yaw_deg, 3),
                "eyeball_pitch_deg": round(self.eyeball_pitch_deg, 3),
                "eyeball_torsion_deg": round(self.eyeball_torsion_deg, 3),
            },
            "optics": {
                "pupil_diameter_mm": round(self.pupil_diameter_mm, 3),
                "tear_film_thickness_um": round(self.tear_film_thickness_um, 3),
                "tear_meniscus_glint": round(self.tear_meniscus_glint, 4),
            },
        }


@dataclass
class CompleteOcularAnatomyState:
    """Unified binocular ocular anatomy & oculomotor telemetry for one frame."""

    left: ExtraocularEyeAnatomy
    right: ExtraocularEyeAnatomy
    active_blink_behavior: BlinkBehavior
    behavior_intensity: float
    gaze_mode: str  # "fixation" | "saccade" | "smooth_pursuit" | "vor_stabilized"
    gaze_target_id: str
    vergence_deg: float
    microsaccade_deg: Tuple[float, float]
    vor_compensation_deg: Tuple[float, float]
    coordinated_head_follow_deg: Tuple[float, float]  # (yaw_deg, pitch_deg)
    # Explicit separation of active neural recruitment vs passive tissue force
    active_neighbor_muscles: Dict[str, float] = field(default_factory=dict)
    passive_tissue_loads: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "active_blink_behavior": self.active_blink_behavior.value,
            "behavior_intensity": round(self.behavior_intensity, 4),
            "gaze_mode": self.gaze_mode,
            "gaze_target_id": self.gaze_target_id,
            "vergence_deg": round(self.vergence_deg, 3),
            "microsaccade_deg": [round(self.microsaccade_deg[0], 4), round(self.microsaccade_deg[1], 4)],
            "vor_compensation_deg": [round(self.vor_compensation_deg[0], 3), round(self.vor_compensation_deg[1], 3)],
            "coordinated_head_follow_deg": [
                round(self.coordinated_head_follow_deg[0], 3),
                round(self.coordinated_head_follow_deg[1], 3),
            ],
            "active_neighbor_muscles": {k: round(v, 4) for k, v in self.active_neighbor_muscles.items()},
            "passive_tissue_loads": {k: round(v, 4) for k, v in self.passive_tissue_loads.items()},
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
        }


class CompleteOcularAnatomyController:
    """
    Character-agnostic ocular biomechanics & oculomotor controller.
    Accepts per-character interpupillary distance (IPD), aperture scale, and
    asymmetry bias so any digital human runs on the exact same solver.
    """

    def __init__(
        self,
        ipd_m: float = 0.063,
        resting_aperture_mm: float = 10.5,
        asymmetry_bias: float = 0.08,
    ) -> None:
        self.ipd_m = float(ipd_m)
        self.resting_aperture_mm = float(resting_aperture_mm)
        self.asymmetry_bias = float(asymmetry_bias)

        self._cur_yaw_L = 0.0
        self._cur_pitch_L = 0.0
        self._cur_yaw_R = 0.0
        self._cur_pitch_R = 0.0
        self._prev_head_yaw = 0.0
        self._prev_head_pitch = 0.0
        self._tear_film_L = 7.2
        self._tear_film_R = 7.2
        self._pupil_mm = 3.8
        self._msac_phase = 0.0
        self._behavior_timer = 0.0
        self._active_behavior = BlinkBehavior.NONE
        self._behavior_duration = 0.0
        self._behavior_peak = 0.0

    def reset(self) -> None:
        self._cur_yaw_L = 0.0
        self._cur_pitch_L = 0.0
        self._cur_yaw_R = 0.0
        self._cur_pitch_R = 0.0
        self._prev_head_yaw = 0.0
        self._prev_head_pitch = 0.0
        self._tear_film_L = 7.2
        self._tear_film_R = 7.2
        self._pupil_mm = 3.8
        self._msac_phase = 0.0
        self._behavior_timer = 0.0
        self._active_behavior = BlinkBehavior.NONE
        self._behavior_duration = 0.0
        self._behavior_peak = 0.0

    def trigger_behavior(
        self,
        behavior: BlinkBehavior,
        intensity: float = 1.0,
        duration_s: Optional[float] = None,
    ) -> None:
        """Triggers a timed physical blink/eye-closure behavior."""
        default_durations = {
            BlinkBehavior.NORMAL_BLINK: 0.24,
            BlinkBehavior.FORCEFUL_CLOSURE: 0.55,
            BlinkBehavior.SQUINT: 0.80,
            BlinkBehavior.WINK_LEFT: 0.42,
            BlinkBehavior.WINK_RIGHT: 0.42,
            BlinkBehavior.LAUGHING_NARROW: 0.65,
            BlinkBehavior.STARTLE_PROTECTIVE: 0.30,
            BlinkBehavior.STARTLE_WIDE: 0.45,
        }
        self._active_behavior = behavior
        self._behavior_peak = float(np.clip(intensity, 0.0, 1.0))
        self._behavior_duration = float(duration_s if duration_s is not None else default_durations.get(behavior, 0.30))
        self._behavior_timer = 0.0

    @staticmethod
    def _solve_six_eom(side: str, yaw_deg: float, pitch_deg: float, torsion_deg: float) -> Tuple[float, float, float, float, float, float]:
        """
        Maps eyeball rotation (yaw, pitch, Listing torsion) to all 6 extraocular
        muscle activations using Sherrington's Law of Reciprocal Innervation.
        Positive yaw = looking toward character's right (+X).
        For Left eye: +yaw is adduction (medial rectus), -yaw is abduction (lateral rectus).
        For Right eye: +yaw is abduction (lateral rectus), -yaw is adduction (medial rectus).
        """
        base_tone = 0.22
        y = float(np.clip(yaw_deg / 32.0, -1.0, 1.0))
        p = float(np.clip(pitch_deg / 24.0, -1.0, 1.0))
        tor = float(np.clip(torsion_deg / 10.0, -1.0, 1.0))

        # Horizontal recti
        if side == "L":
            adduction = y
        else:
            adduction = -y

        medial_rectus = float(np.clip(base_tone + 0.68 * max(0.0, adduction) - 0.18 * max(0.0, -adduction), 0.03, 1.0))
        lateral_rectus = float(np.clip(base_tone + 0.68 * max(0.0, -adduction) - 0.18 * max(0.0, adduction), 0.03, 1.0))

        # Vertical recti & obliques (physiological adduction-dependent vertical leverage)
        abduct_weight = float(np.clip(0.55 - 0.35 * adduction, 0.2, 0.9))
        adduct_weight = float(np.clip(0.55 + 0.35 * adduction, 0.2, 0.9))

        superior_rectus = float(np.clip(
            base_tone + 0.64 * max(0.0, p) * abduct_weight - 0.16 * max(0.0, -p) + 0.15 * max(0.0, tor),
            0.03, 1.0,
        ))
        inferior_rectus = float(np.clip(
            base_tone + 0.64 * max(0.0, -p) * abduct_weight - 0.16 * max(0.0, p) + 0.15 * max(0.0, -tor),
            0.03, 1.0,
        ))
        # Superior oblique depresses in adduction & intorts; Inferior oblique elevates in adduction & extorts
        superior_oblique = float(np.clip(
            0.18 + 0.56 * max(0.0, -p) * adduct_weight + 0.28 * max(0.0, tor),
            0.03, 1.0,
        ))
        inferior_oblique = float(np.clip(
            0.18 + 0.56 * max(0.0, p) * adduct_weight + 0.28 * max(0.0, -tor),
            0.03, 1.0,
        ))
        return (
            superior_rectus,
            inferior_rectus,
            medial_rectus,
            lateral_rectus,
            superior_oblique,
            inferior_oblique,
        )

    def step(
        self,
        t: float,
        dt_s: float,
        gaze_target: Optional[GazeTarget] = None,
        head_yaw_deg: float = 0.0,
        head_pitch_deg: float = 0.0,
        ambient_luminance: float = 0.5,
        arousal: float = 0.25,
        cognitive_load: float = 0.15,
        cheek_smile_L: float = 0.0,
        cheek_smile_R: float = 0.0,
        base_blink_L: float = 0.0,
        base_blink_R: float = 0.0,
        requested_behavior: Optional[BlinkBehavior] = None,
        requested_intensity: float = 0.0,
        sunlight_glare: float = 0.0,
    ) -> CompleteOcularAnatomyState:
        """
        Advances the complete binocular ocular anatomy and oculomotor solver.
        """
        dt = max(dt_s, 1e-4)
        target = gaze_target or GazeTarget()

        # 1. Compute binocular target angles with exact IPD vergence
        tx, ty, tz = target.position_xyz
        tz = max(abs(tz), 0.18)
        half_ipd = 0.5 * self.ipd_m
        # World-to-head relative target accounting for current head orientation
        raw_yaw_L = math.degrees(math.atan2(tx + half_ipd, tz)) - head_yaw_deg
        raw_yaw_R = math.degrees(math.atan2(tx - half_ipd, tz)) - head_yaw_deg
        raw_pitch = math.degrees(math.atan2(ty, math.hypot(tx, tz))) - head_pitch_deg

        # Coordinated head follow when target exceeds comfortable +/-18 deg eye range
        world_yaw = math.degrees(math.atan2(tx, tz))
        world_pitch = math.degrees(math.atan2(ty, math.hypot(tx, tz)))
        head_follow_yaw = float(np.clip((world_yaw - np.sign(world_yaw) * 14.0) * 0.72, -55.0, 55.0)) if abs(world_yaw) > 14.0 else world_yaw * 0.18
        head_follow_pitch = float(np.clip((world_pitch - np.sign(world_pitch) * 10.0) * 0.65, -25.0, 25.0)) if abs(world_pitch) > 10.0 else world_pitch * 0.15

        # VOR compensation from instantaneous head angular velocity
        head_yaw_vel = (head_yaw_deg - self._prev_head_yaw) / dt
        head_pitch_vel = (head_pitch_deg - self._prev_head_pitch) / dt
        self._prev_head_yaw = head_yaw_deg
        self._prev_head_pitch = head_pitch_deg
        vor_yaw = float(np.clip(-0.045 * head_yaw_vel, -10.0, 10.0))
        vor_pitch = float(np.clip(-0.045 * head_pitch_vel, -8.0, 8.0))

        # Physiological microsaccades (1-3 Hz tiny fixation drift < 0.45 deg)
        self._msac_phase += dt * 2.1
        msac_yaw = float(0.24 * math.sin(2.0 * math.pi * self._msac_phase) * (0.5 + 0.5 * math.cos(t * 7.3)))
        msac_pitch = float(0.16 * math.cos(2.0 * math.pi * self._msac_phase * 0.83))

        des_yaw_L = float(np.clip(raw_yaw_L + vor_yaw + msac_yaw, -32.0, 32.0))
        des_yaw_R = float(np.clip(raw_yaw_R + vor_yaw + msac_yaw, -32.0, 32.0))
        des_pitch = float(np.clip(raw_pitch + vor_pitch + msac_pitch, -22.0, 20.0))

        # Determine oculomotor mode: Smooth Pursuit vs Saccade vs VOR vs Fixation
        target_speed = math.sqrt(sum(v * v for v in target.velocity_xyz))
        ang_err = max(abs(des_yaw_L - self._cur_yaw_L), abs(des_pitch - self._cur_pitch_L))
        if abs(head_yaw_vel) > 25.0 or abs(head_pitch_vel) > 25.0:
            gaze_mode = "vor_stabilized"
            tau_eye = 0.018
        elif target_speed > 0.08 and ang_err < 12.0:
            gaze_mode = "smooth_pursuit"
            tau_eye = 0.045
        elif ang_err > 4.5:
            gaze_mode = "saccade"
            # Saccadic main sequence: fast ballistic jump
            tau_eye = 0.016
        else:
            gaze_mode = "fixation"
            tau_eye = 0.040

        alpha = float(1.0 - math.exp(-dt / tau_eye))
        self._cur_yaw_L += alpha * (des_yaw_L - self._cur_yaw_L)
        self._cur_yaw_R += alpha * (des_yaw_R - self._cur_yaw_R)
        self._cur_pitch_L += alpha * (des_pitch - self._cur_pitch_L)
        self._cur_pitch_R += alpha * (des_pitch - self._cur_pitch_R)

        # Listing's Law ocular torsion: slight cyclotorsion on oblique tertiary gaze
        tor_L = float(np.clip(-0.008 * self._cur_yaw_L * self._cur_pitch_L, -6.5, 6.5))
        tor_R = float(np.clip(-0.008 * self._cur_yaw_R * self._cur_pitch_R, -6.5, 6.5))
        vergence_deg = float(max(0.0, self._cur_yaw_L - self._cur_yaw_R))

        # 2. Resolve active Blink / Eye-Closure Behavior (7 distinct physical modes)
        behavior = BlinkBehavior.NONE
        beh_int = 0.0

        # Explicit continuous/director request takes priority
        if requested_behavior is not None and requested_behavior != BlinkBehavior.NONE and requested_intensity > 0.01:
            behavior = requested_behavior
            beh_int = float(np.clip(requested_intensity, 0.0, 1.0))
        elif self._active_behavior != BlinkBehavior.NONE:
            self._behavior_timer += dt
            if self._behavior_timer >= self._behavior_duration:
                self._active_behavior = BlinkBehavior.NONE
            else:
                u = self._behavior_timer / max(self._behavior_duration, 1e-4)
                # Asymmetric biological blink envelope: fast close (30%), slower elastic open (70%)
                env = math.sin(0.5 * math.pi * (u / 0.30)) if u < 0.30 else math.cos(0.5 * math.pi * ((u - 0.30) / 0.70))
                behavior = self._active_behavior
                beh_int = float(np.clip(self._behavior_peak * max(0.0, env), 0.0, 1.0))

        # Automatic photic squint in bright sunlight
        effective_glare = float(np.clip(max(sunlight_glare, max(0.0, (ambient_luminance - 0.72) / 0.28)), 0.0, 1.0))
        if behavior == BlinkBehavior.NONE:
            if effective_glare > 0.15:
                behavior = BlinkBehavior.SQUINT
                beh_int = effective_glare * 0.78
            elif max(cheek_smile_L, cheek_smile_R) > 0.65:
                behavior = BlinkBehavior.LAUGHING_NARROW
                beh_int = float(np.clip((max(cheek_smile_L, cheek_smile_R) - 0.55) / 0.45, 0.0, 1.0))
            elif self._cur_pitch_L < -7.0:
                behavior = BlinkBehavior.DOWNWARD_GAZE_FOLLOW
                beh_int = float(np.clip(abs(self._cur_pitch_L) / 22.0, 0.0, 1.0))
            elif max(base_blink_L, base_blink_R) > 0.05:
                behavior = BlinkBehavior.NORMAL_BLINK
                beh_int = float(max(base_blink_L, base_blink_R))

        # 3. Compute Left/Right eyelid muscles, tarsal/canthal mechanics, & neighbor cascades
        palp_L, palp_R = float(base_blink_L), float(base_blink_R)
        orb_L, orb_R = 0.0, 0.0
        lev_L = float(np.clip(0.58 + 0.25 * (self._cur_pitch_L / 20.0), 0.05, 1.0))
        lev_R = float(np.clip(0.58 + 0.25 * (self._cur_pitch_R / 20.0), 0.05, 1.0))
        muller = float(np.clip(0.42 + 0.35 * arousal + 0.15 * cognitive_load, 0.15, 1.0))

        # Downward gaze physically lowers upper lid via levator inhibition
        down_lid_L = float(np.clip(-self._cur_pitch_L / 26.0, 0.0, 0.62))
        down_lid_R = float(np.clip(-self._cur_pitch_R / 26.0, 0.0, 0.62))

        active_neighbors: Dict[str, float] = {}
        passive_loads: Dict[str, float] = {}

        if behavior == BlinkBehavior.NORMAL_BLINK:
            palp_L = max(palp_L, beh_int)
            palp_R = max(palp_R, beh_int * (1.0 - 0.03 * self.asymmetry_bias))
            orb_L = max(orb_L, beh_int * 0.08)
            orb_R = max(orb_R, beh_int * 0.08)
            lev_L *= (1.0 - 0.92 * palp_L)
            lev_R *= (1.0 - 0.92 * palp_R)
            passive_loads["periorbital_skin"] = beh_int * 0.22
            passive_loads["canthal_tendon_pull"] = beh_int * 0.18

        elif behavior == BlinkBehavior.FORCEFUL_CLOSURE:
            palp_L = max(palp_L, beh_int)
            palp_R = max(palp_R, beh_int)
            orb_L = max(orb_L, beh_int * 0.95)
            orb_R = max(orb_R, beh_int * 0.95)
            lev_L *= (1.0 - 0.98 * beh_int)
            lev_R *= (1.0 - 0.98 * beh_int)
            # Active neural co-activation
            active_neighbors["corrugator_supercilii_L"] = beh_int * 0.62
            active_neighbors["corrugator_supercilii_R"] = beh_int * 0.60
            active_neighbors["procerus"] = beh_int * 0.54
            active_neighbors["nasalis_alar_L"] = beh_int * 0.32
            active_neighbors["nasalis_alar_R"] = beh_int * 0.32
            active_neighbors["zygomaticus_minor_L"] = beh_int * 0.42
            active_neighbors["zygomaticus_minor_R"] = beh_int * 0.40
            # Passive tissue transmission through fascia/SMAS/galea
            passive_loads["periorbital_skin"] = beh_int * 0.95
            passive_loads["crowsfeet_wrinkle"] = beh_int * 0.88
            passive_loads["cheek_elevation_passive"] = beh_int * 0.58
            passive_loads["nose_bridge_wrinkle"] = beh_int * 0.52
            passive_loads["temple_fascia_tension"] = beh_int * 0.44
            passive_loads["scalp_galea_tension"] = beh_int * 0.30
            passive_loads["auricular_passive_shift"] = beh_int * 0.20

        elif behavior == BlinkBehavior.SQUINT:
            palp_L = max(palp_L, beh_int * 0.46)
            palp_R = max(palp_R, beh_int * 0.44)
            orb_L = max(orb_L, beh_int * 0.72)
            orb_R = max(orb_R, beh_int * 0.70)
            lev_L *= (1.0 - 0.42 * beh_int)
            lev_R *= (1.0 - 0.42 * beh_int)
            active_neighbors["corrugator_supercilii_L"] = beh_int * 0.48
            active_neighbors["corrugator_supercilii_R"] = beh_int * 0.46
            active_neighbors["procerus"] = beh_int * 0.30
            passive_loads["periorbital_skin"] = beh_int * 0.64
            passive_loads["crowsfeet_wrinkle"] = beh_int * 0.68
            passive_loads["cheek_elevation_passive"] = beh_int * 0.40
            passive_loads["temple_fascia_tension"] = beh_int * 0.25

        elif behavior == BlinkBehavior.WINK_LEFT:
            palp_L = max(palp_L, beh_int)
            orb_L = max(orb_L, beh_int * 0.82)
            # Subtle contralateral compensation (humans rarely freeze the other eye 100%)
            palp_R = max(palp_R, beh_int * 0.08)
            orb_R = max(orb_R, beh_int * 0.10)
            lev_L *= (1.0 - 0.95 * beh_int)
            lev_R = min(1.0, lev_R + 0.10 * beh_int)
            active_neighbors["zygomaticus_major_L"] = beh_int * 0.36
            active_neighbors["corrugator_supercilii_L"] = beh_int * 0.28
            passive_loads["periorbital_skin"] = beh_int * 0.55
            passive_loads["cheek_elevation_passive"] = beh_int * 0.42
            passive_loads["auricular_passive_shift"] = beh_int * 0.12

        elif behavior == BlinkBehavior.WINK_RIGHT:
            palp_R = max(palp_R, beh_int)
            orb_R = max(orb_R, beh_int * 0.82)
            palp_L = max(palp_L, beh_int * 0.08)
            orb_L = max(orb_L, beh_int * 0.10)
            lev_R *= (1.0 - 0.95 * beh_int)
            lev_L = min(1.0, lev_L + 0.10 * beh_int)
            active_neighbors["zygomaticus_major_R"] = beh_int * 0.36
            active_neighbors["corrugator_supercilii_R"] = beh_int * 0.28
            passive_loads["periorbital_skin"] = beh_int * 0.55
            passive_loads["cheek_elevation_passive"] = beh_int * 0.42
            passive_loads["auricular_passive_shift"] = beh_int * 0.12

        elif behavior == BlinkBehavior.LAUGHING_NARROW:
            orb_L = max(orb_L, beh_int * 0.68 + cheek_smile_L * 0.22)
            orb_R = max(orb_R, beh_int * 0.66 + cheek_smile_R * 0.22)
            palp_L = max(palp_L, beh_int * 0.24)
            palp_R = max(palp_R, beh_int * 0.24)
            passive_loads["periorbital_skin"] = beh_int * 0.56
            passive_loads["crowsfeet_wrinkle"] = beh_int * 0.72
            passive_loads["cheek_elevation_passive"] = beh_int * 0.75

        elif behavior == BlinkBehavior.DOWNWARD_GAZE_FOLLOW:
            lev_L = float(np.clip(lev_L * (1.0 - 0.65 * down_lid_L), 0.12, 1.0))
            lev_R = float(np.clip(lev_R * (1.0 - 0.65 * down_lid_R), 0.12, 1.0))
            passive_loads["periorbital_skin"] = down_lid_L * 0.18

        elif behavior == BlinkBehavior.STARTLE_PROTECTIVE:
            palp_L = max(palp_L, beh_int)
            palp_R = max(palp_R, beh_int)
            orb_L = max(orb_L, beh_int * 0.85)
            orb_R = max(orb_R, beh_int * 0.85)
            lev_L *= (1.0 - 0.96 * beh_int)
            lev_R *= (1.0 - 0.96 * beh_int)
            active_neighbors["corrugator_supercilii_L"] = beh_int * 0.50
            active_neighbors["corrugator_supercilii_R"] = beh_int * 0.50
            active_neighbors["platysma_tension"] = beh_int * 0.45
            passive_loads["periorbital_skin"] = beh_int * 0.82
            passive_loads["temple_fascia_tension"] = beh_int * 0.35

        elif behavior == BlinkBehavior.STARTLE_WIDE:
            palp_L = 0.0
            palp_R = 0.0
            orb_L = 0.0
            orb_R = 0.0
            lev_L = float(np.clip(0.88 + 0.12 * beh_int, 0.0, 1.0))
            lev_R = float(np.clip(0.88 + 0.12 * beh_int, 0.0, 1.0))
            muller = float(np.clip(0.85 + 0.15 * beh_int, 0.0, 1.0))
            active_neighbors["frontalis_medial_L"] = beh_int * 0.78
            active_neighbors["frontalis_medial_R"] = beh_int * 0.78
            active_neighbors["frontalis_lateral_L"] = beh_int * 0.72
            active_neighbors["frontalis_lateral_R"] = beh_int * 0.72
            passive_loads["scalp_galea_tension"] = beh_int * 0.45

        # 4. Pupillary Light & Sympathetic/Cognitive Reflex (direct sun -> ~2.2 mm)
        target_pupil = float(np.clip(
            5.5 - 3.2 * np.clip(ambient_luminance, 0.0, 1.0) - 0.45 * effective_glare
            + 0.70 * arousal + 0.50 * cognitive_load,
            2.0, 6.8,
        ))
        self._pupil_mm += (1.0 - math.exp(-dt / 0.20)) * (target_pupil - self._pupil_mm)

        # 5. Assemble Left & Right 14-structure anatomical states
        def _build_eye(
            side: str,
            yaw: float,
            pitch: float,
            tor: float,
            palp: float,
            orb: float,
            lev: float,
            down_lid: float,
            cheek_smile: float,
            prev_tear: float,
        ) -> Tuple[ExtraocularEyeAnatomy, float]:
            sr, ir, mr, lr_m, so, io = self._solve_six_eom(side, yaw, pitch, tor)
            upper_close = float(np.clip(max(palp, down_lid + 0.45 * orb * (1.0 - 0.5 * lev)) - 0.15 * max(0.0, lev - 0.75), 0.0, 1.0))
            lower_elev = float(np.clip(0.48 * orb + 0.22 * palp + 0.35 * cheek_smile, 0.0, 1.0))
            aperture = float(np.clip(
                self.resting_aperture_mm * (1.0 - 0.85 * upper_close - 0.22 * lower_elev + 0.22 * max(0.0, lev - 0.65) + 0.10 * (muller - 0.45)),
                0.0, 14.2,
            ))
            # Tarsal plate bends tightly during blink/squint; canthal tendons anchor corners
            tarsal_tension = float(np.clip(0.18 + 0.52 * palp + 0.42 * orb + 0.18 * lev, 0.0, 1.0))
            med_canthal = float(np.clip(0.15 + 0.55 * orb + 0.35 * palp, 0.0, 1.0))
            lat_canthal = float(np.clip(0.15 + 0.48 * orb + 0.28 * palp + 0.20 * cheek_smile, 0.0, 1.0))
            # Orbital fat compresses slightly backward during forceful squeeze / extreme gaze
            fat_comp_mm = float(np.clip(1.6 * orb + 0.35 * palp + 0.25 * (abs(yaw) / 32.0), 0.0, 2.4))

            # Tear film thins via evaporation between blinks, replenishes immediately on blink sweep
            if upper_close > 0.75:
                tear = min(9.2, prev_tear + 18.0 * dt)
            else:
                tear = max(3.5, prev_tear - 0.18 * dt)
            glint = float(np.clip(0.42 + 0.055 * tear + 0.18 * lower_elev - 0.35 * upper_close, 0.05, 1.0))

            return (
                ExtraocularEyeAnatomy(
                    side=side,
                    superior_rectus=sr,
                    inferior_rectus=ir,
                    medial_rectus=mr,
                    lateral_rectus=lr_m,
                    superior_oblique=so,
                    inferior_oblique=io,
                    orbicularis_oculi_palpebral=float(np.clip(palp, 0.0, 1.0)),
                    orbicularis_oculi_orbital=float(np.clip(orb, 0.0, 1.0)),
                    levator_palpebrae_superioris=float(np.clip(lev, 0.0, 1.0)),
                    superior_tarsal_muscle=muller,
                    tarsal_plate_tension=tarsal_tension,
                    medial_canthal_tension=med_canthal,
                    lateral_canthal_tension=lat_canthal,
                    orbital_fat_compression_mm=fat_comp_mm,
                    upper_lid_closure=upper_close,
                    lower_lid_elevation=lower_elev,
                    palpebral_aperture_mm=aperture,
                    eyeball_yaw_deg=yaw,
                    eyeball_pitch_deg=pitch,
                    eyeball_torsion_deg=tor,
                    pupil_diameter_mm=self._pupil_mm,
                    tear_film_thickness_um=tear,
                    tear_meniscus_glint=glint,
                ),
                tear,
            )

        left_eye, self._tear_film_L = _build_eye(
            "L", self._cur_yaw_L, self._cur_pitch_L, tor_L, palp_L, orb_L, lev_L, down_lid_L, cheek_smile_L, self._tear_film_L
        )
        right_eye, self._tear_film_R = _build_eye(
            "R", self._cur_yaw_R, self._cur_pitch_R, tor_R, palp_R, orb_R, lev_R, down_lid_R, cheek_smile_R, self._tear_film_R
        )

        return CompleteOcularAnatomyState(
            left=left_eye,
            right=right_eye,
            active_blink_behavior=behavior,
            behavior_intensity=beh_int,
            gaze_mode=gaze_mode,
            gaze_target_id=target.target_id,
            vergence_deg=vergence_deg,
            microsaccade_deg=(msac_yaw, msac_pitch),
            vor_compensation_deg=(vor_yaw, vor_pitch),
            coordinated_head_follow_deg=(head_follow_yaw, head_follow_pitch),
            active_neighbor_muscles=active_neighbors,
            passive_tissue_loads=passive_loads,
        )
