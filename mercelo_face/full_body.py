"""
Phase 5 — Full-Body Neuromusculoskeletal Architecture Extension.

Extends Synerva's unified anatomical control graph from head, face, neck,
shoulders, and respiration (Phases 1–3) down through the entire human body:
  - Thoracic & Lumbar Spine (T1–T12, L1–L5) + Pelvis/Hips
  - Bilateral Arms (Shoulder glenohumeral, Elbow, Forearm pronation, Wrist)
  - Bilateral Hands (20 articulated finger joints per hand — MCP, PIP, DIP)
  - Bilateral Legs (Hip, Knee, Ankle, Metatarsal) & Center-of-Mass Balance
  - Locomotion gait phase, conversational gesture coupling, object grasp
    contact forces, and secondary Hair & Clothing inertial acceleration vectors.

Designed to stay 100% synchronized with `MerceloNFDEngine` head/neck/chest
dynamics so one nervous system drives the entire digital human.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import math
import numpy as np


@dataclass
class HandArticulationState:
    """20-DoF articulated hand & finger posture (Thumb + Index/Middle/Ring/Pinky)."""

    side: str  # "L" or "R"
    wrist_flex_deg: float = 0.0
    wrist_dev_deg: float = 0.0
    finger_curl: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)  # MCP, PIP, DIP [0, 1]
    grasp_contact_force_n: float = 0.0
    is_contacting_object: bool = False


@dataclass
class FullBodyNeuromusculoskeletalFrame:
    """Unified Phase 5 full-body state coupled seamlessly with head & cervical Phases 1–3."""

    timestamp_s: float
    # Spine & Pelvis
    thoracic_t1_t12_pitch_deg: float = 0.0
    thoracic_t1_t12_yaw_deg: float = 0.0
    lumbar_l1_l5_pitch_deg: float = 0.0
    pelvis_tilt_deg: float = 0.0
    pelvis_yaw_deg: float = 0.0
    # Arms & Hands (Phases 4–5)
    left_shoulder_flex_deg: float = 8.0
    right_shoulder_flex_deg: float = 8.0
    left_elbow_flex_deg: float = 18.0
    right_elbow_flex_deg: float = 18.0
    left_hand: HandArticulationState = field(default_factory=lambda: HandArticulationState("L"))
    right_hand: HandArticulationState = field(default_factory=lambda: HandArticulationState("R"))
    # Legs, Balance & Locomotion
    left_hip_flex_deg: float = 0.0
    right_hip_flex_deg: float = 0.0
    left_knee_flex_deg: float = 4.0
    right_knee_flex_deg: float = 4.0
    left_ankle_pitch_deg: float = 0.0
    right_ankle_pitch_deg: float = 0.0
    com_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.98)  # Center of mass
    balance_stability_margin: float = 0.95  # [0 unstable, 1 centered in support polygon]
    gait_phase: float = 0.0                 # [0, 1) walk cycle when locomoting
    locomotion_speed_m_s: float = 0.0
    # Secondary Hair & Clothing Inertial Drivers
    hair_root_accel_m_s2: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    cloth_shoulder_accel_m_s2: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> Dict[str, object]:
        return {
            "t": round(self.timestamp_s, 4),
            "spine_pelvis": {
                "thoracic_pitch_deg": round(self.thoracic_t1_t12_pitch_deg, 3),
                "thoracic_yaw_deg": round(self.thoracic_t1_t12_yaw_deg, 3),
                "lumbar_pitch_deg": round(self.lumbar_l1_l5_pitch_deg, 3),
                "pelvis_yaw_deg": round(self.pelvis_yaw_deg, 3),
            },
            "arms": {
                "left_shoulder_deg": round(self.left_shoulder_flex_deg, 2),
                "right_shoulder_deg": round(self.right_shoulder_flex_deg, 2),
                "left_elbow_deg": round(self.left_elbow_flex_deg, 2),
                "right_elbow_deg": round(self.right_elbow_flex_deg, 2),
            },
            "legs_balance": {
                "left_hip_deg": round(self.left_hip_flex_deg, 2),
                "right_hip_deg": round(self.right_hip_flex_deg, 2),
                "left_knee_deg": round(self.left_knee_flex_deg, 2),
                "right_knee_deg": round(self.right_knee_flex_deg, 2),
                "com_offset_m": [round(c, 4) for c in self.com_offset_m],
                "balance_stability_margin": round(self.balance_stability_margin, 3),
                "gait_phase": round(self.gait_phase, 3),
                "locomotion_speed_m_s": round(self.locomotion_speed_m_s, 3),
            },
            "secondary_drivers": {
                "hair_root_accel_m_s2": [round(a, 3) for a in self.hair_root_accel_m_s2],
                "cloth_shoulder_accel_m_s2": [round(a, 3) for a in self.cloth_shoulder_accel_m_s2],
            },
        }


class FullBodyCouplingEngine:
    """
    Phase 5 whole-body controller coupled directly to head rotation, speech
    emphasis, breathing, balance sway, locomotion, and object grasp targets.
    """

    FINGERS = ("thumb", "index", "middle", "ring", "pinky")

    def __init__(self) -> None:
        self._gait_phase = 0.0
        self._prev_head_yaw = 0.0
        self._prev_head_vel = 0.0

    def reset(self) -> None:
        self._gait_phase = 0.0
        self._prev_head_yaw = 0.0
        self._prev_head_vel = 0.0

    def step(
        self,
        t: float,
        dt_s: float,
        head_yaw_deg: float = 0.0,
        breath_phase: float = 0.0,
        speech_emphasis: float = 0.0,
        locomotion_speed_m_s: float = 0.0,
        grasp_strength_R: float = 0.0,
    ) -> FullBodyNeuromusculoskeletalFrame:
        dt = max(dt_s, 1e-4)
        speed = float(np.clip(locomotion_speed_m_s, 0.0, 2.2))
        if speed > 0.05:
            step_freq_hz = 0.75 + 0.55 * speed
            self._gait_phase = (self._gait_phase + dt * step_freq_hz) % 1.0
        gait_rad = 2.0 * math.pi * self._gait_phase

        # Large head yaw (>22 deg) automatically recruits thoracic spine + subtle pelvis counter-follow
        thor_yaw = float(np.clip((head_yaw_deg - np.sign(head_yaw_deg) * 20.0) * 0.35, -18.0, 18.0)) if abs(head_yaw_deg) > 20.0 else head_yaw_deg * 0.08
        pelvis_yaw = thor_yaw * 0.35 + (math.sin(gait_rad) * 4.5 if speed > 0.05 else 0.0)
        thor_pitch = -1.2 * breath_phase + 0.6 * math.sin(t * 0.45)

        # Conversational hand gestures & walking arm swing
        walk_swing = math.sin(gait_rad) * 22.0 * min(1.0, speed / 1.2)
        gest_lift = 18.0 * float(np.clip(speech_emphasis, 0.0, 1.0))
        l_sh = 8.0 + walk_swing + gest_lift * 0.7
        r_sh = 8.0 - walk_swing + gest_lift + 25.0 * grasp_strength_R
        l_el = 18.0 + max(0.0, walk_swing * 0.6) + gest_lift * 1.4
        r_el = 18.0 + max(0.0, -walk_swing * 0.6) + gest_lift * 1.6 + 38.0 * grasp_strength_R

        def _make_hand(side: str, grasp: float) -> HandArticulationState:
            base = 0.22 + 0.68 * float(np.clip(grasp, 0.0, 1.0))
            curls = {
                f: (round(base * (0.85 + 0.04 * i), 3), round(base * (0.95 + 0.03 * i), 3), round(base * 0.75, 3))
                for i, f in enumerate(self.FINGERS)
            }
            return HandArticulationState(
                side=side,
                wrist_flex_deg=float(-8.0 * grasp + 4.0 * speech_emphasis),
                wrist_dev_deg=0.0,
                finger_curl=curls,
                grasp_contact_force_n=round(18.0 * grasp, 2),
                is_contacting_object=grasp > 0.35,
            )

        # Bipedal gait & postural balance sway
        l_hip = math.sin(gait_rad) * 26.0 * min(1.0, speed / 1.2)
        r_hip = -math.sin(gait_rad) * 26.0 * min(1.0, speed / 1.2)
        l_knee = 4.0 + max(0.0, -math.cos(gait_rad)) * 45.0 * min(1.0, speed / 1.2)
        r_knee = 4.0 + max(0.0, math.cos(gait_rad)) * 45.0 * min(1.0, speed / 1.2)
        sway_x = 0.012 * math.sin(t * 0.62) + (0.025 * math.cos(gait_rad) if speed > 0.05 else 0.0)
        com_z = 0.98 + (0.022 * abs(math.sin(gait_rad)) if speed > 0.05 else 0.004 * breath_phase)
        stability = float(np.clip(0.96 - 0.14 * min(1.0, speed / 1.5) - abs(sway_x) * 2.0, 0.45, 1.0))

        # Head angular acceleration -> Hair & Clothing physics drivers
        head_vel = (head_yaw_deg - self._prev_head_yaw) / dt
        head_acc = (head_vel - self._prev_head_vel) / dt
        self._prev_head_yaw = head_yaw_deg
        self._prev_head_vel = head_vel
        tang_accel = float(np.clip(math.radians(head_acc) * 0.11, -15.0, 15.0))

        return FullBodyNeuromusculoskeletalFrame(
            timestamp_s=t,
            thoracic_t1_t12_pitch_deg=thor_pitch,
            thoracic_t1_t12_yaw_deg=thor_yaw,
            lumbar_l1_l5_pitch_deg=thor_pitch * 0.55,
            pelvis_tilt_deg=1.5 * breath_phase,
            pelvis_yaw_deg=pelvis_yaw,
            left_shoulder_flex_deg=l_sh,
            right_shoulder_flex_deg=r_sh,
            left_elbow_flex_deg=l_el,
            right_elbow_flex_deg=r_el,
            left_hand=_make_hand("L", 0.0),
            right_hand=_make_hand("R", grasp_strength_R),
            left_hip_flex_deg=l_hip,
            right_hip_flex_deg=r_hip,
            left_knee_flex_deg=l_knee,
            right_knee_flex_deg=r_knee,
            left_ankle_pitch_deg=-0.35 * l_hip,
            right_ankle_pitch_deg=-0.35 * r_hip,
            com_offset_m=(sway_x, 0.0, com_z),
            balance_stability_margin=stability,
            gait_phase=self._gait_phase,
            locomotion_speed_m_s=speed,
            hair_root_accel_m_s2=(tang_accel, 0.0, 0.12 * breath_phase),
            cloth_shoulder_accel_m_s2=(tang_accel * 0.35, 0.0, 0.25 * breath_phase),
        )
