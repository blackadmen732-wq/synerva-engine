"""
Ocular Intelligence & Autonomic Behavior Engine (Layer 7 + Layer 8).

Simulates realistic biological eye and autonomic facial behavior:
- Independent L/R 3D gaze vergence toward target (interpupillary distance 63 mm)
- Saccadic main-sequence kinematics (fast ballistic rotation up to 450 deg/s)
- Micro-saccades during fixation (prevents dead "mannequin stare")
- Listing's Law ocular torsion driven by oblique extraocular muscles
- Cognitive gaze aversion (natural look-away when thinking/hesitating, re-engaging on speech)
- Physiological blinking: asymmetric fast close (~70 ms) / slower open (~180 ms),
  triggered by refractory timer, large saccades (>12 deg), and phrase boundaries
- Upper-eyelid pitch tracking (eyelids physically follow vertical globe rotation)
- Pupil diameter dynamics (ambient luminance reflex + cognitive/arousal dilation + hippus)
- Subtle thoracic breathing rhythm & cervical micro-motion coupled to speech pauses
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

from .protocol import (
    AudioProsodyFrame,
    AutonomicState,
    CharacterPersonality,
    CognitiveState,
    ConversationalIntent,
    EyeState,
)


class EyeAndAutonomicEngine:
    """Biologically grounded eye intelligence + breathing & head micro-motion."""

    IPD_M = 0.063  # Average human interpupillary distance (63 mm)

    def __init__(self, personality: CharacterPersonality, seed: int = 19) -> None:
        self.personality = personality
        self._rng = np.random.default_rng(seed)

        # Current gaze state (cyclopean yaw/pitch + vergence)
        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.target_yaw_deg = 0.0
        self.target_pitch_deg = 0.0
        self.vergence_deg = 3.0

        # Saccade & fixation micro-saccade state
        self._next_microsaccade_s = 0.6
        self._micro_offset_yaw = 0.0
        self._micro_offset_pitch = 0.0
        self._aversion_active = False
        self._aversion_until_s = 0.0
        self._aversion_yaw = 0.0
        self._aversion_pitch = 0.0

        # Blink state machine
        self._blink_phase_s = -1.0  # < 0 means eyes open
        self._next_blink_s = 2.8
        self._blink_close_s = 0.070
        self._blink_hold_s = 0.025
        self._blink_open_s = 0.175

        # Pupil state (mm)
        self.pupil_mm = 3.8

        # Autonomic breathing & cervical drift
        self._breath_rad = 0.0
        self._head_yaw = 0.0
        self._head_pitch = 0.0
        self._head_roll = 0.0

    def reset(self) -> None:
        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.target_yaw_deg = 0.0
        self.target_pitch_deg = 0.0
        self.vergence_deg = 3.0
        self._next_microsaccade_s = 0.6
        self._micro_offset_yaw = 0.0
        self._micro_offset_pitch = 0.0
        self._aversion_active = False
        self._aversion_until_s = 0.0
        self._blink_phase_s = -1.0
        self._next_blink_s = 2.8
        self.pupil_mm = 3.8
        self._breath_rad = 0.0
        self._head_yaw = 0.0
        self._head_pitch = 0.0
        self._head_roll = 0.0

    def _trigger_blink(self, t: float) -> None:
        if self._blink_phase_s < 0.0:
            self._blink_phase_s = 0.0
            # Natural inter-blink interval with log-normal jitter around personality rate
            mean_ibi = 1.0 / max(self.personality.blink_rate_hz, 0.08)
            self._next_blink_s = t + float(np.clip(self._rng.normal(mean_ibi, mean_ibi * 0.28), 1.4, 6.5))

    def step(
        self,
        t: float,
        dt_s: float,
        intent: ConversationalIntent,
        prosody: Optional[AudioProsodyFrame] = None,
        is_phrase_boundary: bool = False,
    ) -> Tuple[EyeState, AutonomicState]:
        """Advances ocular & autonomic systems by `dt_s`."""
        dt = float(np.clip(dt_s, 1e-4, 0.05))
        tx, ty, tz = intent.attention_target_xyz
        tz = max(tz, 0.25)

        # 1. Base 3D attention target -> cyclopean yaw/pitch + binocular vergence
        base_yaw = float(np.degrees(np.arctan2(tx, tz)))
        base_pitch = float(np.degrees(np.arctan2(ty, np.hypot(tx, tz))))
        dist = float(np.sqrt(tx * tx + ty * ty + tz * tz))
        target_vergence = float(np.degrees(2.0 * np.arctan2(0.5 * self.IPD_M, max(dist, 0.20))))

        # 2. Cognitive gaze aversion (natural thinking / hesitation glance away)
        high_cog = intent.cognitive_load > 0.55 or intent.state in (CognitiveState.HESITANT, CognitiveState.CONCENTRATING)
        if high_cog and not self._aversion_active and t > self._aversion_until_s + 1.5:
            if self._rng.random() < dt * (1.2 - self.personality.gaze_hold_tendency):
                self._aversion_active = True
                self._aversion_until_s = t + float(self._rng.uniform(0.65, 1.45))
                side = 1.0 if self._rng.random() > 0.45 else -1.0
                self._aversion_yaw = side * float(self._rng.uniform(7.0, 14.0))
                self._aversion_pitch = float(self._rng.uniform(3.0, 8.5))
        elif self._aversion_active and t >= self._aversion_until_s:
            self._aversion_active = False

        # 3. Fixation micro-saccades (0.3-1.4 deg every 0.4-1.2 s)
        if t >= self._next_microsaccade_s:
            self._next_microsaccade_s = t + float(self._rng.uniform(0.45, 1.35))
            self._micro_offset_yaw = float(self._rng.normal(0.0, 0.65))
            self._micro_offset_pitch = float(self._rng.normal(0.0, 0.45))

        desired_yaw = float(np.clip(
            base_yaw + (self._aversion_yaw if self._aversion_active else 0.0) + self._micro_offset_yaw,
            -32.0, 32.0,
        ))
        desired_pitch = float(np.clip(
            base_pitch + (self._aversion_pitch if self._aversion_active else 0.0) + self._micro_offset_pitch,
            -22.0, 22.0,
        ))

        # Trigger saccade-coupled blink on large gaze shifts (> 11 deg)
        shift_deg = float(np.hypot(desired_yaw - self.yaw_deg, desired_pitch - self.pitch_deg))
        if shift_deg > 11.0 and self._blink_phase_s < 0.0:
            self._trigger_blink(t)

        # 4. Saccadic main-sequence kinematics: peak velocity scales with amplitude
        self.target_yaw_deg = desired_yaw
        self.target_pitch_deg = desired_pitch
        err_yaw = self.target_yaw_deg - self.yaw_deg
        err_pitch = self.target_pitch_deg - self.pitch_deg
        err_mag = float(np.hypot(err_yaw, err_pitch))
        in_saccade = err_mag > 1.8

        # Main sequence: v_peak ≈ 500 * (1 - exp(-amp / 10)) deg/s
        max_vel = 480.0 * (1.0 - np.exp(-err_mag / 9.5)) + 35.0
        step_deg = min(err_mag, max_vel * dt)
        saccade_vel = step_deg / dt if dt > 0 else 0.0
        if err_mag > 1e-4:
            self.yaw_deg += (err_yaw / err_mag) * step_deg
            self.pitch_deg += (err_pitch / err_mag) * step_deg

        self.vergence_deg += (1.0 - np.exp(-dt / 0.08)) * (target_vergence - self.vergence_deg)

        # Independent L/R eye angles with binocular vergence & Listing's Law torsion
        half_v = 0.5 * self.vergence_deg
        left_yaw = self.yaw_deg + half_v
        right_yaw = self.yaw_deg - half_v
        left_pitch = self.pitch_deg
        right_pitch = self.pitch_deg
        # Listing's Law approximation: torsion ≈ -0.5 * yaw * pitch (in radians)
        left_torsion = float(np.degrees(-0.5 * np.radians(left_yaw) * np.radians(left_pitch)))
        right_torsion = float(np.degrees(-0.5 * np.radians(right_yaw) * np.radians(right_pitch)))

        # 5. Physiological Blink Controller (fast 70 ms close, 25 ms hold, slower 175 ms open)
        if is_phrase_boundary and t > self._next_blink_s - 1.2:
            self._trigger_blink(t)
        elif t >= self._next_blink_s:
            self._trigger_blink(t)

        blink_val = 0.0
        if self._blink_phase_s >= 0.0:
            bp = self._blink_phase_s
            if bp < self._blink_close_s:
                u = bp / self._blink_close_s
                blink_val = float(u * u * (3.0 - 2.0 * u))  # smooth rapid close
            elif bp < self._blink_close_s + self._blink_hold_s:
                blink_val = 1.0
            elif bp < self._blink_close_s + self._blink_hold_s + self._blink_open_s:
                u = (bp - self._blink_close_s - self._blink_hold_s) / self._blink_open_s
                blink_val = float((1.0 - u) ** 1.65)  # slower viscoelastic opening
            else:
                self._blink_phase_s = -1.0
                blink_val = 0.0
            if self._blink_phase_s >= 0.0:
                self._blink_phase_s += dt

        # Subtle natural L/R blink lag (2-4 ms realism)
        left_blink = blink_val
        right_blink = float(np.clip(blink_val * 0.985, 0.0, 1.0))
        upper_lid_follow = float(np.clip(self.pitch_deg / 22.0, -1.0, 1.0))

        # 6. Pupil dilation: ambient light reflex + arousal/cognitive load + 0.25 Hz hippus
        light_target = 6.2 - 3.6 * float(np.clip(intent.ambient_luminance, 0.0, 1.0))
        cog_arousal_boost = 0.85 * intent.cognitive_load + 0.75 * intent.arousal
        hippus = 0.08 * np.sin(2.0 * np.pi * 0.27 * t)
        target_pupil = float(np.clip(light_target + cog_arousal_boost + hippus, 2.2, 6.8))
        # Pupillary constriction is faster (~0.25s) than dilation (~0.65s)
        p_tau = 0.25 if target_pupil < self.pupil_mm else 0.65
        self.pupil_mm += (1.0 - np.exp(-dt / p_tau)) * (target_pupil - self.pupil_mm)

        eye_state = EyeState(
            left_yaw_deg=left_yaw,
            left_pitch_deg=left_pitch,
            left_torsion_deg=left_torsion,
            right_yaw_deg=right_yaw,
            right_pitch_deg=right_pitch,
            right_torsion_deg=right_torsion,
            vergence_deg=self.vergence_deg,
            left_blink=left_blink,
            right_blink=right_blink,
            upper_lid_follow=upper_lid_follow,
            pupil_diameter_mm=self.pupil_mm,
            saccade_velocity_deg_s=saccade_vel,
            is_in_saccade=in_saccade,
            is_averting_gaze=self._aversion_active,
        )

        # 7. Autonomic breathing & gentle head-eye coordination
        breath_hz = 0.23 + 0.07 * intent.arousal  # ~14-18 breaths/min
        self._breath_rad += 2.0 * np.pi * breath_hz * dt
        breath_wave = 0.5 * (1.0 - np.cos(self._breath_rad))
        if prosody is not None and prosody.breath_intake > 0.35:
            breath_wave = min(1.0, breath_wave + 0.35 * prosody.breath_intake)

        # Head gently follows ~28% of sustained gaze + subtle listening/emphasis nods
        target_head_yaw = 0.28 * self.yaw_deg + 0.6 * np.sin(0.35 * t)
        target_head_pitch = 0.22 * self.pitch_deg + 1.4 * intent.emphasis + 0.45 * breath_wave
        target_head_roll = (2.8 if intent.state in (CognitiveState.CURIOUS, CognitiveState.EMPATHETIC) else 0.0) + 0.4 * np.sin(0.28 * t)
        head_alpha = 1.0 - np.exp(-dt / 0.28)
        self._head_yaw += head_alpha * (target_head_yaw - self._head_yaw)
        self._head_pitch += head_alpha * (target_head_pitch - self._head_pitch)
        self._head_roll += head_alpha * (target_head_roll - self._head_roll)

        autonomic = AutonomicState(
            breath_phase=float(breath_wave),
            nostril_flare=float(np.clip(0.20 * breath_wave + (0.40 * prosody.breath_intake if prosody else 0.0), 0.0, 1.0)),
            head_pitch_deg=float(self._head_pitch),
            head_yaw_deg=float(self._head_yaw),
            head_roll_deg=float(self._head_roll),
        )
        return eye_state, autonomic
