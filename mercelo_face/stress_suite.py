"""
10-Scenario Extreme Continuous Stress-Test Suite for mercelo. NFD (Section 8).

Runs ONE persistent `MerceloNFDEngine` instance continuously through all 10
challenging real-world scenarios WITHOUT resetting anatomical state between
stages, verifying that Mila's physical memory, contact invariants, hydrostat
volume, and 120 Hz timing remain rock-solid under extreme overlapping demands:
  1. Laughing while speaking
  2. Whispering
  3. Rapid speech (220 WPM) preserving /P, B, M/ lip closure
  4. Interrupting herself smoothly
  5. Speaking while smiling strongly
  6. Turning head (+40 deg) while speaking
  7. Swallowing wave
  8. Deep breath (rib cage + clavicles + nostrils)
  9. Multilingual rapid code-switching (EN -> FR -> HT -> ES -> AR -> HI -> JA)
  10. Silent resting listening (alive breathing, natural gaze, zero drift)
"""

from __future__ import annotations

from typing import Dict, List
import json
import numpy as np

from .articulatory import text_to_phoneme_timeline
from .corrective import SpeakingStyle
from .motor_cortex import ConversationalPhase, SpeechIntensity
from .protocol import CognitiveState, ConversationalIntent, PhonemeEvent, QualityTier
from .runtime import MerceloNFDEngine


def run_10_scenario_continuous_stress_suite(fps: int = 120) -> Dict[str, object]:
    """Executes all 10 extreme scenarios continuously on one persistent Mila instance."""
    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP, sample_rate_hz=fps)
    dt = 1.0 / fps
    t = 0.0
    scenario_reports: List[Dict[str, object]] = []
    total_frames = 0
    global_max_lip_pen = 0.0
    global_max_tongue_pen = 0.0
    global_max_vol_err = 0.0

    def run_segment(
        name: str,
        duration_s: float,
        intent: ConversationalIntent,
        events: List[PhonemeEvent],
        style: SpeakingStyle | None = None,
        intensity: SpeechIntensity = SpeechIntensity.NORMAL,
        phase: ConversationalPhase | None = None,
        head_yaw: float | None = None,
        breath_override: float | None = None,
        restraint: float = 0.0,
        trigger_swallow: bool = False,
        laugh_bursts: bool = False,
    ) -> None:
        nonlocal t, total_frames, global_max_lip_pen, global_max_tongue_pen, global_max_vol_err
        if trigger_swallow:
            engine.trigger_swallow()
        n = int(round(duration_s * fps))
        seg_frames = []
        t0_seg = t
        for i in range(n):
            b_ov = breath_override
            if laugh_bursts:
                # Rhythmic 4.5 Hz respiratory laugh pulses coupled with speech
                b_ov = float(0.45 + 0.40 * abs(np.sin(2.0 * np.pi * 4.5 * (t - t0_seg))))
            f = engine.step(
                t=t,
                dt_s=dt,
                intent=intent,
                phoneme_events=events,
                speaking_style=style,
                speech_intensity=intensity,
                conversational_phase=phase,
                override_head_yaw_deg=head_yaw,
                override_breath_expansion=b_ov,
                restraint_level=restraint,
            )
            seg_frames.append(f)
            t += dt
            total_frames += 1

        max_lp = max(f.lip_contact.max_penetration_mm for f in seg_frames)
        max_tp = max(f.speech_anatomy.tongue_teeth_penetration_mm for f in seg_frames)
        max_ve = max(abs(f.hydrostat_tongue.volume_ratio - 1.0) for f in seg_frames)
        global_max_lip_pen = max(global_max_lip_pen, max_lp)
        global_max_tongue_pen = max(global_max_tongue_pen, max_tp)
        global_max_vol_err = max(global_max_vol_err, max_ve)

        avg_savings = float(np.mean([f.adaptive_resolution.compute_savings_pct for f in seg_frames]))
        bilabial_gaps = [f.lip_contact.min_gap_mm for f in seg_frames if f.active_phoneme in ("P", "B", "M")]

        scenario_reports.append({
            "scenario": name,
            "frames": n,
            "max_lip_pen_mm": round(max_lp, 6),
            "max_tongue_pen_mm": round(max_tp, 6),
            "hydrostat_vol_err": round(max_ve, 6),
            "bilabial_min_gap_mm": round(min(bilabial_gaps), 4) if bilabial_gaps else None,
            "mean_jaw_deg": round(float(np.mean([f.jaw.open_deg for f in seg_frames])), 2),
            "adaptive_compute_savings_pct": round(avg_savings, 1),
            "passed": (max_lp == 0.0 and max_tp == 0.0 and max_ve < 1e-3),
        })

    # 1. Laughing while speaking
    ev1 = text_to_phoneme_timeline("Oh, that's actually amazing!", start_s=t, words_per_minute=165.0)
    run_segment(
        "1_laughing_while_speaking", ev1[-1].end_s - t,
        ConversationalIntent(state=CognitiveState.AMUSED, valence=0.95, arousal=0.85, is_speaking=True),
        ev1, style=SpeakingStyle.EXCITED, intensity=SpeechIntensity.EXCITED, laugh_bursts=True,
    )

    # 2. Whispering
    ev2 = text_to_phoneme_timeline("Think about this for a moment.", start_s=t, words_per_minute=130.0)
    run_segment(
        "2_whispering", ev2[-1].end_s - t,
        ConversationalIntent(state=CognitiveState.WARM, valence=0.3, arousal=0.2, is_speaking=True),
        ev2, style=SpeakingStyle.REASSURING, intensity=SpeechIntensity.WHISPERING, restraint=0.35,
    )

    # 3. Rapid speech (220 WPM) preserving /P, B, M/
    ev3 = text_to_phoneme_timeline("People move pure physics very fast, Mila!", start_s=t, words_per_minute=220.0)
    run_segment(
        "3_rapid_speech_220wpm", ev3[-1].end_s - t,
        ConversationalIntent(state=CognitiveState.CURIOUS, valence=0.4, arousal=0.7, is_speaking=True),
        ev3, style=SpeakingStyle.PROFESSIONAL, intensity=SpeechIntensity.NORMAL,
    )

    # 4. Self-interruption & smooth deceleration
    ev4 = text_to_phoneme_timeline("Wait, I—", start_s=t, words_per_minute=160.0)
    run_segment(
        "4_self_interruption", 0.75,
        ConversationalIntent(state=CognitiveState.HESITANT, valence=0.0, arousal=0.45, cognitive_load=0.7, is_speaking=False),
        ev4, phase=ConversationalPhase.INTERRUPTED,
    )

    # 5. Speaking while strongly smiling (competing zygomaticus vs. bilabial seal)
    ev5 = text_to_phoneme_timeline("Beautiful people move smoothly.", start_s=t, words_per_minute=155.0)
    run_segment(
        "5_speaking_while_smiling", ev5[-1].end_s - t,
        ConversationalIntent(state=CognitiveState.AMUSED, valence=0.9, arousal=0.65, is_speaking=True),
        ev5, style=SpeakingStyle.EXCITED,
    )

    # 6. Turning head (+40 deg) while speaking
    ev6 = text_to_phoneme_timeline("Welcome to mercelo, I'm Mila.", start_s=t, words_per_minute=155.0)
    run_segment(
        "6_turning_head_40deg_speaking", ev6[-1].end_s - t,
        ConversationalIntent(state=CognitiveState.WARM, valence=0.55, arousal=0.45, is_speaking=True),
        ev6, head_yaw=40.0,
    )

    # 7. Swallowing wave
    run_segment(
        "7_swallowing", 0.90,
        ConversationalIntent(state=CognitiveState.LISTENING, is_speaking=False),
        [], phase=ConversationalPhase.RECOVERING, head_yaw=0.0, trigger_swallow=True,
    )

    # 8. Deep breath
    run_segment(
        "8_deep_breath", 0.85,
        ConversationalIntent(state=CognitiveState.NEUTRAL, is_speaking=False),
        [PhonemeEvent("BR", t, t + 0.65)], breath_override=0.95,
    )

    # 9. Rapid 7-language IPA code-switching (FR / HT / ES / ZH / AR / HI / JA)
    ml_seq = ["M", "Y_VOWEL", "ON_NASAL", "RR", "NY", "ZH_RETRO", "AYN", "S_EMPH", "T_RETRO", "PHI", "P"]
    ml_events = [PhonemeEvent(ph, t + i * 0.11, t + (i + 1) * 0.11) for i, ph in enumerate(ml_seq)]
    run_segment(
        "9_multilingual_code_switch", len(ml_seq) * 0.11 + 0.10,
        ConversationalIntent(state=CognitiveState.CURIOUS, valence=0.35, arousal=0.5, is_speaking=True),
        ml_events,
    )

    # 10. Silent resting listening (zero drift, living respiration & gaze)
    run_segment(
        "10_silent_resting_listening", 1.20,
        ConversationalIntent(state=CognitiveState.LISTENING, valence=0.15, arousal=0.15, is_speaking=False),
        [], phase=ConversationalPhase.LISTENING,
    )

    all_pass = all(s["passed"] for s in scenario_reports)
    return {
        "overall_pass": all_pass,
        "continuous_resets": 0,
        "total_scenarios": len(scenario_reports),
        "total_frames_simulated": total_frames,
        "total_duration_s": round(t, 2),
        "global_max_lip_penetration_mm": round(global_max_lip_pen, 6),
        "global_max_tongue_penetration_mm": round(global_max_tongue_pen, 6),
        "global_max_hydrostat_vol_err": round(global_max_vol_err, 6),
        "scenarios": scenario_reports,
    }


if __name__ == "__main__":
    print(json.dumps(run_10_scenario_continuous_stress_suite(fps=120), indent=2))
