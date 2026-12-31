"""Comprehensive verification suite for the mercelo. NFD Facial Animation Engine."""

from __future__ import annotations

import numpy as np
import pytest

from mercelo_face import (
    ARKIT_52_NAMES,
    ARKit52ToMuscleLifter,
    CharacterPersonality,
    CognitiveState,
    ConversationalIntent,
    MerceloNFDEngine,
    NUM_MUSCLES,
    QualityTier,
    elevenlabs_alignment_to_phonemes,
    run_controlled_benchmark,
    text_to_phoneme_timeline,
)


def test_7_layer_anatomy_counts_and_rig_controls():
    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP)
    frame = engine.step(t=0.0, dt_s=1.0 / 120.0)
    assert NUM_MUSCLES == 52
    assert len(frame.muscle_activations) == 52
    assert len(frame.fat_displacements) == 10
    assert len(frame.rig_controls) == 249
    assert len(frame.arkit_compat_52) == 52
    assert set(frame.arkit_compat_52.keys()) == set(ARKIT_52_NAMES)


def test_automatic_chain_reaction_from_single_muscle():
    """
    Core NFD invariant: manually activating ONLY zygomaticus_major_L must
    automatically propagate forces into orbicularis_oculi_orbital_L,
    malar/nasolabial fat compartments, and crowsfeet/nasolabial wrinkles.
    """
    engine = MerceloNFDEngine(
        personality=CharacterPersonality(warmth_baseline=0.0, expressiveness=0.0, micro_expression_sensitivity=0.0),
        tier=QualityTier.CINEMATIC,
    )
    frame = None
    for i in range(60):
        frame = engine.step(
            t=i / 120.0,
            dt_s=1.0 / 120.0,
            manual_muscle_overrides={"zygomaticus_major_L": 0.90},
        )
    assert frame is not None
    # Active muscle contracted
    assert frame.muscle_activations["zygomaticus_major_L"] > 0.75
    # Automatic neural/fascia chain reaction: eye corner orbicularis recruited
    assert frame.muscle_activations["orbicularis_oculi_orbital_L"] > 0.25
    # Automatic Layer 5 mechanical force propagation into left cheek fat pads
    assert frame.fat_displacements["malar_medial_fat_L"] > 0.15
    assert frame.fat_displacements["nasolabial_fat_L"] > 0.15
    # Right side stays minimal compared to left
    assert frame.fat_displacements["malar_medial_fat_L"] > frame.fat_displacements["malar_medial_fat_R"] * 3.0
    # Automatic Layer 7 strain-driven epidermis wrinkles
    assert frame.wrinkle_strain_maps["nasolabial_L"] > 0.35
    assert frame.wrinkle_strain_maps["crowsfeet_L"] > 0.20


@pytest.mark.parametrize("tier", [QualityTier.MOBILE, QualityTier.DESKTOP, QualityTier.CINEMATIC])
def test_zero_lip_interpenetration_across_all_tiers(tier: QualityTier):
    """Hard physics invariant: target lip penetration = 0.000 mm across every frame & tier."""
    engine = MerceloNFDEngine(tier=tier, sample_rate_hz=120)
    frames = engine.simulate_utterance(
        "Oh, that's beautiful! People move very fast with pure physics.",
        intent=ConversationalIntent(state=CognitiveState.AMUSED, valence=0.8, arousal=0.7, is_speaking=True),
    )
    assert len(frames) > 100
    max_pen = max(f.lip_contact.max_penetration_mm for f in frames)
    assert max_pen == 0.0, f"Detected lip interpenetration of {max_pen} mm in {tier.value} tier"

    # Bilabials (/P, B, M/) must achieve tight closure
    bilabial_gaps = [f.lip_contact.min_gap_mm for f in frames if f.active_phoneme in ("P", "B", "M")]
    assert len(bilabial_gaps) > 10
    assert float(np.percentile(bilabial_gaps, 50)) < 0.25


def test_elevenlabs_alignment_adapter_and_coarticulation():
    chars = list("Mila!")
    starts = [0.0, 0.06, 0.12, 0.18, 0.24]
    ends = [0.06, 0.12, 0.18, 0.24, 0.34]
    events = elevenlabs_alignment_to_phonemes(chars, starts, ends)
    phonemes = [e.phoneme for e in events]
    assert "M" in phonemes and "IY" in phonemes and "L" in phonemes and "BR" in phonemes


def test_nvidia_a2f_52_arkit_lifter_and_fusion():
    a2f_mock = {
        "jawOpen": 0.45,
        "mouthSmileLeft": 0.72,
        "mouthSmileRight": 0.68,
        "browInnerUp": 0.40,
        "mouthPucker": 0.30,
    }
    lifted = ARKit52ToMuscleLifter.lift(a2f_mock)
    assert lifted["jaw_open_deg"] > 10.0
    assert float(np.max(lifted["muscles"])) > 0.65

    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP, a2f_blend_weight=0.5)
    frame = engine.step(t=0.05, dt_s=1.0 / 120.0, a2f_base_arkit_52=a2f_mock)
    assert frame.lip_contact.max_penetration_mm == 0.0
    assert frame.jaw.open_deg > 3.0


def test_eye_intelligence_vergence_blink_and_pupil():
    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP)
    dark_intent = ConversationalIntent(
        state=CognitiveState.CURIOUS,
        attention_target_xyz=(0.25, 0.10, 0.8),
        ambient_luminance=0.1,
        cognitive_load=0.8,
    )
    bright_intent = ConversationalIntent(
        state=CognitiveState.NEUTRAL,
        attention_target_xyz=(0.0, 0.0, 2.0),
        ambient_luminance=0.95,
        cognitive_load=0.1,
    )
    for i in range(180):
        f_dark = engine.step(t=i / 120.0, dt_s=1.0 / 120.0, intent=dark_intent)
    for i in range(180, 420):
        f_bright = engine.step(t=i / 120.0, dt_s=1.0 / 120.0, intent=bright_intent)

    # Near target has larger binocular vergence than far target; dark+cogload dilates pupil
    assert f_dark.eyes.vergence_deg > f_bright.eyes.vergence_deg
    assert f_dark.eyes.pupil_diameter_mm > f_bright.eyes.pupil_diameter_mm + 0.8


def test_controlled_benchmark_and_4000_expression_validation():
    report = run_controlled_benchmark(fps=120)
    assert report["expression_space_validation"]["validated_distinct_expressions"] >= 4000
    nfd_tiers = [m for m in report["metrics"] if m["tier"] in ("mobile", "desktop", "cinematic")]
    assert len(nfd_tiers) == 3
    for row in nfd_tiers:
        assert row["max_lip_penetration_mm"] == 0.0
        assert row["rig_controls_count"] >= 200
        assert row["bilabial_mean_gap_mm"] < 0.35


def test_phase2_cervical_head_right_turn_scm_and_c1_c7_distribution():
    """
    Turning Mila's head RIGHT (+35 deg) must:
    - Contract LEFT sternocleidomastoid (contralateral rotator)
    - Stretch RIGHT sternocleidomastoid
    - Distribute ~50% of neck yaw across C1-C2 (atlanto-axial joint)
    - Automatically recruit shoulder yaw follow
    - Compress right neck skin and stretch left neck skin
    """
    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP)
    frame = None
    for i in range(180):
        frame = engine.step(t=i / 120.0, dt_s=1.0 / 120.0, override_head_yaw_deg=35.0)
    assert frame is not None and frame.upper_body is not None
    cerv = frame.upper_body.cervical
    ub = frame.upper_body.upper_body

    assert cerv.total_yaw_deg > 30.0
    assert cerv.scm_left_contract > 0.35
    assert cerv.scm_right_stretch > 0.30
    assert cerv.scm_left_contract > cerv.scm_right_contract * 3.0
    assert cerv.neck_skin_compress_R > cerv.neck_skin_compress_L
    assert cerv.neck_skin_stretch_L > cerv.neck_skin_stretch_R
    assert ub.shoulder_yaw_deg > 4.0

    # Verify C1+C2 carries ~50% of total cervical rotation
    c1_c2 = cerv.vertebra_yaw_deg[0] + cerv.vertebra_yaw_deg[1]
    c_total = sum(cerv.vertebra_yaw_deg)
    assert 0.45 <= (c1_c2 / max(c_total, 1e-6)) <= 0.55


def test_phase3_swallowing_and_respiratory_rib_expansion():
    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP)
    engine.trigger_swallow()
    max_larynx = 0.0
    max_rib = 0.0
    for i in range(120):
        f = engine.step(t=i / 120.0, dt_s=1.0 / 120.0, override_breath_expansion=0.92)
        max_larynx = max(max_larynx, f.upper_body.cervical.larynx_height_mm)
        max_rib = max(max_rib, f.upper_body.upper_body.rib_cage_expansion_mm)
    assert max_larynx > 10.0
    assert max_rib > 12.0


def test_material_editor_sensitivity_and_distributed_orbicularis():
    from mercelo_face import TissueMaterialParams

    eng_supple = MerceloNFDEngine(materials=TissueMaterialParams(skin_elasticity=0.95, fat_volume_factor=0.25))
    eng_stiff = MerceloNFDEngine(materials=TissueMaterialParams(skin_elasticity=0.20, fat_volume_factor=0.90))
    for i in range(60):
        f1 = eng_supple.step(t=i / 120.0, dt_s=1.0 / 120.0, manual_muscle_overrides={"zygomaticus_major_L": 0.85})
        f2 = eng_stiff.step(t=i / 120.0, dt_s=1.0 / 120.0, manual_muscle_overrides={"zygomaticus_major_L": 0.85})

    assert f2.fat_displacements["malar_medial_fat_L"] > f1.fat_displacements["malar_medial_fat_L"]
    assert f2.wrinkle_strain_maps["nasolabial_L"] > f1.wrinkle_strain_maps["nasolabial_L"]
    assert len(f2.upper_body.micro_realism.orbicularis_oris_8zones) == 8


def test_research_to_mobile_neural_distillation():
    from mercelo_face import distill_research_physics_to_mobile

    rep = distill_research_physics_to_mobile(hidden_dim=96)
    assert rep.training_frames > 500
    assert rep.model_size_fp16_kb < 30.0
    assert rep.fat_pad_rmse < 0.05
    assert rep.wrinkle_rmse < 0.05
    assert rep.lip_gap_rmse_mm < 0.60
    assert rep.speedup_factor > 10.0


def test_internal_speech_anatomy_velum_tongue_and_rigid_teeth():
    from mercelo_face import PhonemeEvent

    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP)
    # Nasal /M/ should open soft palate (velum); oral stop /P/ should seal velum; /TH/ activates genioglossus
    events = [
        PhonemeEvent("M", 0.0, 0.25),
        PhonemeEvent("P", 0.25, 0.50),
        PhonemeEvent("TH", 0.50, 0.80),
    ]
    velum_M, velum_P, genio_TH = 0.0, 1.0, 0.0
    for i in range(96):
        f = engine.step(t=i / 120.0, dt_s=1.0 / 120.0, phoneme_events=events)
        sa = f.speech_anatomy
        assert sa is not None
        assert sa.teeth_rigid_distortion == 0.0
        assert sa.tongue_teeth_penetration_mm == 0.0
        if 0.15 <= f.timestamp_s <= 0.24:
            velum_M = max(velum_M, sa.velum_nasal_opening)
        if 0.40 <= f.timestamp_s <= 0.49:
            velum_P = min(velum_P, sa.velum_nasal_opening)
        if 0.60 <= f.timestamp_s <= 0.78:
            genio_TH = max(genio_TH, sa.tongue_extrinsic_genioglossus)

    assert velum_M > 0.75, f"Expected velum open on nasal /M/, got {velum_M}"
    assert velum_P < 0.15, f"Expected velum sealed on oral stop /P/, got {velum_P}"
    assert genio_TH > 0.40, f"Expected genioglossus protrusion on /TH/, got {genio_TH}"


def test_elevenlabs_all_three_schemas_including_v3_v4_chunk_rebase():
    from mercelo_face import ElevenLabsStreamAligner

    # 1. REST /with-timestamps (seconds)
    al_rest = ElevenLabsStreamAligner()
    ev1 = al_rest.ingest_payload({
        "normalized_alignment": {
            "characters": list("Mila"),
            "character_start_times_seconds": [0.0, 0.05, 0.10, 0.15],
            "character_end_times_seconds": [0.05, 0.10, 0.15, 0.22],
        }
    })
    assert len(ev1) >= 4 and ev1[-1].end_s == pytest.approx(0.22)

    # 2. Realtime TTS WebSocket (camelCase monotonic ms)
    al_ws = ElevenLabsStreamAligner()
    ev2 = al_ws.ingest_payload({
        "alignment": {
            "chars": list("Wait"),
            "charStartTimesMs": [0, 60, 120, 180],
            "charDurationsMs": [60, 60, 60, 70],
        }
    })
    assert len(ev2) >= 3 and ev2[-1].end_s == pytest.approx(0.25)

    # 3. Eleven v3/v4 Dialogue WebSocket (snake_case chunk-relative ms restarting at 0!)
    al_dlg = ElevenLabsStreamAligner()
    al_dlg.ingest_payload({
        "alignment": {
            "chars": list("Wait "),
            "char_start_times_ms": [0, 50, 100, 150, 200],
            "char_durations_ms": [50, 50, 50, 50, 100],
        }
    })
    ev_chunk2 = al_dlg.ingest_payload({
        "alignment": {
            "chars": list("Mila"),
            "char_start_times_ms": [0, 60, 120, 180],  # Restarts at 0!
            "char_durations_ms": [60, 60, 60, 80],
        }
    })
    # Must be strictly monotonic — chunk 2 starts at >= 0.30s, never jumping backward to 0!
    assert ev_chunk2[0].start_s >= 0.299
    assert ev_chunk2[-1].end_s == pytest.approx(0.56)


def test_automatic_anatomical_quality_inspector_all_8_gates():
    from mercelo_face import run_full_quality_audit

    audit = run_full_quality_audit()
    assert len(audit["gates"]) == 8
    assert audit["overall_pass"] is True, f"Failed QA gates: {[g for g in audit['gates'] if not g['passed']]}"
    assert audit["flagged_frame_count"] == 0
    assert len(audit["uncanny_valley_12_points"]) == 12
    assert all(audit["uncanny_valley_12_points"].values())


def test_predictive_pre_speech_preparation_before_sound_starts():
    """Mila must inhale, flare nostrils, and pre-unlock jaw BEFORE the first audible phoneme."""
    from mercelo_face import PhonemeEvent

    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP)
    events = [PhonemeEvent("OW", 0.25, 0.50)]
    prep_frames = [engine.step(t=i / 120.0, dt_s=1.0 / 120.0, phoneme_events=events) for i in range(28)]

    assert any(f.continuum_dynamics.predictive_prep_active for f in prep_frames)
    late_prep = prep_frames[-1]  # t ≈ 0.225s, still BEFORE OW starts at 0.25s!
    assert late_prep.jaw.open_deg > 1.5
    assert late_prep.muscle_activations["nasalis_alar_L"] > 0.10
    assert late_prep.upper_body.upper_body.rib_cage_expansion_mm > 6.0


def test_muscular_hydrostat_constant_volume_and_j_curl_lips():
    from mercelo_face import PhonemeEvent

    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP)
    events = [PhonemeEvent("OW", 0.0, 0.25), PhonemeEvent("P", 0.25, 0.50), PhonemeEvent("TH", 0.50, 0.75)]
    angle_ow, angle_p = 0.0, 180.0
    for i in range(90):
        f = engine.step(t=i / 120.0, dt_s=1.0 / 120.0, phoneme_events=events)
        # Muscular hydrostat constant volume invariant: lambda_L * lambda_W * lambda_H == 1.0
        assert abs(f.hydrostat_tongue.volume_ratio - 1.0) < 1e-4
        assert len(f.regional_skin_stress_kpa) == 6
        if 0.12 <= f.timestamp_s <= 0.23:
            angle_ow = max(angle_ow, f.sagittal_lips.orbicularis_oris_angle_deg)
        if 0.35 <= f.timestamp_s <= 0.48:
            angle_p = min(angle_p, f.sagittal_lips.orbicularis_oris_angle_deg)
    # J-curl angle opens/everts on rounded /OW/ and curls inward on sealed /P/
    assert angle_ow > angle_p + 12.0


def test_proprioception_physical_memory_and_speech_intensities():
    from mercelo_face import ConversationalPhase, PHONEME_TARGETS, SpeechIntensity

    # Verify all 8-language IPA extensions are registered
    for ph in ("AN_NASAL", "ON_NASAL", "ZH_RETRO", "AYN", "S_EMPH", "T_RETRO", "RR", "PHI", "Y_VOWEL"):
        assert ph in PHONEME_TARGETS

    # Verify SpeechIntensity scaling (WHISPERING < NORMAL < SHOUTING) on identical sentence
    intent = ConversationalIntent(state=CognitiveState.WARM, valence=0.4, arousal=0.5, is_speaking=True)
    eng_w = MerceloNFDEngine()
    eng_s = MerceloNFDEngine()
    f_whisper = eng_w.simulate_utterance("Oh, that's beautiful!", intent=intent, speech_intensity=SpeechIntensity.WHISPERING)
    f_shout = eng_s.simulate_utterance("Oh, that's beautiful!", intent=intent, speech_intensity=SpeechIntensity.SHOUTING)
    assert float(np.mean([f.jaw.open_deg for f in f_shout])) > float(np.mean([f.jaw.open_deg for f in f_whisper])) * 2.0
    assert float(np.mean([f.muscle_activations["platysma_tension"] for f in f_shout])) > float(np.mean([f.muscle_activations["platysma_tension"] for f in f_whisper]))

    # Verify Physical Memory carries residual tension smoothly across smile -> interrupted -> recovering
    eng_m = MerceloNFDEngine()
    for i in range(40):
        eng_m.step(t=i / 120.0, dt_s=1.0 / 120.0, intent=ConversationalIntent(state=CognitiveState.AMUSED, valence=0.9, arousal=0.8), conversational_phase=ConversationalPhase.SPEAKING)
    f_rec = eng_m.step(t=41 / 120.0, dt_s=1.0 / 120.0, intent=ConversationalIntent(state=CognitiveState.NEUTRAL), conversational_phase=ConversationalPhase.RECOVERING)
    assert len(f_rec.muscle_identities) == 52
    assert f_rec.continuum_dynamics.physical_memory_residual_tension > 0.05
    assert f_rec.muscle_activations["zygomaticus_major_L"] > 0.15


def test_bidirectional_inverse_biomechanics_recovery_and_verification():
    from mercelo_face import InverseBiomechanicsSolver

    solver = InverseBiomechanicsSolver()
    # Ground-truth human recording: genuine asymmetric smile + slight brow lift + jaw open
    observed = {
        "mouthSmileLeft": 0.78,
        "mouthSmileRight": 0.66,
        "cheekSquintLeft": 0.42,
        "cheekSquintRight": 0.36,
        "browInnerUp": 0.35,
        "jawOpen": 0.28,
    }
    res = solver.estimate_muscles(
        observed_arkit_52=observed,
        emg_priors={"zygomaticus_major_L": 0.75},
        mask_observed_only=True,
    )
    assert res.observation_rmse < 0.03
    assert res.estimated_muscles["zygomaticus_major_L"] > 0.55
    assert res.estimated_muscles["zygomaticus_major_L"] > res.estimated_muscles["zygomaticus_major_R"]
    assert res.estimated_muscles["digastric_jaw_open"] > 0.18
    # Opposing frown muscle remains suppressed by anatomical antagonism regularization
    assert res.estimated_muscles["depressor_anguli_oris_L"] < 0.12


def test_tactile_self_correction_cocontraction_adaptive_res_and_db():
    from mercelo_face import ScientificAnatomicalDatabase

    db = ScientificAnatomicalDatabase()
    summary = db.summary()
    assert summary["region_count"] == 9
    assert summary["constitutive_tissue_types"] == 9
    assert summary["muscle_count"] == 52

    engine = MerceloNFDEngine(tier=QualityTier.DESKTOP)
    # Test restrained tension (internal effort > visible motion) + head turn allocating HIGH to neck
    f = engine.step(
        t=0.5,
        dt_s=1.0 / 120.0,
        intent=ConversationalIntent(state=CognitiveState.AMUSED, valence=0.8, arousal=0.7),
        override_head_yaw_deg=35.0,
        restraint_level=0.70,
    )
    assert f.sensory_touch is not None
    assert f.effort_cocontraction.internal_muscle_effort > f.effort_cocontraction.visible_motion_norm
    assert f.effort_cocontraction.restrained_tension_ratio > 0.25
    assert len(f.adaptive_resolution.region_levels) == 9
    assert f.adaptive_resolution.compute_savings_pct > 15.0
    assert f.renderer_coupling is not None
    assert 0.0 <= f.renderer_coupling.cupids_bow_sharpness <= 1.0


def test_10_scenario_continuous_extreme_stress_suite():
    from mercelo_face import run_10_scenario_continuous_stress_suite

    report = run_10_scenario_continuous_stress_suite(fps=120)
    assert report["overall_pass"] is True
    assert report["continuous_resets"] == 0
    assert report["total_scenarios"] == 10
    assert report["global_max_lip_penetration_mm"] == 0.0
    assert report["global_max_tongue_penetration_mm"] == 0.0
    assert report["global_max_hydrostat_vol_err"] < 1e-3


def test_complete_ocular_anatomy_14_structures_and_7_blink_behaviors():
    from mercelo_face import BlinkBehavior, CompleteOcularAnatomyController, GazeTarget

    ctrl = CompleteOcularAnatomyController(ipd_m=0.063, resting_aperture_mm=10.5)

    # 1. Sherrington reciprocal innervation on rightward saccade (unclipped inside 32-deg eye range)
    right_target = GazeTarget("co_star", "character", (0.50, 0.0, 1.1))
    for i in range(15):
        s_right = ctrl.step(t=i * 0.016, dt_s=0.016, gaze_target=right_target)
    assert s_right.left.medial_rectus > s_right.left.lateral_rectus
    assert s_right.right.lateral_rectus > s_right.right.medial_rectus
    assert s_right.vergence_deg > 1.5
    assert s_right.coordinated_head_follow_deg[0] > 5.0

    # 2. Smooth pursuit mode on moving object
    moving_target = GazeTarget("ball", "object", (0.12, 0.02, 1.4), velocity_xyz=(0.45, 0.0, 0.0))
    for i in range(25):
        s_pursuit = ctrl.step(t=0.5 + i * 0.016, dt_s=0.016, gaze_target=moving_target)
    assert s_pursuit.gaze_mode == "smooth_pursuit"

    # 3. Normal blink vs Forceful closure — distinct surrounding muscle & passive cascades
    s_norm = ctrl.step(t=1.0, dt_s=0.016, requested_behavior=BlinkBehavior.NORMAL_BLINK, requested_intensity=0.95)
    s_force = ctrl.step(t=1.1, dt_s=0.016, requested_behavior=BlinkBehavior.FORCEFUL_CLOSURE, requested_intensity=0.95)
    assert s_force.left.orbicularis_oculi_orbital > s_norm.left.orbicularis_oculi_orbital + 0.5
    assert s_force.left.orbital_fat_compression_mm > s_norm.left.orbital_fat_compression_mm
    assert s_force.passive_tissue_loads.get("auricular_passive_shift", 0.0) > 0.1
    assert s_force.active_neighbor_muscles.get("corrugator_supercilii_L", 0.0) > 0.4

    # 4. Asymmetric Left Wink
    s_wink = ctrl.step(t=1.2, dt_s=0.016, requested_behavior=BlinkBehavior.WINK_LEFT, requested_intensity=0.95)
    assert s_wink.left.upper_lid_closure > 0.85
    assert s_wink.right.upper_lid_closure < 0.25

    # 5. Bright sunlight automatic photic squint + pupil constriction
    for i in range(20):
        s_sun = ctrl.step(t=1.5 + i * 0.02, dt_s=0.02, ambient_luminance=0.96, sunlight_glare=0.88)
    assert s_sun.active_blink_behavior == BlinkBehavior.SQUINT
    assert s_sun.left.pupil_diameter_mm < 3.0
    assert s_sun.left.palpebral_aperture_mm < 7.5

    # 6. Downward gaze eyelid tracking
    down_target = GazeTarget("floor_prop", "object", (0.0, -0.65, 1.2))
    for i in range(20):
        s_down = ctrl.step(t=2.0 + i * 0.02, dt_s=0.02, gaze_target=down_target)
    assert s_down.active_blink_behavior == BlinkBehavior.DOWNWARD_GAZE_FOLLOW
    assert s_down.left.upper_lid_closure > 0.35

    # 7. Startle wide-eyed sympathetic Muller's + levator retraction vs protective slam
    s_wide = ctrl.step(t=2.6, dt_s=0.016, requested_behavior=BlinkBehavior.STARTLE_WIDE, requested_intensity=0.95)
    s_prot = ctrl.step(t=2.7, dt_s=0.016, requested_behavior=BlinkBehavior.STARTLE_PROTECTIVE, requested_intensity=0.95)
    assert s_wide.left.superior_tarsal_muscle > 0.85
    assert s_wide.left.palpebral_aperture_mm > s_prot.left.palpebral_aperture_mm + 6.0


def test_connected_ear_scalp_and_anatomical_connection_graph():
    from mercelo_face import AnatomicalConnectionGraph

    graph = AnatomicalConnectionGraph()
    meta = graph.to_dict()
    assert meta["node_count"] >= 30
    assert meta["edge_count"] >= 40

    # Forceful squint + brow raise + jaw clench propagates across temple, galea, occipitalis & ears
    muscles = {
        "orbicularis_oculi_orbital_L": 0.92,
        "orbicularis_oculi_orbital_R": 0.90,
        "frontalis_medial_L": 0.65,
        "frontalis_medial_R": 0.65,
        "temporalis_clench": 0.70,
    }
    subtle = graph.propagate(muscles, ear_mobility_gain=0.18)
    mobile = graph.propagate(muscles, ear_mobility_gain=0.45)

    # Clear separation of active neural synergy vs passive fascia/galea force
    assert subtle.active_node_forces["corrugator_L"] > 0.2
    assert subtle.passive_node_forces["crowsfeet_skin_L"] > 0.5
    assert subtle.epicranial_aponeurosis_tension > 0.35
    assert subtle.occipitalis_L > 0.05
    # Subtle & realistic ear shift (< 2.0 mm) and character-dependent scaling
    assert 0.01 < abs(subtle.ear_displacement_L_mm[1]) < 1.5
    assert abs(mobile.ear_displacement_L_mm[1]) > abs(subtle.ear_displacement_L_mm[1])


def test_character_agnostic_multi_character_engine_reuse():
    from mercelo_face import BlinkBehavior, CharacterRegistry, GazeTarget

    profiles = CharacterRegistry.list_profiles()
    assert [p.display_name for p in profiles] == ["Mila", "Marcus", "Elena"]

    results = {}
    near_target = GazeTarget("camera_closeup", "camera", (0.0, 0.0, 0.45))
    for prof in profiles:
        eng = MerceloNFDEngine.from_character_profile(prof, tier=QualityTier.DESKTOP)
        for i in range(25):
            f = eng.step(
                t=i * (1.0 / 60.0),
                dt_s=1.0 / 60.0,
                intent=ConversationalIntent(state=CognitiveState.AMUSED, valence=0.8, arousal=0.6),
                gaze_target=near_target,
                blink_behavior=BlinkBehavior.SQUINT,
                blink_behavior_intensity=0.65,
            )
        results[prof.display_name] = f
        assert f.character_id == prof.character_id
        assert f.ocular_anatomy is not None
        assert f.ear_scalp_graph is not None

    # Wider IPD (Marcus 68mm vs Elena 60mm) yields measurably higher near vergence on the exact same solver
    assert results["Marcus"].ocular_anatomy.vergence_deg > results["Elena"].ocular_anatomy.vergence_deg
    # Elena's higher ear mobility produces slightly larger subtle ear displacement than Marcus
    assert abs(results["Elena"].ear_scalp_graph.ear_displacement_L_mm[1]) > abs(results["Marcus"].ear_scalp_graph.ear_displacement_L_mm[1])


def test_cinematic_director_3_modes_and_offline_cinema_pipeline():
    from mercelo_face import (
        CharacterRegistry,
        CinematicPerformanceRenderer,
        ProductionMode,
        RenderPipelineMode,
        build_example_director_scene,
    )

    timeline = build_example_director_scene()
    renderer = CinematicPerformanceRenderer()

    # 1. Interactive Preview (60 FPS) in Automatic vs Anatomical Editing mode on Mila
    auto_res = renderer.render(
        timeline=timeline,
        character=CharacterRegistry.mila(),
        production_mode=ProductionMode.AUTOMATIC,
        pipeline_mode=RenderPipelineMode.INTERACTIVE_PREVIEW,
        output_fps=30,
    )
    edit_res = renderer.render(
        timeline=timeline,
        character=CharacterRegistry.mila(),
        production_mode=ProductionMode.ANATOMICAL_EDITING,
        pipeline_mode=RenderPipelineMode.INTERACTIVE_PREVIEW,
        output_fps=30,
    )
    # At t ~ 8.3s (frame ~249), director override raises ONLY left brow while speaking
    f_auto_83 = auto_res.frames[249]
    f_edit_83 = edit_res.frames[249]
    assert f_edit_83.muscle_activations["frontalis_lateral_L"] > f_auto_83.muscle_activations["frontalis_lateral_L"] + 0.3
    assert f_edit_83.muscle_activations["frontalis_lateral_L"] > f_edit_83.muscle_activations["frontalis_lateral_R"] + 0.3

    # At t ~ 5.5s (frame ~165), character turns toward co-star (+32 deg head yaw)
    assert edit_res.frames[165].autonomic.head_yaw_deg > 18.0
    # At t ~ 7.5s (frame ~225), bright sunlight constricts pupil & triggers squint
    assert edit_res.frames[225].ocular_anatomy.left.pupil_diameter_mm < 3.2

    # 2. Offline Cinema Production Render (240 Hz internal physics, all 9 regions HIGH) on Marcus
    offline_res = renderer.render(
        timeline=timeline,
        character=CharacterRegistry.marcus(),
        production_mode=ProductionMode.DIRECTOR_CONTROLLED,
        pipeline_mode=RenderPipelineMode.OFFLINE_CINEMA,
        output_fps=24,
    )
    assert offline_res.character_name == "Marcus"
    assert offline_res.physics_hz == 240
    assert offline_res.all_regions_high_res is True
    assert offline_res.max_lip_penetration_mm == 0.0
    assert offline_res.max_tongue_penetration_mm == 0.0
    assert len(offline_res.motion_blur_shutter_vel) == len(offline_res.frames)
    assert any(abs(v["head_yaw_deg_per_s"]) > 10.0 for v in offline_res.motion_blur_shutter_vel)


def test_nvidia_warp_volumetric_3d_soft_tissue_solver():
    from mercelo_face import BlinkBehavior, CharacterMeshLandmarks, SynervaWarpVolumetricSolver

    # Build a synthetic 3D facial grid patch spanning eyes, lips, cheeks & brow (cm units)
    xs = np.linspace(-6.0, 6.0, 15, dtype=np.float32)
    zs = np.linspace(6.0, 22.0, 17, dtype=np.float32)
    verts = []
    nrms = []
    for z in zs:
        for x in xs:
            y = -9.0 + 0.12 * (x * x) + 0.03 * ((z - 14.0) ** 2)
            verts.append([x, y, z])
            nrms.append([0.0, -1.0, 0.0])
    verts_np = np.array(verts, dtype=np.float32)
    nrms_np = np.array(nrms, dtype=np.float32)
    edges = []
    nx, nz = len(xs), len(zs)
    for j in range(nz):
        for i in range(nx):
            idx = j * nx + i
            if i + 1 < nx:
                edges.append([idx, idx + 1])
            if j + 1 < nz:
                edges.append([idx, idx + nx])
    edges_np = np.array(edges, dtype=np.int32)

    solver = SynervaWarpVolumetricSolver(verts_np, nrms_np, edges_np, CharacterMeshLandmarks())
    eng = MerceloNFDEngine(tier=QualityTier.CINEMATIC)
    for k in range(6):
        f = eng.step(
            t=k / 60.0,
            dt_s=1.0 / 60.0,
            intent=ConversationalIntent(state=CognitiveState.AMUSED, valence=0.85, arousal=0.7),
            override_head_yaw_deg=18.0,
            blink_behavior=BlinkBehavior.SQUINT,
            blink_behavior_intensity=0.75,
        )
        pos, strain, tel = solver.step_from_facial_frame(f, dt_s=1.0 / 60.0, physics_hz=240, xpbd_iters=2)

    assert pos.shape == verts_np.shape
    assert strain.shape == (verts_np.shape[0],)
    assert tel.max_eyeball_penetration_mm == 0.0
    assert tel.max_lip_penetration_mm == 0.0
    assert tel.max_vertex_disp_mm > 5.0
    assert tel.max_dermal_strain > 0.01


def test_phase5_full_body_coupling_balance_and_locomotion():
    from mercelo_face import FullBodyCouplingEngine

    fb = FullBodyCouplingEngine()
    f_rest = fb.step(t=0.5, dt_s=1.0 / 60.0, head_yaw_deg=35.0, breath_phase=0.6, speech_emphasis=0.7, locomotion_speed_m_s=0.0, grasp_strength_R=0.8)
    assert f_rest.thoracic_t1_t12_yaw_deg > 4.0
    assert f_rest.right_hand.is_contacting_object is True
    assert len(f_rest.right_hand.finger_curl) == 5
    assert f_rest.balance_stability_margin > 0.7

    # Walking locomotion advances gait cycle & hip/knee kinematics
    for i in range(30):
        f_walk = fb.step(t=1.0 + i / 60.0, dt_s=1.0 / 60.0, locomotion_speed_m_s=1.2)
    assert f_walk.gait_phase > 0.0
    assert max(abs(f_walk.left_hip_flex_deg), abs(f_walk.right_hip_flex_deg)) > 5.0


def test_blender_30s_demo_choreography_all_6_acts():
    from blender_addon.synerva_blender.warp_baker import sample_30s_cinematic_demo_cue

    acts_seen = set()
    for ts in (1.5, 7.0, 12.5, 17.5, 23.0, 28.5):
        cue = sample_30s_cinematic_demo_cue(ts)
        acts_seen.add(cue.act_index)
    assert acts_seen == {1, 2, 3, 4, 5, 6}
    # Act 3 turns head > 20 deg, Act 5 activates sunlight glare & left brow override, Act 6 sweeps X-ray cutaway
    assert sample_30s_cinematic_demo_cue(12.5).head_yaw_deg > 20.0
    c5 = sample_30s_cinematic_demo_cue(23.2)
    assert c5.sunlight_glare > 0.5 and c5.manual_overrides is not None and c5.manual_overrides["frontalis_lateral_L"] > 0.5
    assert sample_30s_cinematic_demo_cue(28.5).xray_cut_x < 1.0


def test_real_wav_acoustic_analyzer_and_multilingual_dubbing_aligner(tmp_path):
    from mercelo_face import (
        AcousticDubbingAligner,
        MultilingualIPAPhonemizer,
        save_wav_mono,
        text_to_phoneme_timeline,
    )

    # Synthesize a deterministic 16 kHz voiced+plosive+sibilant test WAV (2.0s)
    sr = 16000
    t = np.linspace(0.0, 2.0, int(sr * 2.0), endpoint=False, dtype=np.float32)
    wav = np.zeros_like(t)
    m1 = (t >= 0.25) & (t <= 0.95)
    wav[m1] = 0.35 * np.sin(2 * np.pi * 200 * t[m1]) + 0.28 * np.sin(2 * np.pi * 600 * t[m1]) + 0.14 * np.sin(2 * np.pi * 1400 * t[m1])
    m2 = (t >= 1.20) & (t <= 1.80)
    rng = np.random.default_rng(42)
    wav[m2] = 0.30 * np.sin(2 * np.pi * 220 * t[m2]) + 0.25 * np.sin(2 * np.pi * 700 * t[m2]) + 0.08 * rng.standard_normal(int(np.sum(m2))).astype(np.float32)

    wav_path = tmp_path / "synthetic_speech.wav"
    save_wav_mono(str(wav_path), wav, sample_rate=sr)

    track_en = AcousticDubbingAligner.align_wav(str(wav_path), transcript="Hello beautiful world!", language="en", fps=60)
    track_es = AcousticDubbingAligner.align_wav(str(wav_path), transcript="Hola mundo increíble.", language="es", fps=60)
    track_pure = AcousticDubbingAligner.align_wav(str(wav_path), transcript=None, language="en", fps=60)

    assert len(track_en.speech_islands) >= 2
    assert len(track_en.phoneme_events) >= 10
    assert all(
        any(s - 0.05 <= ev.start_s <= e + 0.05 for s, e in track_en.speech_islands)
        for ev in track_en.phoneme_events
    ), "every phoneme must start inside detected speech"
    assert len(track_es.phoneme_events) >= 10
    assert len(track_pure.phoneme_events) >= 6

    fr_phs = MultilingualIPAPhonemizer.text_to_phonemes("Bonjour, c'est magnifique!", language="fr")
    assert len(fr_phs) >= 8
    es_timeline = text_to_phoneme_timeline("Buenos días amigos", language="es", use_ipa_g2p=True)
    assert len(es_timeline) >= 8


def test_2d_single_photo_anatomical_portrait_engine_and_neural_export(face_detector):
    from pathlib import Path
    from mercelo_face import SynervaPhotoPortraitEngine

    portrait_path = Path(__file__).resolve().parents[1] / "assets" / "portraits" / "mila_studio_portrait.jpg"
    assert portrait_path.exists(), "Reference studio portrait missing"

    portrait = SynervaPhotoPortraitEngine.from_file(str(portrait_path), work_size=512)
    assert portrait.rig.landmarks_px.shape == (478, 2)
    assert portrait.rig.interpupillary_px > 50.0

    eng = MerceloNFDEngine(sample_rate_hz=30)
    frames = eng.simulate_utterance(
        "Awesome! Wait, oh that's beautiful!",
        intent=ConversationalIntent(state=CognitiveState.WARM, valence=0.6, is_speaking=True),
        fps=30,
    )
    peak_open = max(frames, key=lambda f: f.jaw.open_deg)
    img_open, tel_open = portrait.render_frame(peak_open)

    assert img_open.shape == portrait.src_bgr.shape
    assert tel_open["mouth_open_px"] > 8.0
    assert tel_open["lip_penetration_mm"] == 0.0
    mean_diff = float(np.mean(np.abs(img_open.astype(np.float32) - portrait.src_bgr.astype(np.float32))))
    assert 0.25 < mean_diff < 35.0

    latent = portrait.export_neural_driving_frame(peak_open)
    assert latent["schema"] == "synerva_neural_portrait_driver_v1"
    assert len(latent["liveportrait_21kp_deltas_ipd"]) == 21
    assert len(latent["arkit_52"]) == 52
    assert latent["lip_penetration_mm"] == 0.0


def test_seamless_multiband_video_dubbing_and_seam_qa_audit(tmp_path, face_detector):
    from pathlib import Path
    import cv2
    from mercelo_face import (
        SynervaPhotoPortraitEngine,
        SynervaVideoDubbingEngine,
        build_organic_lower_face_blend_mask,
        laplacian_pyramid_blend,
        save_wav_mono,
    )

    portrait_path = Path(__file__).resolve().parents[1] / "assets" / "portraits" / "mila_studio_portrait.jpg"
    portrait = SynervaPhotoPortraitEngine.from_file(str(portrait_path), work_size=384)

    soft_mask, _ = build_organic_lower_face_blend_mask(portrait.rig)
    assert soft_mask.shape == (portrait.h, portrait.w)
    assert float(soft_mask.max()) > 0.90 and float(soft_mask.min()) < 0.02
    blended_id = laplacian_pyramid_blend(portrait.src_bgr, portrait.src_bgr, soft_mask, levels=5)
    assert float(np.mean(np.abs(blended_id.astype(np.float32) - portrait.src_bgr.astype(np.float32)))) < 0.5

    src_mp4 = tmp_path / "src_clip.mp4"
    writer = cv2.VideoWriter(str(src_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (portrait.w, portrait.h))
    for _ in range(12):
        writer.write(portrait.src_bgr)
    writer.release()

    sr = 16000
    t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    wav = np.zeros_like(t)
    m = (t >= 0.08) & (t <= 0.42)
    wav[m] = 0.40 * np.sin(2 * np.pi * 210 * t[m]) + 0.25 * np.sin(2 * np.pi * 650 * t[m])
    wav_path = tmp_path / "es_clip.wav"
    save_wav_mono(str(wav_path), wav, sample_rate=sr)

    out_mp4 = tmp_path / "dubbed_clip.mp4"
    dubber = SynervaVideoDubbingEngine(pyramid_levels=5)
    report = dubber.dub_video(
        source_video_path=str(src_mp4),
        target_wav_path=str(wav_path),
        output_video_path=str(out_mp4),
        transcript="Hola mamá",
        language="es",
        clean_reference_image_path=str(portrait_path),
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 5_000
    assert report.frames_processed == 12
    assert report.frames_without_face == 0
    assert report.mean_seam_delta_rgb < 8.0
    assert report.upper_face_delta_rgb is not None and report.upper_face_delta_rgb < 8.0
    assert report.pyramid_levels == 5


def test_fast_vectorized_inverse_biomechanics_video_sequence_tracking():
    import time
    from mercelo_face import InverseBiomechanicsSolver

    solver = InverseBiomechanicsSolver()
    seq = []
    for k in range(10):
        s = k / 9.0
        seq.append({
            "mouthSmileLeft": 0.65 * s,
            "mouthSmileRight": 0.60 * s,
            "jawOpen": 0.35 * np.sin(s * np.pi),
            "eyeBlinkLeft": 0.80 if k == 5 else 0.0,
            "eyeBlinkRight": 0.80 if k == 5 else 0.0,
        })

    t0 = time.perf_counter()
    results = solver.solve_sequence_from_arkit_stream(seq, max_iters_per_frame=10, mask_observed_only=True)
    elapsed_s = time.perf_counter() - t0

    assert len(results) == 10
    assert all(r.observation_rmse < 0.04 for r in results)
    assert results[-1].estimated_muscles["zygomaticus_major_L"] > 0.35
    assert results[5].estimated_muscles["orbicularis_oculi_palpebral_L"] > 0.40
    assert elapsed_s < 4.0







