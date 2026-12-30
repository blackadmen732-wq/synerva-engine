"""
Unified NeuroBiomechanical Facial Dynamics (NFD) Runtime for mercelo.

Orchestrates all 8 interconnected anatomical systems at 60-120 Hz:
  1. Skeletal structure (skull/TMJ collision boundaries)
  2. Internal speech anatomy (articulatory co-articulation, jaw, tongue, teeth)
  3. Virtual nervous system (voluntary intent + spontaneous micro-expressions)
  4. Ocular & autonomic intelligence (gaze, vergence, saccades, blinks, pupils, breath)
  5. 52-muscle interconnected network
  6. Fascia & retaining ligaments
  7. 10 facial fat compartments (volume-preserving bulge & slide)
  8. Dermis & strain-driven epidermis wrinkles

Supports:
- Standalone operation (Option B — zero NVIDIA runtime dependency)
- Residual enhancement on top of NVIDIA Audio2Face-3D base predictions (Option A)
- Direct per-muscle activation inspection (for the 7-layer Anatomy Inspector)
- Renderer-agnostic exports for Unreal Engine 5, Blender, and WebGPU
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import time
import numpy as np

from .a2f_bridge import ARKit52ToMuscleLifter, StreamingAudioAccumulator
from .anatomical_db import AnatomicalIdentityProfile, ScientificAnatomicalDatabase
from .anatomical_graph import AnatomicalConnectionGraph
from .anatomy import FacialAnatomyAtlas, MUSCLE_INDEX, MUSCLE_NAMES, NUM_MUSCLES
from .articulatory import ArticulatoryEngine, text_to_phoneme_timeline
from .character_profile import CharacterAssetProfile, CharacterRegistry
from .corrective import NeuralCorrectiveEngine, SPEAKING_STYLE_PROFILES, SpeakingStyle
from .expression import ExpressionEngine
from .eye_intelligence import EyeAndAutonomicEngine
from .hydrostat import MuscularHydrostatAndLipSolver
from .motor_cortex import (
    ConversationalPhase,
    DigitalMotorCortex,
    SPEECH_INTENSITY_PROFILES,
    SpeechIntensity,
)
from .muscle_physics import MusclePhysicsEngine
from .neuromusculoskeletal import NeuromusculoskeletalEngine, TissueMaterialParams
from .ocular_anatomy import BlinkBehavior, CompleteOcularAnatomyController, GazeTarget
from .protocol import (
    AudioProsodyFrame,
    CharacterPersonality,
    ConversationalIntent,
    FacialFrame,
    PhonemeEvent,
    QualityTier,
)
from .self_correction import SelfCorrectingTactileController
from .speech_anatomy import InternalSpeechAnatomySolver


class MerceloNFDEngine:
    """
    Reusable, LLM-agnostic and character-agnostic digital-human
    neuromusculoskeletal performance engine for interactive & cinema production.
    Implements mercelo.'s 7-module architecture:
      AnatomyCore · NeuroCore · BioPhysics · ArticulationCore ·
      BehaviorCore · NeuralRuntime · AnatomyLab
    """

    def __init__(
        self,
        personality: Optional[CharacterPersonality] = None,
        tier: QualityTier = QualityTier.DESKTOP,
        sample_rate_hz: int = 120,
        a2f_blend_weight: float = 0.0,
        materials: Optional[TissueMaterialParams] = None,
        identity: Optional[AnatomicalIdentityProfile] = None,
        character_profile: Optional[CharacterAssetProfile] = None,
    ) -> None:
        self.character_profile = character_profile or CharacterRegistry.mila()
        self.personality = personality or self.character_profile.personality
        self.tier = tier
        self.sample_rate_hz = sample_rate_hz
        self.a2f_blend_weight = float(np.clip(a2f_blend_weight, 0.0, 1.0))
        self.materials = materials or self.character_profile.materials
        self.anatomical_db = ScientificAnatomicalDatabase(identity=identity or self.character_profile.identity)

        self.atlas = FacialAnatomyAtlas()
        self.articulatory = ArticulatoryEngine(lip_precision_weight=self.personality.lip_precision_weight)
        self.expression = ExpressionEngine(personality=self.personality)
        self.eyes = EyeAndAutonomicEngine(personality=self.personality)
        self.ocular_controller = CompleteOcularAnatomyController(
            ipd_m=self.character_profile.proportions.interpupillary_distance_m,
            resting_aperture_mm=self.character_profile.proportions.resting_eye_aperture_mm,
            asymmetry_bias=self.personality.asymmetry_bias,
        )
        self.anatomical_graph = AnatomicalConnectionGraph()
        self.physics = MusclePhysicsEngine(atlas=self.atlas, tier=tier)
        self.body = NeuromusculoskeletalEngine(materials=self.materials)
        self.speech_anatomy = InternalSpeechAnatomySolver()
        self.hydrostat = MuscularHydrostatAndLipSolver()
        self.motor_cortex = DigitalMotorCortex()
        self.self_corrector = SelfCorrectingTactileController()
        self.corrective = NeuralCorrectiveEngine()
        self.audio_accumulator = StreamingAudioAccumulator(sample_rate=16000, lookahead_ms=20.0)

        self.frame_index = 0
        self._last_rms = 0.0
        self._last_phoneme = "SIL"
        self._last_lip_gap_mm = 0.5
        self._last_tissue_strain = 0.0

    @classmethod
    def from_character_profile(
        cls,
        profile: CharacterAssetProfile,
        tier: QualityTier = QualityTier.DESKTOP,
        sample_rate_hz: int = 120,
        a2f_blend_weight: float = 0.0,
    ) -> "MerceloNFDEngine":
        """Instantiates the shared NFD engine calibrated for any digital human asset."""
        return cls(
            personality=profile.personality,
            tier=tier,
            sample_rate_hz=sample_rate_hz,
            a2f_blend_weight=a2f_blend_weight,
            materials=profile.materials,
            identity=profile.identity,
            character_profile=profile,
        )

    def reset(self) -> None:
        self.frame_index = 0
        self._last_rms = 0.0
        self._last_phoneme = "SIL"
        self._last_lip_gap_mm = 0.5
        self._last_tissue_strain = 0.0
        self.expression.reset()
        self.eyes.reset()
        self.ocular_controller.reset()
        self.physics.reset()
        self.body.reset()
        self.speech_anatomy.reset()
        self.motor_cortex.reset()
        self.self_corrector.reset()
        self.audio_accumulator.reset()

    def set_tier(self, tier: QualityTier) -> None:
        self.tier = tier
        self.physics.set_tier(tier)

    def trigger_swallow(self) -> None:
        self.body.trigger_swallow()

    def trigger_blink_behavior(
        self,
        behavior: BlinkBehavior,
        intensity: float = 1.0,
        duration_s: Optional[float] = None,
    ) -> None:
        """Triggers one of the 7 muscle-driven physical blinking/eye-closure behaviors."""
        self.ocular_controller.trigger_behavior(behavior=behavior, intensity=intensity, duration_s=duration_s)

    def step(
        self,
        t: float,
        dt_s: Optional[float] = None,
        intent: Optional[ConversationalIntent] = None,
        phoneme_events: Optional[List[PhonemeEvent]] = None,
        pcm_16khz_chunk: Optional[np.ndarray] = None,
        prosody: Optional[AudioProsodyFrame] = None,
        a2f_base_arkit_52: Optional[Dict[str, float]] = None,
        manual_muscle_overrides: Optional[Dict[str, float]] = None,
        override_head_yaw_deg: Optional[float] = None,
        override_head_pitch_deg: Optional[float] = None,
        override_head_roll_deg: Optional[float] = None,
        override_breath_expansion: Optional[float] = None,
        speaking_style: Optional[SpeakingStyle] = None,
        conversational_phase: Optional[ConversationalPhase] = None,
        speech_intensity: SpeechIntensity = SpeechIntensity.NORMAL,
        restraint_level: float = 0.0,
        gaze_target: Optional[GazeTarget] = None,
        blink_behavior: Optional[BlinkBehavior] = None,
        blink_behavior_intensity: float = 0.0,
        sunlight_glare: float = 0.0,
        voluntary_ear_wiggle: Tuple[float, float] = (0.0, 0.0),
        force_all_regions_high_res: bool = False,
    ) -> FacialFrame:
        """
        Advances the closed-loop self-correcting NFD system by one tick (60–120 Hz).
        """
        t_start = time.perf_counter()
        dt = dt_s if dt_s is not None else (1.0 / self.sample_rate_hz)
        active_intent = intent or ConversationalIntent()
        events = phoneme_events or []
        style_prof = SPEAKING_STYLE_PROFILES[speaking_style] if speaking_style is not None else None
        int_prof = SPEECH_INTENSITY_PROFILES[speech_intensity]

        # 0. Predictive Neuromuscular Speech Preparation (up to 180 ms BEFORE first sound!)
        prep = self.motor_cortex.plan_predictive_speech_prep(t=t, phoneme_events=events)
        phase = conversational_phase
        if phase is None:
            if prep.is_preparing:
                phase = ConversationalPhase.PREPARING_TO_SPEAK
            elif active_intent.is_speaking:
                phase = ConversationalPhase.SPEAKING
            else:
                phase = ConversationalPhase.LISTENING

        # 1. Acoustic stream ingestion & prosody extraction
        if pcm_16khz_chunk is not None and pcm_16khz_chunk.size > 0:
            self.audio_accumulator.push_pcm(pcm_16khz_chunk)
            if prosody is None:
                prosody = self.articulatory.extract_prosody_from_pcm(
                    self.audio_accumulator.get_window(20.0),
                    timestamp_s=t,
                    prev_rms=self._last_rms,
                )
                self._last_rms = prosody.rms_energy

        # 2. Articulatory engine (Cohen-Massaro co-articulation + jaw/tongue/lip contact targets)
        art = self.articulatory.evaluate(t, events, prosody=prosody)
        is_phrase_boundary = (self._last_phoneme != "BR" and art.active_phoneme == "BR") or (
            self._last_phoneme not in ("SIL", "BR") and art.active_phoneme == "SIL"
        )
        self._last_phoneme = art.active_phoneme

        # 3. Virtual Nervous System: voluntary intent + spontaneous micro-expressions
        expr_muscles = self.expression.step(t, dt, active_intent, prosody=prosody)

        # Apply Expressive Speaking Style & Speech Intensity modulation
        idx = MUSCLE_INDEX
        if style_prof is not None:
            for k in ("frontalis_medial_L", "frontalis_medial_R", "frontalis_lateral_L", "frontalis_lateral_R"):
                expr_muscles[idx[k]] = float(np.clip(expr_muscles[idx[k]] * style_prof.brow_gain, 0.0, 1.0))
            for k in ("zygomaticus_major_L", "zygomaticus_major_R", "orbicularis_oculi_orbital_L", "orbicularis_oculi_orbital_R"):
                expr_muscles[idx[k]] = float(np.clip(expr_muscles[idx[k]] * style_prof.cheek_smile_gain + style_prof.resting_smile_bias * 0.5, 0.0, 1.0))
            if style_prof.resting_brow_tension > 0.0:
                expr_muscles[idx["corrugator_supercilii_L"]] = max(expr_muscles[idx["corrugator_supercilii_L"]], style_prof.resting_brow_tension)
                expr_muscles[idx["corrugator_supercilii_R"]] = max(expr_muscles[idx["corrugator_supercilii_R"]], style_prof.resting_brow_tension * 0.9)

        if speech_intensity != SpeechIntensity.NORMAL:
            expr_muscles = np.clip(expr_muscles * int_prof.expressive_scale, 0.0, 1.0)

        # 4. Ocular & autonomic behavior engine + Complete 14-structure Ocular Anatomy
        eye_state, autonomic = self.eyes.step(
            t, dt, active_intent, prosody=prosody, is_phrase_boundary=is_phrase_boundary
        )
        effective_gaze = gaze_target or GazeTarget(
            target_id="attention_target",
            target_type="object",
            position_xyz=active_intent.attention_target_xyz,
        )
        ocular_state = self.ocular_controller.step(
            t=t,
            dt_s=dt,
            gaze_target=effective_gaze,
            head_yaw_deg=override_head_yaw_deg if override_head_yaw_deg is not None else autonomic.head_yaw_deg,
            head_pitch_deg=override_head_pitch_deg if override_head_pitch_deg is not None else autonomic.head_pitch_deg,
            ambient_luminance=active_intent.ambient_luminance,
            arousal=active_intent.arousal,
            cognitive_load=active_intent.cognitive_load,
            cheek_smile_L=float(expr_muscles[idx["zygomaticus_major_L"]]),
            cheek_smile_R=float(expr_muscles[idx["zygomaticus_major_R"]]),
            base_blink_L=eye_state.left_blink,
            base_blink_R=eye_state.right_blink,
            requested_behavior=blink_behavior,
            requested_intensity=blink_behavior_intensity,
            sunlight_glare=sunlight_glare,
        )
        # Keep EyeState synchronized with complete ocular anatomy (supports all 7 blink modes + sunlight pupil reflex)
        eye_state.left_blink = max(eye_state.left_blink, ocular_state.left.upper_lid_closure)
        eye_state.right_blink = max(eye_state.right_blink, ocular_state.right.upper_lid_closure)
        eye_state.pupil_diameter_mm = ocular_state.left.pupil_diameter_mm
        eye_state.vergence_deg = ocular_state.vergence_deg
        if gaze_target is not None:
            eye_state.left_yaw_deg = ocular_state.left.eyeball_yaw_deg
            eye_state.right_yaw_deg = ocular_state.right.eyeball_yaw_deg
            eye_state.left_pitch_deg = ocular_state.left.eyeball_pitch_deg
            eye_state.right_pitch_deg = ocular_state.right.eyeball_pitch_deg
            eye_state.left_torsion_deg = ocular_state.left.eyeball_torsion_deg
            eye_state.right_torsion_deg = ocular_state.right.eyeball_torsion_deg

        # 5. Unified motor-neuron fusion (speech articulation + expression + ocular + autonomic + predictive prep)
        combined_muscles = 1.0 - (1.0 - art.muscle_targets) * (1.0 - expr_muscles)

        combined_muscles[idx["orbicularis_oculi_palpebral_L"]] = max(
            combined_muscles[idx["orbicularis_oculi_palpebral_L"]], ocular_state.left.orbicularis_oculi_palpebral
        )
        combined_muscles[idx["orbicularis_oculi_palpebral_R"]] = max(
            combined_muscles[idx["orbicularis_oculi_palpebral_R"]], ocular_state.right.orbicularis_oculi_palpebral
        )
        combined_muscles[idx["orbicularis_oculi_orbital_L"]] = max(
            combined_muscles[idx["orbicularis_oculi_orbital_L"]], ocular_state.left.orbicularis_oculi_orbital
        )
        combined_muscles[idx["orbicularis_oculi_orbital_R"]] = max(
            combined_muscles[idx["orbicularis_oculi_orbital_R"]], ocular_state.right.orbicularis_oculi_orbital
        )
        combined_muscles[idx["levator_palpebrae_L"]] = max(
            combined_muscles[idx["levator_palpebrae_L"]], max(0.0, ocular_state.left.levator_palpebrae_superioris - 0.58)
        )
        combined_muscles[idx["levator_palpebrae_R"]] = max(
            combined_muscles[idx["levator_palpebrae_R"]], max(0.0, ocular_state.right.levator_palpebrae_superioris - 0.58)
        )
        for m_name, val in ocular_state.active_neighbor_muscles.items():
            if m_name in idx:
                combined_muscles[idx[m_name]] = max(combined_muscles[idx[m_name]], val)

        # Apply character-specific muscle geometry leverage calibration
        for m_name, scale in self.character_profile.muscle_geometry_scales.items():
            if m_name in idx:
                combined_muscles[idx[m_name]] = float(np.clip(combined_muscles[idx[m_name]] * scale, 0.0, 1.0))

        combined_muscles[idx["nasalis_alar_L"]] = max(
            combined_muscles[idx["nasalis_alar_L"]], autonomic.nostril_flare, prep.nostril_pre_flare
        )
        combined_muscles[idx["nasalis_alar_R"]] = max(
            combined_muscles[idx["nasalis_alar_R"]], autonomic.nostril_flare, prep.nostril_pre_flare
        )
        combined_muscles[idx["rectus_horizontal_couple"]] = float(np.clip(abs(eye_state.left_yaw_deg) / 30.0, 0.0, 1.0))
        combined_muscles[idx["rectus_vertical_couple"]] = float(np.clip(abs(eye_state.left_pitch_deg) / 22.0, 0.0, 1.0))
        combined_muscles[idx["oblique_torsion_couple"]] = float(np.clip(abs(eye_state.left_torsion_deg) / 8.0, 0.0, 1.0))

        if prep.is_preparing:
            for q in ("orbicularis_oris_upper_L", "orbicularis_oris_upper_R", "orbicularis_oris_lower_L", "orbicularis_oris_lower_R"):
                combined_muscles[idx[q]] = max(combined_muscles[idx[q]], prep.lip_pre_round)
            combined_muscles[idx["orbicularis_oris_marginal_upper"]] = max(combined_muscles[idx["orbicularis_oris_marginal_upper"]], prep.lip_pre_seal)
            combined_muscles[idx["orbicularis_oris_marginal_lower"]] = max(combined_muscles[idx["orbicularis_oris_marginal_lower"]], prep.lip_pre_seal)

        lip_ap_target = art.lip_aperture_target_mm
        bilabial_cmd = max(art.bilabial_seal_cmd, prep.lip_pre_seal)
        labiodental_cmd = art.labiodental_tuck_cmd
        jaw_open_deg = max(art.jaw.open_deg, prep.jaw_pre_unlock_deg)

        jaw_mult = (style_prof.jaw_amplitude_gain if style_prof is not None else 1.0) * int_prof.jaw_scale
        if bilabial_cmd < 0.55:
            jaw_open_deg = float(np.clip(jaw_open_deg * jaw_mult, 0.0, 30.0))
            lip_ap_target = float(max(0.0, lip_ap_target * jaw_mult * int_prof.lip_articulation_scale))

        if a2f_base_arkit_52 is not None and self.a2f_blend_weight > 0.0:
            lifted = ARKit52ToMuscleLifter.lift(a2f_base_arkit_52)
            w = self.a2f_blend_weight
            combined_muscles = (1.0 - w) * combined_muscles + w * lifted["muscles"]
            bilabial_cmd = max(bilabial_cmd, float(lifted["bilabial_seal_cmd"]) * w)
            labiodental_cmd = max(labiodental_cmd, float(lifted["labiodental_tuck_cmd"]) * w)
            if bilabial_cmd < 0.55:
                lip_ap_target = (1.0 - w) * lip_ap_target + w * float(lifted["lip_aperture_mm"])
                jaw_open_deg = (1.0 - w) * jaw_open_deg + w * float(lifted["jaw_open_deg"])

        # 5b. Closed-Loop Digital Motor Cortex + Self-Correcting Bilabial & Co-Contraction Loop
        if not manual_muscle_overrides:
            combined_muscles = self.motor_cortex.modulate_motor_command(
                desired_muscles=combined_muscles,
                phase=phase,
                intensity=speech_intensity,
                dt_s=dt,
            )
            combined_muscles, effort_state = self.self_corrector.apply_self_correction_and_cocontraction(
                desired_muscles=combined_muscles,
                active_phoneme=art.active_phoneme,
                bilabial_cmd=bilabial_cmd,
                prev_lip_gap_mm=self._last_lip_gap_mm,
                prev_tissue_strain=self._last_tissue_strain,
                restraint_level=restraint_level,
            )
        else:
            for m_name, val in manual_muscle_overrides.items():
                if m_name in idx:
                    combined_muscles[idx[m_name]] = float(np.clip(val, 0.0, 1.0))
            if "digastric_jaw_open" in manual_muscle_overrides:
                jaw_open_deg = max(jaw_open_deg, manual_muscle_overrides["digastric_jaw_open"] * 26.0)
                lip_ap_target = max(lip_ap_target, manual_muscle_overrides["digastric_jaw_open"] * 18.0)
            _, effort_state = self.self_corrector.apply_self_correction_and_cocontraction(
                desired_muscles=combined_muscles,
                active_phoneme=art.active_phoneme,
                bilabial_cmd=bilabial_cmd,
                prev_lip_gap_mm=self._last_lip_gap_mm,
                prev_tissue_strain=self._last_tissue_strain,
                restraint_level=restraint_level,
            )

        # 6. 7-Layer Coupled Tissue, Fat-Pad & XPBD Lip-Contact Physics Solve
        dt_phys = dt * (style_prof.speed_multiplier if style_prof is not None else 1.0)
        muscles_phys, lip_contact, wrinkles, fat_disps, tissue_strain = self.physics.step(
            target_muscles=combined_muscles,
            lip_aperture_target_mm=lip_ap_target,
            bilabial_seal_cmd=bilabial_cmd,
            labiodental_tuck_cmd=labiodental_cmd,
            jaw_open_deg=jaw_open_deg,
            dt_s=dt_phys,
            fat_volume_factor=self.materials.fat_volume_factor,
            skin_elasticity=self.materials.skin_elasticity,
            fascia_stiffness=self.materials.fascia_stiffness,
        )
        self._last_lip_gap_mm = lip_contact.min_gap_mm
        self._last_tissue_strain = tissue_strain

        # 6b. Bounded Neural Corrective Deformation Layer
        muscles_final, corrective_deltas = self.corrective.apply(
            muscles=muscles_phys,
            fat_displacements=fat_disps,
            jaw_open_deg=jaw_open_deg,
        )

        # 6c. Closed-Loop Proprioception & Continuum Governing Equation Update
        muscle_identities, continuum_dyn = self.motor_cortex.update_proprioception_and_dynamics(
            muscles_final=muscles_final,
            muscle_vel=self.physics.muscle_vel,
            lip_contact=lip_contact,
            prep_active=prep.is_preparing,
            intensity=speech_intensity,
            dt_s=dt,
        )

        # 7. Phase 2-3 Unified Cervical Spine, Shoulders, Respiration & Micro-Realism
        breath_override = override_breath_expansion
        if breath_override is None and prep.is_preparing:
            breath_override = min(1.0, 0.45 + prep.pre_inhale_boost)
        elif breath_override is None and speech_intensity == SpeechIntensity.SHOUTING:
            breath_override = 0.88

        upper_body_frame = self.body.step(
            t=t,
            dt_s=dt,
            intent=active_intent,
            active_phoneme=art.active_phoneme,
            bilabial_seal=lip_contact.bilabial_seal_strength,
            lip_round=art.lip_round_cmd,
            lip_spread=art.lip_spread_cmd,
            jaw_open_deg=jaw_open_deg,
            eye_blink=eye_state.left_blink,
            prosody=prosody,
            override_head_yaw_deg=override_head_yaw_deg,
            override_head_pitch_deg=override_head_pitch_deg,
            override_head_roll_deg=override_head_roll_deg,
            override_breath_expansion=breath_override,
        )

        # 7b. Internal Speech Anatomy + Muscular Hydrostat Tongue + J-Curl Lips + Anisotropic Skin
        art.jaw.open_deg = jaw_open_deg
        speech_anat = self.speech_anatomy.step(
            active_phoneme=art.active_phoneme,
            jaw=art.jaw,
            tongue=art.tongue,
            lip_contact=lip_contact,
            swallow_phase=upper_body_frame.cervical.swallow_phase,
            dt_s=dt,
        )
        art.tongue.tip_protrusion = speech_anat.clamped_tongue_protrusion

        muscles_dict = {name: float(muscles_final[i]) for i, name in enumerate(MUSCLE_NAMES)}
        hydrostat_tongue, sagittal_lips, regional_skin_kpa = self.hydrostat.solve(
            tongue=art.tongue,
            jaw=art.jaw,
            lip=lip_contact,
            muscles=muscles_dict,
            swallow_phase=upper_body_frame.cervical.swallow_phase,
        )

        # 7c. Digital Sense of Touch + Adaptive 9-Region Compute Resolution + Shader Coupling
        head_accel_norm = float(np.linalg.norm(upper_body_frame.micro_realism.head_angular_accel_deg_s2))
        neck_tension = max(
            upper_body_frame.cervical.scm_left_contract,
            upper_body_frame.cervical.scm_right_contract,
            upper_body_frame.upper_body.trapezius_upper_L,
            upper_body_frame.upper_body.trapezius_upper_R,
        )
        sensory_touch, adaptive_res, renderer_coupling = self.self_corrector.compute_sensory_adaptive_and_rendering(
            muscles=muscles_dict,
            jaw=art.jaw,
            tongue=art.tongue,
            lip=lip_contact,
            eyes=eye_state,
            fat=fat_disps,
            wrinkles=wrinkles,
            tissue_strain=tissue_strain,
            head_yaw_deg=upper_body_frame.cervical.total_yaw_deg,
            head_accel_norm=head_accel_norm,
            neck_tension=neck_tension,
            tear_glint=ocular_state.left.tear_meniscus_glint,
            oral_ao=speech_anat.oral_cavity_occlusion,
        )
        if force_all_regions_high_res and adaptive_res is not None:
            for reg_k in list(adaptive_res.region_levels.keys()):
                adaptive_res.region_levels[reg_k] = "HIGH"
            adaptive_res.compute_savings_pct = 0.0

        # 7d. Connected Ear, Scalp & Epicranial Aponeurosis Graph Propagation
        ear_scalp_state = self.anatomical_graph.propagate(
            muscle_activations=muscles_dict,
            ear_mobility_gain=self.character_profile.ear_mobility_gain,
            voluntary_ear_wiggle=voluntary_ear_wiggle,
        )

        # Apply Vestibulo-Ocular Reflex (VOR) gaze stabilization during head rotation
        eye_state.left_yaw_deg = float(np.clip(eye_state.left_yaw_deg + upper_body_frame.micro_realism.vor_eye_comp_yaw_deg, -35.0, 35.0))
        eye_state.right_yaw_deg = float(np.clip(eye_state.right_yaw_deg + upper_body_frame.micro_realism.vor_eye_comp_yaw_deg, -35.0, 35.0))
        eye_state.left_pitch_deg = float(np.clip(eye_state.left_pitch_deg + upper_body_frame.micro_realism.vor_eye_comp_pitch_deg, -25.0, 25.0))
        eye_state.right_pitch_deg = float(np.clip(eye_state.right_pitch_deg + upper_body_frame.micro_realism.vor_eye_comp_pitch_deg, -25.0, 25.0))
        autonomic.head_yaw_deg = upper_body_frame.cervical.total_yaw_deg
        autonomic.head_pitch_deg = upper_body_frame.cervical.total_pitch_deg
        autonomic.head_roll_deg = upper_body_frame.cervical.total_roll_deg
        autonomic.breath_phase = upper_body_frame.upper_body.diaphragm_contract

        # 8. Expand to 249 RigLogic controls & 52 ARKit compatibility vector
        eye_vec = (
            eye_state.left_yaw_deg / 32.0,
            eye_state.left_pitch_deg / 22.0,
            eye_state.left_torsion_deg / 10.0,
            eye_state.right_yaw_deg / 32.0,
            eye_state.right_pitch_deg / 22.0,
            eye_state.right_torsion_deg / 10.0,
            eye_state.left_blink,
            eye_state.right_blink,
            eye_state.upper_lid_follow,
            -0.5 * eye_state.upper_lid_follow,
            (eye_state.pupil_diameter_mm - 2.2) / 4.6,
            (eye_state.pupil_diameter_mm - 2.2) / 4.6,
        )
        tongue_vec = (
            art.tongue.tip_elevation,
            art.tongue.tip_protrusion,
            art.tongue.blade_elevation,
            art.tongue.dorsum_elevation,
            art.tongue.root_retraction,
            art.tongue.lateral_narrowing,
        )
        rig_controls = self.atlas.expand_to_rig_controls(
            muscles=muscles_final,
            fat_displacement=fat_disps,
            lip_upper_z_mm=lip_contact.upper_lip_z_mm,
            lip_lower_z_mm=lip_contact.lower_lip_z_mm,
            bilabial_seal=lip_contact.bilabial_seal_strength,
            labiodental_contact=lip_contact.labiodental_contact,
            jaw_open_deg=jaw_open_deg,
            jaw_protrusion_mm=art.jaw.protrusion_mm,
            jaw_lateral_mm=art.jaw.lateral_mm,
            tongue_vec=tongue_vec,
            eye_vec=eye_vec,
            breath_phase=autonomic.breath_phase,
            wrinkles=wrinkles,
        )
        arkit_52 = self.atlas.project_to_arkit_52(
            muscles=muscles_final,
            jaw_open_deg=jaw_open_deg,
            jaw_protrusion_mm=art.jaw.protrusion_mm,
            jaw_lateral_mm=art.jaw.lateral_mm,
            bilabial_seal=lip_contact.bilabial_seal_strength,
            labiodental_contact=lip_contact.labiodental_contact,
            tongue_protrusion=art.tongue.tip_protrusion,
            left_yaw_deg=eye_state.left_yaw_deg,
            left_pitch_deg=eye_state.left_pitch_deg,
            right_yaw_deg=eye_state.right_yaw_deg,
            right_pitch_deg=eye_state.right_pitch_deg,
            left_blink=eye_state.left_blink,
            right_blink=eye_state.right_blink,
        )

        compute_ms = (time.perf_counter() - t_start) * 1000.0

        frame = FacialFrame(
            timestamp_s=t,
            frame_index=self.frame_index,
            tier=self.tier,
            muscle_activations=muscles_dict,
            rig_controls=rig_controls,
            arkit_compat_52=arkit_52,
            wrinkle_strain_maps=wrinkles,
            jaw=art.jaw,
            tongue=art.tongue,
            lip_contact=lip_contact,
            eyes=eye_state,
            autonomic=autonomic,
            fat_displacements=fat_disps,
            tissue_strain_energy=tissue_strain,
            upper_body=upper_body_frame,
            speech_anatomy=speech_anat,
            hydrostat_tongue=hydrostat_tongue,
            sagittal_lips=sagittal_lips,
            regional_skin_stress_kpa=regional_skin_kpa,
            muscle_identities=muscle_identities,
            continuum_dynamics=continuum_dyn,
            sensory_touch=sensory_touch,
            effort_cocontraction=effort_state,
            adaptive_resolution=adaptive_res,
            renderer_coupling=renderer_coupling,
            ocular_anatomy=ocular_state,
            ear_scalp_graph=ear_scalp_state,
            character_id=self.character_profile.character_id,
            corrective_deltas=corrective_deltas,
            active_phoneme=art.active_phoneme,
            active_state=active_intent.state,
            compute_time_ms=compute_ms,
        )
        self.frame_index += 1
        return frame

    def simulate_utterance(
        self,
        text: str,
        intent: Optional[ConversationalIntent] = None,
        fps: Optional[int] = None,
        speaking_style: Optional[SpeakingStyle] = None,
        speech_intensity: SpeechIntensity = SpeechIntensity.NORMAL,
    ) -> List[FacialFrame]:
        """Simulates a complete spoken utterance and returns every frame."""
        rate = fps or self.sample_rate_hz
        events = text_to_phoneme_timeline(text, start_s=0.0)
        duration = events[-1].end_s if events else 1.0
        n_frames = int(np.ceil(duration * rate))
        dt = 1.0 / rate
        frames: List[FacialFrame] = []
        active_intent = intent or ConversationalIntent(is_speaking=True)

        for i in range(n_frames):
            t = i * dt
            frames.append(
                self.step(
                    t=t,
                    dt_s=dt,
                    intent=active_intent,
                    phoneme_events=events,
                    speaking_style=speaking_style,
                    speech_intensity=speech_intensity,
                )
            )
        return frames
