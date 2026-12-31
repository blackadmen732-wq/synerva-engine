"""
mercelo. NeuroBiomechanical Facial Dynamics (NFD) — Unified Digital-Human Engine.

Reusable, LLM-agnostic neuromusculoskeletal animation engine (Phases 1–3:
Face, Eyes, Mouth, Cervical Spine C1–C7, Shoulders, Rib-Cage Respiration,
Swallowing, Micro-Realism, and Research-to-Mobile Neural Distillation).
"""

from .a2f_bridge import (
    ARKit52ToMuscleLifter,
    EndToEndLatencyBudget,
    NVIDIA_A2F_COMPATIBILITY_SPEC,
    StreamingAudioAccumulator,
)
from .anatomical_db import (
    AnatomicalIdentityProfile,
    CalibratedRegionMaterial,
    NINE_REGION_MATERIALS,
    ScientificAnatomicalDatabase,
    TISSUE_CONSTITUTIVE_MODELS,
)
from .anatomy import (
    ARKIT_52_NAMES,
    FAT_COMPARTMENTS,
    FacialAnatomyAtlas,
    MUSCLE_INDEX,
    MUSCLE_NAMES,
    MUSCLE_SPECS,
    NUM_MUSCLES,
    RETAINING_LIGAMENTS,
)
from .articulatory import (
    ArticulatoryEngine,
    PHONEME_TARGETS,
    elevenlabs_alignment_to_phonemes,
    text_to_phoneme_timeline,
)
from .benchmark import run_controlled_benchmark
from .corrective import (
    NeuralCorrectiveEngine,
    SPEAKING_STYLE_PROFILES,
    SpeakingStyle,
    SpeakingStyleProfile,
)
from .distillation import (
    CompactNeuralTissueSurrogate,
    DistillationReport,
    distill_research_physics_to_mobile,
)
from .exporters import (
    export_blender_driver_json,
    export_ue5_riglogic_json,
    export_webgpu_stream_json,
)
from .expression import ExpressionEngine
from .eye_intelligence import EyeAndAutonomicEngine
from .hydrostat import (
    HydrostatTongueTelemetry,
    MuscularHydrostatAndLipSolver,
    REGIONAL_SKIN_MATERIALS,
    RegionalSkinMaterial,
    SagittalLipMechanicsTelemetry,
)
from .inverse_biomechanics import (
    DifferentiableForwardAnatomicalModel,
    InverseBiomechanicsResult,
    InverseBiomechanicsSolver,
)
from .motor_cortex import (
    ContinuumDynamicsTelemetry,
    ConversationalPhase,
    DigitalMotorCortex,
    MuscleDigitalIdentity,
    PredictivePrepCommand,
    SPEECH_INTENSITY_PROFILES,
    SpeechIntensity,
)
from .muscle_physics import MusclePhysicsEngine
from .neuromusculoskeletal import (
    CervicalSpineState,
    FullUpperBodyFrame,
    MicroRealismState,
    NeuromusculoskeletalEngine,
    TissueMaterialParams,
    UpperBodyAndRespiratoryState,
)
from .protocol import (
    AudioProsodyFrame,
    AutonomicState,
    CharacterPersonality,
    CognitiveState,
    ConversationalIntent,
    EyeState,
    FacialFrame,
    JawPose,
    LipContactTelemetry,
    PhonemeEvent,
    QualityTier,
    TongueState,
)
from .quality_inspector import AnatomicalQualityInspector, QualityGateResult, run_full_quality_audit
from .runtime import MerceloNFDEngine
from .self_correction import (
    AdaptiveResolutionAllocation,
    CoContractionAndEffortState,
    RendererPhysicsCoupling,
    SelfCorrectingTactileController,
    TactileSensoryFrame,
)
from .speech_anatomy import (
    ElevenLabsStreamAligner,
    InternalSpeechAnatomySolver,
    InternalSpeechAnatomyState,
    MULTILINGUAL_PHONEME_TARGETS,
)
from .anatomical_graph import (
    AnatomicalConnectionGraph,
    AnatomicalEdge,
    AnatomicalNode,
    EarScalpCouplingState,
    EdgeMechanism,
)
from .character_profile import (
    CharacterAssetProfile,
    CharacterRegistry,
    DCCTopologyContract,
    FacialProportions,
)
from .cinema_director import (
    AnatomicalOverrideClip,
    BlinkTrackClip,
    CinematicBakeResult,
    CinematicPerformanceRenderer,
    CinematicTimeline,
    ExpressionTrackClip,
    GazeTrackClip,
    HeadNeckTrackClip,
    LightingTrackClip,
    ProductionMode,
    RenderPipelineMode,
    SpeechTrackClip,
    build_example_director_scene,
)
from .full_body import (
    FullBodyCouplingEngine,
    FullBodyNeuromusculoskeletalFrame,
    HandArticulationState,
)
from .ocular_anatomy import (
    BlinkBehavior,
    CompleteOcularAnatomyController,
    CompleteOcularAnatomyState,
    ExtraocularEyeAnatomy,
    GazeTarget,
)
from .audio_dubbing import (
    AcousticDubbingAligner,
    AcousticFrame,
    AcousticSpeechAnalyzer,
    DubbingTrack,
    MultilingualIPAPhonemizer,
    load_wav_mono,
    save_wav_mono,
)
from .stress_suite import run_10_scenario_continuous_stress_suite

# Optional NVIDIA Warp GPU/CPU volumetric 3D solver (requires warp-lang)
try:
    from .warp_physics import (
        CharacterMeshLandmarks,
        SynervaWarpVolumetricSolver,
        WarpStepTelemetry,
    )
    _WARP_EXPORTS = [
        "CharacterMeshLandmarks",
        "SynervaWarpVolumetricSolver",
        "WarpStepTelemetry",
    ]
except ImportError:  # pragma: no cover - embedded runtimes without warp-lang
    _WARP_EXPORTS = []

# Optional CV / portrait & seamless real-video dubbing modules (require opencv-python + mediapipe)
try:
    from .photo_portrait import (
        DetectedFaceRig,
        FaceDetectorUnavailableError,
        MediaPipeAnatomicalDetector,
        SynervaPhotoPortraitEngine,
    )
    from .video_dubbing import (
        DubbingQualityReport,
        SynervaVideoDubbingEngine,
        build_organic_lower_face_blend_mask,
        compute_seam_delta_rgb,
        laplacian_pyramid_blend,
    )
    _PORTRAIT_EXPORTS = [
        "DetectedFaceRig",
        "DubbingQualityReport",
        "FaceDetectorUnavailableError",
        "MediaPipeAnatomicalDetector",
        "SynervaPhotoPortraitEngine",
        "SynervaVideoDubbingEngine",
        "build_organic_lower_face_blend_mask",
        "compute_seam_delta_rgb",
        "laplacian_pyramid_blend",
    ]
except ImportError:  # pragma: no cover - optional CV dependencies
    _PORTRAIT_EXPORTS = []

__all__ = [
    "ARKIT_52_NAMES",
    "ARKit52ToMuscleLifter",
    "AcousticDubbingAligner",
    "AcousticFrame",
    "AcousticSpeechAnalyzer",
    "AdaptiveResolutionAllocation",
    "AnatomicalConnectionGraph",
    "AnatomicalEdge",
    "AnatomicalIdentityProfile",
    "AnatomicalNode",
    "AnatomicalOverrideClip",
    "AnatomicalQualityInspector",
    "ArticulatoryEngine",
    "AudioProsodyFrame",
    "AutonomicState",
    "BlinkBehavior",
    "BlinkTrackClip",
    "CalibratedRegionMaterial",
    "CervicalSpineState",
    "CharacterAssetProfile",
    "CharacterPersonality",
    "CharacterRegistry",
    "CinematicBakeResult",
    "CinematicPerformanceRenderer",
    "CinematicTimeline",
    "CoContractionAndEffortState",
    "CognitiveState",
    "CompactNeuralTissueSurrogate",
    "CompleteOcularAnatomyController",
    "CompleteOcularAnatomyState",
    "ContinuumDynamicsTelemetry",
    "ConversationalIntent",
    "ConversationalPhase",
    "DCCTopologyContract",
    "DifferentiableForwardAnatomicalModel",
    "DigitalMotorCortex",
    "DistillationReport",
    "DubbingTrack",
    "EarScalpCouplingState",
    "EdgeMechanism",
    "ElevenLabsStreamAligner",
    "EndToEndLatencyBudget",
    "ExpressionEngine",
    "ExpressionTrackClip",
    "ExtraocularEyeAnatomy",
    "EyeAndAutonomicEngine",
    "EyeState",
    "FAT_COMPARTMENTS",
    "FacialAnatomyAtlas",
    "FacialFrame",
    "FacialProportions",
    "FullBodyCouplingEngine",
    "FullBodyNeuromusculoskeletalFrame",
    "FullUpperBodyFrame",
    "GazeTarget",
    "GazeTrackClip",
    "HandArticulationState",
    "HeadNeckTrackClip",
    "HydrostatTongueTelemetry",
    "InternalSpeechAnatomySolver",
    "InternalSpeechAnatomyState",
    "InverseBiomechanicsResult",
    "InverseBiomechanicsSolver",
    "JawPose",
    "LightingTrackClip",
    "LipContactTelemetry",
    "MULTILINGUAL_PHONEME_TARGETS",
    "MUSCLE_INDEX",
    "MUSCLE_NAMES",
    "MUSCLE_SPECS",
    "MerceloNFDEngine",
    "MicroRealismState",
    "MultilingualIPAPhonemizer",
    "MuscleDigitalIdentity",
    "MusclePhysicsEngine",
    "MuscularHydrostatAndLipSolver",
    "NINE_REGION_MATERIALS",
    "NUM_MUSCLES",
    "NVIDIA_A2F_COMPATIBILITY_SPEC",
    "NeuralCorrectiveEngine",
    "NeuromusculoskeletalEngine",
    "PHONEME_TARGETS",
    "PhonemeEvent",
    "PredictivePrepCommand",
    "ProductionMode",
    "QualityGateResult",
    "QualityTier",
    "REGIONAL_SKIN_MATERIALS",
    "RETAINING_LIGAMENTS",
    "RegionalSkinMaterial",
    "RenderPipelineMode",
    "RendererPhysicsCoupling",
    "SPEAKING_STYLE_PROFILES",
    "SPEECH_INTENSITY_PROFILES",
    "SagittalLipMechanicsTelemetry",
    "ScientificAnatomicalDatabase",
    "SelfCorrectingTactileController",
    "SpeakingStyle",
    "SpeakingStyleProfile",
    "SpeechIntensity",
    "SpeechTrackClip",
    "StreamingAudioAccumulator",
    "TISSUE_CONSTITUTIVE_MODELS",
    "TactileSensoryFrame",
    "TissueMaterialParams",
    "TongueState",
    "UpperBodyAndRespiratoryState",
    "build_example_director_scene",
    "distill_research_physics_to_mobile",
    "elevenlabs_alignment_to_phonemes",
    "export_blender_driver_json",
    "export_ue5_riglogic_json",
    "export_webgpu_stream_json",
    "load_wav_mono",
    "run_10_scenario_continuous_stress_suite",
    "run_controlled_benchmark",
    "run_full_quality_audit",
    "save_wav_mono",
    "text_to_phoneme_timeline",
    *_WARP_EXPORTS,
    *_PORTRAIT_EXPORTS,
]
