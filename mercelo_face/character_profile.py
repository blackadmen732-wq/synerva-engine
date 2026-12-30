"""
Character-Agnostic Asset Architecture for Multi-Character Video Production.

Cleanly separates:
  - SHARED ENGINE CORE (reusable across every compatible digital human):
      Anatomical simulation, muscle coordination, ocular/blink controller,
      speech articulation, tissue physics, and cinematic timeline.
  - INDIVIDUAL CHARACTER ASSET PROFILE:
      Appearance, facial proportions (IPD, jaw, lips, cheeks, eye aperture),
      muscle geometry scales, skin/material calibration, ear mobility, and
      Blender/UE5 topology fitting contract.

Mila is simply one character asset loaded into the same reusable engine
alongside any other compatible digital human (e.g. Marcus, Elena, or external
Blender/MetaHuman imports).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .anatomical_db import AnatomicalIdentityProfile
from .neuromusculoskeletal import TissueMaterialParams
from .protocol import CharacterPersonality


@dataclass(frozen=True)
class FacialProportions:
    """Individual skeletal & soft-tissue proportions for anatomical retargeting."""

    interpupillary_distance_m: float = 0.063   # Typical adult range 0.056 - 0.072 m
    resting_eye_aperture_mm: float = 10.5
    jaw_length_scale: float = 1.0
    lip_thickness_scale: float = 1.0
    cheek_volume_scale: float = 1.0
    brow_arch_height_scale: float = 1.0
    neck_length_scale: float = 1.0


@dataclass(frozen=True)
class DCCTopologyContract:
    """
    Compatibility manifest for importing arbitrary characters from Blender / UE5.
    Explicitly documents the anatomical fitting requirement: arbitrary character
    meshes need calibrated anatomical landmarks & compatible facial topology so
    internal skull, jaw, muscles, and eyeballs fit without penetration.
    """

    schema_version: str = "mercelo-nfd-topology-v1.0"
    required_landmark_groups: Tuple[str, ...] = (
        "medial_lateral_canthi_LR",
        "eyeball_centers_and_corneal_apex_LR",
        "tmj_condyle_pivot_LR",
        "upper_lower_incisor_arch",
        "modiolus_commissures_LR",
        "alar_base_and_nasal_radix",
        "glabella_and_supraorbital_rim",
        "galea_and_auricular_root_LR",
        "c1_c7_cervical_chain",
    )
    supported_dcc_targets: Tuple[str, ...] = ("Blender 4.x", "Unreal Engine 5 (MetaHuman/RigLogic)", "WebGPU")
    requires_calibrated_internal_fit: bool = True


@dataclass
class CharacterAssetProfile:
    """Complete character-specific configuration loaded into MerceloNFDEngine."""

    character_id: str
    display_name: str
    archetype: str
    proportions: FacialProportions
    personality: CharacterPersonality
    identity: AnatomicalIdentityProfile
    materials: TissueMaterialParams
    ear_mobility_gain: float = 0.20  # Subtle & character-dependent [0.05, 0.45]
    muscle_geometry_scales: Dict[str, float] = field(default_factory=dict)
    dcc_contract: DCCTopologyContract = field(default_factory=DCCTopologyContract)

    def to_dict(self) -> Dict[str, object]:
        return {
            "character_id": self.character_id,
            "display_name": self.display_name,
            "archetype": self.archetype,
            "ear_mobility_gain": self.ear_mobility_gain,
            "proportions": {
                "interpupillary_distance_m": self.proportions.interpupillary_distance_m,
                "resting_eye_aperture_mm": self.proportions.resting_eye_aperture_mm,
                "jaw_length_scale": self.proportions.jaw_length_scale,
                "lip_thickness_scale": self.proportions.lip_thickness_scale,
                "cheek_volume_scale": self.proportions.cheek_volume_scale,
                "brow_arch_height_scale": self.proportions.brow_arch_height_scale,
                "neck_length_scale": self.proportions.neck_length_scale,
            },
            "personality": {
                "name": self.personality.name,
                "expressiveness": self.personality.expressiveness,
                "asymmetry_bias": self.personality.asymmetry_bias,
                "warmth_baseline": self.personality.warmth_baseline,
                "blink_rate_hz": self.personality.blink_rate_hz,
                "gaze_hold_tendency": self.personality.gaze_hold_tendency,
            },
            "materials": {
                "skin_elasticity": self.materials.skin_elasticity,
                "fat_volume_factor": self.materials.fat_volume_factor,
                "fascia_stiffness": self.materials.fascia_stiffness,
                "muscle_stiffness": self.materials.muscle_stiffness,
            },
            "muscle_geometry_scales": dict(self.muscle_geometry_scales),
            "dcc_contract": {
                "schema_version": self.dcc_contract.schema_version,
                "required_landmark_groups": list(self.dcc_contract.required_landmark_groups),
                "supported_dcc_targets": list(self.dcc_contract.supported_dcc_targets),
                "requires_calibrated_internal_fit": self.dcc_contract.requires_calibrated_internal_fit,
            },
        }


class CharacterRegistry:
    """
    Built-in library of distinct digital-human character assets demonstrating
    character-agnostic reuse across the exact same NFD anatomical engine.
    """

    @staticmethod
    def mila() -> CharacterAssetProfile:
        return CharacterAssetProfile(
            character_id="mila_mercelo_v1",
            display_name="Mila",
            archetype="Warm, expressive conversational & cinematic lead",
            proportions=FacialProportions(
                interpupillary_distance_m=0.063,
                resting_eye_aperture_mm=10.8,
                jaw_length_scale=0.96,
                lip_thickness_scale=1.08,
                cheek_volume_scale=1.04,
                brow_arch_height_scale=1.05,
                neck_length_scale=1.02,
            ),
            personality=CharacterPersonality.mila_default(),
            identity=AnatomicalIdentityProfile.mila(),
            materials=TissueMaterialParams(
                skin_elasticity=0.62,
                fat_volume_factor=0.50,
                fascia_stiffness=0.68,
                muscle_stiffness=0.72,
            ),
            ear_mobility_gain=0.18,
            muscle_geometry_scales={"zygomaticus_major_L": 1.06, "zygomaticus_major_R": 1.02, "frontalis_medial_L": 1.04},
        )

    @staticmethod
    def marcus() -> CharacterAssetProfile:
        return CharacterAssetProfile(
            character_id="marcus_cinema_v1",
            display_name="Marcus",
            archetype="Measured dramatic male character with stronger jaw & thicker dermis",
            proportions=FacialProportions(
                interpupillary_distance_m=0.068,
                resting_eye_aperture_mm=9.6,
                jaw_length_scale=1.14,
                lip_thickness_scale=0.90,
                cheek_volume_scale=0.92,
                brow_arch_height_scale=0.92,
                neck_length_scale=0.96,
            ),
            personality=CharacterPersonality(
                name="Marcus",
                expressiveness=0.66,
                asymmetry_bias=0.16,
                warmth_baseline=0.20,
                blink_rate_hz=0.22,
                gaze_hold_tendency=0.84,
                micro_expression_sensitivity=0.70,
                lip_precision_weight=1.0,
            ),
            identity=AnatomicalIdentityProfile(
                character_id="marcus_cinema_v1",
                display_name="Marcus",
                lip_thickness_mm=8.2,
                cheek_fat_volume_scale=0.44,
                resting_muscle_tone=0.09,
                natural_asymmetry_lr=0.16,
                jaw_width_mm=112.0,
                interpupillary_distance_mm=68.0,
                cupids_bow_prominence=0.54,
                speaking_rhythm_wpm=142.0,
                gaze_hold_habit=0.84,
                expressive_regulation_cap=0.82,
            ),
            materials=TissueMaterialParams(
                skin_elasticity=0.46,
                fat_volume_factor=0.40,
                fascia_stiffness=0.78,
                muscle_stiffness=0.82,
            ),
            ear_mobility_gain=0.12,
            muscle_geometry_scales={"masseter_clench": 1.22, "temporalis_clench": 1.18, "corrugator_supercilii_L": 1.12},
        )

    @staticmethod
    def elena() -> CharacterAssetProfile:
        return CharacterAssetProfile(
            character_id="elena_editorial_v1",
            display_name="Elena",
            archetype="High-responsiveness editorial & close-up cinema character",
            proportions=FacialProportions(
                interpupillary_distance_m=0.060,
                resting_eye_aperture_mm=11.2,
                jaw_length_scale=0.93,
                lip_thickness_scale=1.02,
                cheek_volume_scale=0.96,
                brow_arch_height_scale=1.10,
                neck_length_scale=1.06,
            ),
            personality=CharacterPersonality(
                name="Elena",
                expressiveness=0.92,
                asymmetry_bias=0.10,
                warmth_baseline=0.32,
                blink_rate_hz=0.30,
                gaze_hold_tendency=0.74,
                micro_expression_sensitivity=0.94,
                lip_precision_weight=1.05,
            ),
            identity=AnatomicalIdentityProfile(
                character_id="elena_editorial_v1",
                display_name="Elena",
                lip_thickness_mm=9.8,
                cheek_fat_volume_scale=0.50,
                resting_muscle_tone=0.05,
                natural_asymmetry_lr=0.10,
                jaw_width_mm=92.0,
                interpupillary_distance_mm=60.0,
                cupids_bow_prominence=0.78,
                speaking_rhythm_wpm=166.0,
                gaze_hold_habit=0.74,
                expressive_regulation_cap=0.96,
            ),
            materials=TissueMaterialParams(
                skin_elasticity=0.70,
                fat_volume_factor=0.46,
                fascia_stiffness=0.60,
                muscle_stiffness=0.62,
            ),
            ear_mobility_gain=0.26,
            muscle_geometry_scales={"frontalis_lateral_L": 1.14, "frontalis_lateral_R": 1.10, "orbicularis_oculi_orbital_L": 1.08},
        )

    @classmethod
    def list_profiles(cls) -> List[CharacterAssetProfile]:
        return [cls.mila(), cls.marcus(), cls.elena()]

    @classmethod
    def get(cls, name_or_id: str) -> CharacterAssetProfile:
        key = name_or_id.strip().lower()
        for prof in cls.list_profiles():
            if key in (prof.character_id.lower(), prof.display_name.lower()):
                return prof
        raise KeyError(f"Unknown character profile '{name_or_id}'. Available: mila, marcus, elena")
