"""
Scientific Anatomical Database & 7-Module mercelo. Proprietary Architecture Facade.

Implements:
1. Calibrated 9-Region Material Database (Eyelids, Forehead, Cheeks, Nose, Lips,
   Chin, Jawline, Temples, Neck) + 9 Constitutive Tissue Models (Muscle, Fat,
   Skin, Fascia, Ligaments, Bone, Cartilage, Tongue Hydrostat, Frictional Lips).
2. Persistent Character Anatomical Identity (`AnatomicalIdentityProfile`) so
   Mila retains her proportions, resting tone, lip thickness, cheek volume, and
   asymmetry across every conversation — and licensees can register new digital
   humans without rebuilding anatomical relationships.
3. Serializable JSON export (`export_scientific_database_json`) of all 52
   muscles, 10 fat pads, 8 retaining ligaments, 9 regions, and constitutive specs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict
import json

from .anatomy import FAT_COMPARTMENTS, MUSCLE_SPECS, RETAINING_LIGAMENTS


@dataclass(frozen=True)
class CalibratedRegionMaterial:
    """Calibrated biomechanical properties for each of the 9 head/neck regions."""

    region: str
    required_behavior: str
    constitutive_model: str
    thickness_mm: float
    stiffness_kpa: float
    density_kg_m3: float
    damping_ratio: float
    friction_coeff: float
    langer_angle_deg: float


# All 9 Calibrated Head & Neck Regions (Section 3)
NINE_REGION_MATERIALS: Dict[str, CalibratedRegionMaterial] = {
    "eyelids": CalibratedRegionMaterial("eyelids", "Extremely flexible, thin tissue", "layered_anisotropic_elastic", 0.52, 18.0, 1040.0, 0.22, 0.12, 5.0),
    "forehead": CalibratedRegionMaterial("forehead", "Directional stretching and folding", "layered_anisotropic_elastic", 1.85, 68.0, 1090.0, 0.34, 0.35, 0.0),
    "cheeks": CalibratedRegionMaterial("cheeks", "Soft volumetric displacement", "incompressible_viscoelastic", 2.30, 42.0, 1010.0, 0.42, 0.30, 55.0),
    "nose": CalibratedRegionMaterial("nose", "Cartilage-supported deformation", "deformable_cartilage_composite", 1.90, 185.0, 1120.0, 0.38, 0.34, 90.0),
    "lips": CalibratedRegionMaterial("lips", "Flexible, compressible contact tissue", "frictional_contact_viscoelastic", 1.15, 24.0, 1050.0, 0.30, 0.18, 0.0),
    "chin": CalibratedRegionMaterial("chin", "Muscle-driven dimpling", "fibrous_dermal_attachment", 2.45, 76.0, 1100.0, 0.36, 0.38, 82.0),
    "jawline": CalibratedRegionMaterial("jawline", "Bone-supported skin and fat movement", "sliding_smas_over_bone", 2.10, 54.0, 1060.0, 0.35, 0.28, 30.0),
    "temples": CalibratedRegionMaterial("temples", "Muscle contraction and contour changes", "temporalis_fascia_sheath", 1.60, 62.0, 1075.0, 0.33, 0.30, 75.0),
    "neck": CalibratedRegionMaterial("neck", "Large stretching, twisting and folding", "high_strain_anisotropic_elastic", 1.40, 36.0, 1060.0, 0.40, 0.28, 12.0),
}

# All 9 Constitutive Tissue Models (Section 5)
TISSUE_CONSTITUTIVE_MODELS: Dict[str, Dict[str, object]] = {
    "muscle": {"model": "active_anisotropic_hyperelastic", "poisson_ratio": 0.495, "lateral_bulge": True},
    "fat": {"model": "nearly_incompressible_viscoelastic", "poisson_ratio": 0.498, "volume_preserved": True},
    "skin": {"model": "layered_anisotropic_elastic", "poisson_ratio": 0.46, "langer_lines": True},
    "fascia": {"model": "directional_tensile_constraints", "poisson_ratio": 0.45, "force_transmission": True},
    "ligaments": {"model": "nonlinear_tension_attachment", "poisson_ratio": 0.42, "osteocutaneous_anchor": True},
    "bone": {"model": "rigid_body_dynamics", "deformable": False, "teeth_rigid": True},
    "cartilage": {"model": "deformable_load_resistant", "poisson_ratio": 0.44, "nasal_valve_support": True},
    "tongue": {"model": "volume_preserving_muscular_hydrostat", "volume_invariant": 1.0, "skeleton": False},
    "lips": {"model": "deformable_tissue_frictional_contact", "penetration_target_mm": 0.0, "wet_peel": True},
}


@dataclass(frozen=True)
class AnatomicalIdentityProfile:
    """
    Persistent anatomical identity (Section 7) ensuring Mila never looks like a
    different person across varying emotions, intensities, or languages.
    """

    character_id: str = "mila_mercelo_v1"
    display_name: str = "Mila"
    lip_thickness_mm: float = 9.4
    cheek_fat_volume_scale: float = 0.56
    resting_muscle_tone: float = 0.06
    natural_asymmetry_lr: float = 0.12
    jaw_width_mm: float = 96.0
    interpupillary_distance_mm: float = 63.0
    cupids_bow_prominence: float = 0.72
    speaking_rhythm_wpm: float = 155.0
    gaze_hold_habit: float = 0.76
    expressive_regulation_cap: float = 0.94

    @classmethod
    def mila(cls) -> "AnatomicalIdentityProfile":
        return cls()


class ScientificAnatomicalDatabase:
    """Persistent, inspectable scientific registry for mercelo. AnatomyCore."""

    def __init__(self, identity: AnatomicalIdentityProfile | None = None) -> None:
        self.identity = identity or AnatomicalIdentityProfile.mila()
        self.regions = NINE_REGION_MATERIALS
        self.constitutive_models = TISSUE_CONSTITUTIVE_MODELS
        self.muscles = MUSCLE_SPECS
        self.fat_compartments = FAT_COMPARTMENTS
        self.retaining_ligaments = RETAINING_LIGAMENTS

    def summary(self) -> Dict[str, object]:
        return {
            "character_id": self.identity.character_id,
            "display_name": self.identity.display_name,
            "muscle_count": len(self.muscles),
            "region_count": len(self.regions),
            "constitutive_tissue_types": len(self.constitutive_models),
            "fat_compartment_count": len(self.fat_compartments),
            "retaining_ligament_count": len(self.retaining_ligaments),
        }

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": "mercelo.nfd.anatomical_database.v1",
            "identity": asdict(self.identity),
            "regions_9": {k: asdict(v) for k, v in self.regions.items()},
            "constitutive_models_9": self.constitutive_models,
            "muscles_52": [
                {
                    **asdict(m),
                    "fiber_direction_unit": [round(float(x), 4) for x in m.fiber_direction],
                }
                for m in self.muscles
            ],
            "fat_compartments_10": [asdict(f) for f in self.fat_compartments],
            "retaining_ligaments_8": [asdict(r) for r in self.retaining_ligaments],
        }

    def export_json(self, output_path: str) -> str:
        Path(output_path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return output_path
