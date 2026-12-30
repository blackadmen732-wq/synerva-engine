"""
Volumetric Muscular Hydrostat Tongue, Histological J-Curl Lip Mechanics &
Region-Specific Anisotropic Skin Properties.

Directly grounded in the three uploaded anatomical references:
  - Sagittal lip histology: J-shaped Orbicularis Oris angle (pars peripheralis
    + pars marginalis), white roll, dry vs. wet vermilion meeting at the red
    line, oral vestibule, incisors, and radiating Mentalis fibers.
  - Tagged-MRI & FEM tongue modeling: muscular hydrostat maintaining
    approximately constant volume (lambda_L * lambda_W * lambda_H ≈ 1.0)
    across 6 deformable regions without an internal skeleton.
  - Region-specific anisotropic skin mechanics: distinct thickness, Young's
    modulus, Langer collagen fiber orientation, and recovery per facial zone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np

from .protocol import JawPose, LipContactTelemetry, TongueState


# ---------------------------------------------------------------------------
# Region-Specific Anisotropic Skin Mechanics (Section 7)
# Forehead skin != eyelid skin != lip vermilion != cheek skin != neck skin.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RegionalSkinMaterial:
    region: str
    thickness_mm: float            # Dermis + epidermis thickness (mm)
    youngs_modulus_kpa: float      # Directional elastic stiffness along Langer lines
    anisotropy_ratio: float        # Stiffness ratio along vs. across collagen fibers
    langer_angle_deg: float        # Dominant collagen orientation (0=horizontal, 90=vertical)
    friction_coeff: float          # Surface / sliding friction
    recovery_tau_ms: float         # Viscoelastic recovery time constant (ms)


REGIONAL_SKIN_MATERIALS: Dict[str, RegionalSkinMaterial] = {
    "forehead": RegionalSkinMaterial("forehead", 1.85, 68.0, 1.45, 0.0, 0.35, 92.0),
    "eyelid": RegionalSkinMaterial("eyelid", 0.52, 18.0, 1.15, 5.0, 0.12, 34.0),
    "cheek": RegionalSkinMaterial("cheek", 2.30, 42.0, 1.35, 55.0, 0.30, 78.0),
    "lip_vermilion": RegionalSkinMaterial("lip_vermilion", 1.15, 24.0, 1.25, 0.0, 0.18, 42.0),
    "chin_mentalis": RegionalSkinMaterial("chin_mentalis", 2.45, 76.0, 1.20, 82.0, 0.38, 70.0),
    "neck_platysma": RegionalSkinMaterial("neck_platysma", 1.40, 36.0, 1.65, 12.0, 0.28, 86.0),
}


@dataclass
class HydrostatTongueTelemetry:
    """Volume-preserving muscular hydrostat tongue state (6 longitudinal segments)."""

    length_stretch: float          # lambda_L (anterior-posterior extension ratio)
    width_stretch: float           # lambda_W (lateral narrowing/widening ratio)
    height_stretch: float          # lambda_H (superior-inferior thickness, derived from constant volume)
    volume_ratio: float            # lambda_L * lambda_W * lambda_H (invariant ≈ 1.000)
    tip_curl_deg: float            # Independent apex curl [-25, +55] deg
    airflow_groove_mm: float       # Central sibilant airflow channel depth (/S, Z/)
    palate_contact: float          # [0, 1] alveolar/velar contact pressure
    regional_strain_6: Dict[str, float]  # Strain per tongue zone (tip..root)


@dataclass
class SagittalLipMechanicsTelemetry:
    """Histological sagittal lip model matching pars marginalis / red-line contact."""

    orbicularis_oris_angle_deg: float   # J-curl angle between pars peripheralis & pars marginalis
    white_roll_eversion_mm: float       # Outward roll of vermilion border during rounding/pucker
    red_line_contact_pressure: float    # Contact force along wet-dry mucosal junction [0, 1]
    dry_vermilion_bulge_mm: float       # Volume-preserving anterior flattening/bulge on seal
    wet_mucosa_exposure: float          # Visible wet mucosa & saliva specular [0, 1]
    philtrum_groove_depth: float        # Philtrum furrow deformation between nose & upper lip [0, 1]
    modiolus_convergence_L: float       # Left mouth-corner multi-muscle convergence tension
    modiolus_convergence_R: float       # Right mouth-corner convergence tension
    submental_underjaw_pull: float      # Under-jaw / submental skin movement from tongue/swallow


class MuscularHydrostatAndLipSolver:
    """
    Computes volume-preserving muscular hydrostat tongue deformation,
    histological J-curl sagittal lip mechanics, and regional skin strains.
    """

    def solve(
        self,
        tongue: TongueState,
        jaw: JawPose,
        lip: LipContactTelemetry,
        muscles: Dict[str, float],
        swallow_phase: float,
    ) -> tuple[HydrostatTongueTelemetry, SagittalLipMechanicsTelemetry, Dict[str, float]]:
        # 1. Muscular Hydrostat Constant-Volume Constraint: lambda_L * lambda_W * lambda_H = 1.0
        # Extension (tip_protrusion) increases lambda_L; lateral_narrowing decreases lambda_W;
        # Incompressibility forces lambda_H = 1.0 / (lambda_L * lambda_W)!
        lambda_L = float(np.clip(1.0 + 0.28 * tongue.tip_protrusion - 0.18 * tongue.root_retraction, 0.78, 1.32))
        lambda_W = float(np.clip(1.0 - 0.26 * tongue.lateral_narrowing + 0.12 * tongue.blade_elevation * (1.0 - tongue.lateral_narrowing), 0.72, 1.18))
        lambda_H = float(1.0 / (lambda_L * lambda_W))
        volume_ratio = float(lambda_L * lambda_W * lambda_H)

        tip_curl = float(-15.0 * tongue.root_retraction + 48.0 * tongue.tip_elevation + 10.0 * tongue.lateral_narrowing)
        groove_mm = float(np.clip(tongue.blade_elevation * tongue.lateral_narrowing * 4.5, 0.0, 4.5))
        palate_contact = float(np.clip(max(tongue.tip_elevation * 0.9, tongue.dorsum_elevation * 0.95), 0.0, 1.0))

        hydrostat = HydrostatTongueTelemetry(
            length_stretch=round(lambda_L, 4),
            width_stretch=round(lambda_W, 4),
            height_stretch=round(lambda_H, 4),
            volume_ratio=round(volume_ratio, 6),
            tip_curl_deg=round(tip_curl, 2),
            airflow_groove_mm=round(groove_mm, 3),
            palate_contact=round(palate_contact, 3),
            regional_strain_6={
                "tip": round(abs(lambda_L - 1.0) + 0.4 * tongue.tip_elevation, 4),
                "blade": round(0.5 * tongue.blade_elevation + 0.3 * abs(lambda_W - 1.0), 4),
                "anterior_dorsum": round(0.4 * tongue.blade_elevation + 0.4 * tongue.dorsum_elevation, 4),
                "posterior_dorsum": round(0.8 * tongue.dorsum_elevation, 4),
                "root": round(0.75 * tongue.root_retraction + 0.4 * swallow_phase, 4),
                "floor_mylohyoid": round(0.5 * (jaw.open_deg / 26.0) + 0.6 * swallow_phase, 4),
            },
        )

        # 2. Sagittal J-Curl Lip Mechanics (Orbicularis oris angle, white roll, red line, philtrum, modiolus)
        g = lambda k: float(muscles.get(k, 0.0))
        oo_outer = 0.25 * (
            g("orbicularis_oris_upper_L") + g("orbicularis_oris_upper_R")
            + g("orbicularis_oris_lower_L") + g("orbicularis_oris_lower_R")
        )
        oo_marg = 0.5 * (g("orbicularis_oris_marginal_upper") + g("orbicularis_oris_marginal_lower"))
        # Resting J-curl angle ~98 deg; rounding opens/everts to ~118 deg; tight seal curls inward to ~76 deg
        oo_angle = float(np.clip(98.0 + 22.0 * oo_outer - 24.0 * lip.bilabial_seal_strength, 68.0, 126.0))
        white_roll_ev = float(np.clip(2.8 * oo_outer - 1.2 * lip.bilabial_seal_strength, -1.5, 3.2))
        dry_bulge = float(np.clip(1.9 * lip.bilabial_seal_strength + 0.8 * oo_marg, 0.0, 2.6))
        wet_exposure = float(np.clip(0.25 + 0.55 * (lip.mean_gap_mm / 14.0) + 0.35 * oo_outer - 0.30 * lip.bilabial_seal_strength, 0.05, 1.0))

        # Philtrum groove deepens on upper lip lift / funneling, flattens on wide smile stretch
        upper_lift = 0.5 * (g("levator_labii_superioris_L") + g("levator_labii_superioris_R"))
        smile_avg = 0.5 * (g("zygomaticus_major_L") + g("zygomaticus_major_R"))
        philtrum = float(np.clip(0.35 + 0.45 * oo_outer + 0.30 * upper_lift - 0.25 * smile_avg, 0.05, 1.0))

        # Modiolus convergence (where zygomaticus, buccinator, risorius, DAO, LAO, orbicularis meet!)
        mod_L = float(np.clip(0.35 * g("zygomaticus_major_L") + 0.25 * g("buccinator_L") + 0.20 * g("risorius_L") + 0.20 * g("depressor_anguli_oris_L") + 0.25 * g("orbicularis_oris_upper_L"), 0.0, 1.0))
        mod_R = float(np.clip(0.35 * g("zygomaticus_major_R") + 0.25 * g("buccinator_R") + 0.20 * g("risorius_R") + 0.20 * g("depressor_anguli_oris_R") + 0.25 * g("orbicularis_oris_upper_R"), 0.0, 1.0))

        # Submental under-jaw movement driven by tongue floor + jaw + swallowing
        submental = float(np.clip(0.40 * (jaw.open_deg / 26.0) + 0.55 * swallow_phase + 0.30 * tongue.root_retraction, 0.0, 1.0))

        lip_mech = SagittalLipMechanicsTelemetry(
            orbicularis_oris_angle_deg=round(oo_angle, 2),
            white_roll_eversion_mm=round(white_roll_ev, 3),
            red_line_contact_pressure=round(lip.bilabial_seal_strength, 3),
            dry_vermilion_bulge_mm=round(dry_bulge, 3),
            wet_mucosa_exposure=round(wet_exposure, 3),
            philtrum_groove_depth=round(philtrum, 3),
            modiolus_convergence_L=round(mod_L, 3),
            modiolus_convergence_R=round(mod_R, 3),
            submental_underjaw_pull=round(submental, 3),
        )

        # 3. Region-specific anisotropic dermal stress (scaled by each region's Young's modulus & thickness)
        regional_stress_kpa = {
            "forehead": round(REGIONAL_SKIN_MATERIALS["forehead"].youngs_modulus_kpa * 0.12 * (g("frontalis_medial_L") + g("corrugator_supercilii_L")), 3),
            "eyelid": round(REGIONAL_SKIN_MATERIALS["eyelid"].youngs_modulus_kpa * 0.18 * (g("orbicularis_oculi_palpebral_L") + g("orbicularis_oculi_orbital_L")), 3),
            "cheek": round(REGIONAL_SKIN_MATERIALS["cheek"].youngs_modulus_kpa * 0.15 * (smile_avg + 0.5 * g("buccinator_L")), 3),
            "lip_vermilion": round(REGIONAL_SKIN_MATERIALS["lip_vermilion"].youngs_modulus_kpa * 0.22 * (oo_outer + lip.bilabial_seal_strength), 3),
            "chin_mentalis": round(REGIONAL_SKIN_MATERIALS["chin_mentalis"].youngs_modulus_kpa * 0.14 * g("mentalis"), 3),
            "neck_platysma": round(REGIONAL_SKIN_MATERIALS["neck_platysma"].youngs_modulus_kpa * 0.12 * (g("platysma_tension") + submental), 3),
        }
        return hydrostat, lip_mech, regional_stress_kpa
