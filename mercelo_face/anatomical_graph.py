"""
Connected Ear, Scalp & Facial Anatomical Connection Graph (Character-Agnostic).

Implements the structures ordinary character rigs ignore:
  - Anterior auricular muscle (L/R): pulls ear forward
  - Superior auricular muscle (L/R): elevates ear
  - Posterior auricular muscle (L/R): pulls ear backward
  - Temporalis (L/R): jaw movement & temple deformation
  - Frontalis (L/R): forehead & eyebrow movement
  - Occipitalis (L/R): posterior scalp pull
  - Epicranial aponeurosis (galea aponeurotica): fibrous sheet transmitting
    tension bidirectionally across forehead, temples, scalp, and ears
  - Auricular cartilage (L/R): flexible ear structure (strictly subtle and
    character-dependent via `ear_mobility_gain` so motion remains realistic)

Defines a reusable `AnatomicalConnectionGraph` once so any director request
(e.g. forceful squint, brow raise, jaw clench, smile) automatically propagates
both:
  1. ACTIVE_NEURAL_SYNERGY edges (motor-neuron co-activation)
  2. PASSIVE_TISSUE_FORCE edges (fascia, SMAS, and galea mechanical transfer)
  3. ANTAGONISM_RESISTANCE edges (opposing muscle damping)
  4. CARTILAGE_ANCHOR edges (elastic structural support & limits)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Tuple
import numpy as np


class EdgeMechanism(str, Enum):
    """Distinguishes active motor recruitment from passive mechanical tissue transfer."""

    ACTIVE_NEURAL_SYNERGY = "active_neural_synergy"
    PASSIVE_TISSUE_FORCE = "passive_tissue_force"
    ANTAGONISM_RESISTANCE = "antagonism_resistance"
    CARTILAGE_ANCHOR = "cartilage_anchor"


@dataclass(frozen=True)
class AnatomicalNode:
    """Node in the reusable head-scalp-ear anatomical connection graph."""

    node_id: str
    tissue_class: str  # "muscle" | "aponeurosis" | "fascia" | "cartilage" | "fat" | "skin" | "tendon"
    region: str        # "eye" | "brow" | "cheek" | "nose" | "mouth" | "temple" | "scalp" | "ear" | "jaw"
    stiffness_kpa: float
    damping_ratio: float


@dataclass(frozen=True)
class AnatomicalEdge:
    """Directed mechanical or neural relationship between two anatomical structures."""

    source: str
    target: str
    mechanism: EdgeMechanism
    weight: float
    description: str = ""


@dataclass
class EarScalpCouplingState:
    """Per-frame state of the connected ear, temple, scalp & galea aponeurotica complex."""

    anterior_auricular_L: float = 0.0
    anterior_auricular_R: float = 0.0
    superior_auricular_L: float = 0.0
    superior_auricular_R: float = 0.0
    posterior_auricular_L: float = 0.0
    posterior_auricular_R: float = 0.0
    occipitalis_L: float = 0.0
    occipitalis_R: float = 0.0
    epicranial_aponeurosis_tension: float = 0.0  # Galea fibrous sheet strain [0, 1]
    temple_fascia_tension_L: float = 0.0
    temple_fascia_tension_R: float = 0.0
    # Resulting subtle physical ear cartilage displacements (mm, typically 0.0 - 1.5 mm)
    ear_displacement_L_mm: Tuple[float, float] = (0.0, 0.0)  # (anterior_posterior_mm, superior_inferior_mm)
    ear_displacement_R_mm: Tuple[float, float] = (0.0, 0.0)
    auricular_cartilage_flex_L: float = 0.0
    auricular_cartilage_flex_R: float = 0.0
    # Full graph breakdown separating active neural vs passive mechanical propagation
    active_node_forces: Dict[str, float] = field(default_factory=dict)
    passive_node_forces: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "auricular_muscles": {
                "anterior_L": round(self.anterior_auricular_L, 4),
                "anterior_R": round(self.anterior_auricular_R, 4),
                "superior_L": round(self.superior_auricular_L, 4),
                "superior_R": round(self.superior_auricular_R, 4),
                "posterior_L": round(self.posterior_auricular_L, 4),
                "posterior_R": round(self.posterior_auricular_R, 4),
            },
            "scalp_and_galea": {
                "occipitalis_L": round(self.occipitalis_L, 4),
                "occipitalis_R": round(self.occipitalis_R, 4),
                "epicranial_aponeurosis_tension": round(self.epicranial_aponeurosis_tension, 4),
                "temple_fascia_tension_L": round(self.temple_fascia_tension_L, 4),
                "temple_fascia_tension_R": round(self.temple_fascia_tension_R, 4),
            },
            "ear_cartilage": {
                "ear_displacement_L_mm": [round(self.ear_displacement_L_mm[0], 3), round(self.ear_displacement_L_mm[1], 3)],
                "ear_displacement_R_mm": [round(self.ear_displacement_R_mm[0], 3), round(self.ear_displacement_R_mm[1], 3)],
                "flex_L": round(self.auricular_cartilage_flex_L, 4),
                "flex_R": round(self.auricular_cartilage_flex_R, 4),
            },
            "active_node_forces": {k: round(v, 4) for k, v in self.active_node_forces.items() if v > 1e-4},
            "passive_node_forces": {k: round(v, 4) for k, v in self.passive_node_forces.items() if v > 1e-4},
        }


class AnatomicalConnectionGraph:
    """
    Reusable anatomical connection graph encoding muscle attachments, shared
    connective tissue (SMAS, temporoparietal fascia, epicranial aponeurosis),
    neural synergies, antagonistic constraints, and auricular cartilage anchors.
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, AnatomicalNode] = {}
        self.edges: List[AnatomicalEdge] = []
        self._build_graph()

    def _add_node(self, node: AnatomicalNode) -> None:
        self.nodes[node.node_id] = node

    def _add_edge(self, src: str, dst: str, mech: EdgeMechanism, weight: float, desc: str = "") -> None:
        self.edges.append(AnatomicalEdge(src, dst, mech, float(weight), desc))

    def _build_graph(self) -> None:
        # Core head, ocular, perioral, temple, scalp & auricular nodes
        base_nodes = [
            AnatomicalNode("orbicularis_oculi_L", "muscle", "eye", 35.0, 0.25),
            AnatomicalNode("orbicularis_oculi_R", "muscle", "eye", 35.0, 0.25),
            AnatomicalNode("canthal_tendons_L", "tendon", "eye", 380.0, 0.20),
            AnatomicalNode("canthal_tendons_R", "tendon", "eye", 380.0, 0.20),
            AnatomicalNode("corrugator_L", "muscle", "brow", 42.0, 0.28),
            AnatomicalNode("corrugator_R", "muscle", "brow", 42.0, 0.28),
            AnatomicalNode("procerus_nose_bridge", "muscle", "nose", 45.0, 0.30),
            AnatomicalNode("frontalis_L", "muscle", "brow", 48.0, 0.26),
            AnatomicalNode("frontalis_R", "muscle", "brow", 48.0, 0.26),
            AnatomicalNode("zygomaticus_cheek_L", "muscle", "cheek", 38.0, 0.32),
            AnatomicalNode("zygomaticus_cheek_R", "muscle", "cheek", 38.0, 0.32),
            AnatomicalNode("smas_cheek_L", "fascia", "cheek", 240.0, 0.22),
            AnatomicalNode("smas_cheek_R", "fascia", "cheek", 240.0, 0.22),
            AnatomicalNode("temporalis_L", "muscle", "temple", 95.0, 0.30),
            AnatomicalNode("temporalis_R", "muscle", "temple", 95.0, 0.30),
            AnatomicalNode("temporoparietal_fascia_L", "fascia", "temple", 280.0, 0.20),
            AnatomicalNode("temporoparietal_fascia_R", "fascia", "temple", 280.0, 0.20),
            AnatomicalNode("epicranial_aponeurosis", "aponeurosis", "scalp", 420.0, 0.18),
            AnatomicalNode("occipitalis_L", "muscle", "scalp", 52.0, 0.28),
            AnatomicalNode("occipitalis_R", "muscle", "scalp", 52.0, 0.28),
            AnatomicalNode("anterior_auricular_L", "muscle", "ear", 32.0, 0.35),
            AnatomicalNode("anterior_auricular_R", "muscle", "ear", 32.0, 0.35),
            AnatomicalNode("superior_auricular_L", "muscle", "ear", 32.0, 0.35),
            AnatomicalNode("superior_auricular_R", "muscle", "ear", 32.0, 0.35),
            AnatomicalNode("posterior_auricular_L", "muscle", "ear", 34.0, 0.35),
            AnatomicalNode("posterior_auricular_R", "muscle", "ear", 34.0, 0.35),
            AnatomicalNode("auricular_cartilage_L", "cartilage", "ear", 1600.0, 0.16),
            AnatomicalNode("auricular_cartilage_R", "cartilage", "ear", 1600.0, 0.16),
            AnatomicalNode("crowsfeet_skin_L", "skin", "eye", 24.0, 0.38),
            AnatomicalNode("crowsfeet_skin_R", "skin", "eye", 24.0, 0.38),
            AnatomicalNode("nasal_bridge_skin", "skin", "nose", 65.0, 0.32),
        ]
        for n in base_nodes:
            self._add_node(n)

        for s in ("L", "R"):
            # Eye closure -> active neural synergies + passive tissue cascades
            self._add_edge(f"orbicularis_oculi_{s}", f"crowsfeet_skin_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.85, "Lateral orbital skin compression")
            self._add_edge(f"orbicularis_oculi_{s}", f"canthal_tendons_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.62, "Medial/lateral canthal anchor pull")
            self._add_edge(f"orbicularis_oculi_{s}", f"smas_cheek_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.42, "Inferior orbital cheek lift")
            self._add_edge(f"orbicularis_oculi_{s}", f"temporoparietal_fascia_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.36, "Lateral orbital fascia pull to temple")
            self._add_edge(f"orbicularis_oculi_{s}", f"corrugator_{s}", EdgeMechanism.ACTIVE_NEURAL_SYNERGY, 0.34, "Forceful blink/squint brow synergy")
            self._add_edge(f"orbicularis_oculi_{s}", "procerus_nose_bridge", EdgeMechanism.ACTIVE_NEURAL_SYNERGY, 0.28, "Glabella/nasal bridge scrunch")

            # Brow & forehead -> epicranial aponeurosis (galea) -> occipitalis & superior auricular
            self._add_edge(f"frontalis_{s}", "epicranial_aponeurosis", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.58, "Anterior galea tension on brow lift")
            self._add_edge(f"corrugator_{s}", "procerus_nose_bridge", EdgeMechanism.ACTIVE_NEURAL_SYNERGY, 0.46, "Glabellar frown convergence")
            self._add_edge("procerus_nose_bridge", "nasal_bridge_skin", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.78, "Transverse nasal radix fold")
            self._add_edge(f"frontalis_{s}", f"corrugator_{s}", EdgeMechanism.ANTAGONISM_RESISTANCE, 0.38, "Brow elevator vs depressor")
            self._add_edge(f"corrugator_{s}", f"frontalis_{s}", EdgeMechanism.ANTAGONISM_RESISTANCE, 0.30, "Brow depressor resists elevation")

            # Cheek / smile -> SMAS -> eye & temple
            self._add_edge(f"zygomaticus_cheek_{s}", f"smas_cheek_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.74, "Zygomatic fat/SMAS elevation")
            self._add_edge(f"smas_cheek_{s}", f"orbicularis_oculi_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.38, "Passive cheek compression into lower lid")
            self._add_edge(f"smas_cheek_{s}", f"temporoparietal_fascia_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.24, "SMAS continuous with temporoparietal fascia")

            # Jaw / temporalis -> temple fascia -> anterior & superior auricular
            self._add_edge(f"temporalis_{s}", f"temporoparietal_fascia_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.65, "Temporalis bulge tensions temple fascia")
            self._add_edge(f"temporoparietal_fascia_{s}", "epicranial_aponeurosis", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.44, "Lateral fascia merges into galea")
            self._add_edge(f"temporoparietal_fascia_{s}", f"anterior_auricular_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.35, "Temple pull on anterior ear margin")
            self._add_edge(f"temporoparietal_fascia_{s}", f"auricular_cartilage_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.22, "Passive skin/fascia glide at ear root")

            # Epicranial aponeurosis (galea) <-> occipitalis (occipitofrontalis bellies) & superior/posterior auricular
            self._add_edge(f"frontalis_{s}", f"occipitalis_{s}", EdgeMechanism.ACTIVE_NEURAL_SYNERGY, 0.28, "Occipitofrontalis counter-anchoring scalp synergy")
            self._add_edge("epicranial_aponeurosis", f"occipitalis_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.36, "Galea mechanical tension on occipital belly")
            self._add_edge("epicranial_aponeurosis", f"superior_auricular_{s}", EdgeMechanism.PASSIVE_TISSUE_FORCE, 0.38, "Galea anchors superior auricular aponeurosis")
            self._add_edge(f"occipitalis_{s}", f"posterior_auricular_{s}", EdgeMechanism.ACTIVE_NEURAL_SYNERGY, 0.32, "Occipital-auricular scalp retraction")

            # Auricular muscles -> flexible auricular cartilage
            self._add_edge(f"anterior_auricular_{s}", f"auricular_cartilage_{s}", EdgeMechanism.CARTILAGE_ANCHOR, 0.48, "Anterior helix pull")
            self._add_edge(f"superior_auricular_{s}", f"auricular_cartilage_{s}", EdgeMechanism.CARTILAGE_ANCHOR, 0.52, "Superior pinna elevation")
            self._add_edge(f"posterior_auricular_{s}", f"auricular_cartilage_{s}", EdgeMechanism.CARTILAGE_ANCHOR, 0.50, "Posterior pinna retraction")

    def propagate(
        self,
        muscle_activations: Dict[str, float],
        ear_mobility_gain: float = 0.20,
        voluntary_ear_wiggle: Tuple[float, float] = (0.0, 0.0),
    ) -> EarScalpCouplingState:
        """
        Runs 2-hop graph propagation from current facial muscle activations,
        cleanly separating active neural recruitment from passive connective
        tissue force transmission across eye, cheek, temple, scalp, and ears.

        `ear_mobility_gain` in [0.0, 1.0] keeps ear movement subtle and
        character-dependent (default 0.20 -> ~0.1–0.9 mm natural displacement).
        """
        g = lambda k: float(np.clip(muscle_activations.get(k, 0.0), 0.0, 1.0))

        # Seed active inputs from primary 52-muscle runtime state
        active: Dict[str, float] = {nid: 0.0 for nid in self.nodes}
        passive: Dict[str, float] = {nid: 0.0 for nid in self.nodes}

        for s in ("L", "R"):
            active[f"orbicularis_oculi_{s}"] = float(np.clip(
                0.70 * g(f"orbicularis_oculi_orbital_{s}") + 0.45 * g(f"orbicularis_oculi_palpebral_{s}"), 0.0, 1.0
            ))
            active[f"corrugator_{s}"] = g(f"corrugator_supercilii_{s}")
            active[f"frontalis_{s}"] = float(np.clip(0.55 * g(f"frontalis_medial_{s}") + 0.45 * g(f"frontalis_lateral_{s}"), 0.0, 1.0))
            active[f"zygomaticus_cheek_{s}"] = float(np.clip(0.75 * g(f"zygomaticus_major_{s}") + 0.35 * g(f"zygomaticus_minor_{s}"), 0.0, 1.0))
            active[f"temporalis_{s}"] = g("temporalis_clench")
        active["procerus_nose_bridge"] = g("procerus")

        # Optional voluntary ear muscle control (rare, character-dependent)
        active["posterior_auricular_L"] = float(np.clip(voluntary_ear_wiggle[0], 0.0, 1.0))
        active["posterior_auricular_R"] = float(np.clip(voluntary_ear_wiggle[1], 0.0, 1.0))

        # Two propagation hops so cascades reach eye -> temple fascia -> galea -> ear cartilage
        for _ in range(2):
            next_active = active.copy()
            next_passive = passive.copy()
            for e in self.edges:
                src_total = float(np.clip(active[e.source] + passive[e.source], 0.0, 1.0))
                if src_total <= 1e-6:
                    continue
                if e.mechanism == EdgeMechanism.ACTIVE_NEURAL_SYNERGY:
                    # Only active motor signals drive neural synergy
                    contrib = active[e.source] * e.weight
                    next_active[e.target] = float(np.clip(max(next_active[e.target], contrib), 0.0, 1.0))
                elif e.mechanism in (EdgeMechanism.PASSIVE_TISSUE_FORCE, EdgeMechanism.CARTILAGE_ANCHOR):
                    contrib = src_total * e.weight
                    next_passive[e.target] = float(np.clip(1.0 - (1.0 - next_passive[e.target]) * (1.0 - contrib), 0.0, 1.0))
                elif e.mechanism == EdgeMechanism.ANTAGONISM_RESISTANCE:
                    damp = max(0.25, 1.0 - 0.5 * active[e.source] * e.weight)
                    next_active[e.target] *= damp
            active = next_active
            passive = next_passive

        # Scale auricular output by character-specific ear mobility so it stays realistic & subtle
        mob = float(np.clip(ear_mobility_gain, 0.02, 1.0))

        def _ear_disp_mm(side: str) -> Tuple[Tuple[float, float], float]:
            ant = float(np.clip((active[f"anterior_auricular_{side}"] + passive[f"anterior_auricular_{side}"]) * mob, 0.0, 1.0))
            sup = float(np.clip((active[f"superior_auricular_{side}"] + passive[f"superior_auricular_{side}"]) * mob, 0.0, 1.0))
            post = float(np.clip((active[f"posterior_auricular_{side}"] + passive[f"posterior_auricular_{side}"]) * mob, 0.0, 1.0))
            cart_passive = float(np.clip(passive[f"auricular_cartilage_{side}"] * mob, 0.0, 1.0))
            # Realistic human ear micro-shift: <= ~1.8 mm even at high expression intensity
            ap_mm = float(np.clip((ant - post) * 1.6 + 0.45 * cart_passive, -1.8, 1.8))
            si_mm = float(np.clip((sup * 1.8) + 0.35 * cart_passive, -1.2, 2.0))
            flex = float(np.clip(0.5 * cart_passive + 0.5 * max(ant, sup, post), 0.0, 1.0))
            return (ap_mm, si_mm), flex

        disp_L, flex_L = _ear_disp_mm("L")
        disp_R, flex_R = _ear_disp_mm("R")

        return EarScalpCouplingState(
            anterior_auricular_L=float(np.clip((active["anterior_auricular_L"] + passive["anterior_auricular_L"]) * mob, 0.0, 1.0)),
            anterior_auricular_R=float(np.clip((active["anterior_auricular_R"] + passive["anterior_auricular_R"]) * mob, 0.0, 1.0)),
            superior_auricular_L=float(np.clip((active["superior_auricular_L"] + passive["superior_auricular_L"]) * mob, 0.0, 1.0)),
            superior_auricular_R=float(np.clip((active["superior_auricular_R"] + passive["superior_auricular_R"]) * mob, 0.0, 1.0)),
            posterior_auricular_L=float(np.clip((active["posterior_auricular_L"] + passive["posterior_auricular_L"]) * mob, 0.0, 1.0)),
            posterior_auricular_R=float(np.clip((active["posterior_auricular_R"] + passive["posterior_auricular_R"]) * mob, 0.0, 1.0)),
            occipitalis_L=float(np.clip(active["occipitalis_L"] + 0.3 * passive["occipitalis_L"], 0.0, 1.0)),
            occipitalis_R=float(np.clip(active["occipitalis_R"] + 0.3 * passive["occipitalis_R"], 0.0, 1.0)),
            epicranial_aponeurosis_tension=float(np.clip(passive["epicranial_aponeurosis"], 0.0, 1.0)),
            temple_fascia_tension_L=float(np.clip(passive["temporoparietal_fascia_L"], 0.0, 1.0)),
            temple_fascia_tension_R=float(np.clip(passive["temporoparietal_fascia_R"], 0.0, 1.0)),
            ear_displacement_L_mm=disp_L,
            ear_displacement_R_mm=disp_R,
            auricular_cartilage_flex_L=flex_L,
            auricular_cartilage_flex_R=flex_R,
            active_node_forces=active,
            passive_node_forces=passive,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "nodes": [
                {
                    "id": n.node_id,
                    "tissue_class": n.tissue_class,
                    "region": n.region,
                    "stiffness_kpa": n.stiffness_kpa,
                    "damping_ratio": n.damping_ratio,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "mechanism": e.mechanism.value,
                    "weight": e.weight,
                    "description": e.description,
                }
                for e in self.edges
            ],
        }
