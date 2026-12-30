"""
Renderer-Agnostic Export Adapters for mercelo. NFD.

Exports unified 60-120 Hz FacialFrame sequences for:
1. Unreal Engine 5 (MetaHuman / RigLogic LiveLink-compatible JSON payload)
2. Blender (Python bpy animation data / Mila anatomical rig driver export)
3. WebGPU (compact quantized float buffer / JSON stream for browser rendering)
"""

from __future__ import annotations

from typing import Dict, List
import json
from pathlib import Path

from .protocol import FacialFrame


def export_ue5_riglogic_json(frames: List[FacialFrame], output_path: str) -> str:
    """Exports full 249-channel RigLogic + 52 ARKit frames for Unreal Engine 5."""
    payload = {
        "schema": "mercelo.nfd.ue5.riglogic.v1",
        "frame_count": len(frames),
        "rig_control_count": len(frames[0].rig_controls) if frames else 0,
        "frames": [
            {
                "frame": f.frame_index,
                "t": round(f.timestamp_s, 5),
                "rig_controls": {k: round(v, 5) for k, v in f.rig_controls.items()},
                "arkit_52": {k: round(v, 5) for k, v in f.arkit_compat_52.items()},
                "wrinkle_maps": {k: round(v, 5) for k, v in f.wrinkle_strain_maps.items()},
                "head_rot_deg": [
                    round(f.autonomic.head_pitch_deg, 3),
                    round(f.autonomic.head_yaw_deg, 3),
                    round(f.autonomic.head_roll_deg, 3),
                ],
            }
            for f in frames
        ],
    }
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def export_blender_driver_json(frames: List[FacialFrame], output_path: str) -> str:
    """Exports 7-layer muscle, fat-pad, jaw, tongue, eye, and wrinkle curves for Blender."""
    payload = {
        "schema": "mercelo.nfd.blender.anatomy.v1",
        "frame_count": len(frames),
        "layers": [
            "01_skull", "02_jaw_teeth_tongue", "03_muscles_52",
            "04_ligaments_fascia", "05_fat_pads_10", "06_dermis_strain", "07_epidermis_wrinkles",
        ],
        "frames": [f.to_compact_dict() for f in frames],
    }
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def export_webgpu_stream_json(frames: List[FacialFrame], output_path: str) -> str:
    """Exports compact low-bandwidth animation stream tailored for WebGPU / Mobile tier."""
    payload = {
        "schema": "mercelo.nfd.webgpu.compact.v1",
        "frame_count": len(frames),
        "frames": [
            {
                "t": round(f.timestamp_s, 4),
                "ph": f.active_phoneme,
                "st": f.active_state.value,
                "arkit": [round(v, 4) for v in f.arkit_compat_52.values()],
                "wrinkles": [round(v, 4) for v in f.wrinkle_strain_maps.values()],
                "fat": [round(v, 4) for v in f.fat_displacements.values()],
                "pen_mm": round(f.lip_contact.max_penetration_mm, 4),
                "pupil_mm": round(f.eyes.pupil_diameter_mm, 3),
            }
            for f in frames
        ],
    }
    Path(output_path).write_text(json.dumps(payload), encoding="utf-8")
    return output_path
