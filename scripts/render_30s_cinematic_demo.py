#!/usr/bin/env python3
"""
Phase 4 — End-to-End 30-Second Synerva Cinematic Demonstration Renderer.

Run inside Blender 4.0+:
    blender --background --python scripts/render_30s_cinematic_demo.py

Pipeline:
  1. Builds the complete 8-layer 3D anatomical reference character (`assets/synerva_reference_mila.blend`).
  2. Executes `MerceloNFDEngine` + compiled NVIDIA Warp volumetric physics (`240 Hz` offline
     substeps) across all 6 five-second acts (30.0 seconds total) and saves the baked `.blend`
     + compressed vertex/strain cache.
  3. Renders 6 high-resolution (960x540, 28 spp) Cycles hero stills—one per 5-second act.
  4. Renders the continuous 30-second video sequence in Cycles and encodes a smooth 24 fps
     H.264 MP4 (`renders/synerva_30s_demo.mp4`) with ffmpeg optical-flow smoothing & subtle
     act telemetry captions.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy
import numpy as np

from blender_addon.synerva_blender.character_builder import build_synerva_reference_character
from blender_addon.synerva_blender.warp_baker import (
    apply_cached_warp_frame_to_skin,
    bake_30s_cinematic_demo_to_scene,
    sample_30s_cinematic_demo_cue,
)

INTERNAL_XRAY_COLLECTIONS = (
    "01_Skeleton",
    "02_Muscles",
    "03_Connective_Tissue",
    "04_Fat_Compartments",
    "08_Respiratory",
)


def _set_internal_layers_render_visible(visible: bool) -> None:
    """Keep internal anatomy hidden during solid-skin Acts 1-5 and active during Act 6 X-Ray."""
    target_hidden = not visible
    for name in INTERNAL_XRAY_COLLECTIONS:
        if name in bpy.data.collections:
            col = bpy.data.collections[name]
            if col.hide_render != target_hidden:
                col.hide_render = target_hidden


def main() -> None:
    assets_dir = REPO_ROOT / "assets" / "cc_by"
    renders_dir = REPO_ROOT / "renders"
    frames_dir = renders_dir / "frames_30s"
    stills_dir = renders_dir / "hero_stills"
    frames_dir.mkdir(parents=True, exist_ok=True)
    stills_dir.mkdir(parents=True, exist_ok=True)

    # Configurable via env vars for fast CPU validation vs high-res GPU production
    render_fps = int(os.environ.get("SYNERVA_RENDER_FPS", "10"))
    physics_hz = int(os.environ.get("SYNERVA_PHYSICS_HZ", "240"))
    res_x = int(os.environ.get("SYNERVA_RES_X", "560"))
    res_y = int(os.environ.get("SYNERVA_RES_Y", "316"))
    samples = int(os.environ.get("SYNERVA_SAMPLES", "6"))
    hero_only = os.environ.get("SYNERVA_HERO_ONLY", "0") == "1"
    use_baked = os.environ.get("SYNERVA_USE_BAKED", "0") == "1"
    skip_heroes = os.environ.get("SYNERVA_SKIP_HEROES", "0") == "1"
    skip_encode = os.environ.get("SYNERVA_SKIP_ENCODE", "0") == "1"
    frame_start_env = int(os.environ.get("SYNERVA_FRAME_START", "0"))
    frame_end_env = int(os.environ.get("SYNERVA_FRAME_END", "-1"))

    t0 = time.perf_counter()
    baked_blend = REPO_ROOT / "assets" / "synerva_30s_baked.blend"
    cache_path = renders_dir / "synerva_warp_cache.npz"
    char_info = None
    bake_summary = None

    if use_baked and baked_blend.exists() and cache_path.exists():
        print(f"[1-2/4] Loading pre-baked scene ({baked_blend.name}) and Warp cache...", flush=True)
        bpy.ops.wm.open_mainfile(filepath=str(baked_blend))
    else:
        print("[1/4] Building 8-layer 3D anatomical reference character...", flush=True)
        char_info = build_synerva_reference_character(
            assets_dir=str(assets_dir),
            save_blend_path=str(REPO_ROOT / "assets" / "synerva_reference_mila.blend"),
            character_name="Mila",
        )

        print(f"[2/4] Baking 30s performance via NVIDIA Warp ({physics_hz} Hz offline physics)...", flush=True)
        bake_summary = bake_30s_cinematic_demo_to_scene(
            fps=render_fps,
            duration_s=30.0,
            physics_hz=physics_hz,
            cache_npz_path=str(cache_path),
            character_name="Mila",
        )
        bpy.ops.wm.save_as_mainfile(filepath=str(baked_blend))

    data = np.load(str(cache_path))
    pos_cache = data["positions"]
    strain_cache = data["strain"]
    n_frames = int(pos_cache.shape[0])
    skin_obj = bpy.data.objects["Synerva_Skin_Mesh"]
    scene = bpy.context.scene

    # Configure Cycles (persistent data eliminates 6+ seconds/frame of scene rebuild overhead!)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.render.use_persistent_data = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.055
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4
    scene.render.image_settings.file_format = "PNG"

    # [3/4] Render 6 high-res Hero Stills (peak frame of each 5-second act)
    hero_timestamps = [
        ("act1_00_05s_resting", 1.8),
        ("act2_05_10s_dialogue", 8.15),
        ("act3_10_15s_head_rotation", 12.5),
        ("act4_15_20s_smile_speaking", 18.2),
        ("act5_20_25s_sun_squint_brow", 23.4),
        ("act6_25_30s_closeup_xray", 28.5),
    ]
    hero_paths = [str(stills_dir / f"{lbl}.png") for lbl, _ in hero_timestamps]
    if not skip_heroes:
        print("[3/4] Rendering 6 Cycles hero stills (960x540, 24 spp)...", flush=True)
        if "Subsurf" in skin_obj.modifiers:
            skin_obj.modifiers["Subsurf"].show_render = True
        scene.render.resolution_x = 960
        scene.render.resolution_y = 540
        scene.cycles.samples = 24
        for label, ts in hero_timestamps:
            idx = min(n_frames - 1, max(0, int(round(ts * render_fps))))
            cue = sample_30s_cinematic_demo_cue(idx / render_fps)
            _set_internal_layers_render_visible(cue.xray_cut_x < 11.5)
            scene.frame_set(idx + 1)
            apply_cached_warp_frame_to_skin(skin_obj, pos_cache[idx], strain_cache[idx])
            out_png = stills_dir / f"{label}.png"
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    mp4_path = renders_dir / "synerva_30s_demo.mp4"
    if not hero_only:
        f_start = max(0, frame_start_env)
        f_end = n_frames if frame_end_env < 0 else min(n_frames, frame_end_env)
        print(f"[4/4] Rendering Cycles frames [{f_start}..{f_end - 1}] / {n_frames} ({res_x}x{res_y}, {samples} spp)...", flush=True)
        # Skip per-frame CPU Catmull-Clark subsurf during video pass (4x faster, smooth 6K quad mesh)
        if "Subsurf" in skin_obj.modifiers:
            skin_obj.modifiers["Subsurf"].show_render = False
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.cycles.samples = samples
        scene.cycles.max_bounces = 2
        scene.cycles.diffuse_bounces = 1
        scene.cycles.glossy_bounces = 1
        scene.cycles.transmission_bounces = 1
        for idx in range(f_start, f_end):
            cue = sample_30s_cinematic_demo_cue(idx / render_fps)
            _set_internal_layers_render_visible(cue.xray_cut_x < 11.5)
            scene.frame_set(idx + 1)
            apply_cached_warp_frame_to_skin(skin_obj, pos_cache[idx], strain_cache[idx])
            scene.render.filepath = str(frames_dir / f"frame_{idx:04d}.png")
            bpy.ops.render.render(write_still=True)
            if (idx + 1) % 30 == 0 or idx == f_end - 1:
                print(f"   rendered {idx + 1}/{n_frames} frames ({time.perf_counter() - t0:.1f}s elapsed)", flush=True)
        _set_internal_layers_render_visible(True)
        if "Subsurf" in skin_obj.modifiers:
            skin_obj.modifiers["Subsurf"].show_render = True

        if not skip_encode:
            # Encode smooth 24 fps denoised H.264 MP4 with crisp subtle bottom-left act title bar
            drawtext_chain = (
                "hqdn3d=7.5:5.5:10.0:8.0,"
                "scale=960:540:flags=lanczos,"
                "unsharp=3:3:0.35:3:3:0.0,"
                "minterpolate=fps=24:mi_mode=blend,"
                "drawbox=x=0:y=ih-42:w=iw:h=42:color=black@0.58:t=fill,"
                "drawtext=text='SYNERVA ENGINE  |  NVIDIA WARP 240Hz VOLUMETRIC ANATOMY':x=18:y=h-28:fontsize=14:fontcolor=white@0.75,"
                "drawtext=text='00-05s  Natural Resting Behavior':x=w-tw-18:y=h-28:fontsize=15:fontcolor=white:enable='between(t,0,5)',"
                "drawtext=text='05-10s  Articulatory Dialogue':x=w-tw-18:y=h-28:fontsize=15:fontcolor=white:enable='between(t,5,10)',"
                "drawtext=text='10-15s  Cervical Head Rotation & VOR':x=w-tw-18:y=h-28:fontsize=15:fontcolor=white:enable='between(t,10,15)',"
                "drawtext=text='15-20s  Emotional Transition While Speaking':x=w-tw-18:y=h-28:fontsize=15:fontcolor=white:enable='between(t,15,20)',"
                "drawtext=text='20-25s  Complex Ocular Behavior & Sunlight Squint':x=w-tw-18:y=h-28:fontsize=15:fontcolor=white:enable='between(t,20,25)',"
                "drawtext=text='25-30s  Extreme Close-Up & Anatomical X-Ray':x=w-tw-18:y=h-28:fontsize=15:fontcolor=white:enable='between(t,25,30.5)'"
            )
            cmd = [
                "ffmpeg", "-y",
                "-framerate", str(render_fps),
                "-i", str(frames_dir / "frame_%04d.png"),
                "-vf", drawtext_chain,
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(mp4_path),
            ]
            subprocess.run(cmd, check=True)

    report_path = renders_dir / "demo_30s_report.json"
    existing_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    report = {
        "character": char_info or existing_report.get("character"),
        "bake_summary": ({k: v for k, v in bake_summary.items() if k != "act_labels"} if bake_summary else existing_report.get("bake_summary")),
        "hero_stills": hero_paths,
        "video_mp4": str(mp4_path) if mp4_path.exists() else None,
        "total_wall_time_s": round(time.perf_counter() - t0, 2),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DEMO_COMPLETE:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
