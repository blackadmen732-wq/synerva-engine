"""
Synerva Engine — Native Blender 4.0+ Anatomical Character Plugin (Phase 3).

Provides filmmakers and technical artists a complete `Synerva NFD` N-panel in
Blender's 3D Viewport (`VIEW_3D`) backed directly by `MerceloNFDEngine` and
NVIDIA Warp (`SynervaWarpVolumetricSolver`):
  1. Character & 8-layer anatomical asset builder/importer
  2. Automatic dialogue speech animation (with Cohen–Massaro co-articulation)
  3. 3D Gaze target binding & 7 physical blink/eye-closure behaviors
  4. Individual muscle controls & automatic secondary tissue propagation
  5. Interactive (60 Hz) & Offline Cinema (240–480 Hz) NVIDIA Warp physics baking
  6. Anatomical layer toggles, X-Ray half-face cutaway & QA penetration audit
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
try:
    import bpy
    from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
except ImportError:  # Allows headless non-Blender pytest/tooling to import submodules & bl_info
    bpy = None  # type: ignore

bl_info = {
    "name": "Synerva NFD Anatomical Character Engine",
    "author": "mercelo. / Synerva Engine",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Synerva NFD",
    "description": "Unified 8-layer anatomical digital-human simulation & NVIDIA Warp volumetric physics baker for cinema production",
    "category": "Animation",
}


def _ensure_engine_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    for sp in sorted((repo_root / ".venv" / "lib").glob("python*/site-packages")):
        if sp.is_dir() and str(sp) not in sys.path:
            sys.path.append(str(sp))


if bpy is not None:

    class SynervaSceneSettings(bpy.types.PropertyGroup):
        character_profile: EnumProperty(
            name="Character",
            items=[("mila", "Mila", "Warm expressive lead"), ("marcus", "Marcus", "Dramatic male profile"), ("elena", "Elena", "Editorial close-up profile")],
            default="mila",
        )
        dialogue_text: StringProperty(
            name="Dialogue",
            default="Wait, that's actually amazing! Oh, that's beautiful!",
        )
        production_mode: EnumProperty(
            name="Mode",
            items=[
                ("automatic", "Automatic", "Generate from dialogue & scene cues"),
                ("director_controlled", "Director-Controlled", "Gaze, blinks, expressions & posture tracks"),
                ("anatomical_editing", "Anatomical Editing", "Director tracks + per-muscle overrides"),
            ],
            default="director_controlled",
        )
        physics_hz: IntProperty(name="Warp Physics Hz", default=240, min=60, max=480)
        xray_cut_x: FloatProperty(
            name="X-Ray Cutaway X",
            default=12.0,
            min=-10.0,
            max=12.0,
            description="Slide from 12.0 (solid skin) to 0.0 (midline anatomical cutaway)",
            update=lambda self, ctx: _update_xray_cut(self.xray_cut_x),
        )
        eye_behavior: EnumProperty(
            name="Eye Behavior",
            items=[
                ("normal_blink", "Normal Blink", ""),
                ("forceful_closure", "Forceful Closure", ""),
                ("squint", "Sunlight Squint", ""),
                ("wink_left", "Left Wink", ""),
                ("wink_right", "Right Wink", ""),
                ("laughing_narrow", "Laughing Narrow", ""),
                ("startle_wide", "Startle Wide", ""),
            ],
            default="squint",
        )
        muscle_frontalis_l: FloatProperty(name="Frontalis L", default=0.0, min=0.0, max=1.0)
        muscle_zygomaticus_l: FloatProperty(name="Zygomaticus L", default=0.0, min=0.0, max=1.0)
        muscle_corrugator: FloatProperty(name="Corrugator", default=0.0, min=0.0, max=1.0)
        show_skin: BoolProperty(name="05 Skin", default=True, update=lambda s, c: _set_col_vis("05_Skin", s.show_skin))
        show_fat: BoolProperty(name="04 Fat", default=True, update=lambda s, c: _set_col_vis("04_Fat_Compartments", s.show_fat))
        show_fascia: BoolProperty(name="03 Fascia", default=True, update=lambda s, c: _set_col_vis("03_Connective_Tissue", s.show_fascia))
        show_muscles: BoolProperty(name="02 Muscles", default=True, update=lambda s, c: _set_col_vis("02_Muscles", s.show_muscles))
        show_skeleton: BoolProperty(name="01 Skeleton", default=True, update=lambda s, c: _set_col_vis("01_Skeleton", s.show_skeleton))
        portrait_image_path: StringProperty(
            name="Portrait Photo",
            subtype="FILE_PATH",
            default="assets/portraits/mila_studio_portrait.jpg",
            description="Optional real 2D photograph to animate directly or project onto the 3D skin mesh",
        )
        dub_audio_path: StringProperty(
            name="Dub Audio (.wav)",
            subtype="FILE_PATH",
            default="",
            description="Real .wav speech audio track for acoustic-locked multilingual dubbing",
        )
        dub_language: EnumProperty(
            name="Language",
            items=[
                ("en", "English", "English IPA"),
                ("es", "Spanish", "Spanish IPA"),
                ("fr", "French", "French IPA"),
                ("de", "German", "German IPA"),
                ("ja", "Japanese", "Japanese IPA"),
                ("it", "Italian", "Italian IPA"),
            ],
            default="en",
        )


    def _set_col_vis(name: str, visible: bool) -> None:
        if name in bpy.data.collections:
            bpy.data.collections[name].hide_viewport = not visible
            bpy.data.collections[name].hide_render = not visible


    def _update_xray_cut(val: float) -> None:
        if "Synerva_Photoreal_Skin_Mat" in bpy.data.materials:
            nt = bpy.data.materials["Synerva_Photoreal_Skin_Mat"].node_tree
            if "XRay_Cut_X" in nt.nodes:
                nt.nodes["XRay_Cut_X"].outputs[0].default_value = float(val)


    class SYNERVA_OT_build_character(bpy.types.Operator):
        bl_idname = "synerva.build_reference_character"
        bl_label = "Build 8-Layer Reference Character"
        bl_description = "Builds the complete 8-layer anatomical 3D character inside Blender"

        def execute(self, context):
            _ensure_engine_path()
            from .character_builder import build_synerva_reference_character

            props = context.scene.synerva_settings
            repo_root = Path(__file__).resolve().parents[2]
            assets_dir = str(repo_root / "assets" / "cc_by")
            p_tex = Path(props.portrait_image_path)
            if props.portrait_image_path and not p_tex.is_absolute():
                p_tex = repo_root / p_tex
            portrait_arg = str(p_tex) if (props.portrait_image_path and p_tex.exists()) else None
            info = build_synerva_reference_character(
                assets_dir=assets_dir,
                character_name=props.character_profile.capitalize(),
                portrait_texture_path=portrait_arg,
            )
            self.report({"INFO"}, f"Built 8-layer Synerva character ({info['skin_vertices']} skin verts, {info['muscle_mesh_count']} muscles)")
            return {"FINISHED"}


    class SYNERVA_OT_bake_warp(bpy.types.Operator):
        bl_idname = "synerva.bake_warp_physics"
        bl_label = "Bake NVIDIA Warp Volumetric Physics"
        bl_description = "Bakes 240-480 Hz volumetric soft-tissue physics, speech, eyes & secondary motion across the timeline"

        def execute(self, context):
            _ensure_engine_path()
            from .warp_baker import bake_30s_cinematic_demo_to_scene

            props = context.scene.synerva_settings
            cache_path = str(Path(__file__).resolve().parents[2] / "renders" / "synerva_warp_cache.npz")
            summary = bake_30s_cinematic_demo_to_scene(
                fps=max(12, context.scene.render.fps),
                duration_s=30.0,
                physics_hz=props.physics_hz,
                cache_npz_path=cache_path,
                character_name=props.character_profile,
            )
            self.report(
                {"INFO"},
                f"Baked {summary['frames']} frames on Warp ({summary['warp_device']}) | "
                f"Lip Pen={summary['max_lip_penetration_mm']}mm, Eye Pen={summary['max_eyeball_penetration_mm']}mm",
            )
            return {"FINISHED"}


    class SYNERVA_OT_inspect_qa(bpy.types.Operator):
        bl_idname = "synerva.inspect_anatomy_qa"
        bl_label = "Run Anatomical QA & Penetration Audit"
        bl_description = "Runs the 8-gate anatomical quality & zero-penetration verifier"

        def execute(self, context):
            _ensure_engine_path()
            from mercelo_face import run_full_quality_audit

            report = run_full_quality_audit()
            passed = sum(1 for g in report["gates"] if g["passed"])
            uv_passed = sum(1 for ok in report.get("uncanny_valley_12_points", {}).values() if ok)
            uv_total = len(report.get("uncanny_valley_12_points", {}))
            self.report(
                {"INFO"},
                f"Synerva QA Audit: {passed}/{len(report['gates'])} gates PASSED | "
                f"Uncanny: {uv_passed}/{uv_total} | Flagged frames: {report.get('flagged_frame_count', 0)}",
            )
            return {"FINISHED"}


    class SYNERVA_OT_render_photo_demo(bpy.types.Operator):
        bl_idname = "synerva.render_photo_portrait_demo"
        bl_label = "Animate 2D Photo Portrait"
        bl_description = "Drives the selected 2D photograph with Synerva's 8-layer anatomy & dialogue/audio"

        def execute(self, context):
            _ensure_engine_path()
            props = context.scene.synerva_settings
            repo_root = Path(__file__).resolve().parents[2]
            p_path = Path(props.portrait_image_path)
            if not p_path.is_absolute():
                p_path = repo_root / p_path
            if not p_path.exists():
                self.report({"ERROR"}, f"Portrait photo not found: {p_path}")
                return {"CANCELLED"}
            try:
                import cv2
                from mercelo_face import CognitiveState, ConversationalIntent, MerceloNFDEngine
                from mercelo_face.photo_portrait import SynervaPhotoPortraitEngine
            except ImportError as exc:
                self.report({"ERROR"}, f"Install portrait extras (opencv, mediapipe): {exc}")
                return {"CANCELLED"}

            portrait = SynervaPhotoPortraitEngine.from_file(str(p_path), work_size=768)
            eng = MerceloNFDEngine(sample_rate_hz=24)
            frames = eng.simulate_utterance(
                props.dialogue_text,
                intent=ConversationalIntent(state=CognitiveState.WARM, is_speaking=True),
                fps=24,
            )
            out_path = repo_root / "renders" / "synerva_blender_photo_preview.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            peak = max(frames, key=lambda f: f.jaw.open_deg)
            img, tel = portrait.render_frame(peak)
            cv2.imwrite(str(out_path), img)
            self.report({"INFO"}, f"Rendered 2D anatomical photo preview -> {out_path.name} (open={tel['mouth_open_px']}px, pen={tel['lip_penetration_mm']}mm)")
            return {"FINISHED"}


    class SYNERVA_PT_main_panel(bpy.types.Panel):
        bl_label = "Synerva NFD Studio"
        bl_idname = "SYNERVA_PT_main_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Synerva NFD"

        def draw(self, context):
            layout = self.layout
            props = context.scene.synerva_settings

            box = layout.box()
            box.label(text="1. Character & Anatomy", icon="ARMATURE_DATA")
            box.prop(props, "character_profile")
            box.operator("synerva.build_reference_character", icon="OUTLINER_OB_MESH")

            box2 = layout.box()
            box2.label(text="2. Directing & Speech", icon="SPEAKER")
            box2.prop(props, "production_mode")
            box2.prop(props, "dialogue_text")
            box2.prop(props, "eye_behavior")

            if props.production_mode == "anatomical_editing":
                box3 = layout.box()
                box3.label(text="3. Individual Muscle Overrides", icon="MOD_SIMPLEDEFORM")
                box3.prop(props, "muscle_frontalis_l", slider=True)
                box3.prop(props, "muscle_zygomaticus_l", slider=True)
                box3.prop(props, "muscle_corrugator", slider=True)

            box4 = layout.box()
            box4.label(text="4. Anatomical Inspection & X-Ray", icon="XRAY")
            box4.prop(props, "xray_cut_x", slider=True)
            row = box4.row(align=True)
            row.prop(props, "show_skin", toggle=True)
            row.prop(props, "show_fat", toggle=True)
            row.prop(props, "show_muscles", toggle=True)
            row2 = box4.row(align=True)
            row2.prop(props, "show_fascia", toggle=True)
            row2.prop(props, "show_skeleton", toggle=True)

            box5 = layout.box()
            box5.label(text="5. NVIDIA Warp Physics & QA", icon="PHYSICS")
            box5.prop(props, "physics_hz")
            box5.operator("synerva.bake_warp_physics", icon="REC")
            box5.operator("synerva.inspect_anatomy_qa", icon="CHECKMARK")

            box6 = layout.box()
            box6.label(text="6. Photo-to-Video & Seamless Dubbing", icon="IMAGE_DATA")
            box6.prop(props, "portrait_image_path")
            box6.prop(props, "dub_audio_path")
            box6.prop(props, "dub_language")
            box6.operator("synerva.render_photo_portrait_demo", icon="RENDER_STILL")


    CLASSES = (
        SynervaSceneSettings,
        SYNERVA_OT_build_character,
        SYNERVA_OT_bake_warp,
        SYNERVA_OT_inspect_qa,
        SYNERVA_OT_render_photo_demo,
        SYNERVA_PT_main_panel,
    )


    def register():
        for cls in CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.synerva_settings = bpy.props.PointerProperty(type=SynervaSceneSettings)


    def unregister():
        del bpy.types.Scene.synerva_settings
        for cls in reversed(CLASSES):
            bpy.utils.unregister_class(cls)
else:
    CLASSES = ()

    def register():
        pass

    def unregister():
        pass
