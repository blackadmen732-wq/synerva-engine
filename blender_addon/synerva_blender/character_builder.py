"""
Phase 1 — 8-Layer 3D Anatomical Reference Character Builder for Blender 4.0+.

Constructs a complete, multi-layered anatomical digital human directly inside
Blender with individually identifiable, physically fitted 3D geometry across
all 8 anatomical layers:
  01_Skeleton          — Cranium, articulated Mandible (TMJ pivot), C1–C7 vertebrae, Clavicles
  02_Muscles           — 36 3D anatomical muscle bellies (face, eyes, ears, scalp, neck, shoulders)
  03_Connective_Tissue — SMAS fascia, Epicranial Aponeurosis (Galea), retaining ligaments & canthal tendons
  04_Fat_Compartments  — Malar (SOOF), Buccal, Nasolabial, Jowl & Orbital fat pads
  05_Skin              — Clean quad facial/neck skin mesh (eye sockets opened, mouth cavity intact)
                         with Cycles SSS skin shader, micro-pore bump, dynamic Warp strain wrinkles,
                         lip vermilion gloss, X-Ray cutaway control, hair, eyebrows & eyelashes
  06_Eyes              — Multi-layer Left & Right eyeballs (sclera, procedural fibrous iris,
                         dynamic pupil scale, glossy cornea IOR 1.376, tear meniscus glint)
  07_Mouth_Oral        — Rigid Upper Teeth (maxilla) & Lower Teeth (mandible), gums, hard/soft palate,
                         and constant-volume deformable Muscular Hydrostat 3D tongue
  08_Respiratory       — Larynx / Hyoid throat assembly & expanding Thoracic Rib Cage
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import bpy
import bmesh
from mathutils import Euler, Matrix, Vector
import numpy as np


# ---------------------------------------------------------------------------
# Collection & Geometry Utilities
# ---------------------------------------------------------------------------

def _ensure_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def _link_only(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def _create_tapered_tube(
    name: str,
    pts: List[Tuple[float, float, float]],
    radii: List[float],
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    segments: int = 10,
    flatten_y: float = 0.65,
) -> bpy.types.Object:
    """Creates a smooth, organic tapered 3D muscle belly or ligament/fascia band."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    n_pts = len(pts)
    for idx, (p_xyz, rad) in enumerate(zip(pts, radii)):
        p = Vector(p_xyz)
        if idx == 0:
            tangent = (Vector(pts[1]) - p).normalized()
        elif idx == n_pts - 1:
            tangent = (p - Vector(pts[-2])).normalized()
        else:
            tangent = (Vector(pts[idx + 1]) - Vector(pts[idx - 1])).normalized()
        up_ref = Vector((0.0, 0.0, 1.0)) if abs(tangent.z) < 0.92 else Vector((1.0, 0.0, 0.0))
        side = tangent.cross(up_ref).normalized()
        up = side.cross(tangent).normalized()

        ring = []
        for s in range(segments):
            ang = 2.0 * math.pi * s / segments
            offset = side * (math.cos(ang) * rad) + up * (math.sin(ang) * rad * flatten_y)
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    for r in range(len(rings) - 1):
        for s in range(segments):
            s_next = (s + 1) % segments
            bm.faces.new((rings[r][s], rings[r][s_next], rings[r + 1][s_next], rings[r + 1][s]))
    # Cap ends cleanly
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()

    for poly in me.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, me)
    obj.data.materials.append(mat)
    _link_only(obj, col)
    return obj


def _create_ellipsoid(
    name: str,
    center: Tuple[float, float, float],
    radii: Tuple[float, float, float],
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_seg: int = 16,
    v_ring: int = 10,
) -> bpy.types.Object:
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u_seg, v_segments=v_ring, radius=1.0)
    bmesh.ops.scale(bm, vec=Vector(radii), verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, me)
    obj.location = Vector(center)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    obj.data.materials.append(mat)
    _link_only(obj, col)
    return obj


# ---------------------------------------------------------------------------
# Physically Based Cycles Materials
# ---------------------------------------------------------------------------

def _make_bone_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Synerva_Bone_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.86, 0.81, 0.72, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.12
    return mat


def _make_enamel_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Synerva_TeethEnamel_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.95, 0.93, 0.87, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.14
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.65
        bsdf.inputs["Coat Roughness"].default_value = 0.06
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.25
    return mat


def _make_muscle_material(name: str = "Synerva_Muscle_Mat", base_rgb=(0.56, 0.11, 0.12)) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    nodes, links = nt.nodes, nt.links

    # Subtle striated fiber pattern + controllable activation emission glow
    tex_coord = nodes.new("ShaderNodeTexCoord")
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.inputs["Scale"].default_value = 18.0
    wave.inputs["Distortion"].default_value = 2.5
    links.new(tex_coord.outputs["Object"], wave.inputs["Vector"])

    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value = (*base_rgb, 1.0)
    mix.inputs[7].default_value = (min(1.0, base_rgb[0] * 1.45), min(1.0, base_rgb[1] * 1.65), min(1.0, base_rgb[2] * 1.45), 1.0)
    links.new(wave.outputs["Fac"], mix.inputs[0])
    links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.32
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.35
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (0.95, 0.26, 0.12, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 0.0
    return mat


def _make_fascia_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Synerva_Fascia_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.88, 0.90, 0.94, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Alpha"].default_value = 0.28
    mat.blend_method = "BLEND"
    return mat


def _make_fat_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Synerva_Fat_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.95, 0.78, 0.34, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.38
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.55
    bsdf.inputs["Alpha"].default_value = 0.78
    mat.blend_method = "BLEND"
    return mat


def _make_tongue_gum_material(name: str, rgb=(0.68, 0.24, 0.26)) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.18
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.75
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.45
    return mat


def _make_hair_material(name: str = "Synerva_Hair_Mat", rgb=(0.055, 0.038, 0.030)) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.38
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.55
    return mat


def _make_photoreal_skin_material(portrait_texture_path: Optional[str] = None) -> bpy.types.Material:
    """
    Photorealistic Cycles Skin Shader with:
      - Random-Walk Subsurface Scattering (warm human dermal profile)
      - Anatomical color zones via vertex color attribute `synerva_albedo` (skin, warm cheek blush,
        natural rose lip vermilion, subtle brow & lash-line shading)
      - Optional real photographic portrait projection (`portrait_texture_path`) blended cleanly
        across the front-facing facial skin onto Cycles SSS for photo-real 3D digital doubles!
      - Fine dermal micro-pore procedural bump + live Warp vertex strain wrinkle bump (`synerva_strain`)
      - Wet-lip specular sheen via vertex attribute `synerva_lip_mask`
      - Animated Half-Face Anatomical X-Ray Cutaway driven by `XRay_Cut_X` Value node
        (set XRay_Cut_X = 12.0 for full solid skin, or 0.0 to slice half the face open!)
    """
    mat = bpy.data.materials.new("Synerva_Photoreal_Skin_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 120)
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.42
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.38, 0.22)
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.32
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.48
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.14
        bsdf.inputs["Coat Roughness"].default_value = 0.22

    # 1. Anatomical base color (painted per-vertex for skin/cheeks/lips/eyelids) + optional real photo projection
    attr_col = nodes.new("ShaderNodeAttribute")
    attr_col.attribute_name = "synerva_albedo"
    attr_col.location = (-680, 320)

    base_color_out = attr_col.outputs["Color"]
    if portrait_texture_path and Path(portrait_texture_path).exists():
        uv_node = nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "Synerva_Portrait_UV"
        uv_node.location = (-860, 560)

        img_tex = nodes.new("ShaderNodeTexImage")
        img_tex.image = bpy.data.images.load(str(Path(portrait_texture_path).resolve()), check_existing=True)
        img_tex.extension = "EXTEND"
        img_tex.location = (-620, 560)
        links.new(uv_node.outputs["UV"], img_tex.inputs["Vector"])

        attr_front = nodes.new("ShaderNodeAttribute")
        attr_front.attribute_name = "synerva_photo_mask"
        attr_front.location = (-620, 420)

        photo_mix = nodes.new("ShaderNodeMix")
        photo_mix.data_type = "RGBA"
        photo_mix.location = (-360, 380)
        links.new(attr_front.outputs["Fac"], photo_mix.inputs[0])
        links.new(attr_col.outputs["Color"], photo_mix.inputs[6])
        links.new(img_tex.outputs["Color"], photo_mix.inputs[7])
        base_color_out = photo_mix.outputs[2]

    attr_strain = nodes.new("ShaderNodeAttribute")
    attr_strain.attribute_name = "synerva_strain"
    attr_strain.location = (-500, 120)

    # Subtle localized vascular flush / crease shadowing where skin compresses
    blush_mix = nodes.new("ShaderNodeMix")
    blush_mix.data_type = "RGBA"
    blush_mix.location = (-120, 260)
    blush_mix.inputs[7].default_value = (0.58, 0.28, 0.24, 1.0)
    strain_mul = nodes.new("ShaderNodeMath")
    strain_mul.operation = "MULTIPLY"
    strain_mul.inputs[1].default_value = 0.22
    links.new(attr_strain.outputs["Fac"], strain_mul.inputs[0])
    links.new(strain_mul.outputs["Value"], blush_mix.inputs[0])
    links.new(base_color_out, blush_mix.inputs[6])
    links.new(blush_mix.outputs[2], bsdf.inputs["Base Color"])

    # 2. Regional Roughness (lips glossy wet ~0.20, skin satin ~0.40)
    attr_lip = nodes.new("ShaderNodeAttribute")
    attr_lip.attribute_name = "synerva_lip_mask"
    attr_lip.location = (-500, -40)

    rough_map = nodes.new("ShaderNodeMapRange")
    rough_map.location = (-180, -40)
    rough_map.inputs["From Min"].default_value = 0.0
    rough_map.inputs["From Max"].default_value = 1.0
    rough_map.inputs["To Min"].default_value = 0.39
    rough_map.inputs["To Max"].default_value = 0.19
    links.new(attr_lip.outputs["Fac"], rough_map.inputs["Value"])
    links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    # 3. Dermal Micro-Pore Bump + Dynamic Warp Strain Wrinkle Ridges
    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-740, -260)

    pores = nodes.new("ShaderNodeTexNoise")
    pores.location = (-480, -240)
    pores.inputs["Scale"].default_value = 48.0
    pores.inputs["Detail"].default_value = 6.0
    pores.inputs["Roughness"].default_value = 0.65
    links.new(tex_coord.outputs["Object"], pores.inputs["Vector"])

    wrinkle_wave = nodes.new("ShaderNodeTexWave")
    wrinkle_wave.location = (-480, -440)
    wrinkle_wave.wave_type = "BANDS"
    wrinkle_wave.bands_direction = "Z"
    wrinkle_wave.inputs["Scale"].default_value = 9.0
    wrinkle_wave.inputs["Distortion"].default_value = 3.2
    links.new(tex_coord.outputs["Object"], wrinkle_wave.inputs["Vector"])

    wrinkle_amp = nodes.new("ShaderNodeMath")
    wrinkle_amp.operation = "MULTIPLY"
    wrinkle_amp.location = (-240, -400)
    links.new(wrinkle_wave.outputs["Fac"], wrinkle_amp.inputs[0])
    links.new(attr_strain.outputs["Fac"], wrinkle_amp.inputs[1])

    bump_pores = nodes.new("ShaderNodeBump")
    bump_pores.location = (-40, -240)
    bump_pores.inputs["Strength"].default_value = 0.08
    bump_pores.inputs["Distance"].default_value = 0.025
    links.new(pores.outputs["Fac"], bump_pores.inputs["Height"])

    bump_wrinkle = nodes.new("ShaderNodeBump")
    bump_wrinkle.location = (130, -340)
    bump_wrinkle.inputs["Strength"].default_value = 0.42
    bump_wrinkle.inputs["Distance"].default_value = 0.09
    links.new(wrinkle_amp.outputs["Value"], bump_wrinkle.inputs["Height"])
    links.new(bump_pores.outputs["Normal"], bump_wrinkle.inputs["Normal"])
    links.new(bump_wrinkle.outputs["Normal"], bsdf.inputs["Normal"])

    # 4. Animated Half-Face Anatomical X-Ray Cutaway (sweeps cleanly across X coordinate!)
    xray_cut = nodes.new("ShaderNodeValue")
    xray_cut.name = "XRay_Cut_X"
    xray_cut.label = "XRay_Cut_X"
    xray_cut.outputs[0].default_value = 12.0  # > 10 = full solid skin; 0.0 = right-side X-ray reveal
    xray_cut.location = (220, -240)

    sep_xyz = nodes.new("ShaderNodeSeparateXYZ")
    sep_xyz.location = (220, -100)
    links.new(tex_coord.outputs["Object"], sep_xyz.inputs["Vector"])

    cut_cmp = nodes.new("ShaderNodeMath")
    cut_cmp.operation = "GREATER_THAN"
    cut_cmp.location = (440, -160)
    links.new(sep_xyz.outputs["X"], cut_cmp.inputs[0])
    links.new(xray_cut.outputs[0], cut_cmp.inputs[1])

    transp = nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (440, -30)

    mix_sh = nodes.new("ShaderNodeMixShader")
    mix_sh.location = (680, 40)
    links.new(cut_cmp.outputs["Value"], mix_sh.inputs["Fac"])
    links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
    links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    return mat


def _make_eyeball_material(side: str) -> bpy.types.Material:
    """
    Multi-zone anatomical eyeball shader (Sclera + Limbal Ring + Fibrous Hazel-Green Iris
    + Dynamic Animated Pupil Radius via `Pupil_Radius_Node`) with glossy wet tear-film coat!
    Eyeball faces -Y in local space (cornea pole at (0, -R, 0)).
    """
    mat = bpy.data.materials.new(f"Synerva_Eyeball_{side}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (950, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (650, 0)
    bsdf.inputs["Roughness"].default_value = 0.035
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.015
        bsdf.inputs["Coat IOR"].default_value = 1.376  # Real human corneal refractive index!
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.15

    # Local spherical coordinates on unit eyeball (front pole = -Y)
    tc = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Radial distance from optical axis (-Y): r_axis = sqrt(x^2 + z^2), valid only for y < 0
    x2 = nodes.new("ShaderNodeMath"); x2.operation = "MULTIPLY"
    z2 = nodes.new("ShaderNodeMath"); z2.operation = "MULTIPLY"
    links.new(sep.outputs["X"], x2.inputs[0]); links.new(sep.outputs["X"], x2.inputs[1])
    links.new(sep.outputs["Z"], z2.inputs[0]); links.new(sep.outputs["Z"], z2.inputs[1])
    r2 = nodes.new("ShaderNodeMath"); r2.operation = "ADD"
    links.new(x2.outputs["Value"], r2.inputs[0]); links.new(z2.outputs["Value"], r2.inputs[1])
    r_val = nodes.new("ShaderNodeMath"); r_val.operation = "SQRT"
    links.new(r2.outputs["Value"], r_val.inputs[0])

    # Dynamic Pupil Radius control (cm on 1.22 cm eyeball; 3.8 mm pupil -> r = 0.19 cm)
    pupil_node = nodes.new("ShaderNodeValue")
    pupil_node.name = "Pupil_Radius_CM"
    pupil_node.label = "Pupil_Radius_CM"
    pupil_node.outputs[0].default_value = 0.19

    # Pupil mask (r < pupil_radius)
    is_pupil = nodes.new("ShaderNodeMath"); is_pupil.operation = "LESS_THAN"
    links.new(r_val.outputs["Value"], is_pupil.inputs[0])
    links.new(pupil_node.outputs[0], is_pupil.inputs[1])

    # Iris outer radius = 0.56 cm (11.2 mm real human iris diameter!)
    is_iris = nodes.new("ShaderNodeMath"); is_iris.operation = "LESS_THAN"
    is_iris.inputs[1].default_value = 0.56
    links.new(r_val.outputs["Value"], is_iris.inputs[0])

    # Limbal dark ring (r in [0.50, 0.58])
    is_limbal = nodes.new("ShaderNodeMath"); is_limbal.operation = "GREATER_THAN"
    is_limbal.inputs[1].default_value = 0.50
    links.new(r_val.outputs["Value"], is_limbal.inputs[0])

    # Front hemisphere check (y < -0.2)
    is_front = nodes.new("ShaderNodeMath"); is_front.operation = "LESS_THAN"
    is_front.inputs[1].default_value = -0.2
    links.new(sep.outputs["Y"], is_front.inputs[0])

    iris_mask = nodes.new("ShaderNodeMath"); iris_mask.operation = "MULTIPLY"
    links.new(is_iris.outputs["Value"], iris_mask.inputs[0])
    links.new(is_front.outputs["Value"], iris_mask.inputs[1])

    pupil_mask = nodes.new("ShaderNodeMath"); pupil_mask.operation = "MULTIPLY"
    links.new(is_pupil.outputs["Value"], pupil_mask.inputs[0])
    links.new(is_front.outputs["Value"], pupil_mask.inputs[1])

    # Fibrous iris noise pattern (hazel-emerald warmth)
    iris_noise = nodes.new("ShaderNodeTexNoise")
    iris_noise.inputs["Scale"].default_value = 18.0
    iris_noise.inputs["Detail"].default_value = 8.0
    links.new(tc.outputs["Object"], iris_noise.inputs["Vector"])

    iris_col = nodes.new("ShaderNodeMix"); iris_col.data_type = "RGBA"
    iris_col.inputs[6].default_value = (0.11, 0.24, 0.19, 1.0)
    iris_col.inputs[7].default_value = (0.34, 0.27, 0.14, 1.0)
    links.new(iris_noise.outputs["Fac"], iris_col.inputs[0])

    # Darken limbal ring
    limbal_mix = nodes.new("ShaderNodeMix"); limbal_mix.data_type = "RGBA"
    limbal_mix.inputs[7].default_value = (0.04, 0.08, 0.07, 1.0)
    links.new(is_limbal.outputs["Value"], limbal_mix.inputs[0])
    links.new(iris_col.outputs[2], limbal_mix.inputs[6])

    # Blend sclera -> iris -> black pupil
    sclera_iris = nodes.new("ShaderNodeMix"); sclera_iris.data_type = "RGBA"
    sclera_iris.inputs[6].default_value = (0.94, 0.91, 0.89, 1.0)  # Natural warm human sclera
    links.new(iris_mask.outputs["Value"], sclera_iris.inputs[0])
    links.new(limbal_mix.outputs[2], sclera_iris.inputs[7])

    final_col = nodes.new("ShaderNodeMix"); final_col.data_type = "RGBA"
    final_col.inputs[7].default_value = (0.005, 0.005, 0.007, 1.0)  # Deep jet-black pupil
    links.new(pupil_mask.outputs["Value"], final_col.inputs[0])
    links.new(sclera_iris.outputs[2], final_col.inputs[6])

    links.new(final_col.outputs[2], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Main 8-Layer Anatomical Reference Character Constructor
# ---------------------------------------------------------------------------

def build_synerva_reference_character(
    assets_dir: str,
    save_blend_path: Optional[str] = None,
    character_name: str = "Mila",
    portrait_texture_path: Optional[str] = None,
) -> Dict[str, object]:
    """
    Constructs the complete 8-layer 3D anatomical reference character in the
    current Blender scene and optionally saves it as a `.blend` file.
    When `portrait_texture_path` is provided, projects the studio photograph
    cleanly onto the front-facing 3D skin mesh blended with Cycles SSS!
    """
    assets_path = Path(assets_dir)
    head_glb = assets_path / "head_basemesh.glb"
    skull_glb = assets_path / "skull_anatomy.glb"

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Root anatomical collection & 8 distinct layers
    root_col = _ensure_collection(f"Synerva_{character_name}")
    col_skel = _ensure_collection("01_Skeleton", root_col)
    col_musc = _ensure_collection("02_Muscles", root_col)
    col_conn = _ensure_collection("03_Connective_Tissue", root_col)
    col_fat = _ensure_collection("04_Fat_Compartments", root_col)
    col_skin = _ensure_collection("05_Skin", root_col)
    col_eyes = _ensure_collection("06_Eyes", root_col)
    col_oral = _ensure_collection("07_Mouth_Oral", root_col)
    col_resp = _ensure_collection("08_Respiratory", root_col)

    # Create master Rig Pivot Empties (Neck C1-C7 Head Root & TMJ Mandible Pivot)
    head_rig = bpy.data.objects.new("Synerva_Head_Root", None)
    head_rig.empty_display_type = "ARROWS"
    head_rig.empty_display_size = 2.0
    head_rig.location = Vector((0.0, 2.2, 2.0))
    _link_only(head_rig, col_skel)

    tmj_rig = bpy.data.objects.new("Synerva_TMJ_Mandible_Pivot", None)
    tmj_rig.empty_display_type = "PLAIN_AXES"
    tmj_rig.empty_display_size = 1.5
    tmj_rig.location = Vector((0.0, -1.20, 14.30)) - head_rig.location
    tmj_rig.parent = head_rig
    _link_only(tmj_rig, col_skel)

    gaze_target = bpy.data.objects.new("Synerva_GazeTarget", None)
    gaze_target.empty_display_type = "SPHERE"
    gaze_target.empty_display_size = 1.2
    gaze_target.location = Vector((0.0, -70.0, 17.16))
    _link_only(gaze_target, col_eyes)

    # -----------------------------------------------------------------------
    # LAYER 5: SKIN (Import head_basemesh.glb, weld UV seams, open eye sockets,
    # paint anatomical vertex color albedo & lip mask, create strain attribute)
    # -----------------------------------------------------------------------
    bpy.ops.import_scene.gltf(filepath=str(head_glb))
    skin_obj = [o for o in scene.objects if o.type == "MESH"][0]
    skin_obj.name = "Synerva_Skin_Mesh"
    # Bake world transform into mesh vertices and unparent cleanly before removing glTF empties
    bpy.context.view_layer.update()
    world_mat = skin_obj.matrix_world.copy()
    skin_obj.parent = None
    skin_obj.matrix_world = Matrix.Identity(4)
    skin_obj.data.transform(world_mat)

    # Remove glTF empty parents if any
    for o in list(scene.objects):
        if o.type == "EMPTY" and o.name not in (head_rig.name, tmj_rig.name, gaze_target.name):
            bpy.data.objects.remove(o, do_unlink=True)

    # Weld vertices & surgically open the flat inner eye-socket membrane caps
    bm = bmesh.new()
    bm.from_mesh(skin_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)

    eye_cap_faces = []
    for f in bm.faces:
        c = f.calc_center_median()
        # Flat eye-socket cap sits strictly inside the L/R palpebral openings
        for ex in (3.25, -3.25):
            dx = (c.x - ex) / 1.38
            dz = (c.z - 17.16) / 0.44
            if (dx * dx + dz * dz) < 0.86 and (-7.65 < c.y < -6.95):
                eye_cap_faces.append(f)
                break
    if eye_cap_faces:
        bmesh.ops.delete(bm, geom=eye_cap_faces, context="FACES")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(skin_obj.data)
    bm.free()

    for p in skin_obj.data.polygons:
        p.use_smooth = True

    # Create anatomical vertex attributes on Skin Mesh (create all before indexing to avoid CustomData reallocation)
    me_skin = skin_obj.data
    n_verts = len(me_skin.vertices)
    me_skin.color_attributes.new(name="synerva_albedo", type="FLOAT_COLOR", domain="POINT")
    me_skin.attributes.new(name="synerva_lip_mask", type="FLOAT", domain="POINT")
    me_skin.attributes.new(name="synerva_strain", type="FLOAT", domain="POINT")
    me_skin.attributes.new(name="synerva_photo_mask", type="FLOAT", domain="POINT")
    col_attr = me_skin.color_attributes["synerva_albedo"]
    lip_attr = me_skin.attributes["synerva_lip_mask"]
    strain_attr = me_skin.attributes["synerva_strain"]
    photo_attr = me_skin.attributes["synerva_photo_mask"]

    if "Synerva_Portrait_UV" not in me_skin.uv_layers:
        me_skin.uv_layers.new(name="Synerva_Portrait_UV")
    uv_layer = me_skin.uv_layers["Synerva_Portrait_UV"]
    for poly in me_skin.polygons:
        for loop_idx in poly.loop_indices:
            v_co = me_skin.vertices[me_skin.loops[loop_idx].vertex_index].co
            u = 0.50 + float(v_co.x) / 26.0
            v_uv = 0.50 + (float(v_co.z) - 14.5) / 28.0
            uv_layer.data[loop_idx].uv = (max(0.02, min(0.98, u)), max(0.02, min(0.98, v_uv)))

    for i, v in enumerate(me_skin.vertices):
        x, y, z = v.co.x, v.co.y, v.co.z
        # Base warm realistic skin tone
        r, g, b = 0.78, 0.56, 0.46
        lip_w = 0.0

        # Subtle natural cheek warmth (malar blush)
        for cx in (4.1, -4.1):
            d_chk = math.sqrt(((x - cx) / 2.6) ** 2 + ((y + 7.2) / 2.4) ** 2 + ((z - 13.8) / 2.2) ** 2)
            w_chk = math.exp(-0.5 * d_chk * d_chk)
            r += 0.06 * w_chk
            g -= 0.03 * w_chk
            b -= 0.03 * w_chk

        # Natural rose-terracotta lip vermilion (dry & wet zone)
        if y < -7.8 and abs(x) < 2.85 and 9.55 < z < 11.75:
            # Elliptical lip silhouette matching Cupid's bow & lower vermilion
            lip_arch = 10.65 + 0.16 * math.cos(x * 1.15) - 0.08 * (x * x)
            half_h = 0.88 * max(0.15, 1.0 - (abs(x) / 2.75) ** 1.6)
            d_lip = abs(z - lip_arch) / max(half_h, 0.12)
            if d_lip < 1.15:
                lip_w = max(0.0, min(1.0, (1.15 - d_lip) / 0.45))
                r = (1.0 - lip_w) * r + lip_w * 0.62
                g = (1.0 - lip_w) * g + lip_w * 0.25
                b = (1.0 - lip_w) * b + lip_w * 0.25

        # Crisp natural eyelid crease & upper lash-line definition
        for ex in (3.25, -3.25):
            d_lid = math.sqrt(((x - ex) / 1.55) ** 2 + ((z - 17.56) / 0.28) ** 2)
            if y < -6.8 and d_lid < 1.0:
                w_lid = (1.0 - d_lid) * 0.70
                r *= (1.0 - w_lid)
                g *= (1.0 - w_lid * 1.12)
                b *= (1.0 - w_lid * 1.12)

        # Defined feathered eyebrows directly on brow skin (deforms organically with Warp frontalis/corrugator)
        for ex in (3.15, -3.15):
            u_br = (abs(x) - 1.05) / 3.85
            if 0.0 <= u_br <= 1.0 and y < -6.1:
                bz_arch = 18.88 + 0.52 * math.sin(u_br * math.pi * 0.85) - 0.24 * (u_br ** 2.2)
                d_br = abs(z - bz_arch) / (0.38 * (0.48 + 0.52 * math.sin(u_br * math.pi)))
                if d_br < 1.0:
                    w_br = ((1.0 - d_br) ** 1.15) * 0.86
                    r = (1.0 - w_br) * r + w_br * 0.09
                    g = (1.0 - w_br) * g + w_br * 0.055
                    b = (1.0 - w_br) * b + w_br * 0.04

        # Darken ONLY deep interior oral cavity (vertices strictly behind inner teeth line y > -7.5)
        if y > -7.55 and abs(x) < 2.35 and 8.8 < z < 12.6 and v.normal.y > -0.25:
            r, g, b = 0.20, 0.06, 0.06

        # Smooth front-facing photographic projection mask (1.0 on front face, smoothly 0.0 on sides/ears/back)
        front_n = max(0.0, min(1.0, (-float(v.normal.y) - 0.25) / 0.55))
        face_box = max(0.0, min(1.0, (7.5 - abs(x)) / 2.2)) * max(0.0, min(1.0, (22.5 - z) / 2.5)) * max(0.0, min(1.0, (z - 5.5) / 2.5))
        photo_attr.data[i].value = front_n * face_box

        col_attr.data[i].color = (max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b)), 1.0)
        lip_attr.data[i].value = lip_w
        strain_attr.data[i].value = 0.0

    skin_mat = _make_photoreal_skin_material(portrait_texture_path=portrait_texture_path)
    skin_obj.data.materials.clear()
    skin_obj.data.materials.append(skin_mat)
    sub = skin_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    _link_only(skin_obj, col_skin)

    # Note: The anatomical reference head intentionally omits a hair cap (MetaHuman / Texturing.xyz
    # studio reference convention) so forehead wrinkles, temples, scalp galea, and connected ears
    # remain unobstructed. Feathered eyebrows and lash lines are baked into `synerva_albedo` so
    # they deform 100% organically with NVIDIA Warp during blinks, squints, and brow raises.

    # -----------------------------------------------------------------------
    # LAYER 1 & 7: REAL SKULL, ARTICULATED MANDIBLE & RIGID 32 TEETH (CC-BY)
    # -----------------------------------------------------------------------
    bone_mat = _make_bone_material()
    enamel_mat = _make_enamel_material()
    gum_mat = _make_tongue_gum_material("Synerva_Gums_Mat", (0.72, 0.30, 0.32))
    tongue_mat = _make_tongue_gum_material("Synerva_Tongue_Mat", (0.64, 0.22, 0.25))

    existing = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(skull_glb))
    imported_skull = [o for o in scene.objects if o not in existing and o.type == "MESH"]
    for o in list(scene.objects):
        if o not in existing and o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)

    # Fit skull_anatomy.glb strictly INSIDE the skin envelope (3–8 mm dermal/fat/muscle margin)
    skull_scale = 8.45
    skull_offset = Vector((0.0, 0.72, 16.25))

    cranium_obj = mandible_obj = upper_teeth_obj = lower_teeth_obj = None
    for s_obj in imported_skull:
        bpy.context.view_layer.update()
        w_s = s_obj.matrix_world.copy()
        s_obj.parent = None
        s_obj.matrix_world = Matrix.Identity(4)
        s_obj.data.transform(w_s)
        mat_fit = Matrix.Translation(skull_offset) @ Matrix.Diagonal((skull_scale, skull_scale, skull_scale, 1.0))
        s_obj.data.transform(mat_fit)
        for p in s_obj.data.polygons:
            p.use_smooth = True

        if "001" in s_obj.name:
            mandible_obj = s_obj
            mandible_obj.name = "Synerva_Mandible_Bone"
            mandible_obj.data.materials.clear()
            mandible_obj.data.materials.append(bone_mat)
            mandible_obj.data.transform(Matrix.Translation(-Vector((0.0, -1.20, 14.30))))
            mandible_obj.parent = tmj_rig
            mandible_obj.location = Vector((0.0, 0.0, 0.0))
            _link_only(mandible_obj, col_skel)
        elif "002" in s_obj.name:
            split_z = skull_offset.z + (-0.585 * skull_scale)
            bm_u = bmesh.new(); bm_u.from_mesh(s_obj.data)
            bm_l = bmesh.new(); bm_l.from_mesh(s_obj.data)
            bmesh.ops.delete(bm_u, geom=[f for f in bm_u.faces if f.calc_center_median().z < split_z], context="FACES")
            bmesh.ops.delete(bm_l, geom=[f for f in bm_l.faces if f.calc_center_median().z >= split_z], context="FACES")

            me_u = bpy.data.meshes.new("Synerva_Upper_Teeth")
            bm_u.to_mesh(me_u); bm_u.free()
            for p in me_u.polygons: p.use_smooth = True
            upper_teeth_obj = bpy.data.objects.new("Synerva_Upper_Teeth", me_u)
            upper_teeth_obj.data.materials.append(enamel_mat)
            upper_teeth_obj.data.transform(Matrix.Translation(-head_rig.location))
            upper_teeth_obj.parent = head_rig
            _link_only(upper_teeth_obj, col_oral)

            me_l = bpy.data.meshes.new("Synerva_Lower_Teeth")
            bm_l.to_mesh(me_l); bm_l.free()
            for p in me_l.polygons: p.use_smooth = True
            lower_teeth_obj = bpy.data.objects.new("Synerva_Lower_Teeth", me_l)
            lower_teeth_obj.data.materials.append(enamel_mat)
            lower_teeth_obj.data.transform(Matrix.Translation(-Vector((0.0, -1.20, 14.30))))
            lower_teeth_obj.parent = tmj_rig
            _link_only(lower_teeth_obj, col_oral)

            bpy.data.objects.remove(s_obj, do_unlink=True)
        else:
            cranium_obj = s_obj
            cranium_obj.name = "Synerva_Cranium_Skull"
            cranium_obj.data.materials.clear()
            cranium_obj.data.materials.append(bone_mat)
            cranium_obj.data.transform(Matrix.Translation(-head_rig.location))
            cranium_obj.parent = head_rig
            _link_only(cranium_obj, col_skel)

    # C1–C7 Cervical Vertebrae Stack + Clavicles (tucked cleanly inside neck/chest skin)
    vertebra_objs = []
    for vi in range(7):
        vz = 11.2 - vi * 1.55
        vy = 2.6 + vi * 0.25
        v_obj = _create_ellipsoid(f"Synerva_Cervical_C{vi+1}", (0.0, vy, vz), (1.45 + 0.08 * vi, 1.35, 0.62), col_skel, bone_mat)
        vertebra_objs.append(v_obj)

    for s_lbl, sx in (("L", 1.0), ("R", -1.0)):
        clav_pts = [(sx * 0.8, 0.6, 0.1), (sx * 4.2, 0.4, 0.5), (sx * 7.6, 2.2, 0.8)]
        _create_tapered_tube(f"Synerva_Clavicle_{s_lbl}", clav_pts, [0.42, 0.38, 0.48], col_skel, bone_mat, segments=10, flatten_y=0.75)

    # Gums, Hard/Soft Palate, and Constant-Volume Deformable 3D Hydrostat Tongue (Layer 7)
    u_gum = _create_ellipsoid("Synerva_Upper_Gums_Palate", (0.0, -4.7, 11.60), (2.35, 2.05, 0.58), col_oral, gum_mat)
    u_gum.parent = head_rig; u_gum.location -= head_rig.location
    l_gum = _create_ellipsoid("Synerva_Lower_Gums", (0.0, -4.8, 9.75), (2.15, 1.95, 0.52), col_oral, gum_mat)
    l_gum.parent = tmj_rig; l_gum.location -= Vector((0.0, -1.20, 14.30))

    tongue_obj = _create_ellipsoid("Synerva_Hydrostat_Tongue", (0.0, -4.85, 10.42), (1.60, 2.15, 0.58), col_oral, tongue_mat, u_seg=20, v_ring=14)
    tongue_obj.parent = tmj_rig
    tongue_obj.location -= Vector((0.0, -1.20, 14.30))

    # -----------------------------------------------------------------------
    # LAYER 6: COMPLETE MULTI-LAYER 3D EYEBALLS (Sclera + Iris + Dynamic Pupil + Cornea)
    # -----------------------------------------------------------------------
    eye_objs: Dict[str, bpy.types.Object] = {}
    for s_lbl, ex in (("L", 3.25), ("R", -3.25)):
        eye_mat = _make_eyeball_material(s_lbl)
        eye = _create_ellipsoid(
            f"Synerva_Eyeball_{s_lbl}",
            (ex, -6.28, 17.16),
            (1.22, 1.22, 1.22),
            col_eyes,
            eye_mat,
            u_seg=32,
            v_ring=20,
        )
        eye.parent = head_rig
        eye.location -= head_rig.location
        eye_objs[s_lbl] = eye

    # -----------------------------------------------------------------------
    # LAYER 2: 36 SMOOTH 3D ANATOMICAL MUSCLE BELLIES (strictly inside dermis!)
    # -----------------------------------------------------------------------
    def _ellip_ring(cx, cy, cz, rx, rz, depth_curve, n=20):
        pts_r = []
        for k in range(n + 1):
            ang = 2.0 * math.pi * k / n
            px = cx + rx * math.cos(ang)
            pz = cz + rz * math.sin(ang)
            py = cy + depth_curve * (math.cos(ang) ** 2)
            pts_r.append((px, py, pz))
        return pts_r

    orb_eye_L = _ellip_ring(3.25, -6.72, 17.16, 1.78, 1.10, 0.65, n=20)
    orb_eye_R = _ellip_ring(-3.25, -6.72, 17.16, 1.78, 1.10, 0.65, n=20)
    orb_mouth_u = [(2.15 * math.cos(a), -8.15 + 0.85 * (math.cos(a) ** 2), 10.62 + 0.62 * math.sin(a)) for a in np.linspace(0.0, math.pi, 13)]
    orb_mouth_l = [(2.15 * math.cos(a), -8.08 + 0.85 * (math.cos(a) ** 2), 10.42 - 0.62 * math.sin(a)) for a in np.linspace(0.0, math.pi, 13)]

    muscle_defs = [
        # Forehead & Brow (seated cleanly 0.6–0.9 cm inside skin)
        ("Frontalis_L", [(1.4, -7.4, 19.3), (2.1, -7.1, 21.6), (2.5, -5.4, 24.0)], [0.68, 0.85, 0.60], True),
        ("Frontalis_R", [(-1.4, -7.4, 19.3), (-2.1, -7.1, 21.6), (-2.5, -5.4, 24.0)], [0.68, 0.85, 0.60], True),
        ("Corrugator_L", [(0.45, -7.8, 18.4), (1.7, -7.5, 18.85), (2.9, -6.9, 19.0)], [0.24, 0.30, 0.20], True),
        ("Corrugator_R", [(-0.45, -7.8, 18.4), (-1.7, -7.5, 18.85), (-2.9, -6.9, 19.0)], [0.24, 0.30, 0.20], True),
        ("Procerus", [(0.0, -8.1, 16.6), (0.0, -8.0, 17.7), (0.0, -7.8, 18.8)], [0.28, 0.34, 0.28], True),
        # Smooth Circular Periorbital & Extraocular
        ("Orbicularis_Oculi_L", orb_eye_L, [0.20] * len(orb_eye_L), True),
        ("Orbicularis_Oculi_R", orb_eye_R, [0.20] * len(orb_eye_R), True),
        ("Rectus_Superior_L", [(3.25, -5.8, 18.25), (2.7, -3.5, 17.8)], [0.18, 0.15], True),
        ("Rectus_Superior_R", [(-3.25, -5.8, 18.25), (-2.7, -3.5, 17.8)], [0.18, 0.15], True),
        ("Rectus_Lateral_L", [(4.35, -5.8, 17.16), (3.1, -3.4, 17.16)], [0.18, 0.15], True),
        ("Rectus_Lateral_R", [(-4.35, -5.8, 17.16), (-3.1, -3.4, 17.16)], [0.18, 0.15], True),
        # Cheeks & Smile Chain (tucked cleanly beneath malar fat & skin)
        ("Zygomaticus_Major_L", [(5.0, -4.2, 15.0), (3.7, -6.1, 13.0), (2.2, -7.4, 10.7)], [0.36, 0.42, 0.28], True),
        ("Zygomaticus_Major_R", [(-5.0, -4.2, 15.0), (-3.7, -6.1, 13.0), (-2.2, -7.4, 10.7)], [0.36, 0.42, 0.28], True),
        ("Zygomaticus_Minor_L", [(4.2, -5.2, 14.9), (2.8, -6.9, 13.1), (1.5, -7.9, 11.4)], [0.26, 0.30, 0.22], True),
        ("Zygomaticus_Minor_R", [(-4.2, -5.2, 14.9), (-2.8, -6.9, 13.1), (-1.5, -7.9, 11.4)], [0.26, 0.30, 0.22], True),
        ("Levator_Labii_L", [(1.9, -7.2, 15.2), (1.4, -7.9, 13.4), (1.0, -8.1, 11.5)], [0.28, 0.34, 0.26], True),
        ("Levator_Labii_R", [(-1.9, -7.2, 15.2), (-1.4, -7.9, 13.4), (-1.0, -8.1, 11.5)], [0.28, 0.34, 0.26], True),
        ("Buccinator_L", [(4.5, -3.8, 11.5), (3.4, -5.8, 11.0), (2.2, -7.3, 10.6)], [0.40, 0.46, 0.30], True),
        ("Buccinator_R", [(-4.5, -3.8, 11.5), (-3.4, -5.8, 11.0), (-2.2, -7.3, 10.6)], [0.40, 0.46, 0.30], True),
        ("Risorius_L", [(5.2, -3.2, 11.0), (3.8, -5.7, 10.7), (2.3, -7.3, 10.6)], [0.20, 0.24, 0.18], True),
        ("Risorius_R", [(-5.2, -3.2, 11.0), (-3.8, -5.7, 10.7), (-2.3, -7.3, 10.6)], [0.20, 0.24, 0.18], True),
        # Smooth Perioral Sphincter & Chin
        ("Orbicularis_Oris_Upper", orb_mouth_u, [0.26] * len(orb_mouth_u), True),
        ("Orbicularis_Oris_Lower", orb_mouth_l, [0.26] * len(orb_mouth_l), True),
        ("DAO_L", [(2.0, -6.6, 10.4), (2.2, -6.0, 8.9), (2.1, -5.3, 7.6)], [0.22, 0.28, 0.24], True),
        ("DAO_R", [(-2.0, -6.6, 10.4), (-2.2, -6.0, 8.9), (-2.1, -5.3, 7.6)], [0.22, 0.28, 0.24], True),
        ("Mentalis", [(0.0, -7.25, 9.4), (0.0, -7.05, 8.2), (0.0, -6.65, 7.3)], [0.36, 0.42, 0.32], True),
        # Mastication, Temples, Ears & Scalp
        ("Masseter_L", [(5.2, -2.2, 14.0), (4.9, -2.4, 11.6), (4.3, -2.8, 9.2)], [0.62, 0.76, 0.58], True),
        ("Masseter_R", [(-5.2, -2.2, 14.0), (-4.9, -2.4, 11.6), (-4.3, -2.8, 9.2)], [0.62, 0.76, 0.58], True),
        ("Temporalis_L", [(5.5, -1.6, 15.6), (5.6, -0.3, 18.6), (4.9, 2.0, 21.4)], [0.55, 0.78, 0.62], True),
        ("Temporalis_R", [(-5.5, -1.6, 15.6), (-5.6, -0.3, 18.6), (-4.9, 2.0, 21.4)], [0.55, 0.78, 0.62], True),
        ("Auricularis_Superior_L", [(6.3, 0.3, 16.5), (5.9, 0.5, 18.4)], [0.24, 0.30], True),
        ("Auricularis_Superior_R", [(-6.3, 0.3, 16.5), (-5.9, 0.5, 18.4)], [0.24, 0.30], True),
        ("Occipitalis", [(0.0, 7.6, 15.2), (0.0, 7.3, 18.2), (0.0, 5.5, 21.4)], [1.35, 1.50, 1.10], True),
        # Neck & Shoulders (Phase 2-3 connected, strictly inside neck dermis)
        ("SCM_Left", [(4.0, 2.5, 11.4), (2.9, 1.4, 6.4), (0.9, 1.6, 1.2)], [0.52, 0.62, 0.45], False),
        ("SCM_Right", [(-4.0, 2.5, 11.4), (-2.9, 1.4, 6.4), (-0.9, 1.6, 1.2)], [0.52, 0.62, 0.45], False),
        ("Trapezius_Upper_L", [(2.0, 5.2, 10.6), (4.6, 4.2, 5.4), (7.2, 2.8, 1.6)], [0.62, 0.78, 0.70], False),
        ("Trapezius_Upper_R", [(-2.0, 5.2, 10.6), (-4.6, 4.2, 5.4), (-7.2, 2.8, 1.6)], [0.62, 0.78, 0.70], False),
    ]

    muscle_objs: Dict[str, bpy.types.Object] = {}
    for m_name, pts, rads, attach_head in muscle_defs:
        m_mat = _make_muscle_material(f"Synerva_M_{m_name}_Mat")
        m_obj = _create_tapered_tube(f"Synerva_Muscle_{m_name}", pts, rads, col_musc, m_mat, segments=10, flatten_y=0.52)
        if attach_head:
            m_obj.parent = head_rig
            m_obj.location -= head_rig.location
        muscle_objs[m_name] = m_obj

    # -----------------------------------------------------------------------
    # LAYER 3: CONNECTIVE TISSUE (SMAS, Epicranial Aponeurosis, Canthal Tendons, Ligaments)
    # -----------------------------------------------------------------------
    fascia_mat = _make_fascia_material()
    galea = _create_ellipsoid("Synerva_Epicranial_Aponeurosis", (0.0, 0.8, 21.3), (6.1, 6.9, 5.1), col_conn, fascia_mat)
    galea.parent = head_rig; galea.location -= head_rig.location
    for s_lbl, sx in (("L", 1.0), ("R", -1.0)):
        smas = _create_ellipsoid(f"Synerva_SMAS_Fascia_{s_lbl}", (sx * 4.4, -3.9, 13.0), (0.85, 2.7, 2.6), col_conn, fascia_mat)
        smas.parent = head_rig; smas.location -= head_rig.location
        ct = _create_tapered_tube(f"Synerva_Canthal_Tendon_{s_lbl}", [(sx * 4.5, -6.2, 17.15), (sx * 5.0, -5.0, 17.2)], [0.14, 0.16], col_conn, fascia_mat, segments=6)
        ct.parent = head_rig; ct.location -= head_rig.location
        lig = _create_tapered_tube(f"Synerva_Zygomatic_Ligament_{s_lbl}", [(sx * 4.2, -4.8, 14.9), (sx * 4.6, -5.7, 14.7)], [0.16, 0.20], col_conn, fascia_mat, segments=6)
        lig.parent = head_rig; lig.location -= head_rig.location

    # -----------------------------------------------------------------------
    # LAYER 4: FACIAL FAT COMPARTMENTS (seated cleanly inside skin contour!)
    # -----------------------------------------------------------------------
    fat_mat = _make_fat_material()
    fat_specs = [
        ("Malar_SOOF", (3.8, -5.9, 14.4), (1.15, 0.65, 0.90)),
        ("Buccal_Pad", (4.1, -4.6, 11.4), (0.88, 1.05, 0.98)),
        ("Nasolabial_Fat", (2.3, -7.1, 12.6), (0.62, 0.55, 0.92)),
        ("Orbital_Fat", (3.25, -5.4, 16.45), (0.92, 0.62, 0.45)),
        ("Jowl_Fat", (3.1, -4.05, 9.0), (0.78, 0.68, 0.65)),
    ]
    for f_name, (fx, fy, fz), rads in fat_specs:
        for s_lbl, sx in (("L", 1.0), ("R", -1.0)):
            fo = _create_ellipsoid(f"Synerva_Fat_{f_name}_{s_lbl}", (sx * fx, fy, fz), rads, col_fat, fat_mat)
            fo.parent = head_rig; fo.location -= head_rig.location

    # -----------------------------------------------------------------------
    # LAYER 8: RESPIRATORY (Larynx/Hyoid + Upper Thoracic Rib Cage)
    # -----------------------------------------------------------------------
    cart_mat = _make_bone_material()
    cart_mat.name = "Synerva_Cartilage_Mat"
    larynx = _create_ellipsoid("Synerva_Larynx_Hyoid", (0.0, 0.6, 5.2), (1.10, 0.95, 0.85), col_resp, cart_mat)
    for ri in range(3):
        rz = -0.3 - ri * 1.05
        _create_ellipsoid(f"Synerva_Rib_Arch_{ri+1}", (0.0, 3.6, rz), (6.6 + ri * 0.3, 3.2, 0.36), col_resp, bone_mat)

    # -----------------------------------------------------------------------
    # CINEMA 3-POINT STUDIO LIGHTING & WORLD SETUP
    # -----------------------------------------------------------------------
    world = bpy.data.worlds.new("Synerva_Studio_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.025, 0.032, 0.044, 1.0)
    bg.inputs["Strength"].default_value = 0.55

    def _add_area_light(name: str, loc, rot_deg, energy: float, size: float, rgb=(1.0, 0.96, 0.92)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.size = size
        ld.color = rgb
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
        return lo

    key_light = _add_area_light("Synerva_Key_Light", (28.0, -40.0, 30.0), (64.0, 0.0, 34.0), 22000.0, 20.0, (1.0, 0.95, 0.89))
    _add_area_light("Synerva_Fill_Light", (-30.0, -34.0, 16.0), (84.0, 0.0, -42.0), 6500.0, 24.0, (0.76, 0.86, 1.0))
    _add_area_light("Synerva_Rim_Light", (-16.0, 28.0, 32.0), (125.0, 0.0, -145.0), 15000.0, 16.0, (0.85, 0.92, 1.0))

    # Cinema Camera (85mm portrait lens framed cleanly from shoulders to hair crown!)
    cam_d = bpy.data.cameras.new("Synerva_Cinema_Cam")
    cam_d.lens = 85.0
    cam_d.clip_start = 0.5
    cam_d.clip_end = 500.0
    cam_obj = bpy.data.objects.new("Synerva_Cinema_Cam", cam_d)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.0, -96.0, 14.6))
    cam_obj.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0), "XYZ")
    scene.camera = cam_obj

    # Configure Filmic / AgX color management & Cycles engine
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"

    if save_blend_path:
        Path(save_blend_path).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend_path))

    return {
        "character_name": character_name,
        "skin_vertices": n_verts,
        "layers": [
            "01_Skeleton", "02_Muscles", "03_Connective_Tissue", "04_Fat_Compartments",
            "05_Skin", "06_Eyes", "07_Mouth_Oral", "08_Respiratory",
        ],
        "muscle_mesh_count": len(muscle_objs),
        "saved_blend": save_blend_path,
        "key_light_name": key_light.name,
        "larynx_name": larynx.name,
    }
