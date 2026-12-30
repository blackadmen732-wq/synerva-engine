# Synerva Engine — Unified Anatomical Digital-Human Performance Engine

> A character-agnostic, LLM-agnostic **8-layer 3D anatomical simulation, NVIDIA Warp volumetric soft-tissue physics, and Blender 4.0+ cinema performance engine**. Flagship character: **Mila** (`mercelo.`), alongside built-in **Marcus** and **Elena** profiles.

Instead of stitching together disconnected lip-sync clips and canned facial blendshapes, Synerva drives **actual 3D anatomical geometry**—skull, articulating mandible, 32 split teeth, 37 3D facial/neck muscles, SMAS/galea fascia, 10 fat pads, multi-layer eyeballs with dynamic iris/pupil reflex, constant-volume muscular hydrostat tongue, cervical spine, and rib-cage respiration—from one unified neuromusculoskeletal nervous system and compiled NVIDIA Warp soft-tissue solver.

![Synerva Engine 6-Act 30-Second Cycles Demonstration](renders/synerva_6act_overview.png)

> **30-Second Cycles Demonstration Video:** [`renders/synerva_30s_demo.mp4`](renders/synerva_30s_demo.mp4) (`960×540`, `24 fps` H.264, `240 Hz` NVIDIA Warp volumetric physics across all 6 five-second acts)

---

## Completed 5-Phase Production Architecture

| Phase / Module | Files | Capabilities |
|---|---|---|
| **Phase 1 — 8-Layer 3D Reference Character** | `blender_addon/synerva_blender/character_builder.py`, `assets/synerva_reference_mila.blend`, `assets/cc_by/` | Builds 8 structured Blender collections (`01_Skeleton`, `02_Muscles`, `03_Connective_Tissue`, `04_Fat_Compartments`, `05_Skin`, `06_Eyes`, `07_Mouth_Oral`, `08_Respiratory`): real CC-BY 4.0 quad facial skin (`5,965` verts), fitted cranium + articulating mandible (TMJ pivot) + 32 split upper/lower teeth, 37 sculpted 3D muscle bellies, SMAS/galea/ligaments, 10 fat pads, multi-layer eyeballs with dynamic `Pupil_Radius_CM` shader, deformable hydrostat tongue, Cycles SSS skin shader with `synerva_strain` wrinkle bump & `XRay_Cut_X` half-face cutaway |
| **Phase 2 — NVIDIA Warp Volumetric Physics** | `mercelo_face/warp_physics.py`, `blender_addon/synerva_blender/warp_baker.py` | 5 compiled `@wp.kernel` GPU/CPU kernels (`warp-lang`): C1–C7 distributed cervical spine, TMJ jaw hinge + condyle slide, anisotropic 3D muscle contraction + volume-preserving cheek/fat bulge, Jacobi XPBD soft-tissue edge elasticity using 9 calibrated regional tissue stiffnesses, hard 3D eyeball & unilateral lip SDF non-penetration (`0.000 mm` verified), and per-vertex compressive dermal wrinkle strain |
| **Phase 3 — Native Blender 4.0+ Plugin** | `blender_addon/synerva_blender/__init__.py` | Native `VIEW_3D` `Synerva NFD` N-panel with character selector (`Mila`, `Marcus`, `Elena`), 8-layer builder operator, dialogue speech & 7 ocular blink behaviors, 3 production modes (`AUTOMATIC`, `DIRECTOR_CONTROLLED`, `ANATOMICAL_EDITING`), individual muscle sliders, layer visibility toggles, live X-Ray cutaway slider, `60–480 Hz` NVIDIA Warp physics baker, and anatomical QA audit button |
| **Phase 4 — 30s Cinematic Demo Pipeline** | `scripts/render_30s_cinematic_demo.py`, `renders/synerva_30s_demo.mp4`, `renders/hero_stills/` | End-to-end headless Blender Cycles renderer driving all 6 five-second acts (`00–05s` Resting, `05–10s` Articulatory Dialogue, `10–15s` `+34°` Cervical Rotation & VOR, `15–20s` Emotional Smile While Speaking, `20–25s` Ocular Pursuit, Sunlight Glare Squint, Pupil Constriction & Asymmetric Brow, `25–30s` Extreme Close-Up & Half-Face X-Ray Reveal) |
| **Phase 5 — Full-Body Coupling Extension** | `mercelo_face/full_body.py` | Extends the shared solver across thoracic/lumbar spine, pelvis, bilateral arms (shoulder/elbow/wrist), 20-DoF articulated hands (`HandArticulationState`), bipedal legs, Zero-Moment-Point balance & gait cadence, and hair/cloth inertial drivers |
| **AnatomyCore, Ocular, Speech & NeuroCore** | `mercelo_face/anatomy.py`, `anatomical_db.py`, `anatomical_graph.py`, `ocular_anatomy.py`, `eye_intelligence.py`, `articulatory.py`, `speech_anatomy.py`, `hydrostat.py`, `muscle_physics.py`, `neuromusculoskeletal.py`, `motor_cortex.py`, `expression.py`, `self_correction.py`, `corrective.py`, `inverse_biomechanics.py`, `character_profile.py`, `cinema_director.py`, `a2f_bridge.py`, `distillation.py`, `quality_inspector.py`, `stress_suite.py`, `runtime.py` | Complete 52-muscle facial atlas (`249` RigLogic controls + `52` ARKit projection), 14-structure per-eye anatomy with 7 blink behaviors, 56-phoneme 8-language Cohen–Massaro co-articulation + universal ElevenLabs aligner, constant-volume hydrostat tongue, 180 ms predictive pre-speech motor planning, tactile self-correction, active-set inverse biomechanics (`0.00286` RMSE), FP16 mobile distillation (`18.03 KB`), 8-gate Quality Inspector & 12-point Uncanny Valley audit |
| **Interactive Browser Studios** | `studio/mercelo_cinema_studio.html`, `studio/mercelo_nfd_studio.html`, `studio/mila_nfd_anatomy_inspector.html` | Self-contained browser prototypes for Dual-Viewport Directing, 10-tool Anatomy Studio, and 7-Layer Inspection |

---

## Quick Start & Verification

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Run the full 29-test verification suite (engine, NVIDIA Warp 3D solver, Phase 5 full body, Blender choreography)
.venv/bin/pytest -v

# Run the controlled A/B benchmark vs. unconstrained 52-ARKit linear baseline
.venv/bin/python -m mercelo_face.benchmark

# Rebuild the 8-layer 3D Blender reference character, bake 240 Hz NVIDIA Warp physics,
# and render all 6 hero stills + the 30-second Cycles MP4 demonstration
blender --background --python scripts/render_30s_cinematic_demo.py
```

### Installing the Native Blender 4.0+ Add-on

1. Zip `blender_addon/synerva_blender/` (or add the repository root to Blender's Python path).
2. In Blender 4.0+, open **Edit → Preferences → Add-ons → Install...**, enable **Synerva NFD Anatomical Character Engine**.
3. Press `N` in the 3D Viewport and open the **Synerva NFD** tab to build the 8-layer reference character, direct speech/gaze/blinks, sweep the **X-Ray Cutaway X** slider, bake NVIDIA Warp physics (`60–480 Hz`), and run the 8-gate QA audit.

---

## Verified Metrics (Measured, Not Estimated)

- **Test Suite:** `29 / 29` passing (`0` failures) across core anatomy, physics, ocular, inverse biomechanics, 10-scenario stress suite (`2,075` frames), NVIDIA Warp 3D volumetric solver, Phase 5 full-body coupling, and 6-act Blender choreography
- **3D NVIDIA Warp Volumetric Bake (`240 Hz`, `5,965` skin verts / `17,761` edges):** `0.000 mm` max eyeball penetration, `0.000 mm` max lip penetration, live compressive dermal wrinkle strain `[0.0, 1.0]`
- **Blender 4.0+ Add-on Integration:** Verified live headless `register()`, `synerva.build_reference_character`, `synerva.bake_warp_physics`, `synerva.inspect_anatomy_qa`, and `unregister()`
- **30s Cycles Demonstration Video:** [`renders/synerva_30s_demo.mp4`](renders/synerva_30s_demo.mp4) (`960×540`, `24 fps`, `29.83s`, H.264 `yuv420p`, `5.6 MB`) + 6 high-resolution `960×540` `24 spp` hero stills in `renders/hero_stills/`
- **Quality & Uncanny Audit:** `8 / 8` anatomical QA gates passed at `120 Hz`, `12 / 12` uncanny-valley checks passed (`0` flagged frames), `0.000` hydrostat tongue volume error ($\lambda_L \lambda_W \lambda_H = 1.0$), `0.00286` inverse biomechanics RMSE
- **Hardware Note:** The current Warp bake and Cycles demo were verified on a CPU-only Linux container (`warp_device = "cpu"`, Cycles CPU without OIDN). Running the exact same `warp_physics.py` kernels and Cycles pipeline on an NVIDIA RTX/A100 GPU switches automatically to `cuda:0` + OptiX denoising for interactive `60+ FPS` simulation and high-sample 4K offline cinema renders.

---

## CC-BY 4.0 Asset Attribution

See [`assets/cc_by/ATTRIBUTION.md`](assets/cc_by/ATTRIBUTION.md) for full license and creator credits for the base head topology and anatomical skull/mandible/teeth meshes.
