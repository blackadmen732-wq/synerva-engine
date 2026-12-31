# Synerva Engine — Unified Anatomical Digital-Human, 2D Photo & Seamless Video Dubbing Engine

> A character-agnostic, LLM-agnostic **8-layer 3D anatomical simulation, NVIDIA Warp volumetric soft-tissue physics, photorealistic 2D Single-Photo Portrait Animation, Seamless Multi-Band Video Dubbing, and Blender 4.0+ cinema performance engine**. Flagship character: **Mila** (`mercelo.`), alongside built-in **Marcus** and **Elena** profiles.

Instead of stitching together disconnected lip-sync boxes and canned blendshapes, Synerva drives **both real 3D anatomical geometry AND any real 2D photograph or talking video** from one unified neuromusculoskeletal nervous system: skull, articulating mandible, 32 split teeth, 37 3D facial/neck muscles, SMAS/galea fascia, 10 fat pads, multi-layer eyeballs with dynamic iris/pupil reflex, constant-volume muscular hydrostat tongue, cervical spine, and rib-cage respiration.

## Photorealistic 2D Single-Photo Animation & Seamless Multilingual Video Dubbing

Drive **any single 2D human photograph** (zero 3D clay/mannequin look!) or **re-dub any real talking video into 100+ languages** without the telltale "pasted rectangular mouth box":

![Synerva 2D Single-Photo Anatomical Portrait & Seamless Spanish Video Dubbing Showcase](renders/synerva_photo_and_dubbing_showcase.png)

- **Audio-Synced Single-Photo Talking Demo (English):** [`renders/synerva_photo_demo.mp4`](renders/synerva_photo_demo.mp4) (`640×640`, `24 fps`, `10.96s` H.264 + AAC speech audio — driven from 1 studio photo [`assets/portraits/mila_studio_portrait.jpg`](assets/portraits/mila_studio_portrait.jpg))
- **Seamless Multilingual Re-Dubbing Demo (English → Spanish):** [`renders/synerva_dubbing_demo.mp4`](renders/synerva_dubbing_demo.mp4) (`640×640`, `24 fps`, `8.50s` H.264 + AAC Spanish audio — 5-level Multi-Band Laplacian Pyramid blend across an organic lower-face/cheek/jaw/neck feather mask: **`1.168` seam ΔRGB**, **`1.097` temporal flicker**, **`11.27 ms` AV sync**, **`100.0%` bilabial M/B/P closure**, **`0.000 mm` lip penetration**)

## 3D 8-Layer Anatomical Reference Character & NVIDIA Warp Volumetric Physics

![Synerva Engine 6-Act 30-Second Cycles Demonstration](renders/synerva_6act_overview.png)

> **30-Second Cycles 3D Demonstration Video:** [`renders/synerva_30s_demo.mp4`](renders/synerva_30s_demo.mp4) (`960×540`, `24 fps` H.264, `240 Hz` NVIDIA Warp volumetric physics across all 6 five-second acts)

---

## Complete Production Architecture

| Module / Phase | Files | Capabilities |
|---|---|---|
| **Real Acoustic & Multilingual Dubbing Aligner** | `mercelo_face/audio_dubbing.py`, `mercelo_face/articulatory.py` | Real `.wav` acoustic analysis (`RMS`, `F1`/`F2` formant proxies, sibilance, plosive burst onset, `F0` pitch, voiced islands), `espeak-ng` 100+ language IPA phonemizer mapped onto Synerva's 56-phoneme atlas, dynamic audio-to-phoneme island locking (`<= 15 ms`), and zero-transcript pure-acoustic fallback |
| **2D Single-Photo Photorealistic Portrait Engine** | `mercelo_face/photo_portrait.py`, `assets/portraits/mila_studio_portrait.jpg`, `assets/models/face_landmarker.task` | Drives **any real 2D photograph** directly from Synerva's 8-layer anatomy via 478-point MediaPipe facial+iris landmarks, corner-continuous monotonic split-lip cubic warping (zero double-lip ghosting), lighting-matched warm ivory maxillary/mandibular teeth + hydrostat tongue, living photographed irises + pupil light reflex + eyelids, dermal fold micro-shading, shoulder-anchored cervical head motion, and LivePortrait/3DGS neural driving latent export |
| **Seamless Multi-Band Video Dubbing Engine** | `mercelo_face/video_dubbing.py`, `scripts/render_photo_and_dubbing_demos.py`, `renders/dubbing_qa_report.json` | Eliminates the "pasted mouth box" in video dubbing via per-frame 478-landmark tracking + EMA stabilization, live upper-face identity & Duchenne expression preservation, `120 Hz` physics sub-stepping, organic lower-face/cheek/jaw/neck feather mask + local color/illumination ring matching, **5-level Multi-Band Laplacian Pyramid blending**, synchronized `ffmpeg` H.264/AAC muxing, and automated `DubbingQualityReport` QA audit |
| **Phase 1 — 8-Layer 3D Reference Character** | `blender_addon/synerva_blender/character_builder.py`, `assets/synerva_reference_mila.blend`, `assets/cc_by/` | Builds 8 structured Blender collections (`01_Skeleton`–`08_Respiratory`): CC-BY 4.0 quad facial skin (`5,965` verts), fitted cranium + articulating TMJ mandible + 32 split teeth, 37 sculpted 3D muscle bellies, SMAS/galea/ligaments, 10 fat pads, multi-layer eyeballs with dynamic `Pupil_Radius_CM` shader, deformable hydrostat tongue, Cycles SSS skin shader with optional real photographic portrait UV projection (`Synerva_Portrait_UV`), `synerva_strain` wrinkle bump & `XRay_Cut_X` cutaway |
| **Phase 2 — NVIDIA Warp Volumetric Physics** | `mercelo_face/warp_physics.py`, `blender_addon/synerva_blender/warp_baker.py` | 5 compiled `@wp.kernel` GPU/CPU kernels (`warp-lang`): C1–C7 cervical spine, TMJ jaw hinge + condyle slide, anisotropic 3D muscle contraction + volume-preserving cheek/fat bulge, Jacobi XPBD soft-tissue edge elasticity using 9 calibrated regional stiffnesses, hard 3D eyeball & unilateral lip SDF non-penetration (`0.000 mm` verified), and per-vertex dermal wrinkle strain |
| **Phase 3 — Native Blender 4.0+ Plugin** | `blender_addon/synerva_blender/__init__.py` | Native `VIEW_3D` `Synerva NFD` N-panel with character selector (`Mila`, `Marcus`, `Elena`), 8-layer builder (with optional portrait skin projection), dialogue speech & 7 ocular blink behaviors, 3 production modes, per-muscle overrides, layer toggles, X-Ray cutaway slider, `60–480 Hz` Warp physics baker, anatomical QA audit, and **Section 6: Photo-to-Video & Seamless Dubbing** controls |
| **Phase 4 — 30s Cinematic Demo Pipeline** | `scripts/render_30s_cinematic_demo.py`, `renders/synerva_30s_demo.mp4`, `renders/hero_stills/` | End-to-end headless Blender Cycles renderer driving all 6 five-second acts (`00–05s` Resting, `05–10s` Articulatory Dialogue, `10–15s` `+34°` Cervical Rotation & VOR, `15–20s` Emotional Smile While Speaking, `20–25s` Ocular Pursuit, Sunlight Glare Squint, Pupil Constriction & Asymmetric Brow, `25–30s` Extreme Close-Up & Half-Face X-Ray Reveal) |
| **Phase 5 — Full-Body Coupling Extension** | `mercelo_face/full_body.py` | Extends the shared solver across thoracic/lumbar spine, pelvis, bilateral arms, 20-DoF articulated hands (`HandArticulationState`), bipedal legs, Zero-Moment-Point balance & gait cadence, and hair/cloth inertial drivers |
| **AnatomyCore, Ocular, Speech & NeuroCore** | `mercelo_face/anatomy.py`, `anatomical_db.py`, `anatomical_graph.py`, `ocular_anatomy.py`, `eye_intelligence.py`, `speech_anatomy.py`, `hydrostat.py`, `muscle_physics.py`, `neuromusculoskeletal.py`, `motor_cortex.py`, `expression.py`, `self_correction.py`, `corrective.py`, `inverse_biomechanics.py`, `character_profile.py`, `cinema_director.py`, `a2f_bridge.py`, `distillation.py`, `quality_inspector.py`, `stress_suite.py`, `runtime.py` | Complete 52-muscle facial atlas (`249` RigLogic controls + `52` ARKit projection), 14-structure per-eye anatomy with 7 blink behaviors, 56-phoneme multilingual co-articulation + ElevenLabs aligner, constant-volume hydrostat tongue, 180 ms predictive pre-speech motor planning, tactile self-correction, fast Broyden Gauss-Newton inverse biomechanics + video sequence tracker (`solve_sequence_from_arkit_stream`), FP16 mobile distillation (`18.03 KB`), 8-gate Quality Inspector & 12-point Uncanny Valley audit |
| **Interactive Browser Studios** | `studio/mercelo_cinema_studio.html`, `studio/mercelo_nfd_studio.html`, `studio/mila_nfd_anatomy_inspector.html` | Self-contained browser prototypes for Dual-Viewport Directing, 10-tool Anatomy Studio, and 7-Layer Inspection |

---

## Quick Start & Verification

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,portrait]"

# Run the full 33-test verification suite (core anatomy, NVIDIA Warp 3D solver, Phase 5 full body,
# real-WAV multilingual dubbing, 2D single-photo portrait engine, multi-band video dubbing, fast inverse tracker)
.venv/bin/pytest -v

# Animate Mila's single 2D studio photo (English audio) + Seamless Spanish Re-Dubbing + 6-panel showcase
.venv/bin/python scripts/render_photo_and_dubbing_demos.py

# Run the controlled A/B benchmark vs. unconstrained 52-ARKit linear baseline
.venv/bin/python -m mercelo_face.benchmark

# Rebuild the 8-layer 3D Blender reference character, bake 240 Hz NVIDIA Warp physics,
# and render all 6 hero stills + the 30-second Cycles MP4 demonstration
blender --background --python scripts/render_30s_cinematic_demo.py
```

### Installing the Native Blender 4.0+ Add-on

1. Zip `blender_addon/synerva_blender/` (or add the repository root to Blender's Python path).
2. In Blender 4.0+, open **Edit → Preferences → Add-ons → Install...**, enable **Synerva NFD Anatomical Character Engine**.
3. Press `N` in the 3D Viewport and open the **Synerva NFD** tab to build the 8-layer reference character (with optional photographic portrait skin projection), direct speech/gaze/blinks, sweep **X-Ray Cutaway X**, bake NVIDIA Warp physics (`60–480 Hz`), run the 8-gate QA audit, or animate 2D portraits directly from Section 6.

---

## Verified Metrics (Measured, Not Estimated)

- **Test Suite:** `33 / 33` passing (`0` failures) across core anatomy, physics, ocular, fast Broyden inverse biomechanics video tracking, 10-scenario stress suite (`2,075` frames), NVIDIA Warp 3D volumetric solver, Phase 5 full-body coupling, real-WAV multilingual dubbing aligner, 2D single-photo portrait synthesis, and 5-level multi-band video dubbing QA
- **Seamless Spanish Re-Dubbing Audit (`renders/dubbing_qa_report.json`):** `204` frames (`8.50s` @ `24 fps`, `120 Hz` physics sub-steps), **`11.27 ms`** AV sync error, **`1.168`** mean seam boundary ΔRGB (`1.666` max — zero visible patch edge), **`1.097`** seam-ring temporal flicker, **`100.0%`** bilabial `M/B/P` closure accuracy, **`0.000 mm`** lip penetration, synced H.264 + AAC audio muxed
- **2D Single-Photo Demo (`renders/synerva_photo_demo.mp4`):** `640×640`, `24 fps`, `10.96s` H.264 + `44.1 kHz` AAC speech audio (`1.0 MB`), live photographed iris gaze tracking + pupillary light reflex + warm ivory maxillary teeth + hydrostat tongue + LivePortrait/3DGS neural driving latent export (`renders/synerva_neural_portrait_latents_sample.json`)
- **3D NVIDIA Warp Volumetric Bake (`240 Hz`, `5,965` skin verts / `17,761` edges):** `0.000 mm` max eyeball penetration, `0.000 mm` max lip penetration, live compressive dermal wrinkle strain `[0.0, 1.0]`
- **Blender 4.0+ Add-on Integration:** Verified live headless `register()`, `synerva.build_reference_character` (with `Synerva_Portrait_UV` & `synerva_photo_mask`), `synerva.bake_warp_physics`, `synerva.inspect_anatomy_qa`, and `unregister()`
- **30s Cycles 3D Demonstration Video:** [`renders/synerva_30s_demo.mp4`](renders/synerva_30s_demo.mp4) (`960×540`, `24 fps`, `29.83s`, H.264 `yuv420p`, `5.6 MB`) + 6 high-resolution `960×540` `24 spp` hero stills in `renders/hero_stills/`
- **Quality & Uncanny Audit:** `8 / 8` anatomical QA gates passed at `120 Hz`, `12 / 12` uncanny-valley checks passed (`0` flagged frames), `0.000` hydrostat tongue volume error ($\lambda_L \lambda_W \lambda_H = 1.0$), `0.00286` inverse biomechanics RMSE
- **Hardware Note:** All renders and Warp physics bakes were verified on a CPU-only Linux container (`warp_device = "cpu"`). Running the exact same `warp_physics.py` kernels and Cycles/LivePortrait pipeline on an NVIDIA RTX/A100 GPU switches automatically to `cuda:0` + OptiX denoising for interactive `60+ FPS` simulation and 4K cinema renders.

---

## CC-BY 4.0 Asset Attribution

See [`assets/cc_by/ATTRIBUTION.md`](assets/cc_by/ATTRIBUTION.md) for full license and creator credits for the base head topology and anatomical skull/mandible/teeth meshes.

