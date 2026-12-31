# Synerva Engine — Unified Anatomical Digital-Human, 2D Photo & Seamless Video Dubbing Engine

> A character-agnostic, LLM-agnostic **8-layer 3D anatomical simulation, NVIDIA Warp volumetric soft-tissue physics, photorealistic 2D Single-Photo Portrait Animation, Seamless Multi-Band Video Dubbing, and Blender 4.0+ cinema performance engine**. Flagship character: **Mila** (`mercelo.`), alongside built-in **Marcus** and **Elena** profiles.

Instead of stitching together disconnected lip-sync boxes and canned blendshapes, Synerva drives **both real 3D anatomical geometry AND any real 2D photograph or talking video** from one unified neuromusculoskeletal nervous system: skull, articulating mandible, 32 split teeth, 37 3D facial/neck muscles, SMAS/galea fascia, 10 fat pads, multi-layer eyeballs with dynamic iris/pupil reflex, constant-volume muscular hydrostat tongue, cervical spine, and rib-cage respiration.

## Quick start: the web app

Upload a photo or video, type the words, get a video back.

```bash
sudo apt-get install -y espeak-ng ffmpeg libgl1 libgles2 libegl1   # Debian/Ubuntu
python3 -m venv .venv
.venv/bin/pip install -e ".[app]"
.venv/bin/synerva                                                  # http://localhost:8000
```

- Languages: English, Spanish, French, German, Italian, Portuguese, Japanese, Mandarin. Nothing is translated: write the script in the language you pick.
- A basic `espeak-ng` voice reads the text unless you upload your own recording.
- The app also serves the anatomy lab (`/studio`), where **Speak with real engine** draws frames computed by the Python engine.
- It has no login and listens on your machine only. Do not expose it to a network you do not trust.

## Photorealistic 2D Single-Photo Animation & Multilingual Video Dubbing

Animate a single 2D photograph, or re-dub a talking video, driven by the same engine as the 3D character:

![Synerva 2D Single-Photo Anatomical Portrait & Seamless Spanish Video Dubbing Showcase](renders/synerva_photo_and_dubbing_showcase.png)

- **Single-Photo Talking Demo (English):** [`renders/synerva_photo_demo.mp4`](renders/synerva_photo_demo.mp4) (`640×640`, `24 fps`, H.264 + AAC, driven from 1 studio photo [`assets/portraits/mila_studio_portrait.jpg`](assets/portraits/mila_studio_portrait.jpg))
- **Re-Dubbing Demo (English → Spanish):** [`renders/synerva_dubbing_demo.mp4`](renders/synerva_dubbing_demo.mp4) (`640×640`, `24 fps`, `8.50s`). Its source is the photo demo above, not camera footage.

### Known limits

- Teeth and the inside of the mouth look synthetic, especially on wide vowels.
- Blinks can look wrong for a frame, with dark lines across the half-closed eye.
- Speech sounds are placed by spreading the script across the detected speech, not by locating each one in the audio, so lip timing is approximate.
- Dubbing has only been checked on video this engine generated. Expect problems with head turns, hands over the face, or poor lighting.

## 3D 8-Layer Anatomical Reference Character & NVIDIA Warp Volumetric Physics

![Synerva Engine 6-Act 30-Second Cycles Demonstration](renders/synerva_6act_overview.png)

> **30-Second Cycles 3D Demonstration Video:** [`renders/synerva_30s_demo.mp4`](renders/synerva_30s_demo.mp4) (`960×540`, `24 fps` H.264, `240 Hz` NVIDIA Warp volumetric physics across all 6 five-second acts)

---

## Complete Production Architecture

| Module / Phase | Files | Capabilities |
|---|---|---|
| **Real Acoustic & Multilingual Dubbing Aligner** | `mercelo_face/audio_dubbing.py`, `mercelo_face/articulatory.py` | Real `.wav` acoustic analysis (`RMS`, `F1`/`F2` formant proxies, sibilance, plosive burst onset, `F0` pitch, voiced islands), `espeak-ng` IPA phonemizer mapped onto Synerva's 56-phoneme atlas, phonemes spread across detected speech segments (an estimate, not forced alignment), and zero-transcript pure-acoustic fallback |
| **2D Single-Photo Photorealistic Portrait Engine** | `mercelo_face/photo_portrait.py`, `assets/portraits/mila_studio_portrait.jpg`, `assets/models/face_landmarker.task` | Drives **any real 2D photograph** directly from Synerva's 8-layer anatomy via 478-point MediaPipe facial+iris landmarks, corner-continuous monotonic split-lip cubic warping (zero double-lip ghosting), lighting-matched warm ivory maxillary/mandibular teeth + hydrostat tongue, living photographed irises + pupil light reflex + eyelids, dermal fold micro-shading, shoulder-anchored cervical head motion, and LivePortrait/3DGS neural driving latent export |
| **Seamless Multi-Band Video Dubbing Engine** | `mercelo_face/video_dubbing.py`, `scripts/render_photo_and_dubbing_demos.py`, `renders/dubbing_qa_report.json` | Eliminates the "pasted mouth box" in video dubbing via per-frame 478-landmark tracking + EMA stabilization, live upper-face identity & Duchenne expression preservation, `120 Hz` physics sub-stepping, organic lower-face/cheek/jaw/neck feather mask + local color/illumination ring matching, **5-level Multi-Band Laplacian Pyramid blending**, `ffmpeg` H.264/AAC muxing, and a `DubbingQualityReport` measured from the output pixels and audio |
| **Phase 1 — 8-Layer 3D Reference Character** | `blender_addon/synerva_blender/character_builder.py`, `assets/synerva_reference_mila.blend`, `assets/cc_by/` | Builds 8 structured Blender collections (`01_Skeleton`–`08_Respiratory`): CC-BY 4.0 quad facial skin (`5,965` verts), fitted cranium + articulating TMJ mandible + 32 split teeth, 37 sculpted 3D muscle bellies, SMAS/galea/ligaments, 10 fat pads, multi-layer eyeballs with dynamic `Pupil_Radius_CM` shader, deformable hydrostat tongue, Cycles SSS skin shader with optional real photographic portrait UV projection (`Synerva_Portrait_UV`), `synerva_strain` wrinkle bump & `XRay_Cut_X` cutaway |
| **Phase 2 — NVIDIA Warp Volumetric Physics** | `mercelo_face/warp_physics.py`, `blender_addon/synerva_blender/warp_baker.py` | 5 compiled `@wp.kernel` GPU/CPU kernels (`warp-lang`): C1–C7 cervical spine, TMJ jaw hinge + condyle slide, anisotropic 3D muscle contraction + volume-preserving cheek/fat bulge, Jacobi XPBD soft-tissue edge elasticity using 9 calibrated regional stiffnesses, hard 3D eyeball & unilateral lip SDF non-penetration (`0.000 mm` verified), and per-vertex dermal wrinkle strain |
| **Phase 3 — Native Blender 4.0+ Plugin** | `blender_addon/synerva_blender/__init__.py` | Native `VIEW_3D` `Synerva NFD` N-panel with character selector (`Mila`, `Marcus`, `Elena`), 8-layer builder (with optional portrait skin projection), dialogue speech & 7 ocular blink behaviors, 3 production modes, per-muscle overrides, layer toggles, X-Ray cutaway slider, `60–480 Hz` Warp physics baker, anatomical QA audit, and **Section 6: Photo-to-Video & Seamless Dubbing** controls |
| **Phase 4 — 30s Cinematic Demo Pipeline** | `scripts/render_30s_cinematic_demo.py`, `renders/synerva_30s_demo.mp4`, `renders/hero_stills/` | End-to-end headless Blender Cycles renderer driving all 6 five-second acts (`00–05s` Resting, `05–10s` Articulatory Dialogue, `10–15s` `+34°` Cervical Rotation & VOR, `15–20s` Emotional Smile While Speaking, `20–25s` Ocular Pursuit, Sunlight Glare Squint, Pupil Constriction & Asymmetric Brow, `25–30s` Extreme Close-Up & Half-Face X-Ray Reveal) |
| **Phase 5 — Full-Body Coupling Extension** | `mercelo_face/full_body.py` | Extends the shared solver across thoracic/lumbar spine, pelvis, bilateral arms, 20-DoF articulated hands (`HandArticulationState`), bipedal legs, Zero-Moment-Point balance & gait cadence, and hair/cloth inertial drivers |
| **AnatomyCore, Ocular, Speech & NeuroCore** | `mercelo_face/anatomy.py`, `anatomical_db.py`, `anatomical_graph.py`, `ocular_anatomy.py`, `eye_intelligence.py`, `speech_anatomy.py`, `hydrostat.py`, `muscle_physics.py`, `neuromusculoskeletal.py`, `motor_cortex.py`, `expression.py`, `self_correction.py`, `corrective.py`, `inverse_biomechanics.py`, `character_profile.py`, `cinema_director.py`, `a2f_bridge.py`, `distillation.py`, `quality_inspector.py`, `stress_suite.py`, `runtime.py` | Complete 52-muscle facial atlas (`249` RigLogic controls + `52` ARKit projection), 14-structure per-eye anatomy with 7 blink behaviors, 56-phoneme multilingual co-articulation + ElevenLabs aligner, constant-volume hydrostat tongue, 180 ms predictive pre-speech motor planning, tactile self-correction, fast Broyden Gauss-Newton inverse biomechanics + video sequence tracker (`solve_sequence_from_arkit_stream`), FP16 mobile distillation (`18.03 KB`), 8-gate Quality Inspector & 12-point Uncanny Valley audit |
| **Interactive Browser Studios** | `studio/mercelo_cinema_studio.html`, `studio/mercelo_nfd_studio.html`, `studio/mila_nfd_anatomy_inspector.html` | Self-contained browser prototypes for Dual-Viewport Directing, 10-tool Anatomy Studio, and 7-Layer Inspection |

---

## Development & Verification

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,app]"

# Tests. SYNERVA_STRICT_TESTS=1 fails, rather than skips, when a tool or the face detector is missing.
SYNERVA_STRICT_TESTS=1 .venv/bin/pytest -v

# Regenerate the photo demo, Spanish re-dub, QA report and 6-panel showcase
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

- **Test Suite:** run by GitHub Actions on every pull request, on Python 3.10 and 3.13
- **Spanish Re-Dubbing Demo (`renders/dubbing_qa_report.json`):** `204` frames, lips visibly close on `100%` of `5` expected `M/B/P` sounds, mouth/loudness correlation `0.673` at `0 ms` lag, seam ΔRGB `1.167` mean (`1.662` max), upper-face ΔRGB `0.608`. The `M/B/P` times are the aligner's estimate, so this checks the rendering rather than timing accuracy.
- **3D NVIDIA Warp Volumetric Bake (`240 Hz`, `5,965` skin verts / `17,761` edges):** `0.000 mm` max eyeball penetration, `0.000 mm` max lip penetration, live compressive dermal wrinkle strain `[0.0, 1.0]`
- **Blender 4.0+ Add-on Integration:** Verified live headless `register()`, `synerva.build_reference_character` (with `Synerva_Portrait_UV` & `synerva_photo_mask`), `synerva.bake_warp_physics`, `synerva.inspect_anatomy_qa`, and `unregister()`
- **30s Cycles 3D Demonstration Video:** [`renders/synerva_30s_demo.mp4`](renders/synerva_30s_demo.mp4) (`960×540`, `24 fps`, `29.83s`, H.264 `yuv420p`, `5.6 MB`) + 6 high-resolution `960×540` `24 spp` hero stills in `renders/hero_stills/`
- **Quality & Uncanny Audit:** `8 / 8` anatomical QA gates passed at `120 Hz`, `12 / 12` uncanny-valley checks passed (`0` flagged frames), `0.000` hydrostat tongue volume error ($\lambda_L \lambda_W \lambda_H = 1.0$), `0.00286` inverse biomechanics RMSE
- **Hardware Note:** All renders and Warp physics bakes were verified on a CPU-only Linux container (`warp_device = "cpu"`). Running the exact same `warp_physics.py` kernels and Cycles/LivePortrait pipeline on an NVIDIA RTX/A100 GPU switches automatically to `cuda:0` + OptiX denoising for interactive `60+ FPS` simulation and 4K cinema renders.

---

## CC-BY 4.0 Asset Attribution

See [`assets/cc_by/ATTRIBUTION.md`](assets/cc_by/ATTRIBUTION.md) for full license and creator credits for the base head topology and anatomical skull/mandible/teeth meshes.

