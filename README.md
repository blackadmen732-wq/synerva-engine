# Synerva Engine — Unified Anatomical Digital-Human Performance Engine

> A character-agnostic, LLM-agnostic **neuromusculoskeletal simulation & cinematic performance engine** for video production, interactive digital humans, and games. Flagship character: **Mila** (`mercelo.`), alongside built-in **Marcus** and **Elena** assets.

Instead of stitching together disconnected lip-sync clips and canned facial blendshapes, Synerva models an interconnected anatomical system—skull, TMJ, 52 facial muscles, 12 extraocular muscles, 10 fat pads, 8 retaining ligaments, connected ears/scalp/galea aponeurotica, constant-volume muscular hydrostat tongue, C1–C7 cervical spine, shoulders, and rib-cage respiration—so speech, gaze, blinking, expressions, and secondary soft-tissue motion emerge from one shared solver.

---

## Architecture Overview

| Module | File | Responsibility |
|---|---|---|
| **AnatomyCore** | `mercelo_face/anatomy.py`, `anatomical_db.py`, `anatomical_graph.py` | 7-layer facial atlas (52 muscles, 10 fat compartments, 8 ligaments, 249 RigLogic controls, 52 ARKit projection), 9 calibrated head/neck regions, 9 constitutive tissue models, 31-node / 50-edge ear–scalp–galea anatomical connection graph separating active neural synergy vs. passive tissue force |
| **Ocular Engine** | `mercelo_face/ocular_anatomy.py`, `eye_intelligence.py` | Complete 14-structure eye anatomy per side (6 extraocular muscles via Sherrington reciprocal innervation, orbicularis oculi, levator palpebrae, Müller's superior tarsal muscle, tarsal plates, canthal tendons, orbital fat), 7 physical blink/closure behaviors, saccades, smooth pursuit, vergence, microsaccades, VOR, pupillary light/cognitive reflex, tear film optics |
| **ArticulationCore** | `mercelo_face/articulatory.py`, `speech_anatomy.py`, `hydrostat.py` | Cohen–Massaro dominance co-articulation, 56 phonemes across 8 languages, universal ElevenLabs aligner (REST, TTS WS, v3/v4 Dialogue WS chunk rebasing), soft palate velum, rigid teeth (`0.000 mm` tongue/teeth penetration), constant-volume muscular hydrostat tongue ($\lambda_L \lambda_W \lambda_H = 1.0$), sagittal J-curl lip histology |
| **BioPhysics** | `mercelo_face/muscle_physics.py`, `neuromusculoskeletal.py` | Adaptive-substep critically damped 2nd-order viscoelastic muscle ODE (stable 24–240 FPS), unilateral 16-node XPBD lip contact (`0.000 mm` penetration), C1–C7 cervical spine (`C1–C2 = 50%` yaw), contralateral SCM, shoulders, rib-cage respiration, swallowing wave, skin strain & wrinkles |
| **NeuroCore & Self-Correction** | `mercelo_face/motor_cortex.py`, `expression.py`, `self_correction.py`, `corrective.py` | 180 ms predictive pre-speech motor planning, 52 proprioceptive muscle digital identities, physical memory, 8-modality tactile sensory loop, bilabial gap PI self-correction, opposing-muscle co-contraction (internal effort vs. visible movement), 9-region adaptive simulation resolution, 4 speaking styles, 4 vocal intensities, bounded neural corrective layer |
| **Inverse Biomechanics** | `mercelo_face/inverse_biomechanics.py` | Differentiable forward map + Bertsekas active-set projected Gauss–Newton inverse solver recovering muscle activations from 4D/video/ARKit observations + sparse EMG priors (`0.00286` verified RMSE in 4 iterations) |
| **Cinema & Multi-Character** | `mercelo_face/character_profile.py`, `cinema_director.py`, `runtime.py` | Character-agnostic `CharacterAssetProfile` registry (`Mila`, `Marcus`, `Elena`), 3 Production Modes (`AUTOMATIC`, `DIRECTOR_CONTROLLED`, `ANATOMICAL_EDITING`), `INTERACTIVE_PREVIEW` (60 FPS adaptive) & `OFFLINE_CINEMA` (240 Hz internal substepping, 9/9 HIGH regions, 180° shutter motion-blur velocities) |
| **A2F Bridge, Distillation & QA** | `mercelo_face/a2f_bridge.py`, `distillation.py`, `exporters.py`, `benchmark.py`, `quality_inspector.py`, `stress_suite.py` | NVIDIA Audio2Face-3D compatibility bridge, Research-to-Mobile FP16 residual neural surrogate (`18.03 KB`, `~95x` speedup), UE5/Blender/WebGPU exporters, 8-gate Quality Inspector + 12-point Uncanny Valley Detector, 10-scenario continuous stress suite (`2,075` frames, `0` resets) |
| **Interactive Studios** | `studio/mercelo_cinema_studio.html`, `studio/mercelo_nfd_studio.html`, `studio/mila_nfd_anatomy_inspector.html` | Self-contained browser prototypes for Dual-Viewport Cinematic Directing, 10-tool Anatomy Studio, and 7-Layer Anatomy Inspection |

---

## Quick Start & Verification

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Run the full 26-test verification suite
.venv/bin/pytest -v

# Run the controlled A/B benchmark vs. unconstrained 52-ARKit linear baseline
.venv/bin/python -m mercelo_face.benchmark

# Export Preview (60 FPS) & Offline Cinema (24 FPS / 240 Hz) JSON bakes
.venv/bin/python scripts/export_demo_bakes.py
```

---

## Verified Reference Prototype Metrics (CPU Python/NumPy)

- **Test Suite:** `26 / 26` passing (`0` warnings)
- **Lip & Tongue Penetration:** `0.000 mm` across Mobile, Desktop, Cinematic, Preview, Offline Cinema, and the 10-scenario continuous stress suite (`2,075` frames, `0` resets)
- **Muscular Hydrostat Tongue Volume Invariant:** `0.000` volume error ($\lambda_L \lambda_W \lambda_H = 1.0$)
- **Bidirectional Inverse Biomechanics:** `0.00286` forward reconstruction RMSE in `4` iterations (`0.0` antagonism penalty)
- **Quality Audit:** `8 / 8` anatomical gates passed, `12 / 12` uncanny-valley checks passed (`0 / 710` flagged frames)
- **Research-to-Mobile Neural Distillation:** `18.03 KB` FP16 surrogate (`0.019` fat-pad RMSE, `0.0083` wrinkle RMSE, `~95x` speedup)
- **Python Reference Step Latency:** `~5.0 ms` per frame (CPU solver; full GPU volumetric FEM/XPBD and 3D rendering are next-phase production targets)

---

## Engineering Roadmap — Next Upgrades to Cinema-Grade Production

1. **True 3D Volumetric GPU Physics (NVIDIA Warp / C++ CUDA):** Replace the reduced-order NumPy/Python reference solver with tetrahedral FEM + GPU XPBD meshes for anisotropic muscle fibers, incompressible fat pads, sliding SMAS/galea fascia, eyeball-to-lid contact, and volumetric lip/tongue collision.
2. **Real 3D Character Geometry & Automated Anatomical Fitting:** Build a Blender 4.x / Unreal Engine 5.5 (MetaHuman RigLogic) add-on and cage-based landmark-warping fitter so skull, jaw, teeth, eyeballs, muscles, and fascia fit arbitrary imported characters without interpenetration.
3. **Real Human Multi-Modal Calibration Data:** Replace literature-estimated constants with calibrated parameters fitted via `InverseBiomechanicsSolver` against synchronized 4D facial scans, high-speed lip video, real-time speech MRI (USC-TIMIT / rtMRI), facial sEMG, and Tobii eye-tracking datasets.
4. **End-to-End Streaming Audio-to-Muscle Neural Model & A2F-3D Fusion:** Integrate live ONNX/TensorRT inference of NVIDIA Audio2Face-3D v3.0 (MIT SDK + Open Model License) + custom PyTorch phoneme-prosody-intent motor network with real acoustic prosody and ElevenLabs WebSocket clock synchronization.
5. **Native C++ / Rust / WebGPU Runtime & DCC Plugins:** Port the hot loop out of Python into a C++20 / Rust core with Python bindings, UE5 LiveLink/RigLogic plugin, Blender NLA/Geometry Nodes bridge, and WebGPU compute shaders for true 60–120 FPS rendering.
6. **Physics-Driven Cinema Rendering & Hair/Cloth Coupling:** Wire strain tensors, vascular perfusion, tear meniscus, saliva wetness, and enamel subsurface scattering directly into UE5 Substrate / Blender Cycles shaders, and drive Groom hair and cloth from NFD's C1–C7 head/shoulder acceleration vectors.
7. **Phases 4–6 Full-Body Expansion & Blind Perceptual Benchmarks:** Extend the neuromusculoskeletal graph to arms/hands/fingers (Phase 4), full-body balance/locomotion (Phase 5), environmental interaction (Phase 6), and run double-blind human preference studies against stock Audio2Face-3D and real actors.
