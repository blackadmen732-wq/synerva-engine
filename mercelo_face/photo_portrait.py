"""
Synerva 2D Photorealistic Single-Photo Anatomical Portrait Engine.

Animates **ANY real 2D photograph** (not just 3D meshes!) directly from Synerva's
full 8-layer neuromusculoskeletal physics engine (`MerceloNFDEngine`):
  1. Automatic 478-point 3D facial + iris landmark detection (`MediaPipe FaceLandmarker`)
     with clean foreground-vs-background silhouette separation so the background
     NEVER stretches during head turns or breathing.
  2. Smooth dense anatomical displacement field (`cv2.remap` with cubic resampling)
     driven directly by Synerva's 52 facial muscles, TMJ jaw opening, bilabial lip
     compression (`0.000 mm` penetration), labiodental `/F,V/` tuck, lip rounding,
     cheek/malar fat lift, frontalis/corrugator brows, ear/scalp pull, and C1–C7
     cervical head rotation — **zero square mouth box, zero polygon seams**.
  3. Lighting-matched internal oral cavity synthesis strictly inside the exact
     deformed inner-lip contour: rigid maxillary upper teeth with natural curved-arch
     shading & upper-lip cast shadow, articulating mandibular lower teeth, and
     constant-volume deformable muscular hydrostat tongue (`/TH, L, T, D, N, AA/`).
  4. Living photographic ocular synthesis: crops and tracks the character's OWN
     real photographed irises inside the sclera aperture (saccades, smooth pursuit,
     vergence, VOR), dynamically scales pupil diameter (`miosis`/`mydriasis`) under
     lighting/arousal while keeping corneal specular catchlights, and pulls real
     photographed eyelids across the cornea across all 7 blink/squint behaviors.
  5. Physics-driven dermal micro-shading (nasolabial folds, crow's feet, glabellar
     furrows, warm malar blush) + LivePortrait / 3DGS / FLAME neural driving export.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import cv2
import numpy as np

from .protocol import FacialFrame

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _HAS_MEDIAPIPE = True
except Exception:
    _HAS_MEDIAPIPE = False


# Exact MediaPipe 478-landmark anatomical index loops
# Note: in a front-facing photo, viewer-LEFT (smaller X) = character's anatomical RIGHT.
_EYE_R_UPPER = [33, 246, 161, 160, 159, 158, 157, 173, 133]
_EYE_R_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133]
_EYE_R_POLY = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
_IRIS_R_CENTER = 468
_IRIS_R_RING = [469, 470, 471, 472]

_EYE_L_UPPER = [362, 398, 384, 385, 386, 387, 388, 466, 263]
_EYE_L_LOWER = [362, 382, 381, 380, 374, 373, 390, 249, 263]
_EYE_L_POLY = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
_IRIS_L_CENTER = 473
_IRIS_L_RING = [474, 475, 476, 477]

_BROW_R = [70, 63, 105, 66, 107]
_BROW_L = [336, 296, 334, 293, 300]

_LIP_UPPER_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
_LIP_LOWER_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
_LIP_UPPER_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
_LIP_LOWER_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]

_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
]
_CHEEK_R = [116, 123, 147, 187, 205, 50, 101]
_CHEEK_L = [345, 352, 376, 411, 425, 280, 330]
_NOSE_ALAE_R = [48, 115, 220, 45]
_NOSE_ALAE_L = [278, 344, 440, 275]
_CHIN_PTS = [152, 148, 377, 176, 400, 175, 199, 200]
_JAW_LOWER = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]


@dataclass
class DetectedFaceRig:
    """478-point 2D/3D anatomical rig automatically extracted from any real photo or video frame."""

    width: int
    height: int
    landmarks_px: np.ndarray        # (478, 2) float32 pixel coordinates
    landmarks_z: np.ndarray         # (478,) float32 relative depth
    arkit_52: Dict[str, float]      # Observed MediaPipe 52 blendshapes
    interpupillary_px: float        # Canonical scale reference (human avg ~63 mm)
    mouth_width_px: float
    mouth_center_px: Tuple[float, float]
    eye_center_R_px: Tuple[float, float]
    eye_center_L_px: Tuple[float, float]
    iris_radius_R_px: float
    iris_radius_L_px: float
    face_bbox: Tuple[int, int, int, int]
    skin_rgb_mean: Tuple[float, float, float]
    lip_rgb_mean: Tuple[float, float, float]


def default_landmarker_model_path() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / "models" / "face_landmarker.task"


class MediaPipeAnatomicalDetector:
    """Detects 478 exact 3D facial + iris landmarks and 52 ARKit blendshapes on any RGB/BGR image."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = Path(model_path) if model_path else default_landmarker_model_path()
        self._detector = None
        if _HAS_MEDIAPIPE and self.model_path.exists():
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                num_faces=1,
            )
            self._detector = mp_vision.FaceLandmarker.create_from_options(opts)

    def close(self) -> None:
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None

    def __enter__(self) -> "MediaPipeAnatomicalDetector":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def detect_bgr(self, img_bgr: np.ndarray) -> Optional[DetectedFaceRig]:
        h, w = img_bgr.shape[:2]
        if self._detector is None:
            return self._synthetic_fallback_rig(img_bgr)

        rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._detector.detect(mp_img)
        if not res.face_landmarks:
            return None

        lms = res.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float32)
        zs = np.array([p.z for p in lms], dtype=np.float32)

        arkit: Dict[str, float] = {}
        if res.face_blendshapes:
            for bs in res.face_blendshapes[0]:
                if bs.category_name != "_neutral":
                    arkit[bs.category_name] = float(bs.score)

        eye_r = pts[_IRIS_R_CENTER]
        eye_l = pts[_IRIS_L_CENTER]
        ipd = float(np.linalg.norm(eye_l - eye_r))
        ir_r = float(np.mean([np.linalg.norm(pts[idx] - eye_r) for idx in _IRIS_R_RING]))
        ir_l = float(np.mean([np.linalg.norm(pts[idx] - eye_l) for idx in _IRIS_L_RING]))

        m_left_v = pts[61]
        m_right_v = pts[291]
        m_width = float(np.linalg.norm(m_right_v - m_left_v))
        m_center = tuple((0.5 * (pts[13] + pts[14])).tolist())

        xs, ys = pts[:, 0], pts[:, 1]
        bbox = (int(max(0, xs.min())), int(max(0, ys.min())), int(min(w - 1, xs.max())), int(min(h - 1, ys.max())))

        # Sample actor's real cheek skin & lip color directly from the photograph
        chk_pts = pts[_CHEEK_R + _CHEEK_L].astype(int)
        chk_pts[:, 0] = np.clip(chk_pts[:, 0], 0, w - 1)
        chk_pts[:, 1] = np.clip(chk_pts[:, 1], 0, h - 1)
        skin_rgb = tuple(rgb[chk_pts[:, 1], chk_pts[:, 0]].mean(axis=0).tolist())

        lip_pts = pts[_LIP_UPPER_OUTER + _LIP_LOWER_OUTER].astype(int)
        lip_pts[:, 0] = np.clip(lip_pts[:, 0], 0, w - 1)
        lip_pts[:, 1] = np.clip(lip_pts[:, 1], 0, h - 1)
        lip_rgb = tuple(rgb[lip_pts[:, 1], lip_pts[:, 0]].mean(axis=0).tolist())

        return DetectedFaceRig(
            width=w,
            height=h,
            landmarks_px=pts,
            landmarks_z=zs,
            arkit_52=arkit,
            interpupillary_px=max(ipd, 20.0),
            mouth_width_px=max(m_width, 16.0),
            mouth_center_px=(float(m_center[0]), float(m_center[1])),
            eye_center_R_px=(float(eye_r[0]), float(eye_r[1])),
            eye_center_L_px=(float(eye_l[0]), float(eye_l[1])),
            iris_radius_R_px=max(ir_r, 3.0),
            iris_radius_L_px=max(ir_l, 3.0),
            face_bbox=bbox,
            skin_rgb_mean=(float(skin_rgb[0]), float(skin_rgb[1]), float(skin_rgb[2])),
            lip_rgb_mean=(float(lip_rgb[0]), float(lip_rgb[1]), float(lip_rgb[2])),
        )

    @staticmethod
    def _synthetic_fallback_rig(img_bgr: np.ndarray) -> DetectedFaceRig:
        """Clean canonical fallback rig if MediaPipe model is absent (for unit tests on synthetic images)."""
        h, w = img_bgr.shape[:2]
        pts = np.zeros((478, 2), dtype=np.float32)
        pts[:, 0] = w * 0.5
        pts[:, 1] = h * 0.5
        pts[_IRIS_R_CENTER] = [w * 0.41, h * 0.41]
        pts[_IRIS_L_CENTER] = [w * 0.59, h * 0.41]
        for k, ang in enumerate((0, 90, 180, 270)):
            r = w * 0.018
            pts[_IRIS_R_RING[k]] = [w * 0.41 + r * math.cos(math.radians(ang)), h * 0.41 + r * math.sin(math.radians(ang))]
            pts[_IRIS_L_RING[k]] = [w * 0.59 + r * math.cos(math.radians(ang)), h * 0.41 + r * math.sin(math.radians(ang))]
        # Place lip contours smoothly
        for i, idx in enumerate(_LIP_UPPER_INNER):
            u = i / max(len(_LIP_UPPER_INNER) - 1, 1)
            pts[idx] = [w * (0.43 + 0.14 * u), h * (0.61 - 0.004 * math.sin(u * math.pi))]
        for i, idx in enumerate(_LIP_LOWER_INNER):
            u = i / max(len(_LIP_LOWER_INNER) - 1, 1)
            pts[idx] = [w * (0.43 + 0.14 * u), h * (0.61 + 0.004 * math.sin(u * math.pi))]
        for i, idx in enumerate(_LIP_UPPER_OUTER):
            u = i / max(len(_LIP_UPPER_OUTER) - 1, 1)
            pts[idx] = [w * (0.42 + 0.16 * u), h * (0.595 - 0.012 * math.sin(u * math.pi))]
        for i, idx in enumerate(_LIP_LOWER_OUTER):
            u = i / max(len(_LIP_LOWER_OUTER) - 1, 1)
            pts[idx] = [w * (0.42 + 0.16 * u), h * (0.625 + 0.015 * math.sin(u * math.pi))]
        for i, idx in enumerate(_EYE_R_UPPER):
            u = i / max(len(_EYE_R_UPPER) - 1, 1)
            pts[idx] = [w * (0.36 + 0.10 * u), h * (0.41 - 0.022 * math.sin(u * math.pi))]
        for i, idx in enumerate(_EYE_R_LOWER):
            u = i / max(len(_EYE_R_LOWER) - 1, 1)
            pts[idx] = [w * (0.36 + 0.10 * u), h * (0.41 + 0.016 * math.sin(u * math.pi))]
        for i, idx in enumerate(_EYE_L_UPPER):
            u = i / max(len(_EYE_L_UPPER) - 1, 1)
            pts[idx] = [w * (0.54 + 0.10 * u), h * (0.41 - 0.022 * math.sin(u * math.pi))]
        for i, idx in enumerate(_EYE_L_LOWER):
            u = i / max(len(_EYE_L_LOWER) - 1, 1)
            pts[idx] = [w * (0.54 + 0.10 * u), h * (0.41 + 0.016 * math.sin(u * math.pi))]
        for i, idx in enumerate(_BROW_R):
            u = i / max(len(_BROW_R) - 1, 1)
            pts[idx] = [w * (0.34 + 0.13 * u), h * (0.35 - 0.012 * math.sin(u * math.pi))]
        for i, idx in enumerate(_BROW_L):
            u = i / max(len(_BROW_L) - 1, 1)
            pts[idx] = [w * (0.53 + 0.13 * u), h * (0.35 - 0.012 * math.sin(u * math.pi))]
        pts[152] = [w * 0.50, h * 0.72]
        return DetectedFaceRig(
            width=w, height=h, landmarks_px=pts, landmarks_z=np.zeros(478, dtype=np.float32),
            arkit_52={}, interpupillary_px=w * 0.18, mouth_width_px=w * 0.16,
            mouth_center_px=(w * 0.50, h * 0.61), eye_center_R_px=(w * 0.41, h * 0.41),
            eye_center_L_px=(w * 0.59, h * 0.41), iris_radius_R_px=w * 0.018, iris_radius_L_px=w * 0.018,
            face_bbox=(int(w * 0.28), int(h * 0.18), int(w * 0.72), int(h * 0.74)),
            skin_rgb_mean=(195.0, 148.0, 126.0), lip_rgb_mean=(178.0, 112.0, 108.0),
        )


class SynervaPhotoPortraitEngine:
    """
    Drives ANY single 2D human photograph directly from `MerceloNFDEngine` `FacialFrame`s!

    Produces photorealistic talking, blinking, smiling, eye-tracking, pupil-reacting,
    head-turning frames with real internal teeth/tongue synthesis and zero square mouth box,
    PLUS exports neural driving latents for GPU LivePortrait / 3DGS / Diffusion pipelines.
    """

    def __init__(
        self,
        image_bgr: np.ndarray,
        detector: Optional[MediaPipeAnatomicalDetector] = None,
        work_size: int = 768,
    ) -> None:
        # Resize portrait cleanly to square/proportional working resolution for crisp fast rendering
        h0, w0 = image_bgr.shape[:2]
        scale = min(1.0, float(work_size) / max(h0, w0))
        if scale < 0.999:
            self.src_bgr = cv2.resize(image_bgr, (int(round(w0 * scale)), int(round(h0 * scale))), interpolation=cv2.INTER_AREA)
        else:
            self.src_bgr = image_bgr.copy()

        self.h, self.w = self.src_bgr.shape[:2]
        own_det = detector is None
        det = detector or MediaPipeAnatomicalDetector()
        try:
            rig = det.detect_bgr(self.src_bgr)
        finally:
            if own_det:
                det.close()
        if rig is None:
            raise ValueError("No human face detected in portrait image.")
        self.rig = rig
        self.px_per_mm = rig.interpupillary_px / 63.0  # Real human average IPD = 63 mm

        # Precompute low-res spatial grid for fast smooth displacement field evaluation
        self.gw = min(256, max(128, self.w // 3))
        self.gh = min(256, max(128, self.h // 3))
        gx = np.linspace(0.0, self.w - 1.0, self.gw, dtype=np.float32)
        gy = np.linspace(0.0, self.h - 1.0, self.gh, dtype=np.float32)
        self.grid_x, self.grid_y = np.meshgrid(gx, gy)  # (gh, gw)

        # Precompute smooth anatomical spatial influence fields directly from the 478 photo landmarks!
        self._build_photo_anatomical_fields()
        # Extract the actor's real photographed irises & sclera colors for living ocular animation
        self._extract_photographed_eyes()
        # Estimate clean background plate around head silhouette for rock-solid head rotation
        self._build_head_mask_and_bg()

    @classmethod
    def from_file(cls, image_path: str, work_size: int = 768) -> "SynervaPhotoPortraitEngine":
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read portrait image: {image_path}")
        return cls(img, work_size=work_size)

    def _gauss2d(self, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
        dx = (self.grid_x - cx) / max(rx, 1.0)
        dy = (self.grid_y - cy) / max(ry, 1.0)
        return np.exp(-0.5 * (dx * dx + dy * dy)).astype(np.float32)

    def _poly_mask_grid(self, idxs: List[int], blur_px: float = 0.0) -> np.ndarray:
        pts = self.rig.landmarks_px[idxs].copy()
        pts[:, 0] *= (self.gw / float(self.w))
        pts[:, 1] *= (self.gh / float(self.h))
        m = np.zeros((self.gh, self.gw), dtype=np.float32)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1.0)
        if blur_px > 0.5:
            k = max(3, int(round(blur_px)) | 1)
            m = cv2.GaussianBlur(m, (k, k), 0)
        return m

    def _build_photo_anatomical_fields(self) -> None:
        pts = self.rig.landmarks_px
        ipd = self.rig.interpupillary_px
        mw = self.rig.mouth_width_px
        mx, my = self.rig.mouth_center_px
        c_r = pts[61]   # viewer-left mouth corner (character's R)
        c_l = pts[291]  # viewer-right mouth corner (character's L)
        chin = pts[152]

        # 1. Smooth face-oval interior & lower-face cheek/jaw envelope
        face_m = self._poly_mask_grid(_FACE_OVAL, blur_px=max(5, int(ipd * 0.08)))
        self.w_face = face_m

        # 2. Articulated TMJ Jaw weight: sharp parting ONLY between mouth corners,
        # smooth wide feather across cheeks, jawline & chin (zero horizontal crease!)
        half_mw = mw * 0.52
        mouth_x_band = np.clip((half_mw * 1.12 - np.abs(self.grid_x - mx)) / max(mw * 0.28, 4.0), 0.0, 1.0)
        # Lip parting line y(x) interpolated cleanly between corners & center
        lip_line_y = my + 0.08 * (c_r[1] + c_l[1] - 2.0 * my) * np.clip((self.grid_x - mx) / max(half_mw, 1.0), -1.0, 1.0) ** 2

        below_mouth = np.clip((self.grid_y - (lip_line_y - 1.0)) / max(ipd * 0.032, 2.5), 0.0, 1.0)
        below_cheek = np.clip((self.grid_y - (lip_line_y - ipd * 0.26)) / max(ipd * 0.52, 12.0), 0.0, 1.0)
        below_cheek = below_cheek * below_cheek * (3.0 - 2.0 * below_cheek)
        below_lip = mouth_x_band * below_mouth + (1.0 - mouth_x_band) * below_cheek

        # Smooth fade across lower neck into torso so collarbones stay anchored
        neck_fade = np.clip((chin[1] + ipd * 0.58 - self.grid_y) / max(ipd * 0.45, 10.0), 0.0, 1.0)
        lat_jaw = np.exp(-0.5 * ((self.grid_x - mx) / max(ipd * 0.82, 20.0)) ** 2).astype(np.float32)
        self.w_jaw = (below_lip * neck_fade * lat_jaw).astype(np.float32)

        # 3. Upper & Lower Lip fields (masked cleanly inside face oval so hair/background never pinches!)
        mouth_env = self._gauss2d(mx, my, half_mw * 0.96, ipd * 0.14) * self.w_face
        # Extend upper-lip field smoothly BELOW the parting crease so lifting the upper lip translates
        # the lip cleanly instead of stretching the dark lip crease upward onto the upper vermilion!
        self.w_lip_upper = (mouth_env * np.clip((lip_line_y + ipd * 0.065 - self.grid_y) / max(ipd * 0.055, 3.0), 0.0, 1.0)).astype(np.float32)
        self.w_lip_lower = (mouth_env * np.clip((self.grid_y - (lip_line_y - ipd * 0.055)) / max(ipd * 0.055, 3.0), 0.0, 1.0)).astype(np.float32)

        # 4. Modiolus Mouth Corners & Zygomaticus Cheeks (strictly inside face oval — zero hair pinch!)
        self.w_corner_R = (self._gauss2d(float(c_r[0]) - mw * 0.04, float(c_r[1]), mw * 0.34, ipd * 0.22) * self.w_face).astype(np.float32)
        self.w_corner_L = (self._gauss2d(float(c_l[0]) + mw * 0.04, float(c_l[1]), mw * 0.34, ipd * 0.22) * self.w_face).astype(np.float32)

        chk_r_c = pts[_CHEEK_R].mean(axis=0)
        chk_l_c = pts[_CHEEK_L].mean(axis=0)
        self.w_cheek_R = (self._gauss2d(float(chk_r_c[0]), float(chk_r_c[1]), ipd * 0.32, ipd * 0.28) * self.w_face).astype(np.float32)
        self.w_cheek_L = (self._gauss2d(float(chk_l_c[0]), float(chk_l_c[1]), ipd * 0.32, ipd * 0.28) * self.w_face).astype(np.float32)

        # 5. Eyebrows, Glabella, Chin & Nostril Alae
        br_r_c = pts[_BROW_R].mean(axis=0)
        br_l_c = pts[_BROW_L].mean(axis=0)
        self.w_brow_R = self._gauss2d(float(br_r_c[0]), float(br_r_c[1]) - ipd * 0.05, ipd * 0.32, ipd * 0.22)
        self.w_brow_L = self._gauss2d(float(br_l_c[0]), float(br_l_c[1]) - ipd * 0.05, ipd * 0.32, ipd * 0.22)
        glab_c = 0.5 * (pts[107] + pts[336])
        self.w_glabella = self._gauss2d(float(glab_c[0]), float(glab_c[1]), ipd * 0.20, ipd * 0.16)
        self.w_chin = (self._gauss2d(float(chin[0]), float(chin[1]) - ipd * 0.08, ipd * 0.26, ipd * 0.20) * self.w_face).astype(np.float32)

        ala_r = pts[_NOSE_ALAE_R].mean(axis=0)
        ala_l = pts[_NOSE_ALAE_L].mean(axis=0)
        self.w_ala_R = self._gauss2d(float(ala_r[0]), float(ala_r[1]), ipd * 0.11, ipd * 0.10)
        self.w_ala_L = self._gauss2d(float(ala_l[0]), float(ala_l[1]), ipd * 0.11, ipd * 0.10)

        # 6. Upper & Lower Eyelid Skin Warp Fields (pull real photographed eyelids smoothly over cornea!)
        er_u = pts[_EYE_R_UPPER].mean(axis=0)
        el_u = pts[_EYE_L_UPPER].mean(axis=0)
        er_l = pts[_EYE_R_LOWER].mean(axis=0)
        el_l = pts[_EYE_L_LOWER].mean(axis=0)
        er_c = self.rig.eye_center_R_px
        el_c = self.rig.eye_center_L_px
        self.w_ulid_R = self._gauss2d(float(er_u[0]), float(er_u[1]) - ipd * 0.02, ipd * 0.21, ipd * 0.10) * np.clip((er_c[1] + ipd * 0.04 - self.grid_y) / max(ipd * 0.05, 2.0), 0.0, 1.0)
        self.w_ulid_L = self._gauss2d(float(el_u[0]), float(el_u[1]) - ipd * 0.02, ipd * 0.21, ipd * 0.10) * np.clip((el_c[1] + ipd * 0.04 - self.grid_y) / max(ipd * 0.05, 2.0), 0.0, 1.0)
        self.w_llid_R = self._gauss2d(float(er_l[0]), float(er_l[1]) + ipd * 0.02, ipd * 0.22, ipd * 0.10) * np.clip((self.grid_y - (er_c[1] - ipd * 0.02)) / max(ipd * 0.05, 2.0), 0.0, 1.0)
        self.w_llid_L = self._gauss2d(float(el_l[0]), float(el_l[1]) + ipd * 0.02, ipd * 0.22, ipd * 0.10) * np.clip((self.grid_y - (el_c[1] - ipd * 0.02)) / max(ipd * 0.05, 2.0), 0.0, 1.0)

        # 7. Shoulders & Neck Respiratory Expansion Field
        self.w_chest = np.clip((self.grid_y - (chin[1] + ipd * 0.35)) / max(ipd * 0.45, 10.0), 0.0, 1.0).astype(np.float32)

    def _extract_photographed_eyes(self) -> None:
        """Crops the real photographed irises & samples natural sclera tone from the portrait."""
        self._eye_assets: Dict[str, Dict[str, object]] = {}
        for side, poly_idx, iris_c_idx, ir_rad in (
            ("R", _EYE_R_POLY, _IRIS_R_CENTER, self.rig.iris_radius_R_px),
            ("L", _EYE_L_POLY, _IRIS_L_CENTER, self.rig.iris_radius_L_px),
        ):
            poly = self.rig.landmarks_px[poly_idx]
            ic = self.rig.landmarks_px[iris_c_idx]
            r_px = max(5, int(math.ceil(ir_rad * 1.15)))
            x0, y0 = max(0, int(round(ic[0])) - r_px), max(0, int(round(ic[1])) - r_px)
            x1, y1 = min(self.w, x0 + 2 * r_px + 1), min(self.h, y0 + 2 * r_px + 1)
            iris_patch = self.src_bgr[y0:y1, x0:x1].copy()

            # Sample sclera strictly from the bright white lateral/medial sclera (avoid pink inner caruncle!)
            sclera_mask = np.zeros((self.h, self.w), dtype=np.uint8)
            cv2.fillPoly(sclera_mask, [np.round(poly).astype(np.int32)], 255)
            sclera_mask = cv2.erode(sclera_mask, np.ones((3, 3), np.uint8), iterations=1)
            cv2.circle(sclera_mask, (int(round(ic[0])), int(round(ic[1]))), int(round(ir_rad * 1.25)), 0, -1)
            sclera_pixels = self.src_bgr[sclera_mask > 0]
            if len(sclera_pixels) > 8:
                raw_s = np.percentile(sclera_pixels, 84, axis=0).astype(np.float32)
                # Gently reduce red/pink caruncle tint toward realistic warm ivory sclera
                luma = float(0.114 * raw_s[0] + 0.587 * raw_s[1] + 0.299 * raw_s[2])
                sclera_bgr = 0.65 * np.array([luma * 0.96, luma * 0.98, luma * 1.02], dtype=np.float32) + 0.35 * raw_s
            else:
                sclera_bgr = np.array([204.0, 208.0, 214.0], dtype=np.float32)

            gray_p = cv2.cvtColor(iris_patch, cv2.COLOR_BGR2GRAY) if iris_patch.size > 0 else np.zeros((3, 3), dtype=np.uint8)
            max_loc = np.unravel_index(int(np.argmax(gray_p)), gray_p.shape)
            catch_rel = (float(max_loc[1] - r_px), float(max_loc[0] - r_px))

            self._eye_assets[side] = {
                "iris_patch": iris_patch,
                "radius_px": r_px,
                "iris_rad_exact": float(ir_rad),
                "sclera_bgr": sclera_bgr,
                "catchlight_rel": catch_rel,
            }

    def _build_head_mask_and_bg(self) -> None:
        """Builds a smooth spatial head-motion envelope anchored cleanly at the lower shoulders."""
        bx0, by0, bx1, by1 = self.rig.face_bbox
        cx = 0.5 * (bx0 + bx1)
        cy = 0.48 * (by0 + by1)
        rx = max(20.0, (bx1 - bx0) * 0.95)
        ry = max(20.0, (by1 - by0) * 0.95)
        # Smooth super-Gaussian weight for head+hair (1.0 on head, smoothly 0.0 on lower torso & far wall)
        d_head = ((self.grid_x - cx) / rx) ** 2 + ((self.grid_y - cy) / ry) ** 2
        w_h = np.exp(-0.5 * (d_head ** 1.4)).astype(np.float32)
        # Anchor lower shoulders strictly to bottom of image so frame borders never clip!
        chin_y = float(self.rig.landmarks_px[152, 1])
        ipd = self.rig.interpupillary_px
        above_shoulders = np.clip((chin_y + ipd * 0.65 - self.grid_y) / max(ipd * 0.55, 12.0), 0.0, 1.0)
        self.w_head_motion = (w_h * above_shoulders).astype(np.float32)

    # -----------------------------------------------------------------------
    # Core Frame Synthesis: Monotonic Split-Lip Warp + Oral/Ocular Compositing
    # -----------------------------------------------------------------------

    def _compute_anatomical_flow_grids(
        self, frame: FacialFrame, apply_head_pose: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        """
        Computes TWO smooth, C^2 continuous displacement grids on `(gh, gw)`:
          - `(dx_upper, dy_upper)`: Upper face, cheeks, upper lip, brows, eyes, nose (NO jaw drop)
          - `(dx_lower, dy_lower)`: Anatomically arched jaw/mandible drop + lower lip + chin,
            tapering smoothly to match the upper lip at the mouth corners (commissures) so
            `lo_in` and `img_lower` agree to the exact sub-pixel with ZERO corner shelves or double-lips!
        """
        m = frame.muscle_activations
        px_mm = self.px_per_mm
        ipd = self.rig.interpupillary_px
        mw = self.rig.mouth_width_px
        mx, my = self.rig.mouth_center_px

        jaw_open_deg = float(frame.jaw.open_deg)
        bilabial = float(frame.lip_contact.bilabial_seal_strength)
        labiodental = float(frame.lip_contact.labiodental_contact)
        # Physiologically realistic speech jaw opening (~0.56 mm/deg -> crisp natural opening without caricature)
        eff_jaw_drop_px = min(ipd * 0.135, jaw_open_deg * 0.56 * px_mm) * (1.0 - 0.92 * bilabial)
        jaw_lat_px = float(frame.jaw.lateral_mm) * 0.70 * px_mm

        smile_L = float(m.get("zygomaticus_major_L", 0.0))
        smile_R = float(m.get("zygomaticus_major_R", 0.0))
        cheek_L = float(frame.fat_displacements.get("malar_SOOF_L", smile_L * 0.65))
        cheek_R = float(frame.fat_displacements.get("malar_SOOF_R", smile_R * 0.65))
        brow_up_L = float(0.55 * m.get("frontalis_medial_L", 0.0) + 0.45 * m.get("frontalis_lateral_L", 0.0))
        brow_up_R = float(0.55 * m.get("frontalis_medial_R", 0.0) + 0.45 * m.get("frontalis_lateral_R", 0.0))
        brow_dn_L = float(m.get("corrugator_supercilii_L", 0.0))
        brow_dn_R = float(m.get("corrugator_supercilii_R", 0.0))
        pucker = float(0.25 * (
            m.get("orbicularis_oris_upper_L", 0.0) + m.get("orbicularis_oris_upper_R", 0.0)
            + m.get("orbicularis_oris_lower_L", 0.0) + m.get("orbicularis_oris_lower_R", 0.0)
        ))
        stretch = float(0.5 * (m.get("risorius_L", 0.0) + m.get("risorius_R", 0.0)))
        funnel = float(frame.arkit_compat_52.get("mouthFunnel", 0.0))
        mentalis = float(m.get("mentalis", 0.0))
        nostril = float(0.5 * (m.get("nasalis_alar_L", 0.0) + m.get("nasalis_alar_R", 0.0)))
        breath = float(frame.autonomic.breath_phase)

        if frame.ocular_anatomy is not None:
            lid_L = float(frame.ocular_anatomy.left.upper_lid_closure)
            lid_R = float(frame.ocular_anatomy.right.upper_lid_closure)
            llid_L = float(frame.ocular_anatomy.left.lower_lid_elevation)
            llid_R = float(frame.ocular_anatomy.right.lower_lid_elevation)
        else:
            lid_L = float(frame.eyes.left_blink)
            lid_R = float(frame.eyes.right_blink)
            llid_L = float(m.get("orbicularis_oculi_orbital_L", 0.0)) * 0.5
            llid_R = float(m.get("orbicularis_oculi_orbital_R", 0.0)) * 0.5

        dx_base = np.zeros((self.gh, self.gw), dtype=np.float32)
        dy_base = np.zeros((self.gh, self.gw), dtype=np.float32)

        # 1. Lip pucker/rounding narrowing + expressive modiolus smile sweep (strictly inside face oval!)
        to_mid_x = mx - self.grid_x
        puck_in = 0.25 * pucker + 0.12 * funnel
        dx_base += (self.w_lip_upper + self.w_lip_lower) * to_mid_x * puck_in

        # Viewer-RIGHT (+X) = character's L; Viewer-LEFT (-X) = character's R
        dx_base += self.w_corner_L * (mw * (0.165 * smile_L + 0.075 * stretch - 0.08 * pucker))
        dy_base += self.w_corner_L * (-mw * 0.145 * smile_L)
        dx_base += self.w_corner_R * (-mw * (0.165 * smile_R + 0.075 * stretch - 0.08 * pucker))
        dy_base += self.w_corner_R * (-mw * 0.145 * smile_R)

        # Zygomaticus malar cheek elevation (genuine Duchenne cheek rise!)
        dy_base += self.w_cheek_L * (-ipd * (0.062 * smile_L + 0.028 * cheek_L))
        dx_base += self.w_cheek_L * (ipd * 0.028 * smile_L)
        dy_base += self.w_cheek_R * (-ipd * (0.062 * smile_R + 0.028 * cheek_R))
        dx_base += self.w_cheek_R * (-ipd * 0.028 * smile_R)

        # 2. Forehead Frontalis & Corrugator/Procerus Glabella
        dy_base += self.w_brow_L * ((-6.0 * brow_up_L + 3.4 * brow_dn_L) * px_mm)
        dx_base += self.w_brow_L * ((-2.0 * brow_dn_L) * px_mm)
        dy_base += self.w_brow_R * ((-6.0 * brow_up_R + 3.4 * brow_dn_R) * px_mm)
        dx_base += self.w_brow_R * ((2.0 * brow_dn_R) * px_mm)
        dy_base += self.w_glabella * ((2.8 * 0.5 * (brow_dn_L + brow_dn_R)) * px_mm)

        # 3. Nostril Alae Flare & Respiratory Collarbone Rise
        dx_base += self.w_ala_L * (2.0 * nostril * px_mm)
        dx_base += self.w_ala_R * (-2.0 * nostril * px_mm)
        dy_base += (self.w_ala_L + self.w_ala_R) * (-0.9 * nostril * px_mm)
        dy_base += self.w_chest * (-2.8 * breath * px_mm)

        # 4. Smooth Eyelid Skin Tracking
        eye_h_r = float(np.mean(self.rig.landmarks_px[_EYE_R_LOWER, 1]) - np.mean(self.rig.landmarks_px[_EYE_R_UPPER, 1]))
        eye_h_l = float(np.mean(self.rig.landmarks_px[_EYE_L_LOWER, 1]) - np.mean(self.rig.landmarks_px[_EYE_L_UPPER, 1]))
        dy_base += self.w_ulid_L * (eye_h_l * 0.96 * lid_L)
        dy_base += self.w_ulid_R * (eye_h_r * 0.96 * lid_R)
        dy_base += self.w_llid_L * (-eye_h_l * (0.34 * llid_L + 0.16 * smile_L))
        dy_base += self.w_llid_R * (-eye_h_r * (0.34 * llid_R + 0.16 * smile_R))

        # 5. Subtle In-Field Cervical Head Yaw / Pitch / Roll (zero background halo, anchored shoulders!)
        if apply_head_pose:
            yaw = max(-14.0, min(14.0, float(frame.autonomic.head_yaw_deg) * 0.48))
            pitch = max(-9.0, min(9.0, float(frame.autonomic.head_pitch_deg) * 0.55))
            roll = max(-10.0, min(10.0, float(frame.autonomic.head_roll_deg) * 0.72))
            if abs(yaw) > 0.15 or abs(pitch) > 0.15 or abs(roll) > 0.15:
                piv_x = mx
                piv_y = float(self.rig.landmarks_px[152, 1]) + ipd * 0.28
                rx_v = self.grid_x - piv_x
                ry_v = self.grid_y - piv_y
                rad_r = math.radians(roll)
                cr, sr = math.cos(rad_r), math.sin(rad_r)
                h_dx = (cr * rx_v - sr * ry_v - rx_v) - math.sin(math.radians(yaw)) * ipd * 0.42
                h_dy = (sr * rx_v + cr * ry_v - ry_v) + math.sin(math.radians(pitch)) * ipd * 0.35
                dx_base += self.w_head_motion * h_dx
                dy_base += self.w_head_motion * h_dy

        # Upper-face field: gentle anatomical upper-lip elevation (clean translation, zero crease tear!)
        smile_avg = 0.5 * (smile_L + smile_R)
        upper_lip_lift = (-1.15 * funnel - 1.75 * smile_avg - 0.06 * eff_jaw_drop_px / max(px_mm, 0.1) + 1.0 * bilabial) * px_mm
        dx_upper = dx_base.copy()
        dy_upper = dy_base + self.w_lip_upper * upper_lip_lift

        # Lower-face field: Smooth almond arch at the lip parting line (0.0 at mouth corners, 1.0 at center)
        # transitioning smoothly downward into uniform chin/mandible drop — guarantees upper & lower lip
        # meet CONTINUOUSLY at both commissures with ZERO corner step or dark shelf!
        chin_y = float(self.rig.landmarks_px[152, 1])
        half_mw = max(mw * 0.47, 10.0)
        u_corner = np.clip(np.abs(self.grid_x - mx) / half_mw, 0.0, 1.0)
        lip_arch_x = (np.maximum(0.0, np.cos(u_corner * (math.pi * 0.5))) ** 0.80).astype(np.float32)

        jaw_lat_env = np.exp(-0.5 * ((self.grid_x - mx) / max(ipd * 0.68, 18.0)) ** 2).astype(np.float32)
        # Transition from lip-arch profile (at y <= my + 0.08*ipd) to wider mandible/chin drop below
        chin_blend = np.clip((self.grid_y - (my + ipd * 0.06)) / max(ipd * 0.24, 10.0), 0.0, 1.0)
        chin_blend = chin_blend * chin_blend * (3.0 - 2.0 * chin_blend)
        lat_profile = (1.0 - chin_blend) * lip_arch_x + chin_blend * (0.72 * jaw_lat_env)

        # Vertical envelope: flat 1.0 across the lower lip, smoothly 0 above mouth & below neck
        above_start = my - ipd * 0.20
        below_full = my - ipd * 0.03
        w_vertical = np.clip((self.grid_y - above_start) / max(below_full - above_start, 6.0), 0.0, 1.0)
        w_vertical = w_vertical * w_vertical * (3.0 - 2.0 * w_vertical)
        neck_fade = np.clip((chin_y + ipd * 0.50 - self.grid_y) / max(ipd * 0.40, 10.0), 0.0, 1.0)
        w_jaw_smooth = (w_vertical * lat_profile * neck_fade).astype(np.float32)

        # Gentle toothy smile parting when smiling warmly with no bilabial consonant
        smile_part_px = max(0.0, (smile_avg - 0.30) * 14.0 * px_mm) * (1.0 - bilabial)
        total_lower_drop = eff_jaw_drop_px + smile_part_px

        dx_lower = dx_base + w_jaw_smooth * jaw_lat_px
        dy_lower = (
            dy_base
            + w_jaw_smooth * total_lower_drop
            + self.w_lip_lower * ((0.8 * funnel - 1.6 * bilabial - 2.0 * labiodental - 0.9 * mentalis) * px_mm)
            + self.w_chin * ((-1.2 * mentalis) * px_mm)
        )

        edge_x = np.minimum(self.grid_x, (self.w - 1.0) - self.grid_x) / max(self.w * 0.04, 8.0)
        edge_y = np.minimum(self.grid_y, (self.h - 1.0) - self.grid_y) / max(self.h * 0.04, 8.0)
        edge_fade = np.clip(np.minimum(edge_x, edge_y), 0.0, 1.0)

        dx_upper = cv2.GaussianBlur(dx_upper * edge_fade, (5, 5), 0)
        dy_upper = cv2.GaussianBlur(dy_upper * edge_fade, (5, 5), 0)
        dx_lower = cv2.GaussianBlur(dx_lower * edge_fade, (5, 5), 0)
        dy_lower = cv2.GaussianBlur(dy_lower * edge_fade, (5, 5), 0)

        meta = {
            "eff_jaw_drop_px": float(total_lower_drop),
            "bilabial": bilabial,
            "labiodental": labiodental,
            "pucker": pucker,
            "smile_avg": smile_avg,
            "lid_L": lid_L,
            "lid_R": lid_R,
            "llid_L": llid_L,
            "llid_R": llid_R,
        }
        return dx_upper, dy_upper, dx_lower, dy_lower, meta

    def _sample_flow_at_points(self, dx_grid: np.ndarray, dy_grid: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
        """Evaluates the exact forward displacement `(dx, dy)` at arbitrary landmark coordinates."""
        gx = np.clip(pts_xy[:, 0] * ((self.gw - 1.0) / max(self.w - 1.0, 1.0)), 0.0, self.gw - 1.001)
        gy = np.clip(pts_xy[:, 1] * ((self.gh - 1.0) / max(self.h - 1.0, 1.0)), 0.0, self.gh - 1.001)
        ix = gx.astype(np.int32)
        iy = gy.astype(np.int32)
        fx = gx - ix
        fy = gy - iy

        def _bilerp(arr: np.ndarray) -> np.ndarray:
            v00 = arr[iy, ix]
            v10 = arr[iy, ix + 1]
            v01 = arr[iy + 1, ix]
            v11 = arr[iy + 1, ix + 1]
            return (1.0 - fx) * (1.0 - fy) * v00 + fx * (1.0 - fy) * v10 + (1.0 - fx) * fy * v01 + fx * fy * v11

        out = pts_xy.copy()
        out[:, 0] += _bilerp(dx_grid)
        out[:, 1] += _bilerp(dy_grid)
        return out

    def _composite_living_eyes(
        self,
        canvas: np.ndarray,
        dx_grid: np.ndarray,
        dy_grid: np.ndarray,
        frame: FacialFrame,
        meta: Dict[str, float],
    ) -> None:
        """
        Animates the character's REAL photographed irises (gaze tracking, vergence,
        dynamic pupil dilation/constriction, soft corneal catchlight) strictly
        inside each deformed palpebral opening!
        """
        if frame.ocular_anatomy is not None:
            ey_L_yaw = float(frame.ocular_anatomy.left.eyeball_yaw_deg)
            ey_L_pitch = float(frame.ocular_anatomy.left.eyeball_pitch_deg)
            ey_R_yaw = float(frame.ocular_anatomy.right.eyeball_yaw_deg)
            ey_R_pitch = float(frame.ocular_anatomy.right.eyeball_pitch_deg)
            pupil_L_mm = float(frame.ocular_anatomy.left.pupil_diameter_mm)
            pupil_R_mm = float(frame.ocular_anatomy.right.pupil_diameter_mm)
        else:
            ey_L_yaw = float(frame.eyes.left_yaw_deg)
            ey_L_pitch = float(frame.eyes.left_pitch_deg)
            ey_R_yaw = float(frame.eyes.right_yaw_deg)
            ey_R_pitch = float(frame.eyes.right_pitch_deg)
            pupil_L_mm = pupil_R_mm = float(frame.eyes.pupil_diameter_mm)

        specs = [
            ("R", _EYE_R_POLY, _EYE_R_UPPER, _EYE_R_LOWER, _IRIS_R_CENTER, ey_R_yaw, ey_R_pitch, pupil_R_mm, meta["lid_R"], meta["llid_R"]),
            ("L", _EYE_L_POLY, _EYE_L_UPPER, _EYE_L_LOWER, _IRIS_L_CENTER, ey_L_yaw, ey_L_pitch, pupil_L_mm, meta["lid_L"], meta["llid_L"]),
        ]

        for side, poly_idx, up_idx, lo_idx, ic_idx, yaw_deg, pitch_deg, pupil_mm, lid_close, llid_lift in specs:
            asset = self._eye_assets[side]
            iris_patch: np.ndarray = asset["iris_patch"]  # type: ignore
            ir_exact: float = asset["iris_rad_exact"]     # type: ignore
            sclera_bgr: np.ndarray = asset["sclera_bgr"]  # type: ignore
            catch_rel: Tuple[float, float] = asset["catchlight_rel"]  # type: ignore

            up_pts = self._sample_flow_at_points(dx_grid, dy_grid, self.rig.landmarks_px[up_idx])
            lo_pts = self._sample_flow_at_points(dx_grid, dy_grid, self.rig.landmarks_px[lo_idx])
            for k in range(len(up_pts)):
                if up_pts[k, 1] > lo_pts[k, 1] - 0.5:
                    mid_y = 0.5 * (up_pts[k, 1] + lo_pts[k, 1])
                    up_pts[k, 1] = mid_y - 0.25
                    lo_pts[k, 1] = mid_y + 0.25

            open_h = float(np.mean(lo_pts[2:-2, 1] - up_pts[2:-2, 1]))
            if open_h < 2.2 or lid_close > 0.88:
                crease_pts = np.round(0.5 * (up_pts + lo_pts)).astype(np.int32)
                cv2.polylines(canvas, [crease_pts], False, (36, 28, 25), max(1, int(round(self.px_per_mm * 0.55))), cv2.LINE_AA)
                continue

            if abs(yaw_deg) < 1.2 and abs(pitch_deg) < 1.2 and abs(pupil_mm - 3.8) < 0.45 and lid_close < 0.14:
                continue

            aperture = np.vstack([up_pts, lo_pts[::-1]])
            bx0 = max(0, int(math.floor(aperture[:, 0].min())) - 4)
            by0 = max(0, int(math.floor(aperture[:, 1].min())) - 4)
            bx1 = min(self.w, int(math.ceil(aperture[:, 0].max())) + 4)
            by1 = min(self.h, int(math.ceil(aperture[:, 1].max())) + 4)
            if bx1 <= bx0 + 4 or by1 <= by0 + 4:
                continue

            sub_h, sub_w = by1 - by0, bx1 - bx0
            ap_local = aperture - np.array([bx0, by0], dtype=np.float32)
            ap_mask = np.zeros((sub_h, sub_w), dtype=np.float32)
            cv2.fillPoly(ap_mask, [np.round(ap_local).astype(np.int32)], 1.0, cv2.LINE_AA)
            ap_mask = cv2.erode(ap_mask, np.ones((2, 2), np.uint8), iterations=1)
            ap_mask = cv2.GaussianBlur(ap_mask, (3, 3), 0)

            eye_buf = np.empty((sub_h, sub_w, 3), dtype=np.float32)
            eye_buf[:] = sclera_bgr
            yy = np.linspace(0.0, 1.0, sub_h, dtype=np.float32)[:, None, None]
            xx = np.linspace(-1.0, 1.0, sub_w, dtype=np.float32)[None, :, None]
            shade = (0.72 + 0.30 * np.clip(yy * 1.4, 0.0, 1.0)) * (1.0 - 0.24 * (xx * xx))
            eye_buf *= shade

            ic_base = self._sample_flow_at_points(dx_grid, dy_grid, self.rig.landmarks_px[[ic_idx]])[0]
            max_shift_x = sub_w * 0.165
            max_shift_y = sub_h * 0.14
            shift_x = max(-max_shift_x, min(max_shift_x, -math.sin(math.radians(yaw_deg)) * 10.5 * self.px_per_mm))
            shift_y = max(-max_shift_y, min(max_shift_y, -math.sin(math.radians(pitch_deg)) * 10.5 * self.px_per_mm))
            nx = float(ic_base[0] + shift_x - bx0)
            ny = float(ic_base[1] + shift_y - by0)

            ph, pw = iris_patch.shape[:2]
            if ph >= 5 and pw >= 5:
                iy_grid, ix_grid = np.mgrid[0:ph, 0:pw].astype(np.float32)
                rc = (ph - 1) * 0.5
                cc = (pw - 1) * 0.5
                dist_ir = np.sqrt((ix_grid - cc) ** 2 + (iy_grid - rc) ** 2)
                ir_alpha = np.clip((ir_exact * 1.05 - dist_ir) / 2.2, 0.0, 1.0)[..., None]

                ir_float = iris_patch.astype(np.float32)
                pupil_r_px = ir_exact * max(0.16, min(0.54, pupil_mm / 11.2))
                in_pupil = np.clip((pupil_r_px - dist_ir) / 1.4, 0.0, 1.0)[..., None]
                ir_float = ir_float * (1.0 - in_pupil * 0.90) + np.array([10.0, 9.0, 10.0], dtype=np.float32) * (in_pupil * 0.90)
                if pupil_mm < 3.2:
                    mid_stroma = np.clip((ir_exact * 0.85 - dist_ir) / 2.0, 0.0, 1.0) * (1.0 - in_pupil[..., 0])
                    ir_float = np.clip(ir_float * (1.0 + 0.14 * mid_stroma[..., None]), 0.0, 255.0)

                dst_x0 = int(round(nx - cc))
                dst_y0 = int(round(ny - rc))
                for py in range(ph):
                    ty = dst_y0 + py
                    if 0 <= ty < sub_h:
                        sx0 = max(0, -dst_x0)
                        sx1 = min(pw, sub_w - dst_x0)
                        if sx1 > sx0:
                            tx0, tx1 = dst_x0 + sx0, dst_x0 + sx1
                            a = ir_alpha[py, sx0:sx1]
                            eye_buf[ty, tx0:tx1] = eye_buf[ty, tx0:tx1] * (1.0 - a) + ir_float[py, sx0:sx1] * a

            # Soft photorealistic corneal catchlight (Gaussian specular, never a harsh pixel diamond)
            cx_l = nx + catch_rel[0] * 0.42
            cy_l = ny + catch_rel[1] * 0.42
            if 1.0 <= cx_l < sub_w - 1.0 and 1.0 <= cy_l < sub_h - 1.0:
                gy_e, gx_e = np.mgrid[0:sub_h, 0:sub_w].astype(np.float32)
                spec = np.exp(-((gx_e - cx_l) ** 2 + (gy_e - cy_l) ** 2) / max(1.2, (ir_exact * 0.12) ** 2)) * 0.62
                eye_buf = eye_buf * (1.0 - spec[..., None]) + 248.0 * spec[..., None]

            roi = canvas[by0:by1, bx0:bx1].astype(np.float32)
            a3 = ap_mask[..., None]
            canvas[by0:by1, bx0:bx1] = np.clip(roi * (1.0 - a3) + eye_buf * a3, 0, 255).astype(np.uint8)

    def _composite_oral_cavity(
        self,
        canvas: np.ndarray,
        up_in: np.ndarray,
        lo_in: np.ndarray,
        frame: FacialFrame,
        meta: Dict[str, float],
    ) -> float:
        """
        Synthesizes a soft, natural, lighting-matched internal oral cavity
        strictly inside the exact deformed `(up_in, lo_in)` inner-lip polygon:
          - Deep warm-crimson oral interior gradient
          - Natural curved maxillary ivory enamel arch (continuous with subtle translucent
            interdental grooves & realistic upper-lip cast shadow — never blocky rectangles!)
          - Articulating mandibular lower teeth
          - Constant-volume muscular hydrostat tongue driven by `frame.tongue` & `frame.hydrostat_tongue`
        """
        eff_open = float(np.mean(lo_in[3:-3, 1] - up_in[3:-3, 1]))
        if meta["bilabial"] > 0.45 or eff_open < 2.0:
            return max(0.0, eff_open)

        poly = np.vstack([up_in, lo_in[::-1]])
        bx0 = max(0, int(math.floor(poly[:, 0].min())) - 5)
        by0 = max(0, int(math.floor(poly[:, 1].min())) - 5)
        bx1 = min(self.w, int(math.ceil(poly[:, 0].max())) + 5)
        by1 = min(self.h, int(math.ceil(poly[:, 1].max())) + 5)
        sub_h, sub_w = by1 - by0, bx1 - bx0
        if sub_h < 4 or sub_w < 8:
            return eff_open

        poly_loc = poly - np.array([bx0, by0], dtype=np.float32)
        mask = np.zeros((sub_h, sub_w), dtype=np.float32)
        cv2.fillPoly(mask, [np.round(poly_loc).astype(np.int32)], 1.0, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (3, 3), 0)

        skin_luma = (0.299 * self.rig.skin_rgb_mean[0] + 0.587 * self.rig.skin_rgb_mean[1] + 0.114 * self.rig.skin_rgb_mean[2]) / 255.0
        illum = max(0.65, min(1.08, skin_luma * 1.32))

        # 1. Warm deep oral cavity interior (natural shadowed soft burgundy)
        oral = np.zeros((sub_h, sub_w, 3), dtype=np.float32)
        yy = np.linspace(0.0, 1.0, sub_h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, sub_w, dtype=np.float32)[None, :]
        depth_shade = (0.38 + 0.62 * (1.0 - np.abs(xx) ** 1.4)) * (0.58 + 0.42 * yy)
        oral[:, :, 0] = 30.0 * illum * depth_shade
        oral[:, :, 1] = 26.0 * illum * depth_shade
        oral[:, :, 2] = 56.0 * illum * depth_shade

        # 2. Constant-Volume Muscular Hydrostat Tongue (soft wet rose-crimson dorsum)
        t_elev = float(frame.tongue.tip_elevation)
        t_prot = float(frame.tongue.tip_protrusion)
        t_back = float(frame.tongue.dorsum_elevation)
        ht_w = float(frame.hydrostat_tongue.width_stretch) if frame.hydrostat_tongue else 1.0

        tongue_cx = sub_w * 0.5
        tongue_cy = sub_h * (0.90 - 0.28 * t_elev - 0.14 * t_back)
        tongue_rx = max(4.0, sub_w * 0.34 * min(1.15, ht_w))
        tongue_ry = max(3.0, sub_h * (0.34 + 0.15 * t_prot + 0.08 * t_elev))

        tx = (np.arange(sub_w, dtype=np.float32)[None, :] - tongue_cx) / tongue_rx
        ty = (np.arange(sub_h, dtype=np.float32)[:, None] - tongue_cy) / tongue_ry
        t_mask = np.clip((1.0 - (tx * tx + ty * ty)) * 2.2, 0.0, 1.0)
        if np.any(t_mask > 0.01):
            t_mask = cv2.GaussianBlur(t_mask, (5, 5), 0)
            groove = 1.0 - 0.10 * np.exp(-((tx * 4.5) ** 2))
            moist = 1.0 + 0.12 * np.exp(-((tx * 2.2) ** 2 + ((ty + 0.35) * 3.0) ** 2))
            t_col = np.stack([
                np.full_like(t_mask, 78.0),
                np.full_like(t_mask, 74.0),
                np.full_like(t_mask, 134.0),
            ], axis=-1) * illum * groove[..., None] * moist[..., None] * (0.58 + 0.42 * (1.0 - np.abs(xx))[..., None])
            oral = oral * (1.0 - t_mask[..., None]) + t_col * t_mask[..., None]

        # 3. Continuous Natural Curved Maxillary Upper Dental Arch (warm ivory seated flush behind upper lip!)
        # Match portrait color warmth by blending slightly toward the portrait's warm ivory key light
        skin_bgr = np.array([self.rig.skin_rgb_mean[2], self.rig.skin_rgb_mean[1], self.rig.skin_rgb_mean[0]], dtype=np.float32)
        skin_norm = skin_bgr / max(float(np.mean(skin_bgr)), 1.0)
        enamel_base = np.array([186.0, 200.0, 212.0], dtype=np.float32) * (0.72 + 0.28 * skin_norm) * illum

        upper_lip_y_mid = float(np.mean(up_in[3:-3, 1]) - by0)
        tooth_h = max(3.0, min(sub_h * 0.48, 5.8 * self.px_per_mm))

        gy_o, gx_o = np.mgrid[0:sub_h, 0:sub_w].astype(np.float32)
        u_arch = (gx_o - sub_w * 0.5) / max(sub_w * 0.38, 4.0)
        # Natural incisal curve: central incisors slightly longer, smooth dental arch recession at canines
        incisor_scallop = 1.0 - 0.20 * (u_arch ** 2) + 0.04 * np.cos(u_arch * math.pi * 6.0)
        bottom_curve = upper_lip_y_mid + tooth_h * incisor_scallop
        in_x_arch = np.clip((1.00 - np.abs(u_arch)) * 3.8, 0.0, 1.0)
        # Teeth are rooted in the maxilla ABOVE the upper lip -> extend cleanly to y=0 so zero red gap ever shows!
        in_y_bot = np.clip((bottom_curve - gy_o) * 0.55, 0.0, 1.0)
        teeth_alpha = cv2.GaussianBlur((in_x_arch * in_y_bot).astype(np.float32), (3, 3), 0)

        if np.any(teeth_alpha > 0.01):
            arch_shade = np.clip(1.0 - 0.48 * (u_arch ** 2), 0.40, 1.0)
            tooth_phase = np.cos(u_arch * math.pi * 3.0) ** 14
            interdental = 1.0 - 0.10 * tooth_phase
            # Realistic upper-lip cast shadow darkening the top cervical margin of the teeth
            y_rel = np.clip((gy_o - upper_lip_y_mid) / max(tooth_h * 0.65, 2.0), 0.0, 1.0)
            lip_shadow = 0.56 + 0.44 * y_rel
            t_col_map = enamel_base[None, None, :] * (arch_shade * interdental * lip_shadow)[..., None]
            ta = teeth_alpha[..., None]
            oral = oral * (1.0 - ta) + t_col_map * ta

        # 4. Mandibular Lower Teeth Row (subtly visible on wide open vowels, recessed cleanly)
        if eff_open > 6.5 * self.px_per_mm:
            lo_y_mid = float(np.mean(lo_in[3:-3, 1]) - by0)
            lt_h = max(2.0, min(sub_h * 0.22, 3.2 * self.px_per_mm))
            in_lx = np.clip((0.78 - np.abs(u_arch)) * 3.5, 0.0, 1.0)
            in_ly = np.clip((gy_o - (lo_y_mid - lt_h)) * 0.60, 0.0, 1.0)
            lt_m = cv2.GaussianBlur((in_lx * in_ly * 0.68).astype(np.float32), (3, 3), 0)[..., None]
            lt_col = enamel_base * 0.66 * np.clip(1.0 - 0.46 * (u_arch ** 2), 0.38, 1.0)[..., None]
            oral = oral * (1.0 - lt_m) + lt_col * lt_m

        # 5. Soft inner-lip ambient occlusion shadow (gentle natural depth, no harsh black outline)
        edge_ao = cv2.erode((mask > 0.5).astype(np.float32), np.ones((3, 3), np.uint8), iterations=1)
        edge_ao = cv2.GaussianBlur(edge_ao, (7, 7), 0)
        oral *= (0.78 + 0.22 * edge_ao[..., None])

        roi = canvas[by0:by1, bx0:bx1].astype(np.float32)
        m3 = mask[..., None]
        canvas[by0:by1, bx0:bx1] = np.clip(roi * (1.0 - m3) + oral * m3, 0, 255).astype(np.uint8)
        return eff_open

    def _apply_dermal_strain_microshading(self, canvas: np.ndarray, dx_grid: np.ndarray, dy_grid: np.ndarray, frame: FacialFrame) -> None:
        """Applies subtle photographic skin fold AO & cheek flush driven directly by Synerva dermal strain."""
        wr = frame.wrinkle_strain_maps
        naso = float(wr.get("nasolabial_fold", wr.get("nasolabial", 0.0)))
        glab = float(wr.get("glabella_frown", wr.get("glabella", 0.0)))
        crows = float(wr.get("crows_feet", 0.0))
        smile_avg = 0.5 * (float(frame.muscle_activations.get("zygomaticus_major_L", 0.0)) + float(frame.muscle_activations.get("zygomaticus_major_R", 0.0)))

        if naso < 0.08 and glab < 0.08 and crows < 0.08 and smile_avg < 0.15:
            return

        shade = np.ones((self.h, self.w), dtype=np.float32)
        thick = max(2, int(round(self.px_per_mm * 1.4)))

        if naso > 0.08:
            for side_idx in ([205, 206, 216, 61], [425, 426, 436, 291]):
                pts = np.round(self._sample_flow_at_points(dx_grid, dy_grid, self.rig.landmarks_px[side_idx])).astype(np.int32)
                tmp = np.zeros((self.h, self.w), dtype=np.float32)
                cv2.polylines(tmp, [pts], False, min(0.12, naso * 0.13), thick, cv2.LINE_AA)
                tmp = cv2.GaussianBlur(tmp, (11, 11), 0)
                shade -= tmp

        if glab > 0.10:
            p_top = self._sample_flow_at_points(dx_grid, dy_grid, self.rig.landmarks_px[[9]])[0]
            p_bot = self._sample_flow_at_points(dx_grid, dy_grid, self.rig.landmarks_px[[168]])[0]
            tmp = np.zeros((self.h, self.w), dtype=np.float32)
            for off in (-3.0 * self.px_per_mm, 3.0 * self.px_per_mm):
                p0 = (int(round(p_top[0] + off)), int(round(p_top[1])))
                p1 = (int(round(p_bot[0] + off)), int(round(p_bot[1])))
                cv2.line(tmp, p0, p1, min(0.11, glab * 0.12), max(1, thick - 1), cv2.LINE_AA)
            tmp = cv2.GaussianBlur(tmp, (9, 9), 0)
            shade -= tmp

        if crows > 0.10:
            for c_idx, sign in ((33, -1.0), (263, 1.0)):
                p0 = self._sample_flow_at_points(dx_grid, dy_grid, self.rig.landmarks_px[[c_idx]])[0]
                tmp = np.zeros((self.h, self.w), dtype=np.float32)
                for ang_deg in (-18.0, 0.0, 18.0):
                    rad = math.radians(ang_deg)
                    length = 6.5 * self.px_per_mm
                    p1 = (int(round(p0[0] + sign * length * math.cos(rad))), int(round(p0[1] + length * math.sin(rad))))
                    cv2.line(tmp, (int(round(p0[0])), int(round(p0[1]))), p1, min(0.09, crows * 0.10), 1, cv2.LINE_AA)
                tmp = cv2.GaussianBlur(tmp, (7, 7), 0)
                shade -= tmp

        out = canvas.astype(np.float32) * np.clip(shade, 0.85, 1.0)[..., None]

        if smile_avg > 0.18:
            chk_m = cv2.resize(np.clip(self.w_cheek_L + self.w_cheek_R, 0.0, 1.0), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            flush = min(0.075, smile_avg * 0.08) * chk_m
            out[:, :, 2] += flush * 42.0
            out[:, :, 0] -= flush * 10.0

        canvas[:] = np.clip(out, 0, 255).astype(np.uint8)

    def _remap_from_flow(self, dx_g: np.ndarray, dy_g: np.ndarray) -> np.ndarray:
        """Executes monotonic 2-step inverted backward cubic remap from a smooth `(dx_g, dy_g)` grid."""
        dx_full = cv2.resize(dx_g, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        dy_full = cv2.resize(dy_g, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        fx_full, fy_full = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))
        map_x = fx_full - dx_full
        map_y = fy_full - dy_full
        dx_ref = cv2.remap(dx_full, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dy_ref = cv2.remap(dy_full, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.remap(self.src_bgr, fx_full - dx_ref, fy_full - dy_ref, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def render_frame(self, frame: FacialFrame, apply_head_pose: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Renders one photorealistic BGR video frame directly from a Synerva `FacialFrame`.
        Uses monotonic split-lip compositing where `lo_in` is sampled from the EXACT same
        corner-tapered `(dx_l, dy_l)` flow field as `img_lower`, guaranteeing seamless
        commissure continuity, zero double-lip ghosting, and natural warm oral synthesis!
        """
        dx_u, dy_u, dx_l, dy_l, meta = self._compute_anatomical_flow_grids(frame, apply_head_pose=apply_head_pose)

        # Sample inner-lip contours from the EXACT SAME flow fields that warp `img_upper` & `img_lower`!
        up_in = self._sample_flow_at_points(dx_u, dy_u, self.rig.landmarks_px[_LIP_UPPER_INNER])
        lo_in = self._sample_flow_at_points(dx_l, dy_l, self.rig.landmarks_px[_LIP_LOWER_INNER])
        # Guarantee zero self-penetration between upper & lower lip margins
        for k in range(len(up_in)):
            if lo_in[k, 1] < up_in[k, 1]:
                mid = 0.5 * (up_in[k, 1] + lo_in[k, 1])
                up_in[k, 1] = lo_in[k, 1] = mid
        # Pin exact corner vertices to meet continuously
        up_in[0] = lo_in[0] = 0.5 * (up_in[0] + lo_in[0])
        up_in[-1] = lo_in[-1] = 0.5 * (up_in[-1] + lo_in[-1])

        img_upper = self._remap_from_flow(dx_u, dy_u)
        if meta["eff_jaw_drop_px"] > 1.2:
            img_lower = self._remap_from_flow(dx_l, dy_l)
            mx, my = self.rig.mouth_center_px
            mw = self.rig.mouth_width_px
            ipd = self.rig.interpupillary_px
            fy_full, fx_full = np.mgrid[0:self.h, 0:self.w].astype(np.float32)

            # Split smoothly strictly along the moved lower inner-lip curve `lo_in`!
            # Outside the mouth corners, `dx_u == dx_l` and `dy_u ≈ dy_l` at lip level,
            # so transitioning across cheeks is completely invisible!
            xs_curve = lo_in[:, 0]
            ys_curve = lo_in[:, 1]
            order = np.argsort(xs_curve)
            y_split_1d = np.interp(np.arange(self.w, dtype=np.float32), xs_curve[order], ys_curve[order])
            y_split = y_split_1d[None, :]

            mouth_x = np.clip((mw * 0.50 - np.abs(fx_full - mx)) / max(mw * 0.18, 5.0), 0.0, 1.0)
            below_mouth = np.clip((fy_full - (y_split - 1.0)) / 2.5, 0.0, 1.0)
            below_cheek = np.clip((fy_full - (my + ipd * 0.02)) / max(ipd * 0.24, 12.0), 0.0, 1.0)
            below_cheek = below_cheek * below_cheek * (3.0 - 2.0 * below_cheek)
            lower_alpha = (mouth_x * below_mouth + (1.0 - mouth_x) * below_cheek)[..., None]

            warped = np.clip(img_upper.astype(np.float32) * (1.0 - lower_alpha) + img_lower.astype(np.float32) * lower_alpha, 0, 255).astype(np.uint8)
        else:
            warped = img_upper

        self._composite_living_eyes(warped, dx_u, dy_u, frame, meta)
        mouth_open_px = self._composite_oral_cavity(warped, up_in, lo_in, frame, meta)
        self._apply_dermal_strain_microshading(warped, dx_u, dy_u, frame)

        if frame.ocular_anatomy is not None and frame.ocular_anatomy.left.pupil_diameter_mm < 2.9:
            glare = min(1.0, (2.9 - frame.ocular_anatomy.left.pupil_diameter_mm) / 1.1)
            grad_x = np.linspace(0.0, 1.0, self.w, dtype=np.float32)[None, :, None]
            boost = 1.0 + glare * (0.14 + 0.16 * grad_x)
            warped = np.clip(warped.astype(np.float32) * boost, 0, 255).astype(np.uint8)

        telemetry = {
            "mouth_open_px": round(mouth_open_px, 2),
            "eff_jaw_drop_px": round(meta["eff_jaw_drop_px"], 2),
            "lip_penetration_mm": float(frame.lip_contact.max_penetration_mm),
            "smile_avg": round(meta["smile_avg"], 3),
        }
        return warped, telemetry

    def export_neural_driving_frame(self, frame: FacialFrame) -> Dict[str, object]:
        """
        Exports Synerva's exact biomechanical state as neural portrait driving latents
        for GPU neural renderers (LivePortrait 21-keypoint implicit deltas, FLAME/3DGS
        52-ARKit + jaw/eye rig, and dense 2D optical flow).
        """
        dx_u, dy_u, dx_l, dy_l, _ = self._compute_anatomical_flow_grids(frame)
        kp_indices_upper = [10, 33, 133, 159, 145, 362, 263, 386, 374, 105, 334, 1, 48, 278, 61, 291, 13, 205, 425]
        kp_indices_lower = [14, 152]
        base_u = self.rig.landmarks_px[kp_indices_upper]
        base_l = self.rig.landmarks_px[kp_indices_lower]
        moved_u = self._sample_flow_at_points(dx_u, dy_u, base_u)
        moved_l = self._sample_flow_at_points(dx_l, dy_l, base_l)
        deltas_u = (moved_u - base_u) / max(self.rig.interpupillary_px, 1.0)
        deltas_l = (moved_l - base_l) / max(self.rig.interpupillary_px, 1.0)
        deltas_norm = np.vstack([deltas_u, deltas_l]).tolist()

        return {
            "frame_index": frame.frame_index,
            "timestamp_s": round(frame.timestamp_s, 4),
            "schema": "synerva_neural_portrait_driver_v1",
            "liveportrait_21kp_deltas_ipd": [[round(x, 5), round(y, 5)] for x, y in deltas_norm],
            "head_pose_deg": {
                "yaw": round(frame.autonomic.head_yaw_deg, 3),
                "pitch": round(frame.autonomic.head_pitch_deg, 3),
                "roll": round(frame.autonomic.head_roll_deg, 3),
            },
            "jaw_open_deg": round(frame.jaw.open_deg, 3),
            "arkit_52": {k: round(v, 4) for k, v in frame.arkit_compat_52.items()},
            "pupil_diameter_mm": round(frame.ocular_anatomy.left.pupil_diameter_mm if frame.ocular_anatomy else frame.eyes.pupil_diameter_mm, 3),
            "lip_penetration_mm": float(frame.lip_contact.max_penetration_mm),
        }
