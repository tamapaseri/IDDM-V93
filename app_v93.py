# -*- coding: utf-8 -*-
"""
IDDM V93 血糖状態推定 Streamlit アプリ（低血糖見逃し抑制・カメラ撮影・一括リセット対応）
- 閾値: <70 低血糖(2), 70-299 正常(0), >=300 高血糖(1)
- train_fast_v86.py (backbone.* / classifier.*) および expr_imgonly 系チェックポイント対応
- 「ファイルから読み込み」「写真撮影（カメラ）」切替＆ワンクリック一括リセット対応
"""

import io
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import timm
import torch
import torch.nn as nn

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except Exception:
    mp = None
    mp_python = None
    mp_vision = None

try:
    from transformers import AutoImageProcessor, AutoModel
except Exception:
    AutoImageProcessor = None
    AutoModel = None

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_YUNET_ONNX = BASE_DIR / "face_detection_yunet_2023mar.onnx"
DEFAULT_FACE_LANDMARKER_TASK = BASE_DIR / "face_landmarker.task"

YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

POLYGON_SCALE = 1.01
CROP_PAD_RATIO = 0.02
ENABLE_GRAY_WORLD_WB = True
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_GRID = (8, 8)

DEFAULT_IMAGE_SIZE = 224
DEFAULT_EXPR_DIM = 9
NUM_CLASSES = 3
HYPO_CLASS_ID = 2

CLASS_LABELS = {
    0: "正常範囲 (Normal: 70-299 mg/dL)",
    1: "高血糖域 (Hyperglycemia: >=300 mg/dL)",
    2: "低血糖域 (Hypoglycemia: <70 mg/dL)",
}

FACE_OVAL_ORDERED_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234,
    127, 162, 21, 54, 103, 67, 109,
]

LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
UPPER_LIP_INDICES = [13, 82, 312]
LOWER_LIP_INDICES = [14, 87, 317]
MOUTH_LEFT_IDX = 61
MOUTH_RIGHT_IDX = 291
NOSE_TIP_IDX = 1


def ensure_downloaded_file(target_path: Path, url: str, min_bytes: int = 100_000) -> Path | None:
    if target_path.exists() and target_path.stat().st_size > min_bytes:
        return target_path
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
        urllib.request.urlretrieve(url, str(tmp_path))
        if tmp_path.exists() and tmp_path.stat().st_size > min_bytes:
            tmp_path.replace(target_path)
            return target_path
    except Exception:
        pass
    return None


def apply_clahe_assist_bgr(
    img_bgr: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid: tuple[int, int] = CLAHE_TILE_GRID,
) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_gray_world_wb(img_bgr: np.ndarray, bg_gray: int = 128) -> np.ndarray:
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    arr = img_bgr.astype(np.float32)
    b_ch, g_ch, r_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    near_bg = (
        (np.abs(b_ch - bg_gray) < 4.0)
        & (np.abs(g_ch - bg_gray) < 4.0)
        & (np.abs(r_ch - bg_gray) < 4.0)
    )
    valid_mask = ~near_bg
    if int(valid_mask.sum()) < 64:
        valid_mask = np.ones(arr.shape[:2], dtype=bool)

    mean_b = float(b_ch[valid_mask].mean())
    mean_g = float(g_ch[valid_mask].mean())
    mean_r = float(r_ch[valid_mask].mean())

    if min(mean_b, mean_g, mean_r) < 1.0:
        return img_bgr

    gray_target = (mean_b + mean_g + mean_r) / 3.0
    gain_b = float(np.clip(gray_target / mean_b, 0.70, 1.45))
    gain_g = float(np.clip(gray_target / mean_g, 0.70, 1.45))
    gain_r = float(np.clip(gray_target / mean_r, 0.70, 1.45))

    out = arr.copy()
    out[:, :, 0] = b_ch * gain_b
    out[:, :, 1] = g_ch * gain_g
    out[:, :, 2] = r_ch * gain_r
    return np.clip(out, 0, 255).astype(np.uint8)


def build_fallback_contour_polygon(
    bbox: tuple[int, int, int, int],
    landmarks_5pt: np.ndarray | None,
) -> np.ndarray:
    x, y, w, h = [float(v) for v in bbox]
    cx = x + w * 0.5
    cy = y + h * 0.5

    if landmarks_5pt is not None and len(landmarks_5pt) >= 5:
        re, le, nose, rm, lm = landmarks_5pt[:5]
        eye_mid = 0.5 * (re + le)
        mouth_mid = 0.5 * (rm + lm)
        eye_vec = le - re
        eye_dist = max(float(np.linalg.norm(eye_vec)), w * 0.25)
        u_x = eye_vec / (np.linalg.norm(eye_vec) + 1e-6)
        v_y = np.array([-u_x[1], u_x[0]], dtype=np.float32)
        if float(np.dot(mouth_mid - eye_mid, v_y)) < 0:
            v_y = -v_y

        axis_x = float(np.clip(0.45 * eye_mid[0] + 0.30 * nose[0] + 0.25 * mouth_mid[0], x + w * 0.2, x + w * 0.8))
        axis_y = float(np.clip(0.50 * eye_mid[1] + 0.50 * nose[1], y + h * 0.25, y + h * 0.75))
        center = np.array([axis_x, axis_y], dtype=np.float32)

        vert_span = max(float(np.linalg.norm(mouth_mid - eye_mid)), h * 0.32)
        forehead_top = center - v_y * (vert_span * 1.12)
        chin_tip = center + v_y * (vert_span * 1.28)

        half_w_cheek = max(w * 0.46, eye_dist * 0.96)
        half_w_temple = max(w * 0.42, eye_dist * 0.88)
        half_w_jaw = max(w * 0.31, float(np.linalg.norm(lm - rm)) * 0.74)

        cheek_y_offset = float(np.dot(nose - center, v_y)) + vert_span * 0.10
        jaw_y_offset = float(np.dot(mouth_mid - center, v_y)) + vert_span * 0.42
        temple_y_offset = -vert_span * 0.52

        pts = [
            forehead_top - u_x * (half_w_temple * 0.36),
            forehead_top,
            forehead_top + u_x * (half_w_temple * 0.36),
            center + v_y * temple_y_offset + u_x * half_w_temple,
            center + v_y * cheek_y_offset + u_x * half_w_cheek,
            center + v_y * jaw_y_offset + u_x * half_w_jaw,
            chin_tip + u_x * (half_w_jaw * 0.32),
            chin_tip,
            chin_tip - u_x * (half_w_jaw * 0.32),
            center + v_y * jaw_y_offset - u_x * half_w_jaw,
            center + v_y * cheek_y_offset - u_x * half_w_cheek,
            center + v_y * temple_y_offset - u_x * half_w_temple,
        ]
        return np.asarray(pts, dtype=np.float32)

    rx = w * 0.44
    ry = h * 0.48
    return np.asarray(
        [
            [cx - rx * 0.34, cy - ry * 0.92],
            [cx + rx * 0.34, cy - ry * 0.92],
            [cx + rx * 0.90, cy - ry * 0.32],
            [cx + rx * 0.92, cy + ry * 0.22],
            [cx + rx * 0.48, cy + ry * 0.82],
            [cx, cy + ry * 0.94],
            [cx - rx * 0.48, cy + ry * 0.82],
            [cx - rx * 0.92, cy + ry * 0.22],
            [cx - rx * 0.90, cy - ry * 0.32],
        ],
        dtype=np.float32,
    )


def _eye_ear(lms, idxs: list[int], w: int, h: int) -> float:
    pts = np.array([[lms[i].x * w, lms[i].y * h] for i in idxs], dtype=np.float32)
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = max(float(np.linalg.norm(pts[0] - pts[3])), 1e-6)
    return float((v1 + v2) / (2.0 * horiz))


def compute_expr_features_from_landmarks(lms, w: int, h: int) -> tuple[np.ndarray, dict[str, float]]:
    ear_l = _eye_ear(lms, LEFT_EYE_INDICES, w, h)
    ear_r = _eye_ear(lms, RIGHT_EYE_INDICES, w, h)
    ear_mean = 0.5 * (ear_l + ear_r)
    ear_diff = abs(ear_l - ear_r)

    up_pts = np.array([[lms[i].x * w, lms[i].y * h] for i in UPPER_LIP_INDICES], dtype=np.float32)
    lo_pts = np.array([[lms[i].x * w, lms[i].y * h] for i in LOWER_LIP_INDICES], dtype=np.float32)
    lip_v = float(np.mean(np.linalg.norm(lo_pts - up_pts, axis=1)))

    ml = np.array([lms[MOUTH_LEFT_IDX].x * w, lms[MOUTH_LEFT_IDX].y * h], dtype=np.float32)
    mr = np.array([lms[MOUTH_RIGHT_IDX].x * w, lms[MOUTH_RIGHT_IDX].y * h], dtype=np.float32)
    mouth_w = max(float(np.linalg.norm(mr - ml)), 1e-6)
    mar = float(lip_v / mouth_w)

    mouth_y = 0.5 * (ml[1] + mr[1])
    corner_y = 0.5 * (up_pts[:, 1].mean() + lo_pts[:, 1].mean())
    corner_rel = float((mouth_y - corner_y) / mouth_w)

    nose = np.array([lms[NOSE_TIP_IDX].x * w, lms[NOSE_TIP_IDX].y * h], dtype=np.float32)
    face_h = max(float(abs(lms[152].y - lms[10].y) * h), 1e-6)
    nose_mouth_rel = float((mouth_y - nose[1]) / face_h)

    vec = np.array(
        [ear_l, ear_r, ear_mean, ear_diff, mar, corner_rel, nose_mouth_rel, mouth_w / face_h, lip_v / face_h],
        dtype=np.float32,
    )
    info = {
        "ear": ear_mean,
        "ear_l": ear_l,
        "ear_r": ear_r,
        "mar": mar,
        "corner_rel": corner_rel,
    }
    return vec, info


class FaceContourPolygonExtractor:
    def __init__(
        self,
        task_path: Path | None = DEFAULT_FACE_LANDMARKER_TASK,
        yunet_path: Path | None = DEFAULT_YUNET_ONNX,
        polygon_scale: float = POLYGON_SCALE,
        enable_clahe_fallback: bool = True,
    ):
        self.landmarker = None
        self.legacy_mesh = None
        self.yunet = None
        self.haar = None
        self.polygon_scale = polygon_scale
        self.enable_clahe_fallback = enable_clahe_fallback

        if mp is not None and mp_python is not None and mp_vision is not None and task_path is not None:
            resolved_task = ensure_downloaded_file(task_path, FACE_LANDMARKER_URL, min_bytes=100_000)
            if resolved_task is not None:
                try:
                    base_options = mp_python.BaseOptions(
                        model_asset_buffer=resolved_task.read_bytes()
                    )
                    options = mp_vision.FaceLandmarkerOptions(
                        base_options=base_options,
                        running_mode=mp_vision.RunningMode.IMAGE,
                        num_faces=1,
                        min_face_detection_confidence=0.35,
                        min_face_presence_confidence=0.35,
                    )
                    self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
                except Exception:
                    self.landmarker = None

        if self.landmarker is None and mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            try:
                self.legacy_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=False,
                    min_detection_confidence=0.35,
                )
            except Exception:
                self.legacy_mesh = None

        resolved_yunet = ensure_downloaded_file(yunet_path, YUNET_ONNX_URL, min_bytes=10_000) if yunet_path is not None else None
        if resolved_yunet is not None and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    model=str(resolved_yunet),
                    config="",
                    input_size=(320, 320),
                    score_threshold=0.35,
                    nms_threshold=0.3,
                    top_k=50,
                )
            except Exception:
                self.yunet = None

        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if Path(cascade_path).exists():
                hc = cv2.CascadeClassifier(cascade_path)
                if not hc.empty():
                    self.haar = hc
        except Exception:
            self.haar = None

    @property
    def backend_label(self) -> str:
        if self.landmarker is not None:
            return "MP_FaceLandmarker_Polygon"
        if self.legacy_mesh is not None:
            return "MP_LegacyMesh_Polygon"
        if self.yunet is not None:
            return "YuNet_Landmark_Polygon"
        if self.haar is not None:
            return "Haar_Contour_Polygon"
        return "No_Detector"

    @property
    def mode_label(self) -> str:
        base = self.backend_label
        if self.enable_clahe_fallback:
            return f"{base}+CLAHE"
        return base

    def _scale_polygon(self, poly: np.ndarray, scale: float | None = None) -> np.ndarray:
        if len(poly) < 3:
            return poly
        s = self.polygon_scale if scale is None else scale
        center = poly.mean(axis=0, keepdims=True)
        return center + (poly - center) * s

    def _landmarks_to_polygon_and_bbox(
        self, lms, orig_w: int, orig_h: int
    ) -> tuple[bool, np.ndarray | None, tuple[int, int, int, int] | None, np.ndarray, dict[str, float]]:
        expr_vec, expr_info = compute_expr_features_from_landmarks(lms, orig_w, orig_h)
        pts = []
        for idx in FACE_OVAL_ORDERED_INDICES:
            if idx < len(lms):
                px = float(lms[idx].x) * orig_w
                py = float(lms[idx].y) * orig_h
                pts.append([px, py])
        if len(pts) < 10:
            return False, None, None, expr_vec, expr_info

        poly = self._scale_polygon(np.asarray(pts, dtype=np.float32), scale=self.polygon_scale)
        x1 = max(0, int(np.floor(poly[:, 0].min())))
        y1 = max(0, int(np.floor(poly[:, 1].min())))
        x2 = min(orig_w, int(np.ceil(poly[:, 0].max())))
        y2 = min(orig_h, int(np.ceil(poly[:, 1].max())))
        if x2 > x1 + 8 and y2 > y1 + 8:
            return True, poly, (x1, y1, x2 - x1, y2 - y1), expr_vec, expr_info
        return False, None, None, expr_vec, expr_info

    def _detect_on_single_bgr(
        self, img_bgr: np.ndarray
    ) -> tuple[bool, np.ndarray | None, tuple[int, int, int, int] | None, np.ndarray, dict[str, float]]:
        h, w = img_bgr.shape[:2]
        default_vec = np.zeros((DEFAULT_EXPR_DIM,), dtype=np.float32)
        default_info = {"ear": 0.0, "ear_l": 0.0, "ear_r": 0.0, "mar": 0.0, "corner_rel": 0.0}
        if h < 16 or w < 16:
            return False, None, None, default_vec, default_info

        max_side = 1024
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            work_bgr = cv2.resize(
                img_bgr,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work_bgr = img_bgr

        rgb = np.ascontiguousarray(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB))

        if self.landmarker is not None:
            try:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = self.landmarker.detect(mp_image)
                if res and res.face_landmarks:
                    ok, poly, bbox, e_vec, e_info = self._landmarks_to_polygon_and_bbox(
                        res.face_landmarks[0], w, h
                    )
                    if ok:
                        return True, poly, bbox, e_vec, e_info
            except Exception:
                pass

        if self.legacy_mesh is not None:
            try:
                res = self.legacy_mesh.process(rgb)
                if res and res.multi_face_landmarks:
                    ok, poly, bbox, e_vec, e_info = self._landmarks_to_polygon_and_bbox(
                        res.multi_face_landmarks[0].landmark, w, h
                    )
                    if ok:
                        return True, poly, bbox, e_vec, e_info
            except Exception:
                pass

        if self.yunet is not None:
            try:
                det_size = 320
                scale = det_size / float(max(h, w))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

                canvas = np.full((det_size, det_size, 3), 114, dtype=np.uint8)
                pad_x = (det_size - nw) // 2
                pad_y = (det_size - nh) // 2
                canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

                self.yunet.setInputSize((det_size, det_size))
                _, faces = self.yunet.detect(canvas)
                if faces is not None and len(faces) > 0:
                    best = max(faces, key=lambda f: max(0.0, float(f[2])) * max(0.0, float(f[3])))
                    fx = (float(best[0]) - pad_x) / scale
                    fy = (float(best[1]) - pad_y) / scale
                    fw = float(best[2]) / scale
                    fh = float(best[3]) / scale
                    if fw > 4.0 and fh > 4.0:
                        lm_5pt = None
                        if len(best) >= 14:
                            lm_5pt = np.array(
                                [
                                    [(float(best[4]) - pad_x) / scale, (float(best[5]) - pad_y) / scale],
                                    [(float(best[6]) - pad_x) / scale, (float(best[7]) - pad_y) / scale],
                                    [(float(best[8]) - pad_x) / scale, (float(best[9]) - pad_y) / scale],
                                    [(float(best[10]) - pad_x) / scale, (float(best[11]) - pad_y) / scale],
                                    [(float(best[12]) - pad_x) / scale, (float(best[13]) - pad_y) / scale],
                                ],
                                dtype=np.float32,
                            )
                        poly = build_fallback_contour_polygon((fx, fy, fw, fh), lm_5pt)
                        x1 = max(0, int(np.floor(poly[:, 0].min())))
                        y1 = max(0, int(np.floor(poly[:, 1].min())))
                        x2 = min(w, int(np.ceil(poly[:, 0].max())))
                        y2 = min(h, int(np.ceil(poly[:, 1].max())))
                        if x2 > x1 + 8 and y2 > y1 + 8:
                            return True, poly, (x1, y1, x2 - x1, y2 - y1), default_vec, default_info
            except Exception:
                pass

        if self.haar is not None:
            try:
                max_side_haar = 640
                scale = 1.0
                if max(h, w) > max_side_haar:
                    scale = max_side_haar / float(max(h, w))
                    det_bgr = cv2.resize(
                        img_bgr,
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    det_bgr = img_bgr

                dh, dw = det_bgr.shape[:2]
                gray = cv2.cvtColor(det_bgr, cv2.COLOR_BGR2GRAY)
                faces = self.haar.detectMultiScale(
                    gray,
                    scaleFactor=1.08,
                    minNeighbors=3,
                    minSize=(max(16, int(dw * 0.08)), max(16, int(dh * 0.08))),
                )
                if len(faces) > 0:
                    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                    if scale != 1.0:
                        x = int(x / scale)
                        y = int(y / scale)
                        fw = int(fw / scale)
                        fh = int(fh / scale)
                    if fw >= w * 0.08 and fh >= h * 0.08:
                        poly = build_fallback_contour_polygon((x, y, fw, fh), None)
                        x1 = max(0, int(np.floor(poly[:, 0].min())))
                        y1 = max(0, int(np.floor(poly[:, 1].min())))
                        x2 = min(w, int(np.ceil(poly[:, 0].max())))
                        y2 = min(h, int(np.ceil(poly[:, 1].max())))
                        if x2 > x1 + 8 and y2 > y1 + 8:
                            return True, poly, (x1, y1, x2 - x1, y2 - y1), default_vec, default_info
            except Exception:
                pass

        return False, None, None, default_vec, default_info

    def extract_polygon_and_bbox(
        self, img_bgr: np.ndarray
    ) -> tuple[bool, np.ndarray | None, tuple[int, int, int, int] | None, str, np.ndarray, dict[str, float]]:
        ok, poly, bbox, e_vec, e_info = self._detect_on_single_bgr(img_bgr)
        if ok and bbox is not None:
            return True, poly, bbox, "raw", e_vec, e_info

        if self.enable_clahe_fallback:
            clahe_bgr = apply_clahe_assist_bgr(img_bgr)
            ok2, poly2, bbox2, e_vec2, e_info2 = self._detect_on_single_bgr(clahe_bgr)
            if ok2 and bbox2 is not None:
                return True, poly2, bbox2, "clahe_fallback", e_vec2, e_info2

        return False, None, None, "none", e_vec, e_info


def read_image_bytes_exif(raw_bytes: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            transposed = ImageOps.exif_transpose(pil_img)
            rgb = np.array(transposed.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def cut_face_polygon_keep_color(
    img_bgr: np.ndarray,
    poly_pts: np.ndarray | None,
    bbox: tuple[int, int, int, int],
    bg_gray: int = 128,
    pad_ratio: float = CROP_PAD_RATIO,
    apply_wb: bool = ENABLE_GRAY_WORLD_WB,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    bx, by, bw, bh = bbox

    pad_x = int(round(bw * pad_ratio))
    pad_y = int(round(bh * pad_ratio))
    x1 = max(0, bx - pad_x)
    y1 = max(0, by - pad_y)
    x2 = min(w, bx + bw + pad_x)
    y2 = min(h, by + bh + pad_y)

    roi = img_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return apply_gray_world_wb(img_bgr, bg_gray=bg_gray) if apply_wb else img_bgr

    rh, rw = roi.shape[:2]
    mask = np.zeros((rh, rw), dtype=np.float32)

    if poly_pts is not None and len(poly_pts) >= 3:
        shifted = poly_pts.copy()
        shifted[:, 0] -= float(x1)
        shifted[:, 1] -= float(y1)
        poly_int = np.round(shifted).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [poly_int], 1.0)
        blur_k = max(3, (min(rw, rh) // 100) | 1)
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
    else:
        fb_poly = build_fallback_contour_polygon((0, 0, rw, rh), None)
        poly_int = np.round(fb_poly).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [poly_int], 1.0)
        blur_k = max(3, (min(rw, rh) // 100) | 1)
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)

    mask_3ch = mask[:, :, np.newaxis]
    bg = np.full_like(roi, bg_gray, dtype=np.uint8)
    out = roi.astype(np.float32) * mask_3ch + bg.astype(np.float32) * (1.0 - mask_3ch)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if apply_wb:
        out_u8 = apply_gray_world_wb(out_u8, bg_gray=bg_gray)
    return out_u8


def preprocess_for_app(
    extractor: FaceContourPolygonExtractor,
    img_bgr: np.ndarray,
    img_size: int = DEFAULT_IMAGE_SIZE,
    allow_fallback_center: bool = True,
) -> tuple[bool, np.ndarray, np.ndarray, str, np.ndarray, dict[str, float]]:
    h, w = img_bgr.shape[:2]
    found, poly_pts, bbox, det_mode, expr_vec, expr_info = extractor.extract_polygon_and_bbox(img_bgr)

    if found and bbox is not None:
        cut_bgr = cut_face_polygon_keep_color(
            img_bgr,
            poly_pts=poly_pts,
            bbox=bbox,
            bg_gray=128,
            pad_ratio=CROP_PAD_RATIO,
            apply_wb=ENABLE_GRAY_WORLD_WB,
        )
        cut_rgb = cv2.cvtColor(cut_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(cut_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        return True, resized, cut_rgb, det_mode, expr_vec, expr_info

    if not allow_fallback_center:
        empty = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        return False, empty, empty, "none", expr_vec, expr_info

    box_w = int(w * 0.62)
    box_h = int(h * 0.68)
    x1 = max(0, (w - box_w) // 2)
    y1 = max(0, int(h * 0.46) - box_h // 2)
    x2 = min(w, x1 + box_w)
    y2 = min(h, y1 + box_h)
    fb_bbox = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))
    fb_poly = build_fallback_contour_polygon(fb_bbox, None)
    cut_bgr = cut_face_polygon_keep_color(
        img_bgr,
        poly_pts=fb_poly,
        bbox=fb_bbox,
        bg_gray=128,
        pad_ratio=0.0,
        apply_wb=ENABLE_GRAY_WORLD_WB,
    )
    cut_rgb = cv2.cvtColor(cut_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(cut_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return True, resized, cut_rgb, "center_fallback", expr_vec, expr_info


class AppBackboneWrapper(nn.Module):
    def __init__(self, model_name: str, img_size: int = DEFAULT_IMAGE_SIZE):
        super().__init__()
        self.model_name = model_name
        self.img_size = img_size
        self.use_hf = False
        self.hf_model = None
        self.hf_processor = None
        self.timm_model = None
        self.backend_type = "timm"

        timm_err: Exception | None = None
        can_try_timm = ("/" not in model_name) or model_name.startswith(("hf-hub:", "local-dir:"))
        if can_try_timm:
            try:
                self.timm_model = timm.create_model(model_name, pretrained=False, num_classes=0)
                with torch.no_grad():
                    dummy = torch.randn(1, 3, img_size, img_size)
                    self.feat_dim = int(self.timm_model(dummy).shape[1])
                self.backend_type = "timm"
                return
            except Exception as err:
                timm_err = err

        if AutoModel is None:
            raise RuntimeError(
                f"バックボーン '{model_name}' の読み込みに失敗しました（timm error: {timm_err}）。"
            ) from timm_err

        hf_repo_id = model_name.removeprefix("hf-hub:")
        try:
            self.use_hf = True
            self.backend_type = "hf_transformers"
            self.hf_model = AutoModel.from_pretrained(hf_repo_id)
            if AutoImageProcessor is not None:
                try:
                    self.hf_processor = AutoImageProcessor.from_pretrained(hf_repo_id)
                except Exception:
                    self.hf_processor = None
            with torch.no_grad():
                dummy_rgb = np.full((img_size, img_size, 3), 128, dtype=np.uint8)
                feat = self._extract_hf_features(
                    torch.from_numpy(dummy_rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0,
                    torch.device("cpu"),
                )
                self.feat_dim = int(feat.shape[1])
        except Exception as hf_err:
            raise RuntimeError(
                f"バックボーン '{model_name}' の読み込みに失敗しました（timm error: {timm_err} / hf error: {hf_err}）。"
            ) from hf_err

    def _extract_hf_features(self, x_img: torch.Tensor, device: torch.device) -> torch.Tensor:
        if self.hf_processor is not None:
            imgs_np = [
                (t.detach().cpu().numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
                for t in x_img
            ]
            inputs = self.hf_processor(images=imgs_np, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
        else:
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            resized = nn.functional.interpolate(
                x_img.to(device), size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
            )
            pixel_values = (resized - mean) / std

        outputs = self.hf_model(pixel_values=pixel_values)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        last_hidden = outputs.last_hidden_state
        if last_hidden.ndim == 3:
            return last_hidden[:, 0, :]
        return last_hidden.flatten(1)

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        if not self.use_hf and self.timm_model is not None:
            return self.timm_model(x_img)
        return self._extract_hf_features(x_img, x_img.device)


class AppV93Classifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_classes: int = NUM_CLASSES,
        img_size: int = DEFAULT_IMAGE_SIZE,
        expr_dim: int = 0,
        use_classifier_keys: bool = True,
    ):
        super().__init__()
        self.expr_dim = int(expr_dim)
        self.backbone = AppBackboneWrapper(model_name=model_name, img_size=img_size)
        in_dim = self.backbone.feat_dim + (self.expr_dim if self.expr_dim > 0 else 0)
        head_seq = nn.Sequential(
            nn.Dropout(0.45),
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.55),
            nn.Linear(128, num_classes),
        )
        if use_classifier_keys:
            self.classifier = head_seq
            self.head = None
        else:
            self.head = head_seq
            self.classifier = None

    def forward(self, x_img: torch.Tensor, x_expr: torch.Tensor | None = None) -> torch.Tensor:
        img_feat = self.backbone(x_img)
        if self.expr_dim > 0 and x_expr is not None:
            feat = torch.cat([img_feat, x_expr], dim=1)
        else:
            feat = img_feat
        if self.classifier is not None:
            return self.classifier(feat)
        return self.head(feat)


@st.cache_resource(show_spinner=False)
def load_app_model_cached(ckpt_path_str: str):
    ckpt_path = Path(ckpt_path_str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw_sd = ckpt["state_dict"]
        model_name = ckpt.get("model_name", "mobilenetv3_large_100")
        img_size = int(ckpt.get("img_size", DEFAULT_IMAGE_SIZE))
        expr_dim = int(ckpt.get("expr_dim", 0))
        hypo_weight = float(ckpt.get("hypo_weight", 1.40))
    elif isinstance(ckpt, dict):
        raw_sd = ckpt
        model_name = "mobilenetv3_large_100"
        img_size = DEFAULT_IMAGE_SIZE
        expr_dim = 0
        hypo_weight = 1.40
    else:
        raise RuntimeError(f"未対応のチェックポイント形式です: {ckpt_path}")

    has_classifier_prefix = any(k.startswith("classifier.") for k in raw_sd.keys())
    has_head_prefix = any(k.startswith("head.") for k in raw_sd.keys())
    use_classifier_keys = has_classifier_prefix or (not has_head_prefix and expr_dim == 0)

    model = AppV93Classifier(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        img_size=img_size,
        expr_dim=expr_dim,
        use_classifier_keys=use_classifier_keys,
    )

    mapped_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        nk = k
        if not nk.startswith(("backbone.", "classifier.", "head.")):
            if nk.startswith("timm_model.") or nk.startswith("hf_model."):
                nk = "backbone." + nk
        if use_classifier_keys and nk.startswith("head."):
            nk = "classifier." + nk[len("head.") :]
        elif (not use_classifier_keys) and nk.startswith("classifier."):
            nk = "head." + nk[len("classifier.") :]
        mapped_sd[nk] = v

    missing, unexpected = model.load_state_dict(mapped_sd, strict=False)
    model.to(device)
    model.eval()

    meta = {
        "model_name": model_name,
        "img_size": img_size,
        "expr_dim": expr_dim,
        "hypo_weight": hypo_weight,
        "backend_type": model.backbone.backend_type,
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
    }
    return model, device, meta


@st.cache_resource(show_spinner=False)
def load_extractor_cached():
    return FaceContourPolygonExtractor(
        task_path=DEFAULT_FACE_LANDMARKER_TASK,
        yunet_path=DEFAULT_YUNET_ONNX,
        polygon_scale=POLYGON_SCALE,
        enable_clahe_fallback=True,
    )


def discover_checkpoints() -> list[str]:
    candidates: list[Path] = []
    for sub in ("results_v86_class", "results_v86_expr_imgonly", "results_v93_class", "."):
        folder = BASE_DIR / sub
        if folder.exists():
            for p in sorted(folder.glob("*.pth")):
                candidates.append(p)
    seen: set[str] = set()
    out: list[str] = []
    for p in candidates:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return out


def predict_single_image_bytes(
    file_name: str,
    raw_bytes: bytes,
    model: AppV93Classifier,
    device: torch.device,
    meta: dict,
    extractor: FaceContourPolygonExtractor,
    temp: float,
    boosts: np.ndarray,
    hypo_watch: float,
    hypo_rescue: float,
    hypo_margin: float,
    low_conf: float,
    low_luma: float,
    strict_face: bool,
) -> dict | None:
    img_bgr = read_image_bytes_exif(raw_bytes)
    if img_bgr is None:
        return {"file_name": file_name, "error": "画像を読み込めませんでした。"}

    mean_luma = float(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).mean())
    found, rgb_arr, cut_rgb, det_mode, expr_vec, expr_info = preprocess_for_app(
        extractor=extractor,
        img_bgr=img_bgr,
        img_size=meta["img_size"],
        allow_fallback_center=not strict_face,
    )
    if not found:
        return {
            "file_name": file_name,
            "found": False,
            "det_mode": det_mode,
            "mean_luma": mean_luma,
            "orig_rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        }

    x_img = (
        torch.from_numpy(np.ascontiguousarray(rgb_arr.transpose(2, 0, 1)))
        .float()
        .mul_(1.0 / 255.0)
        .unsqueeze(0)
        .to(device)
    )
    x_expr = (
        torch.from_numpy(expr_vec).float().unsqueeze(0).to(device)
        if meta["expr_dim"] > 0
        else None
    )

    with torch.no_grad():
        logits = model(x_img, x_expr).squeeze(0).detach().cpu().numpy().astype(np.float32)

    t_val = max(float(temp), 1e-3)
    scaled = logits / t_val
    scaled = scaled - scaled.max()
    raw_probs = np.exp(scaled)
    raw_probs = raw_probs / raw_probs.sum()

    adj_scores = raw_probs * boosts
    adj_probs = adj_scores / max(float(adj_scores.sum()), 1e-8)

    pred_id = int(np.argmax(adj_probs))
    rescued = False
    if (
        pred_id != HYPO_CLASS_ID
        and float(adj_probs[HYPO_CLASS_ID]) >= float(hypo_rescue)
        and (float(adj_probs[HYPO_CLASS_ID]) + float(hypo_margin)) >= float(adj_probs[pred_id])
    ):
        pred_id = HYPO_CLASS_ID
        rescued = True

    conf = float(adj_probs[pred_id])
    p_hypo = float(adj_probs[HYPO_CLASS_ID])

    return {
        "file_name": file_name,
        "found": True,
        "det_mode": det_mode,
        "mean_luma": mean_luma,
        "expr_info": expr_info,
        "raw_probs": raw_probs,
        "adj_probs": adj_probs,
        "pred_id": pred_id,
        "pred_label": CLASS_LABELS[pred_id],
        "conf": conf,
        "p_hypo": p_hypo,
        "rescued": rescued,
        "hypo_watch": p_hypo >= float(hypo_watch),
        "low_conf": conf < float(low_conf),
        "low_luma": mean_luma < float(low_luma),
        "orig_rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        "cut_rgb": cut_rgb,
    }


def render_result_card(res: dict, hypo_watch: float, low_conf: float, low_luma: float):
    fname = res["file_name"]
    st.markdown("---")
    if "error" in res:
        st.warning(f"**{fname}**: {res['error']}")
        return

    if not res["found"]:
        st.warning(f"**{fname}**: 顔を検出できませんでした（輝度: {res['mean_luma']:.1f}）。")
        st.image(res["orig_rgb"], caption=f"{fname} (元画像)", width=260)
        return

    c1, c2, c3 = st.columns([1.1, 1.1, 1.8])
    with c1:
        st.image(res["orig_rgb"], caption=f"元画像: {fname}", use_container_width=True)
    with c2:
        st.image(res["cut_rgb"], caption=f"切り抜き [{res['det_mode']}]", use_container_width=True)
    with c3:
        st.subheader(res["pred_label"])
        st.write(
            f"単発判定: **ID {res['pred_id']}** (確度: **{res['conf']:.2f}** / 低血糖確率: **{res['p_hypo']:.2f}**)"
        )
        st.write(
            f"補正前確率: [正常: {res['raw_probs'][0]:.2f}, 高血糖: {res['raw_probs'][1]:.2f}, 低血糖: {res['raw_probs'][2]:.2f}]"
        )
        st.write(
            f"補正後確率: [正常: {res['adj_probs'][0]:.2f}, 高血糖: {res['adj_probs'][1]:.2f}, 低血糖: {res['adj_probs'][2]:.2f}]"
        )
        e_info = res["expr_info"]
        st.caption(
            f"平均輝度: {res['mean_luma']:.1f} | EAR: {e_info['ear']:.3f} | MAR: {e_info['mar']:.3f} | 口角比: {e_info['corner_rel']:.3f}"
        )

        alerts = []
        if res["rescued"]:
            alerts.append("低血糖救済適用")
        if res["hypo_watch"]:
            alerts.append(f"低血糖要注意 (P_hypo={res['p_hypo']:.2f} >= {hypo_watch:.2f})")
        if res["low_conf"]:
            alerts.append(f"低確度 ({res['conf']:.2f} < {low_conf:.2f})")
        if res["low_luma"]:
            alerts.append(f"暗所注意 (輝度 {res['mean_luma']:.1f} < {low_luma:.1f})")

        if alerts:
            st.warning(" / ".join(alerts))


def reset_analysis_state():
    st.session_state["analysis_results"] = []
    st.session_state["last_batch_sig"] = None
    st.session_state["input_nonce"] = st.session_state.get("input_nonce", 0) + 1


def main():
    st.set_page_config(page_title="IDDM V93 血糖状態推定（低血糖見逃し抑制）", layout="wide")
    st.title("IDDM V93 血糖状態推定アプリ（低血糖見逃し抑制・改良版）")
    st.caption("血糖区分目安: 低血糖 < 70 mg/dL / 正常 70–299 mg/dL / 高血糖 >= 300 mg/dL")

    if "analysis_results" not in st.session_state:
        st.session_state["analysis_results"] = []
    if "last_batch_sig" not in st.session_state:
        st.session_state["last_batch_sig"] = None
    if "input_nonce" not in st.session_state:
        st.session_state["input_nonce"] = 0

    ckpt_list = discover_checkpoints()
    with st.sidebar:
        st.header("入力方法・リセット")
        input_mode = st.radio(
            "画像データの取得方法",
            options=["ファイルから読み込み", "写真撮影（カメラ）"],
            index=0,
        )
        st.button(
            "解析結果をリセット（次の解析へ）",
            on_click=reset_analysis_state,
            use_container_width=True,
            type="primary",
        )

        st.divider()
        st.header("モデル・低血糖抑制設定")
        if ckpt_list:
            default_idx = 0
            for i, c in enumerate(ckpt_list):
                if "mobilenetv3_v86_classification_best.pth" in c:
                    default_idx = i
                    break
            selected_ckpt = st.selectbox("チェックポイント (.pth)", ckpt_list, index=default_idx)
        else:
            selected_ckpt = st.text_input(
                "チェックポイント (.pth) パス",
                value=str(BASE_DIR / "results_v86_class" / "mobilenetv3_v86_classification_best.pth"),
            )

        temp = st.slider("Softmax 温度 (Temp)", min_value=0.30, max_value=1.50, value=0.70, step=0.05)
        hypo_boost = st.slider("低血糖ブースト (Hypo Boost)", min_value=1.00, max_value=2.50, value=1.35, step=0.05)
        hypo_watch = st.slider("低血糖要注意しきい値 (P_hypo)", min_value=0.05, max_value=0.50, value=0.18, step=0.01)
        hypo_rescue = st.slider("低血糖救済しきい値 (HypoRescue)", min_value=0.10, max_value=0.60, value=0.28, step=0.02)
        hypo_margin = st.slider("低血糖救済マージン (HypoMargin)", min_value=0.00, max_value=0.30, value=0.12, step=0.02)
        low_conf = st.slider("低確度アラートしきい値", min_value=0.20, max_value=0.80, value=0.50, step=0.05)
        low_luma = st.slider("暗所アラート平均輝度", min_value=20.0, max_value=120.0, value=65.0, step=5.0)
        strict_face = st.checkbox("顔未検出時に中央フォールバックしない", value=False)

    if not selected_ckpt or not Path(selected_ckpt).exists():
        st.error(f"チェックポイントが見つかりません: {selected_ckpt}")
        return

    try:
        model, device, meta = load_app_model_cached(selected_ckpt)
        extractor = load_extractor_cached()
    except Exception as err:
        st.error(f"モデルまたは抽出器の初期化に失敗しました: {err}")
        return

    st.info(
        f"モデル: **{meta['model_name']}** ({meta['backend_type']}, size={meta['img_size']}, expr_dim={meta['expr_dim']}) | "
        f"抽出器: **{extractor.mode_label}** | キー不一致数: {meta['missing_count'] + meta['unexpected_count']}"
    )

    nonce = st.session_state["input_nonce"]
    items_to_predict: list[tuple[str, bytes]] = []

    if input_mode == "ファイルから読み込み":
        uploaded_files = st.file_uploader(
            "顔画像をアップロード（複数選択可）",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            key=f"uploader_{nonce}",
        )
        if uploaded_files:
            for uf in uploaded_files:
                items_to_predict.append((uf.name, uf.getvalue()))
    else:
        camera_photo = st.camera_input("カメラで顔を撮影", key=f"camera_{nonce}")
        if camera_photo is not None:
            items_to_predict.append((camera_photo.name or "camera_capture.jpg", camera_photo.getvalue()))

    if items_to_predict:
        boosts = np.array([1.00, 1.00, float(hypo_boost)], dtype=np.float32)
        batch_sig = (
            selected_ckpt,
            input_mode,
            tuple((name, len(b), hash(b[:2048]) if len(b) > 0 else 0) for name, b in items_to_predict),
            round(float(temp), 4),
            round(float(hypo_boost), 4),
            round(float(hypo_watch), 4),
            round(float(hypo_rescue), 4),
            round(float(hypo_margin), 4),
            round(float(low_conf), 4),
            round(float(low_luma), 4),
            bool(strict_face),
        )
        if st.session_state["last_batch_sig"] != batch_sig:
            computed: list[dict] = []
            for fname, raw_b in items_to_predict:
                res = predict_single_image_bytes(
                    file_name=fname,
                    raw_bytes=raw_b,
                    model=model,
                    device=device,
                    meta=meta,
                    extractor=extractor,
                    temp=temp,
                    boosts=boosts,
                    hypo_watch=hypo_watch,
                    hypo_rescue=hypo_rescue,
                    hypo_margin=hypo_margin,
                    low_conf=low_conf,
                    low_luma=low_luma,
                    strict_face=strict_face,
                )
                if res is not None:
                    computed.append(res)
            st.session_state["analysis_results"] = computed
            st.session_state["last_batch_sig"] = batch_sig

    results = st.session_state.get("analysis_results", [])
    if not results:
        st.write("「ファイルから読み込み」または「写真撮影（カメラ）」で画像を指定すると解析結果が表示されます。")
        return

    top_col1, top_col2 = st.columns([3, 1])
    with top_col1:
        st.markdown(f"### 解析結果（{len(results)} 件）")
    with top_col2:
        st.button(
            "結果を消して次へ",
            on_click=reset_analysis_state,
            use_container_width=True,
            key="reset_top_btn",
        )

    for res in results:
        render_result_card(res, hypo_watch=hypo_watch, low_conf=low_conf, low_luma=low_luma)


if __name__ == "__main__":
    main()