# -*- coding: utf-8 -*-
"""
IDDM V93/V94 2値分類 Streamlit アプリ（非低血糖 >=70 vs 低血糖 <70 / 0.5超判定）
- mobilenetv3_v94_binary_best.pth (num_classes=2, expr_dim=9, backbone.timm_model.*) 対応
- チェックポイント内の temperature / best_hypo_thresh 読み込み＆反映対応
- 0.5超判定（ALERT > 0.50 / WATCH > 0.50 / NORMAL）と CSV 出力を統一
- 旧 Streamlit (use_container_width 未対応) 互換 st_image_compat()
"""

import csv
import inspect
import io
from pathlib import Path
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from face_align_v93 import align_and_cut_face_by_eyes
except Exception:
    align_and_cut_face_by_eyes = None

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except Exception:
    mp = None
    mp_python = None
    mp_vision = None

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "results_v94_bin" / "mobilenetv3_v94_binary_best.pth"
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
SOFT_WB_ALPHA = 0.50
EYE_DIST_RATIO_DEFAULT = 0.36
EYE_Y_RATIO_DEFAULT = 0.38
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_GRID = (8, 8)
LOW_CONF_THRESHOLD = 0.55
LOW_LUMA_THRESHOLD = 65.0
HYPO_THRESH_DEFAULT = 0.50
HYPO_WATCH_THRESHOLD = 0.50

DEFAULT_IMAGE_SIZE = 224
DEFAULT_MODEL_NAME = "mobilenetv3_large_100"
DEFAULT_EXPR_DIM = 9
NUM_CLASSES = 2
NON_HYPO_CLASS_ID = 0
HYPO_CLASS_ID = 1

CLASS_NAMES = {
    0: "非低血糖域 (Non-Hypo: >=70 mg/dL)",
    1: "低血糖域 (Hypoglycemia: <70 mg/dL)",
}
CLASS_SHORT_LABELS = {0: "非低血糖", 1: "低血糖"}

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


def st_image_compat(image, caption=None, **kwargs):
    sig = inspect.signature(st.image)
    if "use_container_width" in kwargs and "use_container_width" not in sig.parameters:
        val = kwargs.pop("use_container_width")
        if "use_column_width" in sig.parameters:
            kwargs["use_column_width"] = val
    return st.image(image, caption=caption, **kwargs)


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


def compute_mean_luma(img_bgr: np.ndarray, bbox: tuple[int, int, int, int] | None = None) -> float:
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    h, w = img_bgr.shape[:2]
    roi = img_bgr
    if bbox is not None:
        bx, by, bw, bh = bbox
        x1, y1 = max(0, int(bx)), max(0, int(by))
        x2, y2 = min(w, int(bx + bw)), min(h, int(by + bh))
        if x2 > x1 and y2 > y1:
            roi = img_bgr[y1:y2, x1:x2]
    return float(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean())


def apply_clahe_assist_bgr(
    img_bgr: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid: tuple[int, int] = CLAHE_TILE_GRID,
) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def apply_gray_world_wb(img_bgr: np.ndarray, bg_gray: int = 128, alpha: float = 1.0) -> np.ndarray:
    if img_bgr is None or img_bgr.size == 0 or alpha <= 0.0:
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
    out = arr.copy()
    out[:, :, 0] = b_ch * (1.0 + alpha * (float(np.clip(gray_target / mean_b, 0.70, 1.45)) - 1.0))
    out[:, :, 1] = g_ch * (1.0 + alpha * (float(np.clip(gray_target / mean_g, 0.70, 1.45)) - 1.0))
    out[:, :, 2] = r_ch * (1.0 + alpha * (float(np.clip(gray_target / mean_r, 0.70, 1.45)) - 1.0))
    return np.clip(out, 0, 255).astype(np.uint8)


def _eye_ear(lms, idxs: list[int], w: int, h: int) -> float:
    pts = np.array([[lms[i].x * w, lms[i].y * h] for i in idxs if i < len(lms)], dtype=np.float32)
    if len(pts) < 6:
        return 0.0
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = max(float(np.linalg.norm(pts[0] - pts[3])), 1e-6)
    return float((v1 + v2) / (2.0 * horiz))


def compute_expr_features_from_landmarks(lms, w: int, h: int) -> tuple[np.ndarray, dict[str, float]]:
    if lms is None:
        return np.zeros((DEFAULT_EXPR_DIM,), dtype=np.float32), {"ear": 0.0, "mar": 0.0}
    ear_l = _eye_ear(lms, LEFT_EYE_INDICES, w, h)
    ear_r = _eye_ear(lms, RIGHT_EYE_INDICES, w, h)
    ear_mean = 0.5 * (ear_l + ear_r)
    ear_diff = abs(ear_l - ear_r)

    up_pts = np.array([[lms[i].x * w, lms[i].y * h] for i in UPPER_LIP_INDICES if i < len(lms)], dtype=np.float32)
    lo_pts = np.array([[lms[i].x * w, lms[i].y * h] for i in LOWER_LIP_INDICES if i < len(lms)], dtype=np.float32)
    lip_v = (
        float(np.mean(np.linalg.norm(lo_pts - up_pts, axis=1)))
        if len(up_pts) == len(lo_pts) and len(up_pts) > 0
        else 0.0
    )

    ml = np.array([lms[MOUTH_LEFT_IDX].x * w, lms[MOUTH_LEFT_IDX].y * h], dtype=np.float32)
    mr = np.array([lms[MOUTH_RIGHT_IDX].x * w, lms[MOUTH_RIGHT_IDX].y * h], dtype=np.float32)
    mouth_w = max(float(np.linalg.norm(mr - ml)), 1e-6)
    mar = float(lip_v / mouth_w)

    mouth_y = 0.5 * (ml[1] + mr[1])
    corner_y = 0.5 * (up_pts[:, 1].mean() + lo_pts[:, 1].mean()) if len(up_pts) > 0 else mouth_y
    corner_rel = float((mouth_y - corner_y) / mouth_w)

    nose = np.array([lms[NOSE_TIP_IDX].x * w, lms[NOSE_TIP_IDX].y * h], dtype=np.float32)
    face_h = max(float(abs(lms[152].y - lms[10].y) * h), 1e-6)
    nose_mouth_rel = float((mouth_y - nose[1]) / face_h)

    vec = np.array(
        [ear_l, ear_r, ear_mean, ear_diff, mar, corner_rel, nose_mouth_rel, mouth_w / face_h, lip_v / face_h],
        dtype=np.float32,
    )
    return vec, {"ear": ear_mean, "mar": mar}


def build_fallback_contour_polygon(
    bbox: tuple[int, int, int, int],
    landmarks_5pt: np.ndarray | None,
) -> np.ndarray:
    x, y, w, h = [float(v) for v in bbox]
    cx, cy = x + w * 0.5, y + h * 0.5
    if landmarks_5pt is not None and len(landmarks_5pt) >= 5:
        re, le, nose, rm, lm = landmarks_5pt[:5]
        eye_mid, mouth_mid = 0.5 * (re + le), 0.5 * (rm + lm)
        eye_vec = le - re
        eye_dist = max(float(np.linalg.norm(eye_vec)), w * 0.25)
        u_x = eye_vec / (np.linalg.norm(eye_vec) + 1e-6)
        v_y = np.array([-u_x[1], u_x[0]], dtype=np.float32)
        if float(np.dot(mouth_mid - eye_mid, v_y)) < 0:
            v_y = -v_y
        center = np.array(
            [
                float(np.clip(0.45 * eye_mid[0] + 0.30 * nose[0] + 0.25 * mouth_mid[0], x + w * 0.2, x + w * 0.8)),
                float(np.clip(0.50 * eye_mid[1] + 0.50 * nose[1], y + h * 0.25, y + h * 0.75)),
            ],
            dtype=np.float32,
        )
        vert_span = max(float(np.linalg.norm(mouth_mid - eye_mid)), h * 0.32)
        forehead_top = center - v_y * (vert_span * 1.12)
        chin_tip = center + v_y * (vert_span * 1.28)
        half_w_cheek = max(w * 0.46, eye_dist * 0.96)
        half_w_temple = max(w * 0.42, eye_dist * 0.88)
        half_w_jaw = max(w * 0.31, float(np.linalg.norm(lm - rm)) * 0.74)
        cheek_y = float(np.dot(nose - center, v_y)) + vert_span * 0.10
        jaw_y = float(np.dot(mouth_mid - center, v_y)) + vert_span * 0.42
        temple_y = -vert_span * 0.52
        return np.asarray(
            [
                forehead_top - u_x * (half_w_temple * 0.36),
                forehead_top,
                forehead_top + u_x * (half_w_temple * 0.36),
                center + v_y * temple_y + u_x * half_w_temple,
                center + v_y * cheek_y + u_x * half_w_cheek,
                center + v_y * jaw_y + u_x * half_w_jaw,
                chin_tip + u_x * (half_w_jaw * 0.32),
                chin_tip,
                chin_tip - u_x * (half_w_jaw * 0.32),
                center + v_y * jaw_y - u_x * half_w_jaw,
                center + v_y * cheek_y - u_x * half_w_cheek,
                center + v_y * temple_y - u_x * half_w_temple,
            ],
            dtype=np.float32,
        )
    rx, ry = w * 0.44, h * 0.48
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


class FaceContourPolygonExtractor:
    def __init__(
        self,
        task_path: Path | None = DEFAULT_FACE_LANDMARKER_TASK,
        yunet_path: Path | None = DEFAULT_YUNET_ONNX,
        polygon_scale: float = POLYGON_SCALE,
        enable_clahe_fallback: bool = True,
    ):
        self.landmarker = self.legacy_mesh = self.yunet = self.haar = None
        self.polygon_scale = polygon_scale
        self.enable_clahe_fallback = enable_clahe_fallback

        if mp is not None and mp_python is not None and mp_vision is not None and task_path is not None:
            resolved_task = ensure_downloaded_file(task_path, FACE_LANDMARKER_URL, min_bytes=100_000)
            if resolved_task is not None:
                try:
                    base_options = mp_python.BaseOptions(model_asset_buffer=resolved_task.read_bytes())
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
        return f"{self.backend_label}+CLAHE" if self.enable_clahe_fallback else self.backend_label

    def _landmarks_to_polygon_and_bbox(self, lms, orig_w: int, orig_h: int):
        pts = [[float(lms[i].x) * orig_w, float(lms[i].y) * orig_h] for i in FACE_OVAL_ORDERED_INDICES if i < len(lms)]
        if len(pts) < 10:
            return False, None, None
        poly = np.asarray(pts, dtype=np.float32)
        center = poly.mean(axis=0, keepdims=True)
        poly = center + (poly - center) * self.polygon_scale
        x1, y1 = max(0, int(np.floor(poly[:, 0].min()))), max(0, int(np.floor(poly[:, 1].min())))
        x2, y2 = min(orig_w, int(np.ceil(poly[:, 0].max()))), min(orig_h, int(np.ceil(poly[:, 1].max())))
        if x2 > x1 + 8 and y2 > y1 + 8:
            return True, poly, (x1, y1, x2 - x1, y2 - y1)
        return False, None, None

    def _detect_on_single_bgr(self, img_bgr: np.ndarray):
        h, w = img_bgr.shape[:2]
        if h < 16 or w < 16:
            return False, None, None, None
        max_side = 1024
        work_bgr = (
            cv2.resize(
                img_bgr,
                (max(1, int(round(w * max_side / max(h, w)))), max(1, int(round(h * max_side / max(h, w))))),
                interpolation=cv2.INTER_AREA,
            )
            if max(h, w) > max_side
            else img_bgr
        )
        rgb = np.ascontiguousarray(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB))

        if self.landmarker is not None:
            try:
                res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if res and res.face_landmarks:
                    lms = res.face_landmarks[0]
                    ok, poly, bbox = self._landmarks_to_polygon_and_bbox(lms, w, h)
                    if ok:
                        return True, poly, bbox, lms
            except Exception:
                pass
        if self.legacy_mesh is not None:
            try:
                res = self.legacy_mesh.process(rgb)
                if res and res.multi_face_landmarks:
                    lms = res.multi_face_landmarks[0].landmark
                    ok, poly, bbox = self._landmarks_to_polygon_and_bbox(lms, w, h)
                    if ok:
                        return True, poly, bbox, lms
            except Exception:
                pass
        if self.yunet is not None:
            try:
                det_size = 320
                scale = det_size / float(max(h, w))
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                canvas = np.full((det_size, det_size, 3), 114, dtype=np.uint8)
                pad_x, pad_y = (det_size - nw) // 2, (det_size - nh) // 2
                canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
                self.yunet.setInputSize((det_size, det_size))
                _, faces = self.yunet.detect(canvas)
                if faces is not None and len(faces) > 0:
                    best = max(faces, key=lambda f: max(0.0, float(f[2])) * max(0.0, float(f[3])))
                    fx = (float(best[0]) - pad_x) / scale
                    fy = (float(best[1]) - pad_y) / scale
                    fw = float(best[2]) / scale
                    fh = float(best[3]) / scale
                    lm_5pt = (
                        np.array(
                            [[(float(best[k]) - pad_x) / scale, (float(best[k + 1]) - pad_y) / scale] for k in range(4, 14, 2)],
                            dtype=np.float32,
                        )
                        if len(best) >= 14
                        else None
                    )
                    poly = build_fallback_contour_polygon((fx, fy, fw, fh), lm_5pt)
                    x1, y1 = max(0, int(np.floor(poly[:, 0].min()))), max(0, int(np.floor(poly[:, 1].min())))
                    x2, y2 = min(w, int(np.ceil(poly[:, 0].max()))), min(h, int(np.ceil(poly[:, 1].max())))
                    if x2 > x1 + 8 and y2 > y1 + 8:
                        return True, poly, (x1, y1, x2 - x1, y2 - y1), None
            except Exception:
                pass
        if self.haar is not None:
            try:
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                faces = self.haar.detectMultiScale(
                    gray,
                    scaleFactor=1.08,
                    minNeighbors=3,
                    minSize=(max(16, int(w * 0.08)), max(16, int(h * 0.08))),
                )
                if len(faces) > 0:
                    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                    poly = build_fallback_contour_polygon((x, y, fw, fh), None)
                    x1, y1 = max(0, int(np.floor(poly[:, 0].min()))), max(0, int(np.floor(poly[:, 1].min())))
                    x2, y2 = min(w, int(np.ceil(poly[:, 0].max()))), min(h, int(np.ceil(poly[:, 1].max())))
                    if x2 > x1 + 8 and y2 > y1 + 8:
                        return True, poly, (x1, y1, x2 - x1, y2 - y1), None
            except Exception:
                pass
        return False, None, None, None

    def extract_polygon_and_bbox_with_meta(self, img_bgr: np.ndarray):
        ok, poly, bbox, lms = self._detect_on_single_bgr(img_bgr)
        if ok and bbox is not None:
            return True, poly, bbox, "raw", lms
        if self.enable_clahe_fallback:
            ok2, poly2, bbox2, lms2 = self._detect_on_single_bgr(apply_clahe_assist_bgr(img_bgr))
            if ok2 and bbox2 is not None:
                return True, poly2, bbox2, "clahe_fallback", lms2
        return False, None, None, "none", None


@st.cache_resource
def get_face_extractor() -> FaceContourPolygonExtractor:
    return FaceContourPolygonExtractor(DEFAULT_FACE_LANDMARKER_TASK, DEFAULT_YUNET_ONNX, POLYGON_SCALE, True)


class UnifiedBinaryModel(nn.Module):
    def __init__(
        self,
        model_name=DEFAULT_MODEL_NAME,
        num_classes=NUM_CLASSES,
        img_size=DEFAULT_IMAGE_SIZE,
        hidden_dim=128,
        expr_dim=0,
    ):
        super().__init__()
        self.expr_dim = int(expr_dim)
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        with torch.no_grad():
            feat_dim = int(self.backbone(torch.randn(1, 3, img_size, img_size)).shape[1])
        in_dim = feat_dim + (self.expr_dim if self.expr_dim > 0 else 0)
        self.classifier = nn.Sequential(
            nn.Dropout(0.45),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.55),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x_img: torch.Tensor, x_expr: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.backbone(x_img)
        if self.expr_dim > 0:
            if x_expr is None:
                x_expr = torch.zeros((x_img.shape[0], self.expr_dim), dtype=x_img.dtype, device=x_img.device)
            feat = torch.cat([feat, x_expr], dim=1)
        return self.classifier(feat)


def remap_state_dict_keys(state_dict: dict[str, torch.Tensor], model_keys: set[str]):
    remapped, mode = {}, "direct"
    has_timm_ckpt = any(k.startswith("backbone.timm_model.") for k in state_dict)
    has_timm_model = any(k.startswith("backbone.timm_model.") for k in model_keys)
    for k, v in state_dict.items():
        nk = k
        if has_timm_ckpt and not has_timm_model and k.startswith("backbone.timm_model."):
            nk, mode = "backbone." + k[len("backbone.timm_model.") :], "strip_timm_model"
        elif not has_timm_ckpt and has_timm_model and k.startswith("backbone."):
            nk, mode = "backbone.timm_model." + k[len("backbone.") :], "add_timm_model"
        remapped[nk] = v
    return remapped, mode


@st.cache_resource
def load_trained_model(model_path_str: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = Path(model_path_str)
    meta = {
        "model_name": DEFAULT_MODEL_NAME,
        "img_size": DEFAULT_IMAGE_SIZE,
        "expr_dim": 0,
        "expr_mean": None,
        "expr_std": None,
        "wb_alpha": SOFT_WB_ALPHA,
        "eye_align": True,
        "eye_dist_ratio": EYE_DIST_RATIO_DEFAULT,
        "eye_y_ratio": EYE_Y_RATIO_DEFAULT,
        "ckpt_hypo_weight": None,
        "ckpt_temp": None,
        "ckpt_thresh": None,
        "remap_mode": "none",
    }
    if not p.exists():
        return None, str(device), f"モデル重みが見つかりません: {p}", meta
    try:
        checkpoint = torch.load(p, map_location=device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            raw_sd = checkpoint["state_dict"]
            model_name = checkpoint.get("model_name", DEFAULT_MODEL_NAME)
            img_size = int(checkpoint.get("img_size", DEFAULT_IMAGE_SIZE))
            ckpt_hw = checkpoint.get("hypo_weight", None)
            ckpt_temp = checkpoint.get("temperature", None)
            ckpt_thresh = checkpoint.get("best_hypo_thresh", None)
            spec = checkpoint.get("preprocess_spec") or {}
            wb_alpha = float(spec.get("soft_wb_alpha", SOFT_WB_ALPHA))
            eye_align = bool(spec.get("eye_align", True))
            eye_dist_ratio = float(spec.get("eye_dist_ratio", EYE_DIST_RATIO_DEFAULT))
            eye_y_ratio = float(spec.get("eye_y_ratio", EYE_Y_RATIO_DEFAULT))
            expr_mean = np.asarray(checkpoint["expr_mean"], dtype=np.float32) if checkpoint.get("expr_mean") is not None else None
            expr_std = (
                np.maximum(np.asarray(checkpoint["expr_std"], dtype=np.float32), 1e-4)
                if checkpoint.get("expr_std") is not None
                else None
            )
            expr_dim = int(checkpoint.get("expr_dim", 0))
        else:
            raw_sd = checkpoint
            model_name, img_size, ckpt_hw = DEFAULT_MODEL_NAME, DEFAULT_IMAGE_SIZE, None
            ckpt_temp = ckpt_thresh = None
            wb_alpha, eye_align = SOFT_WB_ALPHA, True
            eye_dist_ratio, eye_y_ratio = EYE_DIST_RATIO_DEFAULT, EYE_Y_RATIO_DEFAULT
            expr_mean = expr_std = None
            expr_dim = 0

        hidden_dim = 128
        if "classifier.1.weight" in raw_sd:
            w_shape = raw_sd["classifier.1.weight"].shape
            hidden_dim = int(w_shape[0])
            tmp_bb = timm.create_model(model_name, pretrained=False, num_classes=0)
            with torch.no_grad():
                feat_dim = int(tmp_bb(torch.randn(1, 3, img_size, img_size)).shape[1])
            if expr_dim == 0 and int(w_shape[1]) > feat_dim:
                expr_dim = int(w_shape[1]) - feat_dim

        model = UnifiedBinaryModel(model_name, NUM_CLASSES, img_size, hidden_dim, expr_dim).to(device)
        sd, remap_mode = remap_state_dict_keys(raw_sd, set(model.state_dict().keys()))
        incompatible = model.load_state_dict(sd, strict=False)
        model.eval()
        missing = [k for k in incompatible.missing_keys if not k.endswith("num_batches_tracked")]
        if missing:
            return None, str(device), f"state_dict 読み込み不完全 ({remap_mode}): {missing[:6]}", meta
        meta.update(
            {
                "model_name": model_name,
                "img_size": img_size,
                "expr_dim": expr_dim,
                "expr_mean": expr_mean,
                "expr_std": expr_std,
                "wb_alpha": wb_alpha,
                "eye_align": eye_align,
                "eye_dist_ratio": eye_dist_ratio,
                "eye_y_ratio": eye_y_ratio,
                "ckpt_hypo_weight": ckpt_hw,
                "ckpt_temp": float(ckpt_temp) if ckpt_temp is not None else None,
                "ckpt_thresh": float(ckpt_thresh) if ckpt_thresh is not None else None,
                "remap_mode": remap_mode,
            }
        )
        return model, str(device), "", meta
    except Exception as e:
        return None, str(device), f"モデル読み込みエラー: {e}", meta


def decode_bytes_to_bgr_exif(raw_bytes: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            rgb = np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)


def cut_face_polygon_keep_color(
    img_bgr,
    poly_pts,
    bbox,
    bg_gray=128,
    enable_mask=True,
    pad_ratio=CROP_PAD_RATIO,
    apply_wb=ENABLE_GRAY_WORLD_WB,
    wb_alpha=SOFT_WB_ALPHA,
):
    if bbox is None:
        return apply_gray_world_wb(img_bgr, bg_gray, wb_alpha) if apply_wb else img_bgr
    h, w = img_bgr.shape[:2]
    bx, by, bw, bh = bbox
    x1, y1 = max(0, bx - int(round(bw * pad_ratio))), max(0, by - int(round(bh * pad_ratio)))
    x2, y2 = min(w, bx + bw + int(round(bw * pad_ratio))), min(h, by + bh + int(round(bh * pad_ratio)))
    roi = img_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return apply_gray_world_wb(img_bgr, bg_gray, wb_alpha) if apply_wb else img_bgr
    if not enable_mask:
        return apply_gray_world_wb(roi, bg_gray, wb_alpha) if apply_wb else roi
    rh, rw = roi.shape[:2]
    mask = np.zeros((rh, rw), dtype=np.float32)
    poly = (
        poly_pts.copy() - np.array([[x1, y1]], dtype=np.float32)
        if (poly_pts is not None and len(poly_pts) >= 3)
        else build_fallback_contour_polygon((0, 0, rw, rh), None)
    )
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32).reshape((-1, 1, 2))], 1.0)
    blur_k = max(3, (min(rw, rh) // 100) | 1)
    mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)[:, :, np.newaxis]
    out = np.clip(
        roi.astype(np.float32) * mask + np.full_like(roi, bg_gray, dtype=np.uint8).astype(np.float32) * (1.0 - mask),
        0,
        255,
    ).astype(np.uint8)
    return apply_gray_world_wb(out, bg_gray, wb_alpha) if apply_wb else out


def predict_single_bgr(
    img_bgr,
    model,
    device_str,
    meta,
    extractor,
    temperature,
    class_boosts,
    hypo_thresh,
    enable_mask,
    apply_wb,
    wb_alpha,
    use_eye_align,
    low_conf_thresh,
    low_luma_thresh,
    hypo_watch_thresh,
):
    h, w = img_bgr.shape[:2]
    found, poly_pts, bbox, det_mode, lms = extractor.extract_polygon_and_bbox_with_meta(img_bgr)
    mean_luma = compute_mean_luma(img_bgr, bbox if found else None)
    expr_vec, _ = compute_expr_features_from_landmarks(lms, w, h)
    mode_str = f"{extractor.backend_label} [{det_mode}]" if found else "Face_Not_Detected (mode=none)"

    reasons = []
    if not found or bbox is None:
        if mean_luma < low_luma_thresh:
            reasons.append(f"低輝度({mean_luma:.1f} < {low_luma_thresh:.1f})")
        return {
            "face_ok": False,
            "mode_str": mode_str,
            "mean_luma": mean_luma,
            "alert_msg": " / ".join(reasons) or None,
            "alert_level": "SKIP",
            "is_hypo_alert": False,
            "is_hypo_watch": False,
            "pred_id": None,
            "pred_conf": 0.0,
            "raw_probs": None,
            "cal_probs": None,
            "logits": None,
            "cropped_rgb": None,
        }

    eff_wb_alpha = float(wb_alpha) if apply_wb else 0.0
    used_align_tag = "PolyCrop"
    cut_bgr = None

    if use_eye_align and align_and_cut_face_by_eyes is not None and lms is not None:
        try:
            aligned = align_and_cut_face_by_eyes(
                img_bgr=img_bgr,
                lms=lms,
                poly_pts=poly_pts,
                out_size=int(meta["img_size"]),
                eye_dist_ratio=float(meta.get("eye_dist_ratio", EYE_DIST_RATIO_DEFAULT)),
                eye_y_ratio=float(meta.get("eye_y_ratio", EYE_Y_RATIO_DEFAULT)),
                bg_gray=128,
                wb_alpha=eff_wb_alpha,
            )
            if aligned is not None and aligned.size > 0:
                cut_bgr = aligned
                used_align_tag = "EyeAlign"
        except Exception:
            cut_bgr = None

    if cut_bgr is None:
        cut_bgr = cut_face_polygon_keep_color(
            img_bgr, poly_pts, bbox, 128, enable_mask, CROP_PAD_RATIO, apply_wb, wb_alpha
        )

    expr_dim = int(meta.get("expr_dim", 0))
    x_expr = None
    if expr_dim > 0:
        vec = expr_vec[:expr_dim].astype(np.float32)
        if meta.get("expr_mean") is not None and meta.get("expr_std") is not None and np.any(np.abs(vec) > 1e-6):
            vec = np.clip((vec - meta["expr_mean"][:expr_dim]) / meta["expr_std"][:expr_dim], -5.0, 5.0).astype(np.float32)
        x_expr = torch.from_numpy(vec).unsqueeze(0).to(torch.device(device_str))

    img_rgb = cv2.resize(
        cv2.cvtColor(cut_bgr, cv2.COLOR_BGR2RGB),
        (int(meta["img_size"]), int(meta["img_size"])),
        interpolation=cv2.INTER_LINEAR,
    )
    x_img = (
        torch.from_numpy(np.ascontiguousarray(img_rgb.transpose((2, 0, 1))))
        .float()
        .mul_(1.0 / 255.0)
        .unsqueeze(0)
        .to(torch.device(device_str))
    )
    with torch.inference_mode():
        logits = model(x_img, x_expr)
        logits_np = logits[0].detach().cpu().numpy().astype(np.float32)
        raw_p = F.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float32)
        cal_p = F.softmax(logits / max(temperature, 1e-6), dim=1)[0].detach().cpu().numpy().astype(np.float64) * np.asarray(
            class_boosts, dtype=np.float64
        )
        cal_p = (cal_p / max(float(cal_p.sum()), 1e-8)).astype(np.float32)

    p_hypo = float(cal_p[HYPO_CLASS_ID])
    eff_watch = min(float(hypo_watch_thresh), float(hypo_thresh))
    is_hypo_alert = p_hypo > float(hypo_thresh)
    is_hypo_watch = (not is_hypo_alert) and (p_hypo > eff_watch)
    alert_level = "ALERT" if is_hypo_alert else ("WATCH" if is_hypo_watch else "NORMAL")

    pred_id = HYPO_CLASS_ID if is_hypo_alert else NON_HYPO_CLASS_ID
    pred_conf = float(cal_p[pred_id])

    if is_hypo_alert:
        reasons.append(f"低血糖判定(P_hypo={p_hypo:.2f} > {hypo_thresh:.2f})")
    elif is_hypo_watch:
        reasons.append(f"低血糖要注意(P_hypo={p_hypo:.2f} > {eff_watch:.2f})")
    if pred_conf < low_conf_thresh:
        reasons.append(f"低確度({pred_conf:.2f} < {low_conf_thresh:.2f})")
    if "clahe_fallback" in mode_str:
        reasons.append("暗所CLAHE補助検出")
    if mean_luma < low_luma_thresh:
        reasons.append(f"低輝度({mean_luma:.1f} < {low_luma_thresh:.1f})")

    return {
        "face_ok": True,
        "mode_str": f"{mode_str} [{used_align_tag}]",
        "mean_luma": mean_luma,
        "alert_msg": " / ".join(reasons) or None,
        "alert_level": alert_level,
        "is_hypo_alert": is_hypo_alert,
        "is_hypo_watch": is_hypo_watch,
        "pred_id": pred_id,
        "pred_conf": pred_conf,
        "raw_probs": raw_p,
        "cal_probs": cal_p,
        "logits": logits_np,
        "cropped_rgb": cv2.cvtColor(cut_bgr, cv2.COLOR_BGR2RGB),
    }


def render_prediction_card(title: str, res: dict):
    st.markdown(f"#### {title}")
    if not res["face_ok"]:
        st.warning(
            f"顔が検出できなかったため判定をスキップしました"
            f"（検出モード: {res['mode_str']} / 平均輝度: {res.get('mean_luma', 0.0):.1f}）"
        )
        return
    pred_id, pred_conf, raw_p, cal_p = res["pred_id"], res["pred_conf"], res["raw_probs"], res["cal_probs"]
    logits_np = res.get("logits")
    alert_level = res.get("alert_level", "NORMAL")
    col_img, col_info = st.columns([1, 2])
    with col_img:
        st_image_compat(res["cropped_rgb"], caption=f"切り抜き入力 ({res['mode_str']})", use_container_width=True)
    with col_info:
        st.markdown(
            f"**単発判定**: `{alert_level}` / `ID {pred_id}` — **{CLASS_NAMES[pred_id]}** (Conf: `{pred_conf:.2f}`)"
        )
        st.caption(f"検出モード: `{res['mode_str']}` | 平均輝度: `{res.get('mean_luma', 0.0):.1f}`")
        if logits_np is not None:
            st.caption(f"Logits: [{logits_np[0]:.3f}, {logits_np[1]:.3f}]")
        st.caption(
            f"補正前: [非低血糖: {raw_p[0]:.2f}, 低血糖: {raw_p[1]:.2f}] / "
            f"補正後: [非低血糖: {cal_p[0]:.2f}, 低血糖: {cal_p[1]:.2f}]"
        )
        if res.get("alert_msg"):
            st.warning(f"アラート: {res['alert_msg']}")
        c0, c1 = st.columns(2)
        c0.metric("非低血糖 (0)", f"{cal_p[0]:.2f}")
        c1.metric("低血糖 (1)", f"{cal_p[1]:.2f}")


def _rows_to_csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def _apply_ckpt_thresholds(meta: dict):
    if meta.get("ckpt_temp") is not None:
        st.session_state["temp"] = float(np.clip(meta["ckpt_temp"], 0.30, 3.00))
    if meta.get("ckpt_thresh") is not None:
        st.session_state["hypo_thresh"] = float(np.clip(meta["ckpt_thresh"], 0.10, 0.95))


def _reset_settings(meta: dict):
    defaults = {
        "temp": float(np.clip(meta.get("ckpt_temp") if meta.get("ckpt_temp") is not None else 1.00, 0.30, 3.00)),
        "hypo_thresh": float(np.clip(meta.get("ckpt_thresh") if meta.get("ckpt_thresh") is not None else HYPO_THRESH_DEFAULT, 0.10, 0.95)),
        "b_non_hypo": 1.00,
        "b_hypo": 1.00,
        "hypo_watch_thresh": HYPO_WATCH_THRESHOLD,
        "use_eye_align": bool(meta.get("eye_align", True)),
        "enable_mask": True,
        "apply_wb": ENABLE_GRAY_WORLD_WB,
        "wb_alpha": float(meta.get("wb_alpha", SOFT_WB_ALPHA)),
        "enable_clahe": True,
        "low_conf_thresh": LOW_CONF_THRESHOLD,
        "low_luma_thresh": LOW_LUMA_THRESHOLD,
        "show_each_card": True,
    }
    for k, v in defaults.items():
        st.session_state[k] = v


def main():
    st.set_page_config(page_title="IDDM V93/V94 2値血糖状態推定", layout="wide")
    st.title("IDDM 2値血糖状態推定システム（非低血糖 >=70 vs 低血糖 <70）")

    st.session_state.setdefault("single_ver", 0)
    st.session_state.setdefault("cam_ver", 0)
    st.session_state.setdefault("batch_rows", None)
    st.session_state.setdefault("batch_summary", None)

    with st.sidebar:
        st.header("モデル・推論設定")
        model_path_str = st.text_input("モデル重みパス", value=str(DEFAULT_MODEL_PATH), key="model_path")
        model, device_str, err_msg, meta = load_trained_model(model_path_str)

        st.session_state.setdefault("use_eye_align", bool(meta.get("eye_align", True)))
        st.session_state.setdefault("wb_alpha", float(meta.get("wb_alpha", SOFT_WB_ALPHA)))
        st.session_state.setdefault("hypo_thresh", HYPO_THRESH_DEFAULT)
        st.session_state.setdefault("hypo_watch_thresh", HYPO_WATCH_THRESHOLD)

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if st.button("設定をリセット", use_container_width=True):
                _reset_settings(meta)
                st.rerun()
        with col_r2:
            if st.button("ckpt値適用", use_container_width=True):
                _apply_ckpt_thresholds(meta)
                st.rerun()

        temp = st.slider("Temperature", 0.30, 3.00, 1.00, 0.05, key="temp")
        hypo_thresh = st.slider("低血糖判定しきい値 (P_hypo >)", 0.10, 0.95, HYPO_THRESH_DEFAULT, 0.02, key="hypo_thresh")
        b_non_hypo = st.number_input("非低血糖 Boost (ID 0)", 0.10, 5.00, 1.00, 0.05, key="b_non_hypo")
        b_hypo = st.number_input("低血糖 Boost (ID 1)", 0.10, 5.00, 1.00, 0.05, key="b_hypo")
        hypo_watch_thresh = st.slider("低血糖要注意アラート閾値 (>)", 0.05, 0.85, HYPO_WATCH_THRESHOLD, 0.01, key="hypo_watch_thresh")
        use_eye_align = st.checkbox("両目基準アラインメント (EyeAlign)", key="use_eye_align")
        enable_mask = st.checkbox("顔輪郭ポリゴンマスク (Fallback用)", True, key="enable_mask")
        apply_wb = st.checkbox("ソフト Gray-World WB", ENABLE_GRAY_WORLD_WB, key="apply_wb")
        wb_alpha = st.slider("Soft WB alpha", 0.00, 1.00, float(meta.get("wb_alpha", SOFT_WB_ALPHA)), 0.05, key="wb_alpha")
        enable_clahe = st.checkbox("暗所CLAHE検出補助", True, key="enable_clahe")
        low_conf_thresh = st.slider("低確度アラート閾値", 0.50, 0.99, LOW_CONF_THRESHOLD, 0.01, key="low_conf_thresh")
        low_luma_thresh = st.slider("低輝度アラート閾値", 20.0, 140.0, LOW_LUMA_THRESHOLD, 5.0, key="low_luma_thresh")
        show_each_card = st.checkbox("一括判定でも各カードを表示", True, key="show_each_card")

    class_boosts = (float(b_non_hypo), float(b_hypo))
    extractor = get_face_extractor()
    extractor.enable_clahe_fallback = bool(enable_clahe)
    if err_msg or model is None:
        st.error(err_msg or "モデルの初期化に失敗しました。")
        return

    align_status = "ON" if (use_eye_align and align_and_cut_face_by_eyes is not None) else "OFF"
    ckpt_temp_str = f"{meta['ckpt_temp']:.2f}" if meta.get("ckpt_temp") is not None else "N/A"
    ckpt_th_str = f"{meta['ckpt_thresh']:.2f}" if meta.get("ckpt_thresh") is not None else "N/A"
    st.info(
        f"モデル: `{meta['model_name']}` (size=`{meta['img_size']}`, expr_dim=`{meta['expr_dim']}`, "
        f"ckpt_temp=`{ckpt_temp_str}`, ckpt_th=`{ckpt_th_str}`, EyeAlign=`{align_status}`, device=`{device_str}`) | "
        f"輪郭抽出器: `{extractor.mode_label}`"
    )

    tab_single, tab_batch, tab_camera = st.tabs(["静止画（1枚〜複数枚）", "フォルダ一括判定", "カメラ撮影"])

    with tab_single:
        if st.button("静止画をリセット", key="reset_single"):
            st.session_state["single_ver"] += 1
            st.rerun()
        uploaded_files = st.file_uploader(
            "静止画を選択",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            key=f"single_{st.session_state['single_ver']}",
        )
        if uploaded_files:
            t0 = time.time()
            valid = skipped = alerts = watches = 0
            counts = {0: 0, 1: 0}
            rows = []
            for idx, up in enumerate(uploaded_files, 1):
                img_bgr = decode_bytes_to_bgr_exif(up.getvalue())
                if img_bgr is None:
                    skipped += 1
                    rows.append({"No": idx, "ファイル名": up.name, "判定": "読込失敗", "alert_level": "SKIP", "検出モード": "none", "平均輝度": 0.0, "アラート": "読込失敗"})
                    continue
                res = predict_single_bgr(
                    img_bgr, model, device_str, meta, extractor, temp, class_boosts, hypo_thresh,
                    enable_mask, apply_wb, wb_alpha, use_eye_align, low_conf_thresh, low_luma_thresh, hypo_watch_thresh,
                )
                if not res["face_ok"]:
                    skipped += 1
                    rows.append({"No": idx, "ファイル名": up.name, "判定": "顔未検出スキップ", "alert_level": "SKIP", "検出モード": res["mode_str"], "平均輝度": round(res["mean_luma"], 1), "アラート": res["alert_msg"] or "顔未検出"})
                    if show_each_card:
                        render_prediction_card(f"[{idx}/{len(uploaded_files)}] {up.name}", res)
                    continue
                valid += 1
                pid = res["pred_id"]
                counts[pid] += 1
                alerts += int(res["is_hypo_alert"])
                watches += int(res["is_hypo_alert"] or res["is_hypo_watch"])
                rows.append({
                    "No": idx,
                    "ファイル名": up.name,
                    "判定": CLASS_SHORT_LABELS[pid],
                    "Conf": round(res["pred_conf"], 2),
                    "非低血糖": round(float(res["cal_probs"][0]), 2),
                    "低血糖": round(float(res["cal_probs"][1]), 2),
                    "alert_level": res["alert_level"],
                    "hypo_alert": int(res["is_hypo_alert"]),
                    "hypo_watch": int(res["is_hypo_alert"] or res["is_hypo_watch"]),
                    "検出モード": res["mode_str"],
                    "平均輝度": round(res["mean_luma"], 1),
                    "アラート": res["alert_msg"] or "",
                })
                if show_each_card:
                    render_prediction_card(f"[{idx}/{len(uploaded_files)}] {up.name}", res)
            st.markdown("---")
            st.text(f"[集計] 有効:{valid} 未検出:{skipped} 低血糖判定:{alerts}(判定/要注意:{watches}) | 非低血糖:{counts[0]} 低血糖:{counts[1]} ({time.time()-t0:.1f}s)")
            if rows:
                st.dataframe(rows)
                st.download_button("静止画CSVをダウンロード", _rows_to_csv_bytes(rows), "predict_v93_bin_single.csv", "text/csv")

    with tab_batch:
        col_b1, col_b2 = st.columns([3, 1])
        with col_b1:
            folder_path_str = st.text_input("評価対象フォルダパス", value=str(BASE_DIR / "images"), key="batch_folder")
        with col_b2:
            if st.button("結果をリセット", key="reset_batch"):
                st.session_state["batch_rows"] = None
                st.session_state["batch_summary"] = None
                st.rerun()
        recursive = st.checkbox("サブフォルダも含める", True, key="batch_recursive")
        if st.button("フォルダ一括推論を実行", type="primary", key="run_batch"):
            folder_path = Path(folder_path_str)
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            if not folder_path.exists() or not folder_path.is_dir():
                st.error(f"フォルダが見つかりません: {folder_path}")
            else:
                iterator = folder_path.rglob("*") if recursive else folder_path.iterdir()
                img_files = sorted([p for p in iterator if p.is_file() and p.suffix.lower() in exts], key=lambda p: str(p).lower())
                if img_files:
                    t0 = time.time()
                    prog = st.progress(0)
                    valid = skipped = alerts = watches = 0
                    counts = {0: 0, 1: 0}
                    rows = []
                    for i, img_path in enumerate(img_files, 1):
                        disp_name = str(img_path.relative_to(folder_path)) if img_path.is_relative_to(folder_path) else img_path.name
                        img_bgr = decode_bytes_to_bgr_exif(img_path.read_bytes())
                        if img_bgr is None:
                            skipped += 1
                            rows.append({"No": i, "ファイル": disp_name, "判定": "読込失敗", "alert_level": "SKIP", "検出モード": "none", "平均輝度": 0.0, "アラート": "読込失敗"})
                        else:
                            res = predict_single_bgr(
                                img_bgr, model, device_str, meta, extractor, temp, class_boosts, hypo_thresh,
                                enable_mask, apply_wb, wb_alpha, use_eye_align, low_conf_thresh, low_luma_thresh, hypo_watch_thresh,
                            )
                            if not res["face_ok"]:
                                skipped += 1
                                rows.append({"No": i, "ファイル": disp_name, "判定": "顔未検出スキップ", "alert_level": "SKIP", "検出モード": res["mode_str"], "平均輝度": round(res["mean_luma"], 1), "アラート": res["alert_msg"] or "顔未検出"})
                            else:
                                valid += 1
                                pid = res["pred_id"]
                                counts[pid] += 1
                                alerts += int(res["is_hypo_alert"])
                                watches += int(res["is_hypo_alert"] or res["is_hypo_watch"])
                                rows.append({
                                    "No": i,
                                    "ファイル": disp_name,
                                    "判定": CLASS_SHORT_LABELS[pid],
                                    "Conf": round(res["pred_conf"], 2),
                                    "非低血糖": round(float(res["cal_probs"][0]), 2),
                                    "低血糖": round(float(res["cal_probs"][1]), 2),
                                    "alert_level": res["alert_level"],
                                    "hypo_alert": int(res["is_hypo_alert"]),
                                    "hypo_watch": int(res["is_hypo_alert"] or res["is_hypo_watch"]),
                                    "検出モード": res["mode_str"],
                                    "平均輝度": round(res["mean_luma"], 1),
                                    "アラート": res["alert_msg"] or "",
                                })
                        prog.progress(i / len(img_files))
                    st.session_state["batch_rows"] = rows
                    st.session_state["batch_summary"] = (
                        f"[集計] 有効:{valid} 未検出:{skipped} 低血糖判定:{alerts}(判定/要注意:{watches}) | "
                        f"非低血糖:{counts[0]} 低血糖:{counts[1]} ({time.time()-t0:.1f}s)"
                    )
        if st.session_state["batch_summary"]:
            st.text(st.session_state["batch_summary"])
        if st.session_state["batch_rows"]:
            st.dataframe(st.session_state["batch_rows"])
            st.download_button("一括判定CSVをダウンロード", _rows_to_csv_bytes(st.session_state["batch_rows"]), "predict_v93_bin_batch.csv", "text/csv")

    with tab_camera:
        if st.button("カメラをリセット", key="reset_cam"):
            st.session_state["cam_ver"] += 1
            st.rerun()
        cam_photo = st.camera_input("カメラで撮影（独立単発判定）", key=f"cam_{st.session_state['cam_ver']}")
        if cam_photo is not None:
            img_bgr = decode_bytes_to_bgr_exif(cam_photo.getvalue())
            if img_bgr is None:
                st.error("カメラ画像の読み込みに失敗しました。")
            else:
                res = predict_single_bgr(
                    img_bgr, model, device_str, meta, extractor, temp, class_boosts, hypo_thresh,
                    enable_mask, apply_wb, wb_alpha, use_eye_align, low_conf_thresh, low_luma_thresh, hypo_watch_thresh,
                )
                render_prediction_card("カメラ単発判定結果", res)


if __name__ == "__main__":
    main()