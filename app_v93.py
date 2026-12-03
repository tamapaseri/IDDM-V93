# -*- coding: utf-8 -*-
"""
IDDM 血糖値3クラス分類 Streamlit アプリ
- MediaPipe ImageSegmenter (face-skin) + FaceLandmarker 輪郭ポリゴンによる高精度顔切り抜き
- YuNet / Haar / 中央輪郭ポリゴンへの自動フォールバック対応
- 外周128単色マスク・CLAHEなし・色味保持
- 閾値: <70 低血糖(2), 70-299 正常(0), >=300 高血糖(1)
"""

import io
from pathlib import Path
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
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except Exception:
    mp = None
    mp_python = None
    mp_vision = None

# ---------------------------------------------------------------------------
# パス・定数設定
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "results_v86_class" / "mobilenetv3_v86_classification_best.pth"
DEFAULT_YUNET_ONNX = BASE_DIR / "face_detection_yunet_2023mar.onnx"
DEFAULT_FACE_LANDMARKER_TASK = BASE_DIR / "face_landmarker.task"
DEFAULT_SELFIE_MULTICLASS_MODEL = BASE_DIR / "selfie_multiclass_256x256.tflite"

YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
SELFIE_MULTICLASS_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)

FACE_SKIN_CATEGORY_INDEX = 3
FACE_SKIN_CONF_THRESHOLD = 0.45

IMAGE_SIZE = 224
MODEL_NAME = "mobilenetv3_small_100"
NUM_CLASSES = 3

DEFAULT_TEMPERATURE = 1.35
DEFAULT_BOOSTS = (1.60, 0.65, 1.40)
CONFIDENCE_MARGIN_THRESHOLD = 0.25
HISTORY_WINDOW_SIZE = 5

CLASS_NAMES = {
    0: "正常範囲 (Normal: 70-299 mg/dL)",
    1: "高血糖 (Hyperglycemia: >=300 mg/dL)",
    2: "低血糖 (Hypoglycemia: <70 mg/dL)",
}

FACE_OVAL_ORDERED_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234,
    127, 162, 21, 54, 103, 67, 109,
]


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
        forehead_top = center - v_y * (vert_span * 1.24)
        chin_tip = center + v_y * (vert_span * 1.40)

        half_w_cheek = max(w * 0.50, eye_dist * 1.02)
        half_w_temple = max(w * 0.46, eye_dist * 0.94)
        half_w_jaw = max(w * 0.34, float(np.linalg.norm(lm - rm)) * 0.80)

        cheek_y_offset = float(np.dot(nose - center, v_y)) + vert_span * 0.12
        jaw_y_offset = float(np.dot(mouth_mid - center, v_y)) + vert_span * 0.48
        temple_y_offset = -vert_span * 0.58

        pts = [
            forehead_top - u_x * (half_w_temple * 0.38),
            forehead_top,
            forehead_top + u_x * (half_w_temple * 0.38),
            center + v_y * temple_y_offset + u_x * half_w_temple,
            center + v_y * cheek_y_offset + u_x * half_w_cheek,
            center + v_y * jaw_y_offset + u_x * half_w_jaw,
            chin_tip + u_x * (half_w_jaw * 0.35),
            chin_tip,
            chin_tip - u_x * (half_w_jaw * 0.35),
            center + v_y * jaw_y_offset - u_x * half_w_jaw,
            center + v_y * cheek_y_offset - u_x * half_w_cheek,
            center + v_y * temple_y_offset - u_x * half_w_temple,
        ]
        return np.asarray(pts, dtype=np.float32)

    rx = w * 0.48
    ry = h * 0.52
    return np.asarray(
        [
            [cx - rx * 0.35, cy - ry * 0.98],
            [cx + rx * 0.35, cy - ry * 0.98],
            [cx + rx * 0.96, cy - ry * 0.35],
            [cx + rx * 0.98, cy + ry * 0.25],
            [cx + rx * 0.52, cy + ry * 0.88],
            [cx, cy + ry * 1.00],
            [cx - rx * 0.52, cy + ry * 0.88],
            [cx - rx * 0.98, cy + ry * 0.25],
            [cx - rx * 0.96, cy - ry * 0.35],
        ],
        dtype=np.float32,
    )


class FaceContourPolygonExtractor:
    def __init__(
        self,
        task_path: Path | None = DEFAULT_FACE_LANDMARKER_TASK,
        yunet_path: Path | None = DEFAULT_YUNET_ONNX,
        segmenter_path: Path | None = DEFAULT_SELFIE_MULTICLASS_MODEL,
    ):
        self.segmenter = None
        self.landmarker = None
        self.legacy_mesh = None
        self.yunet = None
        self.haar = None
        self.init_error = ""

        # 0. MediaPipe ImageSegmenter (selfie_multiclass -> face-skin)
        if mp is not None and mp_python is not None and mp_vision is not None and segmenter_path is not None:
            resolved_seg = ensure_downloaded_file(segmenter_path, SELFIE_MULTICLASS_URL, min_bytes=100_000)
            if resolved_seg is not None:
                try:
                    seg_base = mp_python.BaseOptions(model_asset_buffer=resolved_seg.read_bytes())
                    seg_opts = mp_vision.ImageSegmenterOptions(
                        base_options=seg_base,
                        running_mode=mp_vision.RunningMode.IMAGE,
                        output_category_mask=False,
                        output_confidence_masks=True,
                    )
                    self.segmenter = mp_vision.ImageSegmenter.create_from_options(seg_opts)
                except Exception:
                    self.segmenter = None

        # 1. MediaPipe Tasks API (FaceLandmarker)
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
                except Exception as e:
                    self.init_error = str(e)
                    self.landmarker = None
            else:
                self.init_error = "face_landmarker.task の取得に失敗しました"

        # 2. 旧 MediaPipe Solutions API（互換用）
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

        # 3. YuNet フォールバック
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

        # 4. Haar フォールバック
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if Path(cascade_path).exists():
                hc = cv2.CascadeClassifier(cascade_path)
                if not hc.empty():
                    self.haar = hc
        except Exception:
            self.haar = None

    @property
    def is_polygon_active(self) -> bool:
        return any(
            x is not None
            for x in (self.segmenter, self.landmarker, self.legacy_mesh, self.yunet, self.haar)
        )

    @property
    def mode_label(self) -> str:
        has_seg = self.segmenter is not None
        if self.landmarker is not None:
            return "MP_ImageSegmenter+FaceLandmarker" if has_seg else "MP_FaceLandmarker_Polygon"
        if self.legacy_mesh is not None:
            return "MP_ImageSegmenter+LegacyMesh" if has_seg else "MP_LegacyMesh_Polygon"
        if self.yunet is not None:
            return "MP_ImageSegmenter+YuNet" if has_seg else "YuNet_Landmark_Polygon"
        if self.haar is not None:
            return "MP_ImageSegmenter+Haar" if has_seg else "Haar_Contour_Polygon"
        if has_seg:
            return "MP_ImageSegmenter_FaceSkin"
        return "No_Detector"

    def extract_face_skin_prob_map(self, rgb_work: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray | None:
        if self.segmenter is None or mp is None:
            return None
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_work)
            res = self.segmenter.segment(mp_image)
            if not res or not res.confidence_masks:
                return None
            masks = res.confidence_masks
            if len(masks) <= FACE_SKIN_CATEGORY_INDEX:
                return None
            prob_small = masks[FACE_SKIN_CATEGORY_INDEX].numpy_view().astype(np.float32)
            if prob_small.ndim == 3:
                prob_small = prob_small[:, :, 0]
            if prob_small.shape[1] != orig_w or prob_small.shape[0] != orig_h:
                prob_full = cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            else:
                prob_full = prob_small
            return np.clip(prob_full, 0.0, 1.0)
        except Exception:
            return None

    def _expand_polygon_slightly(self, poly: np.ndarray, scale: float = 1.06) -> np.ndarray:
        if len(poly) < 3:
            return poly
        center = poly.mean(axis=0, keepdims=True)
        return center + (poly - center) * scale

    def _landmarks_to_polygon_and_bbox(
        self, lms, orig_w: int, orig_h: int
    ) -> tuple[bool, np.ndarray | None, tuple[int, int, int, int] | None]:
        pts = []
        for idx in FACE_OVAL_ORDERED_INDICES:
            if idx < len(lms):
                px = float(lms[idx].x) * orig_w
                py = float(lms[idx].y) * orig_h
                pts.append([px, py])
        if len(pts) < 10:
            return False, None, None

        poly = self._expand_polygon_slightly(np.asarray(pts, dtype=np.float32), scale=1.06)
        x1 = max(0, int(np.floor(poly[:, 0].min())))
        y1 = max(0, int(np.floor(poly[:, 1].min())))
        x2 = min(orig_w, int(np.ceil(poly[:, 0].max())))
        y2 = min(orig_h, int(np.ceil(poly[:, 1].max())))
        if x2 > x1 + 8 and y2 > y1 + 8:
            return True, poly, (x1, y1, x2 - x1, y2 - y1)
        return False, None, None

    def extract_segmentation_info(
        self, img_bgr: np.ndarray
    ) -> tuple[bool, np.ndarray | None, tuple[int, int, int, int] | None, np.ndarray | None]:
        h, w = img_bgr.shape[:2]
        if h < 16 or w < 16:
            return False, None, None, None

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
        face_skin_prob = self.extract_face_skin_prob_map(rgb, w, h)

        # 1. MediaPipe FaceLandmarker
        if self.landmarker is not None:
            try:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = self.landmarker.detect(mp_image)
                if res and res.face_landmarks:
                    ok, poly, bbox = self._landmarks_to_polygon_and_bbox(res.face_landmarks[0], w, h)
                    if ok:
                        return True, poly, bbox, face_skin_prob
            except Exception:
                pass

        # 2. 旧 MediaPipe FaceMesh
        if self.legacy_mesh is not None:
            try:
                res = self.legacy_mesh.process(rgb)
                if res and res.multi_face_landmarks:
                    ok, poly, bbox = self._landmarks_to_polygon_and_bbox(
                        res.multi_face_landmarks[0].landmark, w, h
                    )
                    if ok:
                        return True, poly, bbox, face_skin_prob
            except Exception:
                pass

        # 3. YuNet フォールバック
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
                            return True, poly, (x1, y1, x2 - x1, y2 - y1), face_skin_prob
            except Exception:
                pass

        # 4. Haar フォールバック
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
                            return True, poly, (x1, y1, x2 - x1, y2 - y1), face_skin_prob
            except Exception:
                pass

        # 5. ImageSegmenter の face-skin 領域のみ検出できた場合のフォールバック
        if face_skin_prob is not None:
            skin_bin = (face_skin_prob >= FACE_SKIN_CONF_THRESHOLD).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            skin_bin = cv2.morphologyEx(skin_bin, cv2.MORPH_CLOSE, kernel)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin_bin, connectivity=8)
            if num_labels > 1:
                best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                area = int(stats[best_idx, cv2.CC_STAT_AREA])
                if area >= max(64, int(w * h * 0.01)):
                    x1 = int(stats[best_idx, cv2.CC_STAT_LEFT])
                    y1 = int(stats[best_idx, cv2.CC_STAT_TOP])
                    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
                    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
                    return True, None, (x1, y1, bw, bh), face_skin_prob

        return False, None, None, None


class Unified3ClassModel(nn.Module):
    def __init__(self, feat_dim: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.backbone = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.45),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.backbone(x))


def decode_uploaded_image_bgr(file_bytes: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(file_bytes)) as pil_img:
            transposed = ImageOps.exif_transpose(pil_img)
            rgb = np.array(transposed.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def cut_face_polygon_keep_color(
    img_bgr: np.ndarray,
    poly_pts: np.ndarray | None,
    bbox: tuple[int, int, int, int],
    face_skin_prob: np.ndarray | None = None,
    use_segmenter: bool = True,
    bg_gray: int = 128,
    enable_mask: bool = True,
    pad_ratio: float = 0.06,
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
        return img_bgr
    if not enable_mask:
        return roi

    rh, rw = roi.shape[:2]
    poly_mask = np.zeros((rh, rw), dtype=np.float32)

    if poly_pts is not None and len(poly_pts) >= 3:
        shifted = poly_pts.copy()
        shifted[:, 0] -= float(x1)
        shifted[:, 1] -= float(y1)
        poly_int = np.round(shifted).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(poly_mask, [poly_int], 1.0)
    else:
        fb_poly = build_fallback_contour_polygon((0, 0, rw, rh), None)
        poly_int = np.round(fb_poly).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(poly_mask, [poly_int], 1.0)

    if use_segmenter and face_skin_prob is not None:
        skin_roi = face_skin_prob[y1:y2, x1:x2]
        if skin_roi.shape == (rh, rw):
            # ポリゴンをわずかに広げて許容範囲を作り、face-skin 確度と組み合わせる（目・口・眉など内部特徴は保持）
            dil_k = max(5, (min(rw, rh) // 24) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
            allowed_poly = cv2.dilate((poly_mask > 0.5).astype(np.uint8), kernel, iterations=1).astype(np.float32)

            # 内部特徴（目・口・眉など）の穴埋めのためクロージング
            close_k = max(7, (min(rw, rh) // 18) | 1)
            close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
            skin_soft = np.clip((skin_roi - 0.25) / 0.50, 0.0, 1.0)
            skin_closed = cv2.morphologyEx((skin_soft >= 0.40).astype(np.float32), cv2.MORPH_CLOSE, close_kernel)
            combined_skin = np.maximum(skin_soft, skin_closed * 0.85)

            # ポリゴン外は完全に抑制しつつ、ポリゴン内は顔輪郭と顔肌セグメンテーションを融合
            mask = np.minimum(allowed_poly, np.maximum(poly_mask * 0.45, combined_skin))
        else:
            mask = poly_mask
    else:
        mask = poly_mask

    blur_k = max(3, (min(rw, rh) // 80) | 1)
    mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)

    mask_3ch = mask[:, :, np.newaxis]
    bg = np.full_like(roi, bg_gray, dtype=np.uint8)
    out = roi.astype(np.float32) * mask_3ch + bg.astype(np.float32) * (1.0 - mask_3ch)
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess_face_only_keep_color(
    img_bgr: np.ndarray,
    extractor: FaceContourPolygonExtractor,
    enable_mask: bool = True,
    use_segmenter: bool = True,
    allow_fallback: bool = False,
) -> tuple[bool, np.ndarray, str]:
    h, w = img_bgr.shape[:2]
    found, poly_pts, bbox, face_skin_prob = extractor.extract_segmentation_info(img_bgr)
    if found and bbox is not None:
        cut_bgr = cut_face_polygon_keep_color(
            img_bgr,
            poly_pts=poly_pts,
            bbox=bbox,
            face_skin_prob=face_skin_prob,
            use_segmenter=use_segmenter,
            bg_gray=128,
            enable_mask=enable_mask,
            pad_ratio=0.06,
        )
        return True, cut_bgr, extractor.mode_label

    if not allow_fallback:
        return False, img_bgr, "Face_Not_Detected"

    box_w = int(w * 0.65)
    box_h = int(h * 0.72)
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
        face_skin_prob=face_skin_prob,
        use_segmenter=use_segmenter,
        bg_gray=128,
        enable_mask=enable_mask,
        pad_ratio=0.0,
    )
    return True, cut_bgr, "Fallback_Contour_Polygon"


@st.cache_resource
def get_extractor() -> FaceContourPolygonExtractor:
    return FaceContourPolygonExtractor(
        task_path=DEFAULT_FACE_LANDMARKER_TASK,
        yunet_path=DEFAULT_YUNET_ONNX,
        segmenter_path=DEFAULT_SELFIE_MULTICLASS_MODEL,
    )


@st.cache_resource
def load_trained_model(model_path_str: str) -> tuple[Unified3ClassModel | None, str, str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = Path(model_path_str)
    if not p.exists():
        return None, str(device), f"モデル重みが見つかりません: {p}"

    temp_backbone = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
    with torch.no_grad():
        feat_dim = temp_backbone(torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)).shape[1]

    model = Unified3ClassModel(feat_dim=feat_dim, num_classes=NUM_CLASSES).to(device)
    checkpoint = torch.load(p, map_location=device)
    state_dict = (
        checkpoint["state_dict"]
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model, str(device), ""


def to_tensor(processed_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    img_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(
        img_rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
    )
    tensor = (
        torch.from_numpy(np.ascontiguousarray(img_resized.transpose((2, 0, 1))))
        .float()
        .mul_(1.0 / 255.0)
    )
    return tensor.unsqueeze(0).to(device)


def calibrate_probs(
    logits: torch.Tensor,
    temperature: float,
    class_boosts: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    raw_probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float64)
    cal = (
        F.softmax(logits / max(temperature, 1e-6), dim=1)[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    cal = cal * np.asarray(class_boosts, dtype=np.float64)
    total = float(cal.sum())
    if total > 1e-8:
        cal /= total
    return raw_probs.astype(np.float32), cal.astype(np.float32)


def stabilize_history(
    raw_id: int,
    cal_probs: np.ndarray,
    last_stable_id: int | None,
    recent_history: list[int],
) -> tuple[int, float, int | None, list[int]]:
    stable_id = raw_id
    if last_stable_id is not None and raw_id != last_stable_id:
        sorted_p = np.sort(cal_probs)
        margin = float(sorted_p[-1] - sorted_p[-2])
        if margin < CONFIDENCE_MARGIN_THRESHOLD:
            stable_id = last_stable_id

    updated_hist = list(recent_history)
    updated_hist.append(stable_id)
    if len(updated_hist) > HISTORY_WINDOW_SIZE:
        updated_hist.pop(0)

    final_id = int(np.bincount(updated_hist).argmax())
    final_conf = float(cal_probs[final_id])
    return final_id, final_conf, final_id, updated_hist


def main():
    st.set_page_config(page_title="IDDM 血糖値3クラス分類", layout="wide")
    st.title("IDDM 血糖値3クラス分類（ImageSegmenter + FaceLandmarker 輪郭版）")

    extractor = get_extractor()
    model, device_str, err_msg = load_trained_model(str(MODEL_PATH))

    with st.sidebar:
        st.header("推論・前処理設定")
        status_text = "セグメンタ有効" if extractor.is_polygon_active else "検出器未初期化"
        st.caption(f"輪郭抽出: `{extractor.mode_label}` ({status_text}) / Device: `{device_str}`")
        if extractor.landmarker is None and extractor.init_error:
            st.caption(f"FaceLandmarker詳細: `{extractor.init_error}`")

        enable_mask = st.checkbox("顔輪郭マスクで背景を除去（色味保持）", value=True)
        use_segmenter = st.checkbox("ImageSegmenter (face-skin) マスクを併用", value=True)
        allow_fallback = st.checkbox("顔未検出時も中央枠で判定する（Fallback）", value=False)
        show_roi_preview = st.checkbox("前処理後の切り出し画像を表示", value=True)

        st.divider()
        st.subheader("確率補正（Boost）")
        temp = st.slider("Temperature", min_value=0.5, max_value=3.0, value=DEFAULT_TEMPERATURE, step=0.05)
        boost_norm = st.slider("正常 (0) Boost", min_value=0.1, max_value=3.0, value=DEFAULT_BOOSTS[0], step=0.05)
        boost_hyper = st.slider("高血糖 (1) Boost", min_value=0.1, max_value=3.0, value=DEFAULT_BOOSTS[1], step=0.05)
        boost_hypo = st.slider("低血糖 (2) Boost", min_value=0.1, max_value=3.0, value=DEFAULT_BOOSTS[2], step=0.05)

        if st.button("判定履歴をリセット"):
            st.session_state["last_stable_id"] = None
            st.session_state["recent_history"] = []
            st.rerun()

    if err_msg or model is None:
        st.error(err_msg or "モデルの読み込みに失敗しました。")
        return

    if "last_stable_id" not in st.session_state:
        st.session_state["last_stable_id"] = None
    if "recent_history" not in st.session_state:
        st.session_state["recent_history"] = []

    uploaded_files = st.file_uploader(
        "顔画像をアップロード（複数枚対応）",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("画像を1枚以上アップロードすると判定を実行します。")
        return

    class_boosts = (boost_norm, boost_hyper, boost_hypo)
    device = torch.device(device_str)
    last_stable_id = st.session_state["last_stable_id"]
    recent_history = list(st.session_state["recent_history"])

    valid_cnt = 0
    skip_cnt = 0

    with torch.inference_mode():
        for up in uploaded_files:
            img_bgr = decode_uploaded_image_bgr(up.getvalue())
            st.markdown("---")
            st.subheader(f"ファイル: {up.name}")

            if img_bgr is None:
                st.warning("画像を読み込めなかったためスキップしました。")
                skip_cnt += 1
                continue

            face_ok, processed_bgr, mode_str = preprocess_face_only_keep_color(
                img_bgr,
                extractor=extractor,
                enable_mask=enable_mask,
                use_segmenter=use_segmenter,
                allow_fallback=allow_fallback,
            )
            if not face_ok:
                st.warning(f"検出モード: `{mode_str}` — 顔が検出できなかったため判定をスキップしました。")
                skip_cnt += 1
                continue

            valid_cnt += 1
            tensor = to_tensor(processed_bgr, device)
            logits = model(tensor)
            raw_p, cal_p = calibrate_probs(logits, temp, class_boosts)
            raw_id = int(np.argmax(cal_p))

            final_id, final_conf, last_stable_id, recent_history = stabilize_history(
                raw_id=raw_id,
                cal_probs=cal_p,
                last_stable_id=last_stable_id,
                recent_history=recent_history,
            )

            col1, col2 = st.columns([1, 2])
            with col1:
                if show_roi_preview:
                    roi_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
                    st.image(roi_rgb, caption=f"前処理ROI ({mode_str})", width="stretch")
                else:
                    orig_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    st.image(orig_rgb, caption="元画像", width="stretch")

            with col2:
                st.markdown(f"**判定結果**: `{CLASS_NAMES[final_id]}`（確度: `{final_conf:.2f}` / 履歴: `{recent_history}`）")
                st.caption(f"検出モード: `{mode_str}`")
                st.write(
                    f"補正前確率 — 正常: `{raw_p[0]:.2f}` / 高血糖: `{raw_p[1]:.2f}` / 低血糖: `{raw_p[2]:.2f}`"
                )
                st.write(
                    f"補正後確率 — 正常: `{cal_p[0]:.2f}` / 高血糖: `{cal_p[1]:.2f}` / 低血糖: `{cal_p[2]:.2f}`"
                )

    st.session_state["last_stable_id"] = last_stable_id
    st.session_state["recent_history"] = recent_history

    st.markdown("---")
    st.caption(f"集計: 有効判定 {valid_cnt} 枚 / 顔未検出スキップ {skip_cnt} 枚")


if __name__ == "__main__":
    main()