# -*- coding: utf-8 -*-
"""
IDDM V93 血糖状態推定アプリ（Streamlit / 輪郭縮小・独立判定・モデル自動判別版）
- MediaPipe FaceLandmarker (Tasks API) による顔輪郭ポリゴン切り抜き優先
- YuNet / Haar 輪郭ポリゴンへの自動フォールバック対応
- 静止画・フォルダ一括・カメラ入力すべてで独立判定（履歴引きずりなし）
- 閾値: <70 低血糖(2), 70-299 正常(0), >=300 高血糖(1)
"""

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
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except Exception:
    mp = None
    mp_python = None
    mp_vision = None

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "results_v86_class" / "mobilenetv3_v86_classification_best.pth"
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

DEFAULT_IMAGE_SIZE = 224
DEFAULT_MODEL_NAME = "mobilenetv3_large_100"
NUM_CLASSES = 3

CLASS_NAMES = {
    0: "正常範囲 (Normal: 70-299 mg/dL)",
    1: "高血糖 (Hyperglycemia: >=300 mg/dL)",
    2: "低血糖 (Hypoglycemia: <70 mg/dL)",
}

CLASS_SHORT_LABELS = {
    0: "正常",
    1: "高血糖",
    2: "低血糖",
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


class FaceContourPolygonExtractor:
    def __init__(
        self,
        task_path: Path | None = DEFAULT_FACE_LANDMARKER_TASK,
        yunet_path: Path | None = DEFAULT_YUNET_ONNX,
        polygon_scale: float = POLYGON_SCALE,
    ):
        self.landmarker = None
        self.legacy_mesh = None
        self.yunet = None
        self.haar = None
        self.polygon_scale = polygon_scale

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
    def mode_label(self) -> str:
        if self.landmarker is not None:
            return "MP_FaceLandmarker_Polygon"
        if self.legacy_mesh is not None:
            return "MP_LegacyMesh_Polygon"
        if self.yunet is not None:
            return "YuNet_Landmark_Polygon"
        if self.haar is not None:
            return "Haar_Contour_Polygon"
        return "No_Detector"

    def _scale_polygon(self, poly: np.ndarray, scale: float | None = None) -> np.ndarray:
        if len(poly) < 3:
            return poly
        s = self.polygon_scale if scale is None else scale
        center = poly.mean(axis=0, keepdims=True)
        return center + (poly - center) * s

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

        poly = self._scale_polygon(np.asarray(pts, dtype=np.float32), scale=self.polygon_scale)
        x1 = max(0, int(np.floor(poly[:, 0].min())))
        y1 = max(0, int(np.floor(poly[:, 1].min())))
        x2 = min(orig_w, int(np.ceil(poly[:, 0].max())))
        y2 = min(orig_h, int(np.ceil(poly[:, 1].max())))
        if x2 > x1 + 8 and y2 > y1 + 8:
            return True, poly, (x1, y1, x2 - x1, y2 - y1)
        return False, None, None

    def extract_polygon_and_bbox(
        self, img_bgr: np.ndarray
    ) -> tuple[bool, np.ndarray | None, tuple[int, int, int, int] | None]:
        h, w = img_bgr.shape[:2]
        if h < 16 or w < 16:
            return False, None, None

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
                    ok, poly, bbox = self._landmarks_to_polygon_and_bbox(res.face_landmarks[0], w, h)
                    if ok:
                        return True, poly, bbox
            except Exception:
                pass

        if self.legacy_mesh is not None:
            try:
                res = self.legacy_mesh.process(rgb)
                if res and res.multi_face_landmarks:
                    ok, poly, bbox = self._landmarks_to_polygon_and_bbox(
                        res.multi_face_landmarks[0].landmark, w, h
                    )
                    if ok:
                        return True, poly, bbox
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
                            return True, poly, (x1, y1, x2 - x1, y2 - y1)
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
                            return True, poly, (x1, y1, x2 - x1, y2 - y1)
            except Exception:
                pass

        return False, None, None


@st.cache_resource
def get_face_extractor() -> FaceContourPolygonExtractor:
    return FaceContourPolygonExtractor(
        task_path=DEFAULT_FACE_LANDMARKER_TASK,
        yunet_path=DEFAULT_YUNET_ONNX,
        polygon_scale=POLYGON_SCALE,
    )


class Unified3ClassModel(nn.Module):
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        num_classes: int = NUM_CLASSES,
        img_size: int = DEFAULT_IMAGE_SIZE,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        with torch.no_grad():
            feat_dim = self.backbone(torch.randn(1, 3, img_size, img_size)).shape[1]
        self.classifier = nn.Sequential(
            nn.Dropout(0.45),
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.55),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.backbone(x))


@st.cache_resource
def load_trained_model(
    model_path_str: str,
) -> tuple[Unified3ClassModel | None, str, str, str, int]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = Path(model_path_str)
    if not p.exists():
        return None, str(device), f"モデル重みが見つかりません: {p}", "", DEFAULT_IMAGE_SIZE

    try:
        checkpoint = torch.load(p, map_location=device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
            model_name = checkpoint.get("model_name", DEFAULT_MODEL_NAME)
            img_size = int(checkpoint.get("img_size", DEFAULT_IMAGE_SIZE))
        else:
            state_dict = checkpoint
            model_name = "mobilenetv3_small_100"
            img_size = DEFAULT_IMAGE_SIZE

        hidden_dim = 128
        if "classifier.1.weight" in state_dict:
            hidden_dim = int(state_dict["classifier.1.weight"].shape[0])

        model = Unified3ClassModel(
            model_name=model_name,
            num_classes=NUM_CLASSES,
            img_size=img_size,
            hidden_dim=hidden_dim,
        ).to(device)
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        return model, str(device), "", model_name, img_size
    except Exception as e:
        return None, str(device), f"モデル読み込みエラー: {e}", "", DEFAULT_IMAGE_SIZE


def decode_bytes_to_bgr_exif(raw_bytes: bytes) -> np.ndarray | None:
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
    enable_mask: bool = True,
    pad_ratio: float = CROP_PAD_RATIO,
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
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess_face_only_keep_color(
    img_bgr: np.ndarray,
    extractor: FaceContourPolygonExtractor,
    enable_mask: bool = True,
) -> tuple[bool, np.ndarray, str]:
    found, poly_pts, bbox = extractor.extract_polygon_and_bbox(img_bgr)
    if not found or bbox is None:
        return False, img_bgr, "Face_Not_Detected"

    cut_bgr = cut_face_polygon_keep_color(
        img_bgr,
        poly_pts=poly_pts,
        bbox=bbox,
        bg_gray=128,
        enable_mask=enable_mask,
        pad_ratio=CROP_PAD_RATIO,
    )
    return True, cut_bgr, extractor.mode_label


def to_tensor(processed_bgr: np.ndarray, device_str: str, img_size: int) -> torch.Tensor:
    img_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    tensor = (
        torch.from_numpy(np.ascontiguousarray(img_resized.transpose((2, 0, 1))))
        .float()
        .mul_(1.0 / 255.0)
    )
    return tensor.unsqueeze(0).to(torch.device(device_str))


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


def predict_single_bgr(
    img_bgr: np.ndarray,
    model: Unified3ClassModel,
    device_str: str,
    img_size: int,
    extractor: FaceContourPolygonExtractor,
    temperature: float,
    class_boosts: tuple[float, float, float],
    enable_mask: bool,
) -> dict:
    face_ok, processed_bgr, mode_str = preprocess_face_only_keep_color(
        img_bgr, extractor=extractor, enable_mask=enable_mask
    )
    if not face_ok:
        return {
            "face_ok": False,
            "mode_str": mode_str,
            "pred_id": None,
            "pred_conf": 0.0,
            "raw_probs": None,
            "cal_probs": None,
            "cropped_rgb": None,
        }

    with torch.inference_mode():
        tensor = to_tensor(processed_bgr, device_str=device_str, img_size=img_size)
        logits = model(tensor)
        raw_p, cal_p = calibrate_probs(logits, temperature=temperature, class_boosts=class_boosts)

    pred_id = int(np.argmax(cal_p))
    pred_conf = float(cal_p[pred_id])
    cropped_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    return {
        "face_ok": True,
        "mode_str": mode_str,
        "pred_id": pred_id,
        "pred_conf": pred_conf,
        "raw_probs": raw_p,
        "cal_probs": cal_p,
        "cropped_rgb": cropped_rgb,
    }


def render_prediction_card(title: str, res: dict):
    st.markdown(f"#### {title}")
    if not res["face_ok"]:
        st.warning(f"顔が検出できなかったため判定をスキップしました（検出モード: {res['mode_str']}）")
        return

    pred_id = res["pred_id"]
    pred_conf = res["pred_conf"]
    raw_p = res["raw_probs"]
    cal_p = res["cal_probs"]

    col_img, col_info = st.columns([1, 2])
    with col_img:
        st.image(res["cropped_rgb"], caption=f"切り抜き入力 ({res['mode_str']})", use_container_width=True)
    with col_info:
        st.markdown(f"**単発判定**: `ID {pred_id}` — **{CLASS_NAMES[pred_id]}** (Conf: `{pred_conf:.2f}`)")
        st.caption(
            f"補正前確率: [正常: {raw_p[0]:.2f}, 高血糖: {raw_p[1]:.2f}, 低血糖: {raw_p[2]:.2f}]"
        )
        st.caption(
            f"補正後確率: [正常: {cal_p[0]:.2f}, 高血糖: {cal_p[1]:.2f}, 低血糖: {cal_p[2]:.2f}]"
        )
        c0, c1, c2 = st.columns(3)
        c0.metric("正常 (0)", f"{cal_p[0]:.2f}")
        c1.metric("高血糖 (1)", f"{cal_p[1]:.2f}")
        c2.metric("低血糖 (2)", f"{cal_p[2]:.2f}")


def main():
    st.set_page_config(page_title="IDDM V93 血糖状態推定", layout="wide")
    st.title("IDDM V93 血糖状態推定システム（独立判定版）")
    st.caption("閾値基準: 低血糖 `<70 mg/dL` (ID 2) / 正常 `70-299 mg/dL` (ID 0) / 高血糖 `>=300 mg/dL` (ID 1)")

    with st.sidebar:
        st.header("モデル・推論設定")
        model_path_str = st.text_input("モデル重みパス", value=str(DEFAULT_MODEL_PATH))
        temp = st.slider("Temperature", min_value=0.50, max_value=3.00, value=1.20, step=0.05)
        st.markdown("**クラス補正倍率 (Boosts)**")
        b_norm = st.number_input("正常 (ID 0)", min_value=0.10, max_value=5.00, value=1.00, step=0.05)
        b_hyper = st.number_input("高血糖 (ID 1)", min_value=0.10, max_value=5.00, value=1.00, step=0.05)
        b_hypo = st.number_input("低血糖 (ID 2)", min_value=0.10, max_value=5.00, value=1.00, step=0.05)
        enable_mask = st.checkbox("顔輪郭ポリゴンマスクを有効化", value=True)
        show_each_card = st.checkbox("一括判定でも各画像のカードを表示", value=True)

    class_boosts = (float(b_norm), float(b_hyper), float(b_hypo))
    model, device_str, err_msg, model_name, img_size = load_trained_model(model_path_str)
    extractor = get_face_extractor()

    if err_msg or model is None:
        st.error(err_msg or "モデルの初期化に失敗しました。")
        return

    st.info(
        f"モデル: `{model_name}` (size=`{img_size}`, device=`{device_str}`) | "
        f"輪郭抽出器: `{extractor.mode_label}` (scale=`{POLYGON_SCALE}`, pad=`{CROP_PAD_RATIO}`) | "
        f"Boosts=[正常:{class_boosts[0]:.2f}, 高血糖:{class_boosts[1]:.2f}, 低血糖:{class_boosts[2]:.2f}]"
    )

    tab_single, tab_batch, tab_camera = st.tabs(["静止画（1枚〜複数枚）", "フォルダ一括判定", "カメラ撮影"])

    with tab_single:
        uploaded_files = st.file_uploader(
            "静止画を選択してください（複数選択可・各画像ごとに独立判定）",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            key="single_uploader",
        )
        if uploaded_files:
            t0 = time.time()
            valid_count = 0
            skipped_count = 0
            class_counts = {0: 0, 1: 0, 2: 0}
            summary_rows = []

            for idx, up in enumerate(uploaded_files, 1):
                raw_bytes = up.getvalue()
                img_bgr = decode_bytes_to_bgr_exif(raw_bytes)
                if img_bgr is None:
                    skipped_count += 1
                    summary_rows.append({"No": idx, "ファイル名": up.name, "判定": "読込失敗"})
                    continue

                res = predict_single_bgr(
                    img_bgr=img_bgr,
                    model=model,
                    device_str=device_str,
                    img_size=img_size,
                    extractor=extractor,
                    temperature=temp,
                    class_boosts=class_boosts,
                    enable_mask=enable_mask,
                )
                if not res["face_ok"]:
                    skipped_count += 1
                    summary_rows.append({"No": idx, "ファイル名": up.name, "判定": "顔未検出スキップ"})
                    if show_each_card:
                        render_prediction_card(f"[{idx}/{len(uploaded_files)}] {up.name}", res)
                    continue

                valid_count += 1
                pid = res["pred_id"]
                class_counts[pid] = class_counts.get(pid, 0) + 1
                cal_p = res["cal_probs"]
                summary_rows.append(
                    {
                        "No": idx,
                        "ファイル名": up.name,
                        "判定": CLASS_SHORT_LABELS[pid],
                        "Conf": round(res["pred_conf"], 2),
                        "正常": round(float(cal_p[0]), 2),
                        "高血糖": round(float(cal_p[1]), 2),
                        "低血糖": round(float(cal_p[2]), 2),
                    }
                )
                if show_each_card:
                    render_prediction_card(f"[{idx}/{len(uploaded_files)}] {up.name}", res)

            elapsed = time.time() - t0
            st.markdown("---")
            st.markdown("### 集計結果")
            st.text(
                f"[集計] 有効判定: {valid_count} 枚 / 顔未検出スキップ: {skipped_count} 枚 "
                f"| 正常: {class_counts[0]} 枚 / 高血糖: {class_counts[1]} 枚 / 低血糖: {class_counts[2]} 枚 "
                f"({elapsed:.1f}s)"
            )
            m0, m1, m2, m3 = st.columns(4)
            m0.metric("正常", f"{class_counts[0]} 枚")
            m1.metric("高血糖", f"{class_counts[1]} 枚")
            m2.metric("低血糖", f"{class_counts[2]} 枚")
            m3.metric("未検出スキップ", f"{skipped_count} 枚")
            if summary_rows:
                st.dataframe(summary_rows, use_container_width=True)

    with tab_batch:
        folder_path_str = st.text_input("評価対象フォルダパス", value=str(BASE_DIR / "images"))
        recursive = st.checkbox("サブフォルダも含める", value=True)
        run_batch = st.button("フォルダ一括推論を実行", type="primary")

        if run_batch:
            folder_path = Path(folder_path_str)
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            if not folder_path.exists() or not folder_path.is_dir():
                st.error(f"フォルダが見つかりません: {folder_path}")
            else:
                iterator = folder_path.rglob("*") if recursive else folder_path.iterdir()
                img_files = sorted(
                    [p for p in iterator if p.is_file() and p.suffix.lower() in exts],
                    key=lambda p: str(p).lower(),
                )
                st.write(f"評価対象静止画数: **{len(img_files)}** 枚")
                if img_files:
                    t0 = time.time()
                    prog = st.progress(0)
                    valid_count = 0
                    skipped_count = 0
                    class_counts = {0: 0, 1: 0, 2: 0}
                    rows = []

                    for i, img_path in enumerate(img_files, 1):
                        disp_name = (
                            str(img_path.relative_to(folder_path))
                            if img_path.is_relative_to(folder_path)
                            else img_path.name
                        )
                        try:
                            img_bgr = decode_bytes_to_bgr_exif(img_path.read_bytes())
                        except Exception:
                            img_bgr = None

                        if img_bgr is None:
                            skipped_count += 1
                            rows.append({"No": i, "ファイル": disp_name, "判定": "読込失敗"})
                        else:
                            res = predict_single_bgr(
                                img_bgr=img_bgr,
                                model=model,
                                device_str=device_str,
                                img_size=img_size,
                                extractor=extractor,
                                temperature=temp,
                                class_boosts=class_boosts,
                                enable_mask=enable_mask,
                            )
                            if not res["face_ok"]:
                                skipped_count += 1
                                rows.append({"No": i, "ファイル": disp_name, "判定": "顔未検出スキップ"})
                            else:
                                valid_count += 1
                                pid = res["pred_id"]
                                class_counts[pid] = class_counts.get(pid, 0) + 1
                                cal_p = res["cal_probs"]
                                rows.append(
                                    {
                                        "No": i,
                                        "ファイル": disp_name,
                                        "判定": CLASS_SHORT_LABELS[pid],
                                        "Conf": round(res["pred_conf"], 2),
                                        "正常": round(float(cal_p[0]), 2),
                                        "高血糖": round(float(cal_p[1]), 2),
                                        "低血糖": round(float(cal_p[2]), 2),
                                    }
                                )
                        prog.progress(i / len(img_files))

                    elapsed = time.time() - t0
                    st.markdown("### 一括集計結果")
                    st.text(
                        f"[集計] 有効判定: {valid_count} 枚 / 顔未検出スキップ: {skipped_count} 枚 "
                        f"| 正常: {class_counts[0]} 枚 / 高血糖: {class_counts[1]} 枚 / 低血糖: {class_counts[2]} 枚 "
                        f"({elapsed:.1f}s)"
                    )
                    c0, c1, c2, c3 = st.columns(4)
                    c0.metric("正常", f"{class_counts[0]} 枚")
                    c1.metric("高血糖", f"{class_counts[1]} 枚")
                    c2.metric("低血糖", f"{class_counts[2]} 枚")
                    c3.metric("未検出スキップ", f"{skipped_count} 枚")
                    st.dataframe(rows, use_container_width=True)

    with tab_camera:
        cam_photo = st.camera_input("カメラで撮影（独立単発判定）")
        if cam_photo is not None:
            img_bgr = decode_bytes_to_bgr_exif(cam_photo.getvalue())
            if img_bgr is None:
                st.error("カメラ画像の読み込みに失敗しました。")
            else:
                res = predict_single_bgr(
                    img_bgr=img_bgr,
                    model=model,
                    device_str=device_str,
                    img_size=img_size,
                    extractor=extractor,
                    temperature=temp,
                    class_boosts=class_boosts,
                    enable_mask=enable_mask,
                )
                render_prediction_card("カメラ単発判定結果", res)


if __name__ == "__main__":
    main()