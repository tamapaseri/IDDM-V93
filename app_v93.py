# -*- coding: utf-8 -*-
"""
IDDM 血糖値3クラス分類 Streamlit アプリ
- MediaPipe 顔輪郭ポリゴンマスク（外周128・CLAHEなし・色味保持）
- 顔未検出時はスキップ（Fallback切替可）
- 閾値: <70 低血糖(2), 70-299 正常(0), >=300 高血糖(1)
"""

import io
from pathlib import Path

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
except Exception:
    mp = None

# ---------------------------------------------------------------------------
# パス・定数設定
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "results_v86_class" / "mobilenetv3_v86_classification_best.pth"
DEFAULT_YUNET_ONNX = BASE_DIR / "face_detection_yunet_2023mar.onnx"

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


# ---------------------------------------------------------------------------
# 顔輪郭ポリゴン抽出器（MediaPipe 優先 + YuNet / Haar フォールバック）
# ---------------------------------------------------------------------------
class FacePolygonExtractor:
    def __init__(self, yunet_path: Path | None = None):
        self.face_mesh = None
        self.yunet = None
        self.haar = None

        if mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            try:
                self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=False,
                    min_detection_confidence=0.35,
                )
            except Exception:
                self.face_mesh = None

        if yunet_path is not None and yunet_path.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    model=str(yunet_path),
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
        if self.face_mesh is not None:
            return "MP_FaceOval_Polygon"
        if self.yunet is not None:
            return "Face_ROI_YuNet"
        return "Face_ROI_Haar"

    def extract_polygon_and_bbox(
        self, img_bgr: np.ndarray
    ) -> tuple[bool, np.ndarray | None, tuple[int, int, int, int] | None]:
        h, w = img_bgr.shape[:2]
        if h < 16 or w < 16:
            return False, None, None

        if self.face_mesh is not None:
            try:
                max_side = 1024
                scale = 1.0
                if max(h, w) > max_side:
                    scale = max_side / float(max(h, w))
                    work_bgr = cv2.resize(
                        img_bgr,
                        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    work_bgr = img_bgr

                rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
                res = self.face_mesh.process(rgb)
                if res and res.multi_face_landmarks:
                    lms = res.multi_face_landmarks[0].landmark
                    pts = []
                    for idx in FACE_OVAL_ORDERED_INDICES:
                        if idx < len(lms):
                            px = float(lms[idx].x) * w
                            py = float(lms[idx].y) * h
                            pts.append([px, py])
                    if len(pts) >= 10:
                        poly = np.asarray(pts, dtype=np.float32)
                        x1 = max(0, int(np.floor(poly[:, 0].min())))
                        y1 = max(0, int(np.floor(poly[:, 1].min())))
                        x2 = min(w, int(np.ceil(poly[:, 0].max())))
                        y2 = min(h, int(np.ceil(poly[:, 1].max())))
                        if x2 > x1 + 8 and y2 > y1 + 8:
                            return True, poly, (x1, y1, x2 - x1, y2 - y1)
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
                    best = max(
                        faces, key=lambda f: max(0.0, float(f[2])) * max(0.0, float(f[3]))
                    )
                    fx = (float(best[0]) - pad_x) / scale
                    fy = (float(best[1]) - pad_y) / scale
                    fw = float(best[2]) / scale
                    fh = float(best[3]) / scale
                    if fw > 4.0 and fh > 4.0:
                        x1 = max(0, int(round(fx)))
                        y1 = max(0, int(round(fy)))
                        x2 = min(w, int(round(fx + fw)))
                        y2 = min(h, int(round(fy + fh)))
                        if x2 > x1 and y2 > y1:
                            return True, None, (x1, y1, x2 - x1, y2 - y1)
            except Exception:
                pass

        if self.haar is not None:
            try:
                max_side = 640
                scale = 1.0
                if max(h, w) > max_side:
                    scale = max_side / float(max(h, w))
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
                        return True, None, (int(x), int(y), int(fw), int(fh))
            except Exception:
                pass

        return False, None, None


# ---------------------------------------------------------------------------
# モデル定義・前処理・推論ヘルパー
# ---------------------------------------------------------------------------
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
    mask = np.zeros((rh, rw), dtype=np.float32)

    if poly_pts is not None and len(poly_pts) >= 3:
        shifted = poly_pts.copy()
        shifted[:, 0] -= float(x1)
        shifted[:, 1] -= float(y1)
        poly_int = np.round(shifted).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [poly_int], 1.0)
        blur_k = max(3, (min(rw, rh) // 64) | 1)
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
    else:
        center = (rw // 2, int(rh * 0.48))
        axes = (max(4, int(rw * 0.42)), max(4, int(rh * 0.46)))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        blur_k = max(5, (min(rw, rh) // 28) | 1)
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)

    mask_3ch = mask[:, :, np.newaxis]
    bg = np.full_like(roi, bg_gray, dtype=np.uint8)
    out = roi.astype(np.float32) * mask_3ch + bg.astype(np.float32) * (1.0 - mask_3ch)
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess_face_only_keep_color(
    img_bgr: np.ndarray,
    extractor: FacePolygonExtractor,
    enable_mask: bool = True,
    allow_fallback: bool = False,
) -> tuple[bool, np.ndarray, str]:
    h, w = img_bgr.shape[:2]
    found, poly_pts, bbox = extractor.extract_polygon_and_bbox(img_bgr)
    if found and bbox is not None:
        cut_bgr = cut_face_polygon_keep_color(
            img_bgr,
            poly_pts=poly_pts,
            bbox=bbox,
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
    cut_bgr = cut_face_polygon_keep_color(
        img_bgr,
        poly_pts=None,
        bbox=(x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
        bg_gray=128,
        enable_mask=enable_mask,
        pad_ratio=0.0,
    )
    return True, cut_bgr, "Fallback_Rect"


@st.cache_resource
def get_extractor() -> FacePolygonExtractor:
    return FacePolygonExtractor(DEFAULT_YUNET_ONNX)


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


# ---------------------------------------------------------------------------
# UI メイン
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="IDDM 血糖値3クラス分類", layout="wide")
    st.title("IDDM 血糖値3クラス分類（MediaPipe輪郭ポリゴン・閾値<70/70-299/>=300）")

    extractor = get_extractor()
    model, device_str, err_msg = load_trained_model(str(MODEL_PATH))

    with st.sidebar:
        st.header("推論・前処理設定")
        mp_status = "MediaPipe有効" if extractor.face_mesh is not None else "フォールバック検出器"
        st.caption(f"輪郭抽出: `{extractor.mode_label}` ({mp_status}) / Device: `{device_str}`")

        enable_mask = st.checkbox("顔輪郭ポリゴンで背景を除去（色味保持）", value=True)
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