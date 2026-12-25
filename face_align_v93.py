# -*- coding: utf-8 -*-
"""
IDDM V93 Step 2: 学習・推論共通の顔アラインメント & ソフト色恒常性モジュール
- 両目基準 (index 33, 263) の 2D Similarity Transform でズーム倍率・傾きを吸収
- 顔ポリゴン内部のソフト Gray-World で極端な照明色被りを緩和（alpha=0.5）
"""

import cv2
import numpy as np

EYE_OUTER_LEFT_IDX = 33
EYE_OUTER_RIGHT_IDX = 263


def apply_soft_gray_world_wb(
    img_bgr: np.ndarray,
    alpha: float = 0.5,
    bg_gray: int = 128,
) -> np.ndarray:
    """背景(bg_gray付近)を除いた顔領域のR/G/B平均で弱めの色恒常性補正をかける。"""
    if img_bgr is None or img_bgr.size == 0 or alpha <= 0.0:
        return img_bgr
    arr = img_bgr.astype(np.float32)
    b_ch, g_ch, r_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    near_bg = (
        (np.abs(b_ch - bg_gray) < 4.0)
        & (np.abs(g_ch - bg_gray) < 4.0)
        & (np.abs(r_ch - bg_gray) < 4.0)
    )
    valid = ~near_bg
    if int(valid.sum()) < 64:
        valid = np.ones(arr.shape[:2], dtype=bool)

    mb, mg, mr = float(b_ch[valid].mean()), float(g_ch[valid].mean()), float(r_ch[valid].mean())
    if min(mb, mg, mr) < 1.0:
        return img_bgr

    target = (mb + mg + mr) / 3.0
    gb = 1.0 + alpha * (float(np.clip(target / mb, 0.70, 1.45)) - 1.0)
    gg = 1.0 + alpha * (float(np.clip(target / mg, 0.70, 1.45)) - 1.0)
    gr = 1.0 + alpha * (float(np.clip(target / mr, 0.70, 1.45)) - 1.0)

    out = arr.copy()
    out[:, :, 0] = b_ch * gb
    out[:, :, 1] = g_ch * gg
    out[:, :, 2] = r_ch * gr
    return np.clip(out, 0, 255).astype(np.uint8)


def align_and_cut_face_by_eyes(
    img_bgr: np.ndarray,
    lms,
    poly_pts: np.ndarray | None = None,
    out_size: int = 224,
    eye_dist_ratio: float = 0.36,
    eye_y_ratio: float = 0.38,
    bg_gray: int = 128,
    wb_alpha: float = 0.5,
) -> np.ndarray | None:
    """
    MediaPipe FaceLandmarker のランドマーク (33, 263) を基準に
    両目を水平・一定間隔に揃えて out_size x out_size で切り出す。
    """
    if img_bgr is None or lms is None or len(lms) <= max(EYE_OUTER_LEFT_IDX, EYE_OUTER_RIGHT_IDX):
        return None

    h, w = img_bgr.shape[:2]
    l_pt = np.array([lms[EYE_OUTER_LEFT_IDX].x * w, lms[EYE_OUTER_LEFT_IDX].y * h], dtype=np.float32)
    r_pt = np.array([lms[EYE_OUTER_RIGHT_IDX].x * w, lms[EYE_OUTER_RIGHT_IDX].y * h], dtype=np.float32)

    dx = float(r_pt[0] - l_pt[0])
    dy = float(r_pt[1] - l_pt[1])
    cur_dist = float(np.hypot(dx, dy))
    if cur_dist < 8.0:
        return None

    # 回転角（両目を水平にする）とスケール
    angle_deg = float(np.degrees(np.arctan2(dy, dx)))
    target_dist = out_size * eye_dist_ratio
    scale = target_dist / cur_dist

    eye_mid = 0.5 * (l_pt + r_pt)
    M = cv2.getRotationMatrix2D((float(eye_mid[0]), float(eye_mid[1])), angle_deg, scale)
    # 平行移動：両目中点を (out_size * 0.5, out_size * eye_y_ratio) へ
    M[0, 2] += (out_size * 0.5) - float(eye_mid[0])
    M[1, 2] += (out_size * eye_y_ratio) - float(eye_mid[1])

    warped = cv2.warpAffine(
        img_bgr,
        M,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(bg_gray, bg_gray, bg_gray),
    )

    if poly_pts is not None and len(poly_pts) >= 3:
        pts_h = np.hstack([poly_pts.astype(np.float32), np.ones((len(poly_pts), 1), dtype=np.float32)])
        warped_poly = (M @ pts_h.T).T
        mask = np.zeros((out_size, out_size), dtype=np.float32)
        cv2.fillPoly(mask, [np.round(warped_poly).astype(np.int32).reshape((-1, 1, 2))], 1.0)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)[:, :, np.newaxis]
        bg = np.full_like(warped, bg_gray, dtype=np.uint8)
        warped = np.clip(warped.astype(np.float32) * mask + bg.astype(np.float32) * (1.0 - mask), 0, 255).astype(np.uint8)

    if wb_alpha > 0.0:
        warped = apply_soft_gray_world_wb(warped, alpha=wb_alpha, bg_gray=bg_gray)

    return warped