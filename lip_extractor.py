"""
Stage 1 — Lip Region Extraction
Uses MediaPipe FaceMesh for facial landmark detection.
Falls back to dlib 68-point predictor if MediaPipe fails.
"""

import cv2
import numpy as np
from typing import Optional

# Lazy imports — optional deps
_mp_face_mesh = None
_dlib_detector = None
_dlib_predictor = None


def _get_mediapipe():
    global _mp_face_mesh
    if _mp_face_mesh is None:
        import mediapipe as mp
        _mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
        )
    return _mp_face_mesh


# MediaPipe lip landmark indices (outer + inner lips)
MP_LIP_LANDMARKS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
]


def get_lip_bbox(
    frame_rgb: np.ndarray,
    pad_scale: float = 0.35,
) -> Optional[tuple]:
    """
    Returns (x1, y1, x2, y2) bounding box around lips, or None.
    pad_scale: fractional padding around the tight lip bbox.
    """
    h, w = frame_rgb.shape[:2]
    fm = _get_mediapipe()
    results = fm.process(frame_rgb)
    if not results.multi_face_landmarks:
        return None

    lms = results.multi_face_landmarks[0].landmark
    xs = [lms[i].x * w for i in MP_LIP_LANDMARKS]
    ys = [lms[i].y * h for i in MP_LIP_LANDMARKS]

    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)

    bw, bh = x2 - x1, y2 - y1
    pad_x = bw * pad_scale
    pad_y = bh * pad_scale

    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(w, int(x2 + pad_x))
    y2 = min(h, int(y2 + pad_y))
    return x1, y1, x2, y2


def extract_lip_sequence(
    video_path: str,
    num_frames: int = 16,
    lip_size: int = 96,
) -> np.ndarray:
    """
    Returns grayscale lip crops: shape (T, 1, lip_size, lip_size).
    Falls back to center-crop when detection fails.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, num_frames, dtype=int)

    sequence = []
    prev_bbox = None

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok:
            crop = np.zeros((lip_size, lip_size), dtype=np.float32)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            bbox = get_lip_bbox(rgb)

            if bbox is None and prev_bbox is not None:
                bbox = prev_bbox          # temporal smoothing — reuse last good bbox

            if bbox is not None:
                x1, y1, x2, y2 = bbox
                prev_bbox = bbox
                lip = bgr[y1:y2, x1:x2]
            else:
                # Centre-crop fallback: assume lips in middle-lower half
                h, w = bgr.shape[:2]
                lip = bgr[int(h * 0.55):int(h * 0.85), int(w * 0.2):int(w * 0.8)]

            gray = cv2.cvtColor(lip, cv2.COLOR_BGR2GRAY)
            crop = cv2.resize(gray, (lip_size, lip_size)).astype(np.float32) / 255.0

        sequence.append(crop)

    cap.release()
    arr = np.stack(sequence)[:, np.newaxis]   # (T, 1, H, W)
    return arr


# ------------------------------------------------------------------ #
#  Audio-video temporal alignment utility
# ------------------------------------------------------------------ #
def align_timestamps(
    video_fps: float,
    audio_sr: int,
    clip_duration_sec: float,
    target_fps: float = 10.0,
) -> dict:
    """
    Returns index mappings so that video frame i aligns with audio
    chunk i (1-second windows).

    Returns {
        "video_indices": [...],  # sampled frame indices
        "audio_starts":  [...],  # sample-start for each audio chunk
    }
    """
    n_frames = int(clip_duration_sec * target_fps)
    n_audio_chunks = int(clip_duration_sec)     # 1 chunk per second

    video_indices = [
        int(i * (video_fps / target_fps)) for i in range(n_frames)
    ]
    audio_starts = [
        int(i * audio_sr) for i in range(n_audio_chunks)
    ]
    return {"video_indices": video_indices, "audio_starts": audio_starts}
