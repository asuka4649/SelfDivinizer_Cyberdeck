#!/usr/bin/env python3
"""
swapper.py — the face swap, kept separate from the ritual shell.

Two asymmetric halves, mirroring the workflow diagram:

    the user    detected live, every session, by SCRFD
    the deity   annotated by hand, once, offline (see annotate.py)

The deity side is never detected at runtime. Detectors are trained on
photographs and fail on painted, carved, three-eyed and wrathful faces —
which is to say, on exactly the images that matter here. Annotating by
hand removes that failure mode and halves the work done per session.

Setup:
    pip install insightface onnxruntime
    put inswapper_128.onnx in ./models/

The detector and recognition models download themselves on first run.
"""

import json
import os

import cv2
import numpy as np

MODEL_PATH = os.path.join("models", "inswapper_128.onnx")
LANDMARKS_PATH = os.path.join("deities", "landmarks.json")

# The five points, in the order every ArcFace-derived model expects.
# "Left" means left as you look at the picture.
POINT_NAMES = ("left eye", "right eye", "nose tip",
               "left mouth corner", "right mouth corner")

_app = None
_swapper = None
_landmarks = None
_ready = None
_reason = ""


# ------------------------------------------------------------------ load
def _load_landmarks():
    global _landmarks
    if _landmarks is None:
        if os.path.exists(LANDMARKS_PATH):
            with open(LANDMARKS_PATH, "r", encoding="utf-8") as fh:
                _landmarks = json.load(fh)
        else:
            _landmarks = {}
    return _landmarks


def preload():
    """Load the models. Slow — ten to thirty seconds the first time, and it
    downloads a few hundred megabytes on the very first run. Call it once at
    startup, not in the middle of a session."""
    global _app, _swapper, _ready, _reason
    if _ready is not None:
        return _ready

    try:
        import insightface
        from insightface.app import FaceAnalysis
    except ImportError:
        _ready, _reason = False, "insightface is not installed"
        return False

    if not os.path.exists(MODEL_PATH):
        _ready, _reason = False, f"{MODEL_PATH} not found"
        return False

    providers = ["CPUExecutionProvider"]
    try:
        # detection + recognition only; the age, gender and 3D-landmark
        # modules are dead weight for this.
        _app = FaceAnalysis(name="buffalo_l",
                            allowed_modules=["detection", "recognition"],
                            providers=providers)
        _app.prepare(ctx_id=0, det_size=(640, 640))
        _swapper = insightface.model_zoo.get_model(MODEL_PATH,
                                                   providers=providers)
    except Exception as exc:
        _ready, _reason = False, f"could not load models: {exc}"
        return False

    _load_landmarks()
    _ready, _reason = True, ""
    return True


def available():
    return bool(_ready)


def reason():
    return _reason


def annotated(deity_key):
    return deity_key in _load_landmarks()


# ------------------------------------------------------------------ swap
def _deity_face(deity_key, image_size):
    """Build a Face from the landmarks you marked by hand.

    INSwapper only reads `kps` off the target face — it uses those five
    points to align, replace, and warp back. So no detector is involved on
    the deity side at any stage."""
    from insightface.app.common import Face

    entry = _load_landmarks().get(deity_key)
    if entry is None:
        return None

    pts = np.array(entry["kps"], dtype=np.float32)
    if entry.get("size", image_size) != image_size:
        pts = pts * (float(image_size) / float(entry["size"]))

    pad = 0.35 * float(np.linalg.norm(pts[1] - pts[0]) + 1e-3)
    bbox = np.array([pts[:, 0].min() - pad, pts[:, 1].min() - pad,
                     pts[:, 0].max() + pad, pts[:, 1].max() + pad],
                    dtype=np.float32)
    return Face(kps=pts, bbox=bbox, det_score=1.0)


def user_face(frame_bgr):
    """Detect the person. Returns the largest face, or None.

    None is not an error condition — it means the capture did not happen.
    The ritual shell treats that as a non-event, not as a failed attempt."""
    if not _ready:
        return None
    faces = _app.get(frame_bgr)
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def swap_onto(frame_bgr, deity_bgr, deity_key):
    """Put the person's face where the deity's face is.

    Returns None if no face was found in the frame, or if this deity has
    not been annotated yet."""
    if not _ready:
        return None

    src = user_face(frame_bgr)
    if src is None:
        return None

    dst = _deity_face(deity_key, deity_bgr.shape[0])
    if dst is None:
        print(f"[swapper] '{deity_key}' has no landmarks — run annotate.py")
        return None

    return _swapper.get(deity_bgr.copy(), dst, src, paste_back=True)
