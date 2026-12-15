#!/usr/bin/env python3
"""
annotate.py — mark the five landmarks on each deity, once.

Run this before deck.py. It walks through every image in ./deities and asks
you to click five points on each. The result is saved to
./deities/landmarks.json, which the deck reads at runtime.

This is the "prepared once, off the deck" lane of the workflow, done by
hand. It exists because face detectors are trained on photographs and fail
on painted and carved faces — so you are the detector for the deity side,
once, carefully, instead of a model guessing badly every session.

    python annotate.py

Click, in this order:

    1  left eye            2  right eye
    3  nose tip
    4  left mouth corner   5  right mouth corner

"Left" means left as you look at the picture — so the deity's own right.
For a face turned away, or one eye hidden, put the point where the feature
would be. The alignment tolerates a good guess better than a missing point.

Keys:
    u    undo the last point
    r    start this image again
    n    accept and go to the next image
    s    skip this image, leave it unannotated
    q    save everything and quit
"""

import glob
import json
import os

import cv2
import numpy as np

DEITY_DIR = "deities"
OUT_PATH = os.path.join(DEITY_DIR, "landmarks.json")
SIZE = 800                     # must match SIZE in deck.py
EXTS = (".jpg", ".jpeg", ".png", ".webp")

POINTS = ("left eye", "right eye", "nose tip",
          "left mouth corner", "right mouth corner")
COLOURS = ((90, 200, 255), (90, 200, 255), (120, 255, 160),
           (200, 160, 255), (200, 160, 255))
FONT = cv2.FONT_HERSHEY_DUPLEX

# Where ArcFace expects those five points to land in a 112x112 crop.
ARCFACE_DST = np.array([[38.2946, 51.6963],
                        [73.5318, 51.5014],
                        [56.0252, 71.7366],
                        [41.5493, 92.3655],
                        [70.7299, 92.2041]], dtype=np.float32)


def center_square(img, size):
    """Same crop deck.py applies, so the coordinates agree."""
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size))


def aligned_preview(img, kps, size=160):
    """What the swapper will actually see. If this looks like a face, your
    points are good. If it looks sheared or upside down, they are not."""
    dst = ARCFACE_DST * (size / 112.0)
    src = np.array(kps, dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(img, M, (size, size), borderValue=0)


def draw(img, kps):
    view = img.copy()
    for i, (x, y) in enumerate(kps):
        p = (int(x), int(y))
        cv2.circle(view, p, 9, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(view, p, 7, COLOURS[i], -1, cv2.LINE_AA)
        cv2.putText(view, str(i + 1), (p[0] + 12, p[1] - 8),
                    FONT, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, str(i + 1), (p[0] + 12, p[1] - 8),
                    FONT, 0.6, COLOURS[i], 1, cv2.LINE_AA)

    bar = view.shape[0] - 64
    cv2.rectangle(view, (0, bar), (view.shape[1], view.shape[0]),
                  (0, 0, 0), -1)
    if len(kps) < 5:
        msg = f"click {len(kps) + 1} of 5:  {POINTS[len(kps)]}"
        col = (235, 235, 235)
    else:
        msg = "n  next     r  redo     u  undo     q  save and quit"
        col = (140, 235, 170)
    cv2.putText(view, msg, (18, bar + 40), FONT, 0.7, col, 1, cv2.LINE_AA)

    if len(kps) == 5:
        prev = aligned_preview(img, kps)
        if prev is not None:
            h = prev.shape[0]
            view[12:12 + h, view.shape[1] - h - 12:view.shape[1] - 12] = prev
            cv2.rectangle(view, (view.shape[1] - h - 12, 12),
                          (view.shape[1] - 12, 12 + h), (235, 235, 235), 1)
    return view


def main():
    paths = sorted(p for p in glob.glob(os.path.join(DEITY_DIR, "*"))
                   if os.path.splitext(p)[1].lower() in EXTS)
    if not paths:
        print(f"No images found in {DEITY_DIR}/")
        return

    saved = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as fh:
            saved = json.load(fh)
        print(f"{len(saved)} already annotated; those are pre-loaded.")

    state = {"kps": []}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(state["kps"]) < 5:
            state["kps"].append([float(x), float(y)])

    cv2.namedWindow("annotate", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("annotate", on_mouse)

    quit_now = False
    for path in paths:
        if quit_now:
            break
        key_name = os.path.splitext(os.path.basename(path))[0].lower()
        raw = cv2.imread(path)
        if raw is None:
            print(f"skipping unreadable {path}")
            continue
        img = center_square(raw, SIZE)

        prior = saved.get(key_name)
        state["kps"] = list(prior["kps"]) if prior else []
        print(f"\n{key_name}" + ("   (already done — edit or press n)" if prior else ""))

        while True:
            cv2.imshow("annotate", draw(img, state["kps"]))
            k = cv2.waitKey(20) & 0xFF
            if k == ord("u") and state["kps"]:
                state["kps"].pop()
            elif k == ord("r"):
                state["kps"] = []
            elif k == ord("s"):
                saved.pop(key_name, None)
                break
            elif k in (ord("n"), 13, 32) and len(state["kps"]) == 5:
                saved[key_name] = {"kps": state["kps"], "size": SIZE}
                print(f"  saved 5 points for {key_name}")
                break
            elif k in (ord("q"), 27):
                if len(state["kps"]) == 5:
                    saved[key_name] = {"kps": state["kps"], "size": SIZE}
                quit_now = True
                break

    cv2.destroyAllWindows()
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(saved, fh, indent=2)
    print(f"\nWrote {len(saved)} entries to {OUT_PATH}")
    missing = [os.path.splitext(os.path.basename(p))[0].lower()
               for p in paths
               if os.path.splitext(os.path.basename(p))[0].lower() not in saved]
    if missing:
        print("Still unannotated: " + ", ".join(missing))


if __name__ == "__main__":
    main()
