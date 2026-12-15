#!/usr/bin/env python3
"""
recrop.py — tighten the crop on each deity, keeping the landmarks.

Reads the points you marked with annotate.py, proposes a square crop that
brings each face up to a workable size, and lets you nudge it. On accept it
writes the cropped image and rewrites the landmarks into the new frame, so
nothing has to be marked again.

Originals are copied to ./deities_original before anything is overwritten.

    python recrop.py

Keys:
    w a s d    move the box
    k / j      bigger / smaller box
    r          back to the proposed box
    n          accept, write, next
    s          skip this one, leave it as it is
    q          save what has been done and quit

The number in the bar is eye-to-eye distance after cropping. Aim for 100 or
more. Below about 50 the face is too small for a swap to read.
"""

import glob
import json
import os
import shutil

import cv2
import numpy as np

DEITY_DIR = "deities"
BACKUP_DIR = "deities_original"
LANDMARKS = os.path.join(DEITY_DIR, "landmarks.json")
SIZE = 800                 # must match SIZE in deck.py
TARGET_IOD = 110           # eye-to-eye pixels aimed for after cropping
EXTS = (".jpg", ".jpeg", ".png", ".webp")
FONT = cv2.FONT_HERSHEY_DUPLEX


def center_square(img, size):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size))


def iod_of(kps):
    return float(np.linalg.norm(np.array(kps[1]) - np.array(kps[0])))


def propose(kps):
    """A square centred between the eyes and the mouth, sized so the eyes
    end up TARGET_IOD apart once the crop is resized back to SIZE."""
    pts = np.array(kps, dtype=np.float32)
    eyes = pts[:2].mean(axis=0)
    mouth = pts[3:].mean(axis=0)
    centre = eyes * 0.62 + mouth * 0.38          # a little above the mouth
    side = iod_of(kps) * SIZE / float(TARGET_IOD)
    return float(centre[0]), float(centre[1]), float(side)


def transform(kps, cx, cy, side):
    ox, oy = cx - side / 2.0, cy - side / 2.0
    k = SIZE / side
    return [[(p[0] - ox) * k, (p[1] - oy) * k] for p in kps]


def crop_from_original(raw, cx, cy, side):
    """Crop at full resolution. The box is given in the 800-space that the
    landmarks live in, so map it back through the centre-square first."""
    h, w = raw.shape[:2]
    s = min(h, w)
    x0, y0 = (w - s) // 2, (h - s) // 2
    m = s / float(SIZE)

    ocx, ocy, oside = x0 + cx * m, y0 + cy * m, side * m
    pad = int(oside)
    padded = cv2.copyMakeBorder(raw, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    left = int(round(ocx - oside / 2.0)) + pad
    top = int(round(ocy - oside / 2.0)) + pad
    n = max(8, int(round(oside)))
    patch = padded[top:top + n, left:left + n]
    if patch.shape[0] != n or patch.shape[1] != n:
        return None
    return cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def draw(disp, kps, cx, cy, side, name):
    view = (disp.astype(np.float32) * 0.32).astype(np.uint8)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x1, y1 = int(x0 + side), int(y0 + side)
    a, b = max(0, x0), max(0, y0)
    c, d = min(SIZE, x1), min(SIZE, y1)
    if c > a and d > b:
        view[b:d, a:c] = disp[b:d, a:c]
    cv2.rectangle(view, (x0, y0), (x1, y1), (235, 235, 235), 2)

    for (px, py) in kps:
        cv2.circle(view, (int(px), int(py)), 5, (90, 200, 255), -1, cv2.LINE_AA)

    new_iod = iod_of(kps) * SIZE / side
    bar = SIZE - 60
    cv2.rectangle(view, (0, bar), (SIZE, SIZE), (0, 0, 0), -1)
    colour = (140, 235, 170) if new_iod >= 90 else (
        (120, 200, 245) if new_iod >= 60 else (110, 130, 240))
    cv2.putText(view, f"{name}    eye-to-eye after crop: {new_iod:.0f}",
                (18, bar + 26), FONT, 0.6, colour, 1, cv2.LINE_AA)
    cv2.putText(view, "wasd move    k/j size    r reset    n accept    s skip    q quit",
                (18, bar + 48), FONT, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    return view


def main():
    if not os.path.exists(LANDMARKS):
        print(f"{LANDMARKS} not found — run annotate.py first.")
        return
    with open(LANDMARKS, "r", encoding="utf-8") as fh:
        marks = json.load(fh)

    os.makedirs(BACKUP_DIR, exist_ok=True)
    paths = sorted(p for p in glob.glob(os.path.join(DEITY_DIR, "*"))
                   if os.path.splitext(p)[1].lower() in EXTS)

    cv2.namedWindow("recrop", cv2.WINDOW_AUTOSIZE)
    quit_now = False

    for path in paths:
        if quit_now:
            break
        name = os.path.splitext(os.path.basename(path))[0].lower()
        if name not in marks:
            print(f"{name}: no landmarks, skipping")
            continue

        raw = cv2.imread(path)
        if raw is None:
            continue
        disp = center_square(raw, SIZE)
        kps = marks[name]["kps"]
        cx, cy, side = propose(kps)
        print(f"\n{name}: eye-to-eye now {iod_of(kps):.0f}")

        while True:
            cv2.imshow("recrop", draw(disp, kps, cx, cy, side, name))
            k = cv2.waitKey(20) & 0xFF
            step = max(2.0, side * 0.02)
            if k == ord("w"):
                cy -= step
            elif k == ord("s") and False:
                pass
            elif k == ord("a"):
                cx -= step
            elif k == ord("d"):
                cx += step
            elif k == ord("k"):
                side = min(SIZE * 2.5, side * 1.04)
            elif k == ord("j"):
                side = max(40.0, side * 0.96)
            elif k == ord("r"):
                cx, cy, side = propose(kps)
            elif k == ord("x"):
                cy += step                      # 's' is taken by skip
            elif k == ord("s"):
                print("  skipped")
                break
            elif k in (ord("n"), 13, 32):
                out = crop_from_original(raw, cx, cy, side)
                if out is None:
                    print("  crop fell outside the image, adjust and retry")
                    continue
                backup = os.path.join(BACKUP_DIR, os.path.basename(path))
                if not os.path.exists(backup):
                    shutil.copy2(path, backup)
                cv2.imwrite(os.path.join(DEITY_DIR, name + ".jpg"),
                            out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not path.lower().endswith(".jpg"):
                    os.remove(path)
                marks[name] = {"kps": transform(kps, cx, cy, side), "size": SIZE}
                print(f"  written, eye-to-eye now {iod_of(marks[name]['kps']):.0f}")
                break
            elif k in (ord("q"), 27):
                quit_now = True
                break

    cv2.destroyAllWindows()
    with open(LANDMARKS, "w", encoding="utf-8") as fh:
        json.dump(marks, fh, indent=2)
    print(f"\nlandmarks.json updated. Originals kept in {BACKUP_DIR}/")


if __name__ == "__main__":
    main()
