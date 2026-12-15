#!/usr/bin/env python3
"""
preview.py — take one frame, then tune the composite until it looks right.

Nothing is saved. The settings are printed when you quit, ready to paste
into transform.py.

    python preview.py

    space    capture a frame (or recapture)
    tab      cycle deity
    1 2 3 4  what to show: composite / warped deity / your aligned face /
             the deity untouched
    5 6      diagnostics: the structure being added / the blend region
    q        print the settings and quit

Tuning, each pair is lower / higher:

    a d      WARP      0 is the deity untouched, 1 is your proportions
    w s      OPACITY   how strongly your face shows through
    o p      STYLIZE   render your face as paint before placing it
    t y      STRUCTURE your facial form as light and shadow
    e r      MASK      size of the blended region
    f g      FEATHER   softness of its edge
    c v      COLOUR    how far your skin is pulled toward the deity's
    z x      LINE      draw both as line work instead of blending tone
    b n      FLATTEN   lay the deity's colour flat, as pigment
"""

import glob
import json
import os

import cv2
import numpy as np

import transform as T

DEITY_DIR = "deities"
LANDMARKS = os.path.join(DEITY_DIR, "landmarks.json")
SIZE = 800
EXTS = (".jpg", ".jpeg", ".png", ".webp")
FONT = cv2.FONT_HERSHEY_DUPLEX


def center_square(img, size):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size))


def load_deities():
    if not os.path.exists(LANDMARKS):
        print(f"{LANDMARKS} not found — run annotate.py first.")
        return []
    with open(LANDMARKS, "r", encoding="utf-8") as fh:
        marks = json.load(fh)
    out = []
    for p in sorted(glob.glob(os.path.join(DEITY_DIR, "*"))):
        if os.path.splitext(p)[1].lower() not in EXTS:
            continue
        name = os.path.splitext(os.path.basename(p))[0].lower()
        if name not in marks:
            continue
        img = cv2.imread(p)
        if img is None:
            continue
        kps = np.array(marks[name]["kps"], np.float32)
        if marks[name].get("size", SIZE) != SIZE:
            kps = kps * (SIZE / float(marks[name]["size"]))
        out.append((name, center_square(img, SIZE), kps))
    return out


def bar(img, lines):
    h = 26 * len(lines) + 14
    cv2.rectangle(img, (0, SIZE - h), (SIZE, SIZE), (0, 0, 0), -1)
    for i, (text, colour) in enumerate(lines):
        cv2.putText(img, text, (16, SIZE - h + 24 + i * 26),
                    FONT, 0.5, colour, 1, cv2.LINE_AA)
    return img


def main():
    deities = load_deities()
    if not deities:
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No camera.")
        return
    cv2.namedWindow("preview", cv2.WINDOW_AUTOSIZE)

    p = {"warp": T.WARP, "opacity": T.OPACITY, "mask": T.MASK_SCALE,
         "feather": T.FEATHER, "colour": T.COLOUR, "structure": T.STRUCTURE,
         "line": T.LINE, "flatten": float(T.FLATTEN), "stylize": T.STYLIZE}
    which = 0
    view = 1
    frame = None
    kps = None
    panels = None
    dirty = False

    def rebuild():
        name, deity, dkps = deities[which]
        r = T.compose(frame, deity, dkps, kps,
                      p["warp"], p["opacity"], p["mask"],
                      p["feather"], p["colour"], p["structure"],
                      p["line"], int(round(p["flatten"])), p["stylize"])
        return r

    while True:
        if frame is None:
            ok, live = cap.read()
            if not ok:
                break
            show = center_square(cv2.flip(live, 1), SIZE)
            bar(show, [("space to capture      tab changes deity      q quits",
                        (235, 235, 235)),
                       (f"deity: {deities[which][0]}", (150, 150, 150))])
        else:
            if dirty or panels is None:
                panels = rebuild()
                dirty = False
            if panels is None:
                show = np.zeros((SIZE, SIZE, 3), np.uint8)
                bar(show, [("No face found in that frame. Space to retry.",
                            (120, 140, 240))])
            else:
                comp, warped, aligned, dbg = panels
                det = np.clip(dbg["detail"] * 2.0 + 128, 0, 255).astype(np.uint8)
                det = cv2.cvtColor(det, cv2.COLOR_GRAY2BGR)
                msk = cv2.cvtColor((dbg["mask"] * 255).astype(np.uint8),
                                   cv2.COLOR_GRAY2BGR)
                name = deities[which][0]
                show = [comp, warped, aligned, deities[which][1],
                        det, msk][view - 1].copy()
                label = ["composite", "deity, warped to your measure",
                         "your face, aligned", "deity, untouched",
                         "structure being added", "blend region"][view - 1]
                bar(show, [
                    (f"{name}   [{view}] {label}", (235, 235, 235)),
                    (f"WARP {p['warp']:.2f}   STYLIZE {p['stylize']:.2f}   "
                     f"OPACITY {p['opacity']:.2f}", (150, 200, 245)),
                    (f"STRUCTURE {p['structure']:.2f}   LINE {p['line']:.2f}   "
                     f"FLATTEN {int(round(p['flatten']))}", (170, 235, 190)),
                    (f"MASK {p['mask']:.2f}   FEATHER {p['feather']:.2f}   "
                     f"COLOUR {p['colour']:.2f}", (150, 200, 245)),

                    ("a/d o/p w/s t/y z/x b/n e/r f/g c/v   space   q",
                     (120, 120, 120)),
                ])

        cv2.imshow("preview", show)
        k = cv2.waitKey(16) & 0xFF
        if k == 255:
            continue

        if k == ord("q") or k == 27:
            break
        elif k == 32:
            ok, live = cap.read()
            if ok:
                frame = center_square(cv2.flip(live, 1), SIZE)
                kps = T.detect_user_kps(frame)
                if kps is None:
                    print("no face found — try again, facing the camera")
                else:
                    def ratio(k):
                        k = np.asarray(k, np.float32)
                        i = np.linalg.norm(k[1] - k[0])
                        return float(np.linalg.norm(
                            (k[3] + k[4]) / 2 - (k[0] + k[1]) / 2) / i), float(i)
                    ur, ui = ratio(kps)
                    dr, di = ratio(deities[which][2])
                    print(f"  you:   eye-to-eye {ui:.0f}px   proportion {ur:.2f}")
                    print(f"  deity: eye-to-eye {di:.0f}px   proportion {dr:.2f}")
                dirty = True
        elif k == 9:
            which = (which + 1) % len(deities)
            dirty = True
        elif k in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6")):
            view = k - ord("0")
        else:
            step = {ord("a"): ("warp", -0.05), ord("d"): ("warp", 0.05),
                    ord("t"): ("structure", -0.05), ord("y"): ("structure", 0.05),
                    ord("z"): ("line", -0.05), ord("x"): ("line", 0.05),
                    ord("o"): ("stylize", -0.05), ord("p"): ("stylize", 0.05),
                    ord("b"): ("flatten", -1.0), ord("n"): ("flatten", 1.0),
                    ord("w"): ("opacity", 0.05), ord("s"): ("opacity", -0.05),
                    ord("e"): ("mask", -0.05), ord("r"): ("mask", 0.05),
                    ord("f"): ("feather", -0.05), ord("g"): ("feather", 0.05),
                    ord("c"): ("colour", -0.05), ord("v"): ("colour", 0.05)}
            if k in step:
                key, dv = step[k]
                hi = 12.0 if key == "flatten" else (
                    2.0 if key in ("mask", "structure") else 1.0)
                p[key] = float(np.clip(p[key] + dv, 0.0, hi))
                dirty = True

    cap.release()
    cv2.destroyAllWindows()
    print("\nPaste these into transform.py:\n")
    print(f"WARP = {p['warp']:.2f}")
    print(f"STYLIZE = {p['stylize']:.2f}")
    print(f"STRUCTURE = {p['structure']:.2f}")
    print(f"OPACITY = {p['opacity']:.2f}")
    print(f"MASK_SCALE = {p['mask']:.2f}")
    print(f"FEATHER = {p['feather']:.2f}")
    print(f"COLOUR = {p['colour']:.2f}")
    print(f"LINE = {p['line']:.2f}")
    print(f"FLATTEN = {int(round(p['flatten']))}")


if __name__ == "__main__":
    main()
