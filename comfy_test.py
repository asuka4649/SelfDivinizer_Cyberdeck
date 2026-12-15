#!/usr/bin/env python3
"""
comfy_test.py — webcam straight through ComfyUI, nothing else involved.

Run this before touching deck.py. It proves the bridge works, and tells you
how long a swap actually takes, which decides whether SWAP_MIN_WAIT in the
deck is still a floor or has become a wait.

    python comfy_test.py            uses amida.jpg
    python comfy_test.py fugen.jpg  uses that one instead

    space   capture and swap
    q       quit
"""

import sys
import time

import cv2

import comfy

DEITY = sys.argv[1] if len(sys.argv) > 1 else "amida.jpg"
SIZE = 800


def center_square(img, size):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size))


def main():
    print(f"ComfyUI at {comfy.base()} ... ", end="", flush=True)
    if not comfy.reachable():
        print("not reachable.")
        print("Is ComfyUI running? If its address bar shows a different "
              "port, set PORT in comfy.py to match.")
        return
    print("yes")
    print(f"deity: {DEITY}   (must already be in ComfyUI's input folder)")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No camera.")
        return
    cv2.namedWindow("test", cv2.WINDOW_AUTOSIZE)
    result = None

    while True:
        if result is None:
            ok, live = cap.read()
            if not ok:
                break
            frame = center_square(cv2.flip(live, 1), SIZE)
            view = frame.copy()
            cv2.putText(view, "space to capture, q to quit", (20, SIZE - 24),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (235, 235, 235), 1,
                        cv2.LINE_AA)
            cv2.imshow("test", view)
        else:
            cv2.imshow("test", result)

        k = cv2.waitKey(16) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == 32:
            if result is not None:
                result = None
                continue
            ok, live = cap.read()
            if not ok:
                break
            shot = center_square(cv2.flip(live, 1), SIZE)
            print("swapping ... ", end="", flush=True)
            t0 = time.time()
            try:
                out = comfy.swap(shot, DEITY)
                print(f"{time.time() - t0:.1f}s")
                result = cv2.resize(out, (SIZE, SIZE)) if out is not None else None
                if result is None:
                    print("  no image came back")
            except Exception as exc:
                print(f"failed after {time.time() - t0:.1f}s")
                print(f"  {exc}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
