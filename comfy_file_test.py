#!/usr/bin/env python3
"""
comfy_file_test.py — prove the bridge works, without needing the camera.

Takes a photo you already have and a deity already uploaded to ComfyUI,
runs the swap over HTTP, and saves the result next to this file.

    python comfy_file_test.py me.jpg
    python comfy_file_test.py me.jpg fugen.jpg

The photo can be anywhere: drag it into the self-divinizer folder, or give
the full path in quotes. The deity must already be in ComfyUI's input
folder, which it is if you uploaded it through a Load Image node.
"""

import os
import sys
import time

import cv2

import comfy

SIZE = 800
OUT = "bridge_result.png"


def center_square(img, size):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    photo = sys.argv[1]
    deity = sys.argv[2] if len(sys.argv) > 2 else "amida.jpg"

    if not os.path.exists(photo):
        print(f"Cannot find {photo}")
        print("Put the photo in this folder, or give its full path in quotes.")
        return

    print(f"ComfyUI at {comfy.base()} ... ", end="", flush=True)
    if not comfy.reachable():
        print("not reachable. Is ComfyUI open on its canvas?")
        return
    print("yes")

    img = cv2.imread(photo)
    if img is None:
        print(f"{photo} is not a readable image.")
        return
    frame = center_square(img, SIZE)
    print(f"photo: {photo}   deity: {deity}")

    print("swapping ... ", end="", flush=True)
    t0 = time.time()
    try:
        out = comfy.swap(frame, deity)
    except Exception as exc:
        print(f"failed after {time.time() - t0:.1f}s")
        print(f"  {exc}")
        return
    took = time.time() - t0

    if out is None:
        print("no image came back")
        return
    cv2.imwrite(OUT, out)
    print(f"{took:.1f}s")
    print(f"saved as {OUT} — open it to see the result")


if __name__ == "__main__":
    main()
