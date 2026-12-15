#!/usr/bin/env python3
"""
Self-Divinizer Deck - ritual shell, laptop build.

Four-phase state machine on a webcam.

The portrait comes from ComfyUI when it is running: the frame is posted to
its local HTTP server, ReActor performs the swap, and the result comes
back. When ComfyUI cannot be reached the deck falls back to the geometry
composite in transform.py, so the ritual never stops for a missing server.

    pip install opencv-python numpy insightface onnxruntime requests

In order:
    1. deity images in ./deities, and uploaded into ComfyUI once
    2. python annotate.py    mark five points on each (geometry fallback)
    3. python recrop.py      tighten the crops (optional)
    4. python comfy_test.py  prove the bridge works
    5. python deck.py        the ritual

Keys, standing in for the 5-way pad:
    w a s d     up / left / down / right
    enter/space centre press
    q           quit
"""

import json
import os
import threading
import time

import cv2
import numpy as np

import comfy
import transform as T

# ---------------------------------------------------------------- config
SIZE = 800                 # matches the 3.4" round panel
PRINT_W = 384              # thermal head width, in dots
CAM_INDEX = 0
DEITY_DIR = "deities"
LANDMARKS = os.path.join(DEITY_DIR, "landmarks.json")

# ComfyUI does the swap when it is reachable. False forces the geometry
# composite even when it is running, which is useful for comparing them.
USE_COMFY = True

YEAR_MIN, YEAR_MAX = 1920, 2026
YEAR_START = 1990
ASK_SPRING_BOUNDARY = True   # False for the shorter flow

FADE_IN = 1.5
REVEAL_HOLD = 3.0
SWAP_MIN_WAIT = 8.0        # a floor, not a sleep — see generate()
STABILIZE_HOLD = 20.0
PRINT_HOLD = 4.0
FADE_OUT = 3.0
NOTICE_HOLD = 3.5

PRINT_GAMMA = 1.7          # >1 lightens the print; raise if too much ink
PRINT_VIGNETTE = 0.55      # 0 = hard-edged disc, 1 = strong fade to paper

FONT = cv2.FONT_HERSHEY_DUPLEX

# ------------------------------------------------------------- guardians
BRANCHES = ["Rat", "Ox", "Tiger", "Rabbit", "Dragon", "Snake",
            "Horse", "Sheep", "Monkey", "Rooster", "Dog", "Boar"]

GUARDIANS = {
    "Rat":     ("Senju Kannon", "Sahasrabhuja Avalokitesvara", "N"),
    "Ox":      ("Kokuzo",       "Akasagarbha",                 "NE"),
    "Tiger":   ("Kokuzo",       "Akasagarbha",                 "NE"),
    "Rabbit":  ("Monju",        "Manjusri",                    "E"),
    "Dragon":  ("Fugen",        "Samantabhadra",               "SE"),
    "Snake":   ("Fugen",        "Samantabhadra",               "SE"),
    "Horse":   ("Seishi",       "Mahasthamaprapta",            "S"),
    "Sheep":   ("Dainichi",     "Mahavairocana",               "SW"),
    "Monkey":  ("Dainichi",     "Mahavairocana",               "SW"),
    "Rooster": ("Fudo Myoo",    "Acalanatha",                  "W"),
    "Dog":     ("Amida",        "Amitabha",                    "NW"),
    "Boar":    ("Amida",        "Amitabha",                    "NW"),
}

def key_of(name):
    return name.lower().replace(" ", "_")


def branch_for(year, before_risshun=False):
    """Four Pillars takes the year boundary at risshun, about 4 February.
    Popular zodiac reckoning uses lunar new year, which drifts between late
    January and late February. Pick one deliberately."""
    if before_risshun:
        year -= 1
    return BRANCHES[(year - 4) % 12]


# ------------------------------------------------------------ interfaces
class KeyboardPad:
    """Replace with a gpiozero version on the deck."""
    KEYS = {ord('w'): "UP", ord('s'): "DOWN", ord('a'): "LEFT",
            ord('d'): "RIGHT", 13: "CENTER", 32: "CENTER",
            ord('q'): "QUIT", 27: "QUIT"}

    def poll(self):
        return self.KEYS.get(cv2.waitKey(16) & 0xFF)


class LaptopCamera:
    """Replace with Picamera2 on the deck."""
    def __init__(self, index=CAM_INDEX):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError("No camera. Try another CAM_INDEX.")

    def frame(self):
        ok, img = self.cap.read()
        if not ok:
            return None
        return center_square(cv2.flip(img, 1), SIZE)

    def close(self):
        self.cap.release()


# --------------------------------------------------------------- images
def center_square(img, size):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size))


_DEITIES = {}
_MARKS = None


def landmarks_for(deity_key):
    global _MARKS
    if _MARKS is None:
        if os.path.exists(LANDMARKS):
            with open(LANDMARKS, "r", encoding="utf-8") as fh:
                _MARKS = json.load(fh)
        else:
            _MARKS = {}
            print(f"[deck] {LANDMARKS} not found - run annotate.py")
    e = _MARKS.get(deity_key)
    if e is None:
        return None
    kps = np.array(e["kps"], np.float32)
    if e.get("size", SIZE) != SIZE:
        kps = kps * (SIZE / float(e["size"]))
    return kps


_FILENAMES = {}


def deity_filename(jp_name):
    """The file's own name, as ComfyUI knows it.

    ComfyUI keeps whatever name the file had when it was uploaded, so the
    deck looks up the real extension rather than assuming .jpg."""
    k = key_of(jp_name)
    if k not in _FILENAMES:
        found = None
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            if os.path.exists(os.path.join(DEITY_DIR, k + ext)):
                found = k + ext
                break
        _FILENAMES[k] = found
    return _FILENAMES[k]


def deity_image(jp_name):
    k = key_of(jp_name)
    if k not in _DEITIES:
        found = None
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            p = os.path.join(DEITY_DIR, k + ext)
            if os.path.exists(p):
                img = cv2.imread(p)
                if img is not None:
                    found = center_square(img, SIZE)
                    break
        if found is None:
            print(f"[deck] no usable image for '{k}' in {DEITY_DIR}/")
        _DEITIES[k] = found
    return _DEITIES[k]


_MASK = None


def round_off(img):
    """Black out what the round panel cannot show."""
    global _MASK
    if _MASK is None:
        _MASK = np.zeros((SIZE, SIZE), np.uint8)
        cv2.circle(_MASK, (SIZE // 2, SIZE // 2), SIZE // 2 - 2, 255, -1)
    return cv2.bitwise_and(img, img, mask=_MASK)


def dim(img, factor):
    """Stands in for the panel's backlight."""
    return (img.astype(np.float32) * float(factor)).clip(0, 255).astype(np.uint8)


def caption(img, lines, y0, scale=1.0, thick=2, colour=(235, 235, 235), gap=2.0):
    y = y0
    for line in lines:
        (tw, th), _ = cv2.getTextSize(line, FONT, scale, thick)
        cv2.putText(img, line, ((SIZE - tw) // 2, y), FONT, scale,
                    colour, thick, cv2.LINE_AA)
        y += int(th * gap)
    return img


# ---------------------------------------------------------- the portrait
def _geometry_portrait(frame_bgr, jp_name):
    """The fallback: no model, just the five points and a warp."""
    k = key_of(jp_name)
    deity = deity_image(jp_name)
    if deity is None:
        return None
    kps = landmarks_for(k)
    if kps is None:
        print(f"[deck] '{k}' has no landmarks - run annotate.py")
        return deity.copy()
    r = T.compose(frame_bgr, deity, kps)
    return None if r is None else r[0]


def make_portrait(frame_bgr, jp_name):
    """The deity with your face in it.

    Returns None when no face was found in the frame. That is not a failed
    attempt - it means the capture did not happen."""
    if USE_COMFY and comfy.available():
        name = deity_filename(jp_name)
        if name is None:
            print(f"[deck] no image file for {jp_name}")
            return None
        try:
            t0 = time.time()
            out = comfy.swap(frame_bgr, name)
            if out is not None:
                print(f"[deck] portrait from ComfyUI, {name}, "
                      f"{time.time() - t0:.1f}s")
                return cv2.resize(out, (SIZE, SIZE))
            print("[deck] ComfyUI returned nothing; using the geometry composite")
        except Exception as exc:
            print(f"[deck] ComfyUI failed ({exc}); using the geometry composite")
    print("[deck] portrait from the geometry composite")
    return _geometry_portrait(frame_bgr, jp_name)


# --------------------------------------------------------------- output
def atkinson(gray):
    """Atkinson discards part of the error, so highlights stay clean and ink
    coverage drops — on a thermal head that means less heat, less current,
    and a faster print than Floyd-Steinberg."""
    img = gray.astype(np.float32)
    h, w = img.shape
    for y in range(h):
        for x in range(w):
            old = img[y, x]
            new = 255.0 if old > 127.0 else 0.0
            img[y, x] = new
            err = (old - new) / 8.0
            for dx, dy in ((1, 0), (2, 0), (-1, 1), (0, 1), (1, 1), (0, 2)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    img[ny, nx] += err
    return np.where(img > 127, 255, 0).astype(np.uint8)


def make_printable(portrait):
    small = cv2.resize(portrait, (PRINT_W, PRINT_W), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g = np.power(np.clip(g, 0, 1), 1.0 / PRINT_GAMMA)

    # Fade towards blank paper at the rim, so the image sits on the slip
    # rather than being a hard-edged disc. Saves a great deal of ink.
    yy, xx = np.mgrid[0:PRINT_W, 0:PRINT_W].astype(np.float32)
    rr = np.sqrt((xx - PRINT_W / 2) ** 2 + (yy - PRINT_W / 2) ** 2) / (PRINT_W / 2)
    fade = np.clip((rr - (1.0 - PRINT_VIGNETTE)) / max(1e-3, PRINT_VIGNETTE), 0, 1)
    g = g * (1 - fade) + fade

    bits = atkinson(g * 255.0)
    m = np.zeros((PRINT_W, PRINT_W), np.uint8)
    cv2.circle(m, (PRINT_W // 2, PRINT_W // 2), PRINT_W // 2 - 1, 255, -1)
    bits[m == 0] = 255                      # paper stays blank outside the circle
    print(f"[deck] ink coverage {100.0 * (bits == 0).mean():.0f}%")
    return bits


# ------------------------------------------------------------ the ritual
class Deck:
    def __init__(self):
        self.cam = LaptopCamera()
        self.pad = KeyboardPad()
        self.year = YEAR_START
        self.guardian = None
        self.portrait = None
        self.printable = None
        cv2.namedWindow("deck", cv2.WINDOW_AUTOSIZE)

        f = self.blank()
        caption(f, ["preparing"], 400, 0.9, 2, (120, 120, 120))
        self.show(f)
        cv2.waitKey(1)
        if USE_COMFY and comfy.reachable():
            comfy.mark_available(True)
            print(f"[deck] ComfyUI at {comfy.base()} - swapping there")
        else:
            comfy.mark_available(False)
            if USE_COMFY:
                print("[deck] ComfyUI not reachable - using the geometry "
                      "composite. Open ComfyUI and restart to swap.")
            T.detect_user_kps(np.zeros((SIZE, SIZE, 3), np.uint8))

    def blank(self):
        return np.zeros((SIZE, SIZE, 3), np.uint8)

    def show(self, img):
        cv2.imshow("deck", round_off(img))

    def notice(self, lines, hold=NOTICE_HOLD):
        f = self.blank()
        caption(f, lines, 380, 0.75, 2, (170, 170, 170), 2.4)
        t0 = time.time()
        while time.time() - t0 < hold:
            self.show(f)
            if self.pad.poll() == "QUIT":
                return False
        return True

    # -- year picker: reads as a scrolling list, runs on five buttons
    def picker_frame(self):
        f = self.blank()
        caption(f, ["In which year were you born?"], 190, 0.65, 1, (120, 120, 120))
        for off in range(-2, 3):
            y = self.year + off
            if not (YEAR_MIN <= y <= YEAR_MAX):
                continue
            d = abs(off)
            scale = 1.9 if d == 0 else (0.95 if d == 1 else 0.7)
            shade = 245 if d == 0 else (105 if d == 1 else 55)
            thick = 3 if d == 0 else 1
            text = str(y)
            (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
            cv2.putText(f, text, ((SIZE - tw) // 2, 400 + off * 74 + th // 2),
                        FONT, scale, (shade,) * 3, thick, cv2.LINE_AA)
        caption(f, [f"Year of the {branch_for(self.year)}"], 620, 0.75, 2, (150, 150, 150))
        caption(f, ["w / s  year      a / d  decade", "centre  confirm"],
                690, 0.42, 1, (95, 95, 95), 2.4)
        return f

    def pick_year(self):
        t0 = time.time()
        while (t := time.time() - t0) < FADE_IN:
            self.show(dim(self.picker_frame(), t / FADE_IN))
            if self.pad.poll() == "QUIT":
                return False
        while True:
            self.show(self.picker_frame())
            ev = self.pad.poll()
            if ev == "QUIT":
                return False
            step = {"UP": 1, "DOWN": -1, "RIGHT": 10, "LEFT": -10}.get(ev)
            if step:
                self.year = min(YEAR_MAX, max(YEAR_MIN, self.year + step))
            elif ev == "CENTER":
                return True

    def ask_boundary(self):
        """One press. Fixes everyone born between 1 January and 3 February,
        whose zodiac year is the previous one."""
        choice = 0
        while True:
            f = self.blank()
            caption(f, ["Were you born before", "4 February?"], 300, 0.75, 2, (170, 170, 170))
            for i, o in enumerate(("No", "Yes")):
                on = (i == choice)
                (tw, _), _ = cv2.getTextSize(o, FONT, 1.2, 3 if on else 2)
                x = 260 + i * 280
                cv2.putText(f, o, (x - tw // 2, 490), FONT, 1.2,
                            (240,) * 3 if on else (100,) * 3,
                            3 if on else 2, cv2.LINE_AA)
                if on:
                    cv2.line(f, (x - tw // 2, 512), (x + tw // 2, 512), (240,) * 3, 2)
            caption(f, ["a / d  choose      centre  confirm"], 620, 0.42, 1, (95, 95, 95))
            self.show(f)
            ev = self.pad.poll()
            if ev == "QUIT":
                return None
            if ev == "LEFT":
                choice = 0
            elif ev == "RIGHT":
                choice = 1
            elif ev == "CENTER":
                return choice == 1

    def dissolve(self):
        if not self.pick_year():
            return False
        before = False
        if ASK_SPRING_BOUNDARY:
            before = self.ask_boundary()
            if before is None:
                return False

        branch = branch_for(self.year, before)
        jp, sk, direction = GUARDIANS[branch]
        self.guardian = (branch, jp, sk, direction)

        # The assignment is revealed. No alternatives are offered.
        f = self.blank()
        caption(f, [f"Year of the {branch}"], 300, 0.8, 2, (150, 150, 150))
        caption(f, [jp], 400, 1.5)
        caption(f, [sk, direction], 470, 0.62, 1, (150, 150, 150), 2.6)
        t0 = time.time()
        while time.time() - t0 < REVEAL_HOLD:
            self.show(f)
            if self.pad.poll() == "QUIT":
                return False
        return True

    def _attempt(self):
        """True: portrait made.  False: no face, so nothing happened.
        None: quit."""
        while True:
            img = self.cam.frame()
            if img is None:
                return None
            view = img.copy()
            caption(view, ["centre to capture"], 740, 0.55, 1, (200, 200, 200))
            self.show(view)
            ev = self.pad.poll()
            if ev == "QUIT":
                return None
            if ev == "CENTER":
                break

        captured = self.cam.frame()
        if captured is None:
            return None

        # The swap runs on a thread while the wait animates. SWAP_MIN_WAIT is
        # a floor, not a sleep: if inference finishes sooner, the deck still
        # waits. The rite therefore takes the same time on a fast laptop and
        # a slow Pi — the duration is a design decision, not a hardware fact.
        box = {}

        def work():
            try:
                box["img"] = make_portrait(captured, self.guardian[1])
            except Exception as exc:
                box["err"] = exc

        th = threading.Thread(target=work, daemon=True)
        th.start()

        t0 = time.time()
        while th.is_alive() or (time.time() - t0) < SWAP_MIN_WAIT:
            f = self.blank()
            t = time.time() - t0
            caption(f, [self.guardian[1] + "." * (1 + int(t * 2) % 3)], 400, 1.0)
            self.show(f)
            if self.pad.poll() == "QUIT":
                return None
        th.join()

        if "err" in box:
            print(f"[deck] portrait failed: {box['err']}")
        result = box.get("img")
        captured.fill(0)

        if result is None:
            # Not a failed attempt — the capture simply did not occur.
            if not self.notice(["No face was found.", "", "Nothing was taken."]):
                return None
            return False

        self.portrait = result
        return True

    def generate(self):
        while True:
            got = self._attempt()
            if got is None:
                return False
            if got:
                return True
            # fall through: back to the preview, nothing having happened

    def stabilize(self):
        t0 = time.time()
        while time.time() - t0 < STABILIZE_HOLD:
            self.show(self.portrait)
            if self.pad.poll() == "QUIT":     # nothing else is listened for
                return False
        return True

    def release(self):
        self.printable = make_printable(self.portrait)
        sheet = cv2.resize(cv2.cvtColor(self.printable, cv2.COLOR_GRAY2BGR),
                           (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        t0 = time.time()
        while time.time() - t0 < PRINT_HOLD:
            self.show(sheet)
            if self.pad.poll() == "QUIT":
                return False

        # On the deck this is a backlight ramp, not a software dim.
        t0 = time.time()
        while (t := time.time() - t0) < FADE_OUT:
            self.show(dim(sheet, 1.0 - t / FADE_OUT))
            if self.pad.poll() == "QUIT":
                return False

        # Nothing was written, so there is nothing to delete. Zeroing the
        # buffers is a deliberate act, not a security claim.
        for buf in (self.portrait, self.printable):
            buf.fill(0)
        self.portrait = self.printable = self.guardian = None
        return True

    def run(self):
        try:
            while (self.dissolve() and self.generate()
                   and self.stabilize() and self.release()):
                pass
        finally:
            self.cam.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    Deck().run()
