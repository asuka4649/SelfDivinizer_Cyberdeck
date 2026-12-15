#!/usr/bin/env python3
"""
Self-Divinizer Deck — ritual shell, laptop build.

Four-phase state machine on a webcam. Nothing is written to disk.
The swap is a placeholder; see swap().

    pip install opencv-python numpy

Put deity images in ./deities named after the guardian:
    senju_kannon  kokuzo  monju  fugen  seishi  dainichi  fudo_myoo  amida
with extension .jpg, .jpeg, .png or .webp

Keys, standing in for the 5-way pad:
    w a s d     up / left / down / right
    enter/space centre press
    q           quit
"""

import os
import time
import cv2
import numpy as np

# ---------------------------------------------------------------- config
SIZE = 800                 # matches the 3.4" round panel
PRINT_W = 384              # thermal head width, in dots
CAM_INDEX = 0
DEITY_DIR = "deities"

YEAR_MIN, YEAR_MAX = 1920, 2026
YEAR_START = 1990
ASK_SPRING_BOUNDARY = True   # False for the shorter flow

FADE_IN = 1.5
REVEAL_HOLD = 3.0
SWAP_LATENCY = 8.0
STABILIZE_HOLD = 20.0
PRINT_HOLD = 4.0
FADE_OUT = 3.0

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

# Where each deity's face sits: centre-x, centre-y, half-width, half-height,
# as fractions of the frame. Eyeball and adjust. Placeholder only — the real
# pipeline uses landmarks annotated offline.
DEFAULT_FACE_BOX = (0.50, 0.36, 0.15, 0.20)
FACE_BOX = {
    # "fugen": (0.50, 0.30, 0.13, 0.17),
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


# ---------------------------------------------------------------- swap
def tint_fallback(face_bgr):
    """Used only when no image exists for this guardian."""
    out = face_bgr.astype(np.float32)
    out[:, :, 0] *= 0.72
    out[:, :, 2] *= 1.18
    out = out.clip(0, 255).astype(np.uint8)
    halo = np.zeros_like(out)
    cv2.circle(halo, (SIZE // 2, SIZE // 2 - 40), 250, (60, 150, 190), 14, cv2.LINE_AA)
    return cv2.addWeighted(out, 1.0, halo, 0.75, 0)


def swap(face_bgr, jp_name):
    """PLACEHOLDER. Blends an oval of the camera frame into the deity image
    at a hand-set position, with a crude colour match. Not a face swap —
    just enough to judge composition and register.

    The real thing:
        faces  = analyser.get(face_bgr)     # SCRFD — user only, never the icon
        target = DEITY_PACK[jp_name]        # landmarks + warp baked offline
        out    = swapper.get(target.image, target.face, faces[0], paste_back=True)
    """
    target = deity_image(jp_name)
    if target is None:
        return tint_fallback(face_bgr)

    fx, fy, frx, fry = FACE_BOX.get(key_of(jp_name), DEFAULT_FACE_BOX)
    cx, cy = int(fx * SIZE), int(fy * SIZE)
    rx, ry = max(8, int(frx * SIZE)), max(8, int(fry * SIZE))
    x0, x1, y0, y1 = cx - rx, cx + rx, cy - ry, cy + ry
    if x0 < 0 or y0 < 0 or x1 > SIZE or y1 > SIZE:
        return tint_fallback(face_bgr)

    s = int(SIZE * 0.55)
    sy = int(SIZE * 0.12)
    sx = (SIZE - s) // 2
    crop = cv2.resize(face_bgr[sy:sy + s, sx:sx + s], (rx * 2, ry * 2))

    out = target.copy()
    region = out[y0:y1, x0:x1]

    crop = crop.astype(np.float32)
    for c in range(3):
        crop[:, :, c] += (float(region[:, :, c].mean())
                          - float(crop[:, :, c].mean())) * 0.6
    crop = crop.clip(0, 255)

    m = np.zeros((ry * 2, rx * 2), np.uint8)
    cv2.ellipse(m, (rx, ry), (int(rx * 0.86), int(ry * 0.9)), 0, 0, 360, 255, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(2.0, rx * 0.18))
    a = (m.astype(np.float32) / 255.0)[:, :, None]
    out[y0:y1, x0:x1] = (crop * a + region.astype(np.float32) * (1 - a)).astype(np.uint8)
    return out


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
    bits = atkinson(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    m = np.zeros((PRINT_W, PRINT_W), np.uint8)
    cv2.circle(m, (PRINT_W // 2, PRINT_W // 2), PRINT_W // 2 - 1, 255, -1)
    bits[m == 0] = 255                      # paper stays blank outside the circle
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

    def blank(self):
        return np.zeros((SIZE, SIZE, 3), np.uint8)

    def show(self, img):
        cv2.imshow("deck", round_off(img))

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

    def generate(self):
        while True:
            img = self.cam.frame()
            if img is None:
                return False
            view = img.copy()
            caption(view, ["centre to capture"], 740, 0.55, 1, (200, 200, 200))
            self.show(view)
            ev = self.pad.poll()
            if ev == "QUIT":
                return False
            if ev == "CENTER":
                break

        captured = self.cam.frame()
        if captured is None:
            return False

        # The wait is doing design work. Tune SWAP_LATENCY until it reads as
        # a rite rather than as an app being slow.
        t0 = time.time()
        while (t := time.time() - t0) < SWAP_LATENCY:
            f = self.blank()
            caption(f, [self.guardian[1] + "." * (1 + int(t * 2) % 3)], 400, 1.0)
            self.show(f)
            if self.pad.poll() == "QUIT":
                return False

        self.portrait = swap(captured, self.guardian[1])
        captured.fill(0)
        return True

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