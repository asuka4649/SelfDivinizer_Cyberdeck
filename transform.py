#!/usr/bin/env python3
"""
transform.py — the deity redrawn to your measure, and your face placed in it.

No swap model. Geometry only, from the five points you marked with
annotate.py and the five found in the camera frame.

Four steps:

    1  fit     the one similarity (scale, rotation, position) that best
               maps your five points onto the deity's. What is left over
               after that fit is the difference in proportion, and nothing
               else.
    2  warp    pull the deity's image so its features move toward where
               yours are. WARP carries this: 0 leaves the deity untouched,
               1 gives it your proportions entirely.
    3  align   place your face onto the warped deity. Because the two now
               agree on shape, this fit is close to exact.
    4  blend   feather the two together, matching colour as it goes.

At WARP = 0 this is pure superimposition. At WARP = 1 the deity has been
redrawn to your measure first, and your face lands on a geometry that
already matches it. The dial spans both.
"""

import cv2
import numpy as np

# Defaults. Tune them with preview.py, then paste the numbers back here.
WARP = 0.65          # 0 = deity untouched, 1 = fully your proportions
STYLIZE = 0.85       # render your face as paint before it is placed
STRUCTURE = 0.00     # your facial form, carried as light and shadow
OPACITY = 0.75       # how much of your actual image shows through
MASK_SCALE = 0.85    # size of the blended region
FEATHER = 0.55       # 0 = hard edge, 1 = very soft
COLOUR = 0.70        # 0 = your own colour, 1 = fully the deity's
LINE = 0.00          # draw both as line work instead of blending tone
FLATTEN = 0          # 0 = keep the deity's colour, 4-10 = flatten it

_app = None
_tried = False


# ------------------------------------------------------------- detection
def detect_user_kps(frame_bgr):
    """Five points on the largest face in the frame, or None.

    Detection only — no swap model is loaded or used."""
    global _app, _tried
    if not _tried:
        _tried = True
        try:
            from insightface.app import FaceAnalysis
            _app = FaceAnalysis(name="buffalo_l",
                                allowed_modules=["detection"],
                                providers=["CPUExecutionProvider"])
            _app.prepare(ctx_id=0, det_size=(640, 640))
        except Exception as exc:
            print(f"[transform] detector unavailable: {exc}")
            _app = None
    if _app is None:
        return None
    faces = _app.get(frame_bgr)
    if not faces:
        return None
    big = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return np.array(big.kps, dtype=np.float32)


# ----------------------------------------------------------------- warp
def _similarity(src, dst):
    M, _ = cv2.estimateAffinePartial2D(np.asarray(src, np.float32),
                                       np.asarray(dst, np.float32),
                                       method=cv2.LMEDS)
    return M


def _apply(M, pts):
    p = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.transform(p, M).reshape(-1, 2)


def _warp_triangle(src_img, dst_img, t_src, t_dst):
    rs = cv2.boundingRect(np.float32([t_src]))
    rd = cv2.boundingRect(np.float32([t_dst]))
    if rs[2] < 1 or rs[3] < 1 or rd[2] < 1 or rd[3] < 1:
        return
    os_ = np.float32([[p[0] - rs[0], p[1] - rs[1]] for p in t_src])
    od = np.float32([[p[0] - rd[0], p[1] - rd[1]] for p in t_dst])
    patch = src_img[rs[1]:rs[1] + rs[3], rs[0]:rs[0] + rs[2]]
    if patch.size == 0:
        return
    M = cv2.getAffineTransform(os_, od)
    warped = cv2.warpAffine(patch, M, (rd[2], rd[3]), None,
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
    m = np.zeros((rd[3], rd[2], 3), np.float32)
    cv2.fillConvexPoly(m, np.int32(od), (1.0, 1.0, 1.0), cv2.LINE_AA, 0)
    region = dst_img[rd[1]:rd[1] + rd[3], rd[0]:rd[0] + rd[2]]
    if region.shape[:2] != warped.shape[:2]:
        return
    region[:] = (region.astype(np.float32) * (1 - m)
                 + warped.astype(np.float32) * m).astype(np.uint8)


def piecewise_warp(img, src_pts, dst_pts):
    """Deform img so each src point lands on its dst point, smoothly in
    between. The frame is pinned at eight anchors so the border holds."""
    h, w = img.shape[:2]
    anchors = np.float32([[0, 0], [w // 2, 0], [w - 1, 0],
                          [0, h // 2], [w - 1, h // 2],
                          [0, h - 1], [w // 2, h - 1], [w - 1, h - 1]])

    def clamp(p):
        p = np.asarray(p, np.float32).copy()
        p[:, 0] = p[:, 0].clip(0, w - 1)
        p[:, 1] = p[:, 1].clip(0, h - 1)
        return p

    src = np.vstack([clamp(src_pts), anchors])
    dst = np.vstack([clamp(dst_pts), anchors])

    subdiv = cv2.Subdiv2D((0, 0, w, h))
    for p in dst:
        subdiv.insert((float(p[0]), float(p[1])))

    out = img.copy()
    for t in subdiv.getTriangleList():
        corners = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]
        idx = []
        for px, py in corners:
            d = np.sum((dst - np.float32([px, py])) ** 2, axis=1)
            i = int(np.argmin(d))
            if d[i] > 4.0:
                idx = None
                break
            idx.append(i)
        if idx is None or len(set(idx)) != 3:
            continue
        _warp_triangle(img, out, src[idx], dst[idx])
    return out


# ----------------------------------------------------------------- mask
def face_mask(pts, size, scale=MASK_SCALE, feather=FEATHER):
    """A feathered ellipse over the face, tilted to the eye line."""
    pts = np.asarray(pts, np.float32)
    iod = float(np.linalg.norm(pts[1] - pts[0])) + 1e-6
    centre = pts.mean(axis=0)
    angle = np.degrees(np.arctan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0]))
    rx = max(6, int(scale * iod * 1.00))
    ry = max(6, int(scale * iod * 1.30))
    m = np.zeros((size, size), np.float32)
    cv2.ellipse(m, (int(centre[0]), int(centre[1])), (rx, ry),
                float(angle), 0, 360, 1.0, -1, cv2.LINE_AA)
    k = max(3, int(feather * iod * 0.9))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(m, (k, k), 0)


def match_colour(src, ref, mask, strength=COLOUR):
    """Pull src's colour toward ref's, inside the mask. Done in LAB, which
    separates lightness from hue, so skin does not go strange."""
    if strength <= 0:
        return src
    sel = mask > 0.4
    if sel.sum() < 64:
        return src
    s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    r = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        sm, ss = s[:, :, c][sel].mean(), s[:, :, c][sel].std() + 1e-6
        rm, rs = r[:, :, c][sel].mean(), r[:, :, c][sel].std() + 1e-6
        adj = (s[:, :, c] - sm) * (rs / ss) + rm
        s[:, :, c] = s[:, :, c] * (1 - strength) + adj * strength
    return cv2.cvtColor(s.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def add_structure(base, face, mask, strength=STRUCTURE, iod=None,
                  target_sd=30.0, return_detail=False):
    """Lay your facial form onto the deity as light and shadow.

    A bandpass keeps the structure that makes a face recognisable — nose,
    cheek, lip, jaw — and drops both the overall lighting gradient and the
    skin texture, neither of which belongs on a painted face. The band is
    set from the distance between the eyes, so it follows the face's actual
    size in the frame rather than assuming one.

    It is added to lightness only, so the deity's colour is untouched: flat
    pigment underneath, your drawing over it."""
    if strength <= 0:
        return (base, np.zeros(base.shape[:2], np.float32)) if return_detail else base
    if iod is None:
        iod = base.shape[0] * 0.2

    g = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fine = max(0.8, iod * 0.02)      # below this is noise and pores
    broad = max(4.0, iod * 0.80)     # above this is the lighting of the room
    d = cv2.GaussianBlur(g, (0, 0), fine) - cv2.GaussianBlur(g, (0, 0), broad)

    # Normalise so the result does not depend on how bright the room was.
    # The scale is taken from the solid core of the mask only, and from a
    # percentile rather than the standard deviation, so that a few very hard
    # edges — spectacle frames, headphones, a hair line — cannot set it and
    # crush everything else to nothing.
    core = mask > 0.8
    if core.sum() < 64:
        core = mask > 0.3
    if core.sum() > 64:
        scale = float(np.percentile(np.abs(d[core]), 70)) + 1e-6
        d = d / scale * (target_sd * 0.55)
        d = np.clip(d, -target_sd * 2.5, target_sd * 2.5)

    lab = cv2.cvtColor(base, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] = np.clip(lab[:, :, 0] + d * strength * mask, 0, 255)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return (out, d * strength * mask) if return_detail else out


def xdog(gray, sigma=1.2, k=1.6, tau=0.985, phi=25.0, amount=0.12):
    """An extended difference of Gaussians. Where a plain edge detector
    gives a hard binary outline, this gives line work with weight to it —
    closer to a drawn line than a traced one.

    The threshold is taken from each picture's own distribution rather than
    fixed, because a painted icon, a photographed statue and a webcam frame
    have nothing in common numerically. `amount` is roughly the fraction of
    the picture that becomes line."""
    g = gray.astype(np.float32) / 255.0
    d = (cv2.GaussianBlur(g, (0, 0), sigma)
         - tau * cv2.GaussianBlur(g, (0, 0), sigma * k))
    eps = float(np.percentile(d, float(np.clip(amount * 100.0, 1.0, 50.0))))
    out = np.where(d >= eps, 1.0, 1.0 + np.tanh(phi * (d - eps)))
    return np.clip(out, 0.0, 1.0)


def flatten_colour(img, levels):
    """Pigment, laid flat. Bilateral first so the fields come out clean
    rather than blotchy."""
    if levels < 2:
        return img
    sm = cv2.bilateralFilter(img, 9, 60, 60)
    step = max(1, 256 // int(levels))
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.int32)
    lab[:, :, 0] = (lab[:, :, 0] // step) * step + step // 2
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def stylize_face(img, strength=STYLIZE):
    """Render a photograph as paint: flat fields, edges kept, texture gone.

    This is the step that was missing. A photograph laid onto a painting
    always reads as pasted, however well it is aligned — the two are
    different substrates. Rendered flat first, it can sit at full strength
    and still belong to the picture."""
    if strength <= 0:
        return img
    s = cv2.stylization(img, sigma_s=60, sigma_r=0.45)
    if strength >= 1:
        return s
    return cv2.addWeighted(s, float(strength), img, 1.0 - float(strength), 0)


def line_render(base, face, mask, strength=LINE, flatten=FLATTEN, iod=None):
    """Draw the deity and your face as one piece of line work.

    The deity's own line is kept; yours is added inside the face region
    only. Darkest wins where they cross, as ink does on paper. Edges, not
    shading, so flat room light costs nothing here."""
    if strength <= 0:
        return base
    if iod is None:
        iod = base.shape[0] * 0.2

    field = flatten_colour(base, flatten) if flatten >= 2 else base
    sigma = max(0.6, iod * 0.012)

    # One dial: pushing LINE up draws more line, and draws it darker.
    amount = 0.04 + 0.16 * float(np.clip(strength, 0, 1))

    d_line = xdog(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), sigma, amount=amount)

    # Clean the camera frame before tracing, or every pore becomes a stroke.
    f = cv2.bilateralFilter(face, 9, 75, 75)
    u_line = xdog(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), sigma, amount=amount)

    # Concentrate your line work in the middle of the face, so the wall
    # behind you does not get drawn in along with your jaw.
    inner = np.clip(mask, 0, 1) ** 1.6
    u_line = 1.0 - (1.0 - u_line) * inner

    ink = np.minimum(d_line, u_line)
    ink = 1.0 - (1.0 - ink) * strength
    return (field.astype(np.float32) * ink[:, :, None]).clip(0, 255).astype(np.uint8)


# ------------------------------------------------------------- the whole
def compose(frame_bgr, deity_bgr, deity_kps, user_kps=None,
            warp=WARP, opacity=OPACITY, mask_scale=MASK_SCALE,
            feather=FEATHER, colour=COLOUR, structure=STRUCTURE,
            line=LINE, flatten=FLATTEN, stylize=STYLIZE):
    """Returns (composite, warped_deity, aligned_face, debug) or None if no
    face was found. debug holds the mask and the structure layer actually
    added, for inspection."""
    if user_kps is None:
        user_kps = detect_user_kps(frame_bgr)
    if user_kps is None:
        return None

    size = deity_bgr.shape[0]
    deity_kps = np.asarray(deity_kps, np.float32)
    user_kps = np.asarray(user_kps, np.float32)

    # 1 — strip away position, scale and rotation; keep only shape
    S = _similarity(user_kps, deity_kps)
    if S is None:
        return None
    user_in_frame = _apply(S, user_kps)

    # 2 — move the deity's features toward yours
    target = deity_kps + warp * (user_in_frame - deity_kps)
    warped = piecewise_warp(deity_bgr, deity_kps, target) if warp > 0.01 \
        else deity_bgr.copy()

    # 3 — place your face on the result
    S2 = _similarity(user_kps, target)
    if S2 is None:
        return None
    aligned = cv2.warpAffine(frame_bgr, S2, (size, size),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    aligned = stylize_face(aligned, stylize)

    # 4 — feather the two together
    m = face_mask(target, size, mask_scale, feather)

    # structure first: your form as light and shadow on the deity's colour
    iod = float(np.linalg.norm(target[1] - target[0]))
    out, detail = add_structure(warped, aligned, m, structure, iod,
                                return_detail=True)
    out = line_render(out, aligned, m, line, flatten, iod)

    # then a little of your actual image over the top, if wanted at all
    aligned_cm = match_colour(aligned, warped, m, colour)
    if opacity > 0:
        a = (m * opacity)[:, :, None]
        out = (aligned_cm.astype(np.float32) * a
               + out.astype(np.float32) * (1 - a)).astype(np.uint8)
    return out, warped, aligned_cm, {"mask": m, "detail": detail,
                                     "target": target, "iod": iod}
