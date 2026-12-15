#!/usr/bin/env python3
"""
comfy.py — send a captured frame to ComfyUI, get the portrait back.

ComfyUI runs a local HTTP server. This posts the frame, runs the workflow
you built by hand, and returns the result as a numpy image. The deity side
never moves: the eight icons live in ComfyUI's own input folder and are
named per session, the same prepared-once / live-each-session split as
everywhere else in this design.

Setup, once:

 1. Copy your eight deity images into ComfyUI's `input` folder.
    Desktop app, Windows, usually:
        %USERPROFILE%\\Documents\\ComfyUI\\input
    If you cannot find it, upload one by hand through a Load Image node and
    then search the drive for that filename.

 2. In ComfyUI, right-click each Load Image node -> Title, and rename them
    exactly:  DEITY  and  FACE
    The bridge finds them by title, so it does not care about node numbers
    or which version of ReActor you have.

 3. Workflow menu -> Export (API).  Save it next to this file as
    workflow_api.json.  If there is no such entry, turn on Dev Mode in
    Settings first.

A caveat worth stating plainly: this writes files. The frame goes into
ComfyUI's input folder and the result into its output folder. That is a
real departure from "nothing reaches storage". With CLEANUP_LOCAL set and
ComfyUI on this same machine, both are deleted once the image is in hand —
but they existed. On a Pi talking to a laptop they cannot be deleted at
all, and the frame leaves the deck over the network. Say so in the writing
rather than letting it pass.
"""

import json
import os
import time
import uuid

import cv2
import numpy as np
import requests

# ComfyUI Desktop usually serves on 8000; a manual install on 8188.
# From the Pi, put the laptop's address here instead of 127.0.0.1.
HOST = "127.0.0.1"
PORT = 8188
# 8188 is where your instance runs. The rest are tried only if it moves.
PORTS = (8188, 8000, 8189, 8288, 8190, 7860, 3000)
WORKFLOW = "workflow_api.json"
TIMEOUT = 120.0          # seconds to wait for one swap
CLEANUP_LOCAL = True     # delete the files afterwards, if we can reach them

_client_id = str(uuid.uuid4())
_workflow = None
_available = None


def base():
    return f"http://{HOST}:{PORT}"


def _load_workflow():
    global _workflow
    if _workflow is None:
        if not os.path.exists(WORKFLOW):
            raise RuntimeError(f"{WORKFLOW} not found — export it from "
                               f"ComfyUI with Workflow > Export (API)")
        with open(WORKFLOW, "r", encoding="utf-8") as fh:
            w = json.load(fh)
        if "nodes" in w:
            raise RuntimeError(f"{WORKFLOW} is the editor format, not the "
                               f"API format. Use Export (API), not Export.")
        _workflow = w
    return json.loads(json.dumps(_workflow))     # a fresh copy each time


def _find(wf, title):
    """Locate a node by the title you gave it in ComfyUI."""
    for nid, node in wf.items():
        if node.get("_meta", {}).get("title", "").strip().upper() == title:
            return nid
    return None


def discover():
    """Find the port ComfyUI is actually on, and remember it."""
    global PORT
    for p in (PORT,) + tuple(q for q in PORTS if q != PORT):
        try:
            if requests.get(f"http://{HOST}:{p}/system_stats", timeout=1.5).ok:
                PORT = p
                return p
        except requests.RequestException:
            pass
    return None


def mark_available(flag):
    """Remember the decision made at startup, so the ritual never pauses
    mid-session to probe the network."""
    global _available
    _available = bool(flag)


def available():
    return bool(_available)


def reachable():
    return discover() is not None


def _upload(frame_bgr):
    ok, buf = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise RuntimeError("could not encode the frame")
    r = requests.post(
        f"{base()}/upload/image",
        files={"image": ("deck_capture.png", buf.tobytes(), "image/png")},
        data={"type": "input", "overwrite": "true"},
        timeout=30)
    r.raise_for_status()
    return r.json()["name"]


def _wait(prompt_id, deadline):
    while time.time() < deadline:
        r = requests.get(f"{base()}/history/{prompt_id}", timeout=10)
        if r.ok:
            h = r.json().get(prompt_id)
            if h:
                status = h.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError("ComfyUI reported an error — check "
                                       "its console. A painted face that "
                                       "the detector cannot find is the "
                                       "likely cause.")
                for out in h.get("outputs", {}).values():
                    if out.get("images"):
                        return out["images"][0]
                raise RuntimeError("the workflow produced no image")
        time.sleep(0.4)
    raise TimeoutError(f"no result within {TIMEOUT:.0f}s")


def _fetch(info):
    r = requests.get(f"{base()}/view",
                     params={"filename": info["filename"],
                             "subfolder": info.get("subfolder", ""),
                             "type": info.get("type", "output")},
                     timeout=30)
    r.raise_for_status()
    arr = np.frombuffer(r.content, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _dirs():
    """Where ComfyUI keeps its input and output folders.

    Recent builds do not report a base path, but they do report the
    command line they were started with, and the folders are named there."""
    try:
        sysinfo = requests.get(f"{base()}/system_stats", timeout=5).json()
        sysinfo = sysinfo.get("system", {})
    except requests.RequestException:
        return None, None

    argv = sysinfo.get("argv", [])
    inp = out = None
    for i, a in enumerate(argv):
        if a == "--input-directory" and i + 1 < len(argv):
            inp = argv[i + 1]
        elif a == "--output-directory" and i + 1 < len(argv):
            out = argv[i + 1]

    root = sysinfo.get("comfyui_path")          # older builds
    if root:
        inp = inp or os.path.join(root, "input")
        out = out or os.path.join(root, "output")
    return inp, out


def _try_delete(info, uploaded):
    """Remove the two files this session left behind.

    Only possible when ComfyUI is on this machine. From the Pi it is not,
    and the frame stays on the laptop's disk until something else clears
    it — a real gap in the no-storage claim, worth stating rather than
    hiding."""
    if not CLEANUP_LOCAL or HOST not in ("127.0.0.1", "localhost"):
        return
    try:
        inp, out = _dirs()
        kind = info.get("type", "output")
        base_out = {"output": out, "temp": out}.get(kind, out)
        targets = []
        if base_out:
            targets.append(os.path.join(base_out, info.get("subfolder", ""),
                                        info["filename"]))
        if inp:
            targets.append(os.path.join(inp, uploaded))
        for p in targets:
            if p and os.path.exists(p):
                os.remove(p)
    except Exception:
        pass            # best effort; never let cleanup break a session


def swap(frame_bgr, deity_filename):
    """Returns the portrait, or None if the swap did not produce one."""
    wf = _load_workflow()
    face_id, deity_id = _find(wf, "FACE"), _find(wf, "DEITY")
    if face_id is None or deity_id is None:
        raise RuntimeError("could not find nodes titled FACE and DEITY — "
                           "rename them in ComfyUI and export again")

    uploaded = _upload(frame_bgr)
    wf[face_id]["inputs"]["image"] = uploaded
    wf[deity_id]["inputs"]["image"] = deity_filename

    r = requests.post(f"{base()}/prompt",
                      json={"prompt": wf, "client_id": _client_id},
                      timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected the workflow: {r.text[:300]}")

    info = _wait(r.json()["prompt_id"], time.time() + TIMEOUT)
    img = _fetch(info)
    _try_delete(info, uploaded)
    return img
