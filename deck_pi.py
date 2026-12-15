#!/usr/bin/env python3
"""Self-Divinizer hardware adapter for the original deck.py ritual.
Default: ComfyUI via reverse SSH tunnel (Pi localhost:18188 -> laptop:8188).
Run --check before launching. No local portrait file or physical print is made.
"""
import argparse
import os
from pathlib import Path
import time
import threading
import textwrap
from datetime import date

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
import cv2
import numpy as np
import comfy
import deck as D

PINS = {'UP': 17, 'DOWN': 27, 'LEFT': 22, 'RIGHT': 23, 'CENTER': 24}


def configure(args):
    comfy.HOST = args.host
    comfy.PORT = args.port
    comfy.PORTS = (args.port,)  # do not probe unrelated ports
    comfy.WORKFLOW = str(ROOT / 'workflow_api.json')
    comfy.CLEANUP_LOCAL = False  # loopback is a tunnel, not local storage!
    D.DEITY_DIR = str(ROOT / 'deities')
    D.LANDMARKS = str(ROOT / 'deities' / 'landmarks.json')
    D.YEAR_MAX = date.today().year


def check():
    errors = []
    print('Project:', ROOT, flush=True)
    names = []
    for jp in dict.fromkeys(x[0] for x in D.GUARDIANS.values()):
        name = D.deity_filename(jp)
        if name and D.deity_image(jp) is not None:
            names.append(name)
            print('OK deity:', name)
        else:
            errors.append('Missing/unreadable deity: ' + D.key_of(jp))
    try:
        wf = comfy._load_workflow()
        for title in ('FACE', 'DEITY'):
            matches = [n for n in wf.values() if n.get('_meta', {}).get('title', '').strip().upper() == title]
            if len(matches) != 1 or 'image' not in matches[0].get('inputs', {}):
                raise ValueError('Need exactly one image input titled ' + title)
        print('OK workflow: FACE and DEITY image inputs')
        outputs = [nid for nid, node in wf.items() if node.get('class_type') in ('SaveImage', 'PreviewImage')]
        if len(outputs) != 1:
            print('NOTE: check workflow output; original comfy.py returns the first image from history. Output nodes:', outputs)
    except Exception as exc:
        errors.append('Workflow: ' + str(exc))
    try:
        r = comfy.requests.get(comfy.base() + '/system_stats', timeout=5)
        r.raise_for_status()
        if 'system' not in r.json():
            raise ValueError('Response is not ComfyUI system_stats')
        print('OK ComfyUI:', comfy.base())
        for name in names:
            try:
                with comfy.requests.get(comfy.base() + '/view', params={'filename': name, 'type': 'input'}, stream=True, timeout=5) as r:
                    r.raise_for_status()
                    if not r.headers.get('Content-Type', '').startswith('image/'):
                        raise ValueError('not an image response')
                print('OK server input:', name)
            except Exception as exc:
                errors.append(f'ComfyUI input {name}: {exc}')
    except Exception as exc:
        errors.append(f'ComfyUI at {comfy.base()}: {exc}')
    for error in errors:
        print('ERROR:', error, flush=True)
    print('Preflight ' + ('FAILED' if errors else 'PASSED'), flush=True)
    return not errors


def setup_display():
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        runtime = Path(f'/run/user/{os.getuid()}')
        sockets = sorted(p for p in runtime.glob('wayland-*') if p.is_socket())
        if sockets:
            os.environ['XDG_RUNTIME_DIR'] = str(runtime)
            os.environ['WAYLAND_DISPLAY'] = sockets[0].name
            os.environ.setdefault('SDL_VIDEODRIVER', 'wayland')
        else:
            os.environ['DISPLAY'] = ':0'


class GPIOPad:
    def __init__(self, pg):
        from gpiozero import Button
        self.pg = pg
        self.buttons = {}
        try:
            for name, pin in PINS.items():
                self.buttons[name] = Button(pin, pull_up=True, bounce_time=0.05)
        except BaseException:
            self.close()
            raise
        self.prev = {name: button.is_pressed for name, button in self.buttons.items()}
        self.clock = pg.time.Clock()
        self.keys = {pg.K_UP: 'UP', pg.K_w: 'UP', pg.K_DOWN: 'DOWN', pg.K_s: 'DOWN',
                     pg.K_LEFT: 'LEFT', pg.K_a: 'LEFT', pg.K_RIGHT: 'RIGHT', pg.K_d: 'RIGHT',
                     pg.K_RETURN: 'CENTER', pg.K_SPACE: 'CENTER', pg.K_q: 'QUIT', pg.K_ESCAPE: 'QUIT'}
        self.pending = []

    def poll(self):
        self.clock.tick(25)
        for event in self.pg.event.get():
            if event.type == self.pg.QUIT:
                return 'QUIT'
            if event.type == self.pg.KEYDOWN and event.key in self.keys:
                action = self.keys[event.key]
                if action == 'QUIT':
                    return action
                self.pending.append(action)
        for name, button in self.buttons.items():
            now = button.is_pressed
            if now and not self.prev[name]:
                self.pending.append(name)
            self.prev[name] = now
        return self.pending.pop(0) if self.pending else None

    def close(self):
        for button in self.buttons.values():
            button.close()
        self.buttons.clear()


class PiCamera:
    def __init__(self):
        from picamera2 import Picamera2
        from libcamera import controls
        self.cam = Picamera2()
        try:
            # RGB888 gives B,G,R bytes for OpenCV, unlike the Pygame preview v0.1.
            self.cam.configure(self.cam.create_preview_configuration(main={'size': (1280, 720), 'format': 'RGB888'}))
            if 'AfMode' in self.cam.camera_controls:
                self.cam.set_controls({'AfMode': controls.AfModeEnum.Continuous})
            self.cam.start()
        except BaseException:
            self.cam.close()
            raise

    def frame(self):
        img = self.cam.capture_array('main')
        return D.center_square(cv2.flip(img, 1), D.SIZE)

    def close(self):
        try:
            self.cam.stop()
        finally:
            self.cam.close()


class PiDeck(D.Deck):
    def __init__(self, pg, args):
        # Intentionally bypass laptop-only webcam and OpenCV window constructor.
        self.pg = pg
        self.args = args
        self.year = D.YEAR_START
        self.guardian = self.portrait = self.printable = None
        self.cam = None
        self.pad = None
        pg.display.init()
        try:
            self.screen = pg.display.set_mode((0, 0), pg.FULLSCREEN)
            pg.display.set_caption('Self-Divinizer')
            pg.mouse.set_visible(False)
            w, h = self.screen.get_size()
            self.side = min(w, h)
            self.xy = ((w-self.side)//2, (h-self.side)//2)
            self.pad = GPIOPad(pg)
        except BaseException:
            pg.quit()
            raise

    def show(self, img):
        rgb = cv2.cvtColor(D.round_off(img), cv2.COLOR_BGR2RGB)
        surf = self.pg.image.frombuffer(rgb.tobytes(), (D.SIZE, D.SIZE), 'RGB')
        if self.side != D.SIZE:
            surf = self.pg.transform.smoothscale(surf, (self.side, self.side))
        self.screen.fill((0, 0, 0))
        self.screen.blit(surf, self.xy)
        self.pg.display.flip()

    def picker_frame(self):
        f = super().picker_frame()
        f[660:] = 0
        D.caption(f, ['UP / DOWN  year', 'LEFT / RIGHT  decade', 'CENTER  confirm'], 675, .43, 1, (150, 150, 150), 2.0)
        return f

    def ask_boundary(self):
        choice = 0
        while True:
            f = self.blank()
            D.caption(f, ['Were you born before', '4 February?'], 300, .75, 2, (200, 200, 200))
            for i, label in enumerate(('No', 'Yes')):
                selected = choice == i
                tw = cv2.getTextSize(label, D.FONT, 1.2, 2)[0][0]
                x = 260 + i * 280
                cv2.putText(f, label, (x-tw//2, 490), D.FONT, 1.2, (240,)*3 if selected else (100,)*3, 3 if selected else 2, cv2.LINE_AA)
                if selected:
                    cv2.line(f, (x-tw//2, 512), (x+tw//2, 512), (240,)*3, 2)
            D.caption(f, ['LEFT / RIGHT  choose', 'CENTER  confirm'], 620, .5, 1, (150,)*3)
            self.show(f)
            ev = self.pad.poll()
            if ev == 'QUIT': return None
            if ev == 'LEFT': choice = 0
            if ev == 'RIGHT': choice = 1
            if ev == 'CENTER': return bool(choice)

    def close_camera(self):
        if self.cam is not None:
            cam, self.cam = self.cam, None
            cam.close()

    def _attempt(self):
        try:
            self.cam = PiCamera()
            while True:
                img = self.cam.frame()
                view = img.copy()
                # All text inside the usable circle.
                cv2.ellipse(view, (400, 385), (185, 240), 0, 0, 360, (117,185,221), 2, cv2.LINE_AA)
                cv2.rectangle(view, (240, 654), (560, 716), (0,0,0), -1)
                D.caption(view, ['CENTER  capture'], 692, .65, 2)
                self.show(view)
                ev = self.pad.poll()
                if ev == 'QUIT': return None
                if ev == 'CENTER':
                    captured = img.copy()
                    break
        except Exception as exc:
            print('Camera error:', exc, flush=True)
            self.notice(['Camera error.', 'Check SSH console.'])
            return None
        finally:
            self.close_camera()

        result = {}
        jp = self.guardian[1]

        def work():
            try:
                name = D.deity_filename(jp)
                if not name:
                    raise RuntimeError('Missing deity file: ' + D.key_of(jp))
                try:
                    out = comfy.swap(captured, name)
                    if out is None or not out.size:
                        raise RuntimeError('ComfyUI returned no image')
                    result['image'] = D.center_square(out, D.SIZE)
                    print('[Pi] ComfyUI portrait:', name, flush=True)
                except Exception as exc:
                    if not self.args.geometry_fallback:
                        raise
                    print('[Pi] ComfyUI failed; trying geometry:', exc, flush=True)
                    if D.landmarks_for(D.key_of(jp)) is None:
                        raise RuntimeError('Geometry requires deity landmarks') from exc
                    out = D._geometry_portrait(captured, jp)
                    if out is None:
                        raise RuntimeError('Geometry could not detect a face') from exc
                    result['image'] = out
                    result['fallback'] = True
            except Exception as exc:
                result['error'] = str(exc)
            finally:
                captured.fill(0)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        t0 = time.monotonic()
        while th.is_alive() or time.monotonic()-t0 < D.SWAP_MIN_WAIT:
            t = time.monotonic()-t0
            f = self.blank()
            D.caption(f, [jp + '.'*(1+int(t*2)%3)], 370, 1.0)
            D.caption(f, ['Transforming your portrait', f'{int(t)} s'], 455, .65, 1, (160,)*3)
            self.show(f)
            if self.pad.poll() == 'QUIT':
                print('Exiting; queued server job may continue.', flush=True)
                return None
        th.join()
        if 'error' in result:
            print('[Pi] Generation failed:', result['error'], flush=True)
            if not self.notice(['Transformation failed.', 'Check SSH console.', 'Retrying camera.']):
                return None
            return False
        if result.get('fallback') and not self.notice(['Geometry fallback', 'Not a ComfyUI result.'], 2.0):
            return None
        self.portrait = result['image']
        return True

    def run(self):
        try:
            # Reuse original dissolve / generate / stabilize / release ritual.
            while self.dissolve() and self.generate() and self.stabilize() and self.release():
                pass
        finally:
            try:
                self.close_camera()
            finally:
                if self.pad is not None:
                    self.pad.close()
                self.pg.quit()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=18188)
    ap.add_argument('--check', action='store_true', help='Validate assets, workflow and server; no camera capture')
    ap.add_argument('--geometry-fallback', action='store_true', help='Try original geometry on failure; requires landmarks and InsightFace on Pi')
    args = ap.parse_args()
    configure(args)
    if not check():
        return 1
    if args.check:
        return 0
    setup_display()
    import pygame as pg
    try:
        PiDeck(pg, args).run()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
