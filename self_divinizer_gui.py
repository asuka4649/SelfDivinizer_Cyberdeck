#!/usr/bin/env python3
"""Self-Divinizer v0.1: circular menu, camera and physical navigation."""
import os
from pathlib import Path
from datetime import datetime
import math
import signal

# SSH shells do not normally inherit the local desktop's Wayland variables.
if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
    runtime = Path(f'/run/user/{os.getuid()}')
    sockets = sorted(p for p in runtime.glob('wayland-*') if p.is_socket())
    if sockets:
        os.environ['XDG_RUNTIME_DIR'] = str(runtime)
        os.environ['WAYLAND_DISPLAY'] = sockets[0].name
        os.environ.setdefault('SDL_VIDEODRIVER', 'wayland')
    else:
        os.environ.setdefault('DISPLAY', ':0')

import pygame as pg
from gpiozero import Button
from picamera2 import Picamera2
from libcamera import controls

SIZE = 800
CENTER = (400, 400)
GOLD = (221, 185, 117)
DIM = (155, 133, 99)
INK = (13, 13, 23)
WHITE = (240, 232, 215)
PINS = {'UP': 17, 'DOWN': 27, 'LEFT': 22, 'RIGHT': 23, 'CENTER': 24}
CAPTURES = Path(__file__).resolve().parent / 'captures'


def main():
    pg.display.init()
    pg.font.init()
    screen = pg.display.set_mode((0, 0), pg.FULLSCREEN)
    pg.display.set_caption('Self-Divinizer')
    pg.mouse.set_visible(False)
    canvas = pg.Surface((SIZE, SIZE))
    # Transparent centre; black corners outside the physical circle.
    mask = pg.Surface((SIZE, SIZE), pg.SRCALPHA)
    mask.fill((0, 0, 0, 255))
    pg.draw.circle(mask, (0, 0, 0, 0), CENTER, 399)
    fonts = {n: pg.font.SysFont('dejavusans', n) for n in (22, 26, 32, 42, 56)}
    clock = pg.time.Clock()
    buttons = {}
    camera = None
    frame = None
    photo = None
    saved = None
    state = 'menu'
    selection = 0
    choices = ['Begin portrait', 'About', 'Exit']
    error = ''
    running = True

    def stop_signal(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)

    def text(value, y, size=26, color=WHITE):
        surf = fonts[size].render(value, True, color)
        canvas.blit(surf, surf.get_rect(center=(400, y)))

    def lotus(y=202):
        # Original line-art lotus, no external assets needed.
        for angle in (-65, -35, 0, 35, 65):
            a = math.radians(angle)
            pts = []
            for i in range(51):
                t = i / 50 * 2 * math.pi
                x = 23 * math.sin(t) * (1 - 0.35 * math.cos(t))
                z = 65 * (1 - math.cos(t)) / 2
                pts.append((round(400 + x*math.cos(a) + z*math.sin(a)),
                            round(y - z*math.cos(a) + x*math.sin(a))))
            pg.draw.lines(canvas, GOLD, True, pts, 2)
        pg.draw.arc(canvas, GOLD, (345, y-9, 110, 36), math.pi, 2*math.pi, 2)

    def close_camera():
        nonlocal camera
        if camera is not None:
            cam, camera = camera, None
            try:
                cam.stop()
            finally:
                cam.close()

    def open_camera():
        nonlocal camera, state, error, frame
        try:
            camera = Picamera2()
            # libcamera BGR888 is RGB byte order in capture_array().
            config = camera.create_preview_configuration(main={'size': (1280, 720), 'format': 'BGR888'})
            camera.configure(config)
            if 'AfMode' in camera.camera_controls:
                camera.set_controls({'AfMode': controls.AfModeEnum.Continuous})
            camera.start()
            frame = None
            state = 'camera'
        except Exception as exc:
            print(f'Camera: {exc}', flush=True)
            try:
                close_camera()
            except Exception:
                pass
            error = 'Camera could not start'
            state = 'error'

    def show_frame(image, mirror=False):
        w, h = image.get_size()
        side = min(w, h)
        square = image.subsurface(((w-side)//2, (h-side)//2, side, side))
        if mirror:
            square = pg.transform.flip(square, True, False)
        canvas.blit(pg.transform.smoothscale(square, (800, 800)), (0, 0))

    def action(key):
        nonlocal state, selection, running, photo, saved, error
        if key == 'EXIT':
            running = False
        elif state == 'menu':
            if key == 'UP': selection = (selection-1) % len(choices)
            elif key == 'DOWN': selection = (selection+1) % len(choices)
            elif key in ('CENTER', 'RIGHT'):
                if selection == 0: open_camera()
                elif selection == 1: state = 'about'
                else: running = False
        elif state == 'camera':
            if key == 'LEFT':
                close_camera()
                state = 'menu'
            elif key == 'CENTER' and frame is not None:
                photo = frame.copy()
                close_camera()
                state = 'review'
        elif state == 'review':
            if key == 'LEFT': open_camera()
            elif key in ('CENTER', 'RIGHT'):
                try:
                    CAPTURES.mkdir(parents=True, exist_ok=True)
                    saved = CAPTURES / datetime.now().strftime('portrait_%Y%m%d_%H%M%S_%f.jpg')
                    pg.image.save(photo, str(saved))
                    print(f'Saved: {saved}', flush=True)
                    state = 'saved'
                except Exception as exc:
                    print(f'Save failed: {exc}', flush=True)
                    error = 'Could not save portrait'
                    state = 'error'
        elif state in ('about', 'saved', 'error'):
            if key in ('LEFT', 'CENTER', 'RIGHT'): state = 'menu'

    try:
        for name, pin in PINS.items():
            buttons[name] = Button(pin, pull_up=True, bounce_time=0.05)
        previous = {name: b.is_pressed for name, b in buttons.items()}
        keyboard = {pg.K_UP:'UP', pg.K_DOWN:'DOWN', pg.K_LEFT:'LEFT', pg.K_RIGHT:'RIGHT',
                    pg.K_RETURN:'CENTER', pg.K_SPACE:'CENTER', pg.K_ESCAPE:'EXIT'}
        print('Self-Divinizer v0.1 running. Ctrl+C to exit.', flush=True)
        while running:
            for event in pg.event.get():
                if event.type == pg.QUIT: running = False
                elif event.type == pg.KEYDOWN and event.key in keyboard: action(keyboard[event.key])
            for name, button in buttons.items():
                pressed = button.is_pressed
                if pressed and not previous[name]: action(name)
                previous[name] = pressed
            if state == 'camera' and camera is not None:
                try:
                    arr = camera.capture_array('main')
                    frame = pg.surfarray.make_surface(arr.swapaxes(0, 1))
                except Exception as exc:
                    print(f'Capture failed: {exc}', flush=True)
                    close_camera()
                    error = 'Camera preview interrupted'
                    state = 'error'
            canvas.fill(INK)
            if state in ('camera', 'review'):
                image = frame if state == 'camera' else photo
                if image is not None: show_frame(image, mirror=True)
                shade = pg.Surface((800, 800), pg.SRCALPHA)
                pg.draw.rect(shade, (9, 9, 18, 190), (0, 0, 800, 150))
                pg.draw.rect(shade, (9, 9, 18, 210), (0, 635, 800, 165))
                canvas.blit(shade, (0, 0))
                text('SELF-DIVINIZER' if state == 'camera' else 'REVIEW PORTRAIT', 112, 32, GOLD)
                if state == 'camera':
                    pg.draw.ellipse(canvas, GOLD, (235, 190, 330, 410), 2)
                    text('CENTER  Capture', 668, 26)
                    text('LEFT  Back', 710, 22, GOLD)
                else:
                    text('CENTER  Save', 668, 26)
                    text('LEFT  Retake', 710, 22, GOLD)
            else:
                pg.draw.circle(canvas, DIM, CENTER, 374, 1)
                pg.draw.circle(canvas, GOLD, CENTER, 384, 2)
                lotus()
                if state == 'menu':
                    text('SELF-DIVINIZER', 270, 42, GOLD)
                    text('A ritual of becoming', 323, 26, DIM)
                    for i, option in enumerate(choices):
                        y = 420 + i*76
                        if i == selection:
                            pg.draw.rect(canvas, (49, 39, 38), (180, y-31, 440, 62), border_radius=22)
                            pg.draw.rect(canvas, GOLD, (180, y-31, 440, 62), 2, border_radius=22)
                        text(option, y, 32, GOLD if i == selection else WHITE)
                    text('UP / DOWN  Select', 676, 22, DIM)
                    text('CENTER  Enter', 711, 22, GOLD)
                elif state == 'about':
                    text('SELF-DIVINIZER', 290, 42, GOLD)
                    text('Prototype 0.1', 360, 32)
                    text('Camera + physical navigation', 424, 26)
                    text('AI transformation comes next', 468, 22, DIM)
                    text('CENTER  Home', 680, 26, GOLD)
                elif state == 'saved':
                    text('PORTRAIT SAVED', 320, 42, GOLD)
                    text('Saved locally on your Pi', 400, 26)
                    text('No image uploaded', 445, 22, DIM)
                    text('CENTER  Home', 680, 26, GOLD)
                elif state == 'error':
                    text('CHECK CONNECTION', 320, 32, GOLD)
                    text(error, 400, 26)
                    text('See SSH terminal for details', 448, 22, DIM)
                    text('CENTER  Home', 680, 26, GOLD)
            canvas.blit(mask, (0, 0))
            w, h = screen.get_size()
            side = min(w, h)
            screen.fill((0, 0, 0))
            screen.blit(canvas if side == SIZE else pg.transform.smoothscale(canvas, (side, side)), ((w-side)//2, (h-side)//2))
            pg.display.flip()
            clock.tick(24)
    finally:
        try:
            close_camera()
        finally:
            for button in buttons.values(): button.close()
            pg.quit()


if __name__ == '__main__':
    main()
