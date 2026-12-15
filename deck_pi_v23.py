#!/usr/bin/env python3
"""Self-Divinizer v2.3: UP/DOWN/CENTER ritual UI, with optional Windows export and CUPS.
Keep deck_pi.py, deck.py, comfy.py, transform.py and workflow_api.json beside this file.
Run using the existing ComfyUI SSH tunnel; add a second reverse forward for export.
"""
import argparse
import calendar
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import deck_pi as legacy
import deck as D
import comfy

SIZE = 800
INK = (16, 17, 28)
GOLD = (221, 190, 126)
DIM = (151, 138, 112)
MUTED = (162, 165, 179)
WHITE = (240, 233, 218)
SELECT = (52, 43, 32)
PANEL = (25, 27, 39)
PINS = {'UP': 17, 'DOWN': 27, 'CENTER': 24}  # BCM; physical pins 11, 13, 18


def guardian_for(year, month, early_feb=False):
    branch = D.branch_for(year, month == 1 or (month == 2 and early_feb))
    return (branch, *D.GUARDIANS[branch])


def export_to_windows(image, port):
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('Could not encode portrait')
    response = comfy.requests.post(f'http://127.0.0.1:{port}/export',
        data=encoded.tobytes(), headers={'Content-Type': 'image/png'}, timeout=25)
    response.raise_for_status()
    return response.json()['filename']


def discover_printers():
    """CUPS local queues and DNS-SD/IPP destinations on the local network."""
    if not shutil.which('lpstat') or not shutil.which('lp'):
        raise RuntimeError('Install CUPS and cups-client on the Pi')
    result = subprocess.run(['lpstat', '-e'], capture_output=True, text=True, timeout=18)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or 'CUPS discovery failed')
    return sorted(set(line.strip() for line in result.stdout.splitlines()
                      if line.strip()), key=str.casefold)


HOME_OPTIONS = ['Start ritual', 'Camera preview', 'Exit application']
RESULT_OPTIONS = ['Use this image', 'Retake']
EXPORT_OPTIONS = ['Save to computer', 'Print out', 'No thanks', 'Back to Beginning']
DONE_OPTIONS = ['Back to Beginning', 'Back to export menu']


def print_portrait(image, printer=None):
    if not printer:
        raise RuntimeError('Select a printer first')
    if not shutil.which('lp'):
        raise RuntimeError('CUPS lp is not installed; printer unavailable')
    # Reuse original 384-dot thermal dithering, with white paper at the rim.
    bitmap = D.make_printable(D.center_square(image, SIZE))
    with tempfile.TemporaryDirectory(prefix='sd_print_') as folder:
        path = Path(folder) / 'portrait.png'
        if not cv2.imwrite(str(path), bitmap):
            raise RuntimeError('Could not create print image')
        cmd = ['lp'] + (['-d', printer] if printer else []) + [str(path)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or 'Print queue rejected job')
        return result.stdout.strip()


class ButtonFilter:
    """Debounce the whole pad, reject chords, confirm only on clean release."""
    def __init__(self):
        self.reset(time.monotonic())

    def reset(self, now):
        self.raw = self.stable = None
        self.changed = now
        self.blocked = True
        self.confirm_pending = False
        self.repeat_at = float('inf')

    def sample(self, pressed, now, editing=False):
        raw = frozenset(pressed)
        if raw != self.raw:
            self.raw, self.changed = raw, now
        # Even a brief multi-button contact cancels the whole gesture.
        if len(raw) > 1 or (self.confirm_pending and raw not in (frozenset(), frozenset({'CENTER'}))):
            self.blocked = True
            self.confirm_pending = False
        if now-self.changed < .065:
            return None
        if self.blocked:
            if not raw:
                self.blocked = False
                self.stable = raw
            return None
        if raw != self.stable:
            old, self.stable = self.stable, raw
            if not raw:
                confirmed = self.confirm_pending and old == frozenset({'CENTER'})
                self.confirm_pending = False
                self.repeat_at = float('inf')
                return 'CENTER' if confirmed else None
            if old:
                # Direction changes without a release are not a new press.
                self.blocked = True
                self.confirm_pending = False
                return None
            key = next(iter(raw))
            if key == 'CENTER':
                self.confirm_pending = True
                return None
            self.repeat_at = now + .5
            return key
        if editing and len(raw) == 1 and now >= self.repeat_at:
            key = next(iter(raw))
            if key in ('UP', 'DOWN'):
                self.repeat_at = now + .12
                return key
        return None


class Pad:
    def __init__(self, pg):
        from gpiozero import Button
        self.pg = pg
        self.buttons = {}
        try:
            for name, pin in PINS.items():
                self.buttons[name] = Button(pin, pull_up=True, bounce_time=.05)
        except BaseException:
            self.close()
            raise
        self.filter = ButtonFilter()
        self.clock = pg.time.Clock()
        self.held_keys = set()
        self.keys = {pg.K_UP:'UP', pg.K_w:'UP', pg.K_DOWN:'DOWN', pg.K_s:'DOWN',
                     pg.K_RETURN:'CENTER', pg.K_SPACE:'CENTER',
                     pg.K_ESCAPE:'QUIT', pg.K_q:'QUIT'}

    def reset(self):
        self.filter.reset(time.monotonic())
        # Discard stale key-downs, but let key-up events clear held keys.
        self.pg.event.clear(self.pg.KEYDOWN)

    def poll(self, editing=False):
        self.clock.tick(40)
        action = None
        for e in self.pg.event.get():
            if e.type == self.pg.QUIT:
                return 'QUIT'
            if e.type == self.pg.KEYUP:
                self.held_keys.discard(e.key)
            if e.type == self.pg.KEYDOWN and e.key in self.keys and e.key not in self.held_keys:
                self.held_keys.add(e.key)
                k = self.keys[e.key]
                if k == 'QUIT': return k
                if action is None: action = k
        gpio = self.filter.sample({k for k,b in self.buttons.items() if b.is_pressed}, time.monotonic(), editing)
        return action if action is not None else gpio

    def close(self):
        for b in self.buttons.values(): b.close()
        self.buttons.clear()


def test_buttons():
    """Read GPIO states without launching camera, display or ComfyUI."""
    from gpiozero import Button
    buttons = {}
    try:
        for name, pin in PINS.items():
            buttons[name] = Button(pin, pull_up=True, bounce_time=.05)
        print('UP=BCM17, DOWN=BCM27, CENTER=BCM24. Press and release each. Ctrl+C to stop.', flush=True)
        filt = ButtonFilter()
        previous = None
        while True:
            pressed = {k for k,b in buttons.items() if b.is_pressed}
            if pressed != previous:
                print('Raw:', '+'.join(sorted(pressed)) or '(released)', flush=True)
                previous = pressed
            action = filt.sample(pressed, time.monotonic())
            if action: print('Accepted:', action, flush=True)
            time.sleep(.02)
    except KeyboardInterrupt:
        pass
    finally:
        for b in buttons.values(): b.close()


class App:
    def __init__(self, pg, args):
        self.pg, self.args = pg, args
        self.pad = self.cam = None
        self.photo = self.live = self.portrait = None
        self.guardian = None
        self.worker = None
        self.result = None
        self.state = 'home'
        self.selection = 0
        self.edit = None
        self.year, self.month, self.early = D.YEAR_START, 1, False
        self.birth_prior = (self.year, self.month, self.early)
        self.preview_only = False
        self.message = ('','')
        self.notice_target = 'home'
        self.entered = time.monotonic()
        self.running = True
        self.fallback = False
        self.printers = []
        self.selected_printer = None
        self.scan_error = ''
        self.done_title = self.done_detail = ''
        pg.display.init(); pg.font.init()
        try:
            self.screen = pg.display.set_mode((0,0), pg.FULLSCREEN)
            pg.display.set_caption('Self-Divinizer v2.3')
            pg.mouse.set_visible(False)
            self.canvas = pg.Surface((SIZE,SIZE))
            self.mask = pg.Surface((SIZE,SIZE), pg.SRCALPHA)
            self.mask.fill((0,0,0,255))
            pg.draw.circle(self.mask,(0,0,0,0),(400,400),399)
            self.fonts = {}
            self.pad = Pad(pg)
        except BaseException:
            if self.pad: self.pad.close()
            pg.quit(); raise

    def goto(self, state, selection=0):
        self.state, self.selection = state, selection
        self.edit = None
        self.entered = time.monotonic()
        self.pad.reset()

    def text(self, value, y, size=27, color=WHITE, serif=False, maxw=530):
        value = str(value)
        while True:
            key = (size, serif)
            if key not in self.fonts:
                self.fonts[key] = self.pg.font.SysFont('dejavuserif' if serif else 'dejavusans', size)
            f = self.fonts[key].render(value, True, color)
            if f.get_width() <= maxw or size <= 14: break
            size -= 1
        self.canvas.blit(f, f.get_rect(center=(400,y)))

    def base(self):
        self.canvas.fill(INK)
        for r,c,w in ((397,GOLD,2),(380,DIM,1),(362,(77,70,61),1)):
            self.pg.draw.circle(self.canvas,c,(400,400),r,w)

    def lotus(self, y=174):
        for angle in (-63,-32,0,32,63):
            a = math.radians(angle)
            pts=[]
            for i in range(61):
                t = 2*math.pi*i/60
                x = 24*math.sin(t)*(1-.35*math.cos(t))
                z = 76*(1-math.cos(t))/2
                pts.append((round(400+x*math.cos(a)+z*math.sin(a)),round(y-z*math.cos(a)+x*math.sin(a))))
            self.pg.draw.lines(self.canvas,GOLD,True,pts,2)

    def pill(self,label,y,selected,width=440,height=56):
        r=self.pg.Rect((800-width)//2,y-height//2,width,height)
        self.pg.draw.rect(self.canvas,SELECT if selected else PANEL,r,border_radius=height//2)
        self.pg.draw.rect(self.canvas,GOLD if selected else (107,97,76),r,2 if selected else 1,border_radius=height//2)
        self.text(label,y,28,GOLD if selected else WHITE,maxw=width-24)

    def footer(self, line1='UP / DOWN  -  SELECT', line2='CENTER  -  CONFIRM', y=662):
        self.text(line1,y,21,MUTED,maxw=420)
        self.text(line2,y+30,21,GOLD,maxw=355)

    def image_disc(self,img,cy=350,r=210,guide=False):
        if img is None: return
        n=2*r
        rgb=cv2.cvtColor(D.center_square(img,n),cv2.COLOR_BGR2RGB)
        surf=self.pg.image.frombuffer(rgb.tobytes(),(n,n),'RGB').convert_alpha()
        alpha=self.pg.Surface((n,n),self.pg.SRCALPHA)
        self.pg.draw.circle(alpha,(255,255,255,255),(r,r),r-1)
        surf.blit(alpha,(0,0),special_flags=self.pg.BLEND_RGBA_MULT)
        self.canvas.blit(surf,(400-r,cy-r))
        self.pg.draw.circle(self.canvas,GOLD,(400,cy),r,2)
        if guide:
            self.pg.draw.ellipse(self.canvas,GOLD,(400-int(r*.56),cy-int(r*.77),int(r*1.12),int(r*1.54)),2)

    def menu(self,labels,ev):
        if ev=='UP': self.selection=max(0,self.selection-1)
        elif ev=='DOWN': self.selection=min(len(labels)-1,self.selection+1)
        elif ev=='CENTER': return labels[self.selection]
        return None

    def birth_rows(self):
        rows=['year','month']
        if self.month==2: rows.append('early')
        return rows+['confirm','back']

    def open_birth(self):
        self.birth_prior=(self.year,self.month,self.early)
        self.goto('birth')

    def close_camera(self):
        if self.cam is not None:
            cam,self.cam=self.cam,None
            cam.close()
        self.live=None

    def open_camera(self):
        try:
            self.close_camera()
            self.cam=legacy.PiCamera()
            self.goto('camera')
        except Exception as exc:
            print('[camera]',exc,flush=True)
            self.notice('Camera unavailable','See SSH terminal','home')

    def notice(self,title,detail,target):
        self.message=(title,detail); self.notice_target=target
        self.goto('notice')

    def clear_session(self):
        self.close_camera()
        for im in (self.photo,self.portrait):
            if im is not None: im.fill(0)
        self.photo=self.portrait=self.guardian=None
        self.fallback=False
        self.printers=[]; self.selected_printer=None; self.scan_error=''
        self.done_title=self.done_detail=''
        self.year,self.month,self.early=D.YEAR_START,1,False
        self.preview_only=False

    def printer_options(self):
        # Tagged choices prevent a printer name from colliding with navigation.
        return [('printer', name) for name in self.printers] + [
            ('scan', 'Rescan printers'), ('export', 'Back to export menu'),
            ('home', 'Back to Beginning')]

    def scan_printers(self):
        self.result={}
        box=self.result
        self.selected_printer=None
        self.printers=[]
        self.scan_error=''
        def work():
            try: box['printers']=discover_printers()
            except Exception as exc:
                box['error']=str(exc)
                print('[printers]',exc,flush=True)
        self.worker=threading.Thread(target=work,daemon=True)
        self.goto('scan')
        self.worker.start()

    def finish_export(self,title,detail):
        self.done_title,self.done_detail=title,detail
        self.goto('export_done')

    def start_work(self,kind):
        self.result={}
        box=self.result
        image=(self.photo if kind=='generate' else self.portrait).copy()
        guardian=self.guardian
        printer=self.selected_printer
        def work():
            try:
                if kind=='generate':
                    jp=guardian[1]
                    name=D.deity_filename(jp)
                    if not name: raise RuntimeError('Missing deity image')
                    try:
                        out=comfy.swap(image,name)
                        if out is None or not out.size: raise RuntimeError('ComfyUI returned no image')
                    except Exception:
                        if not self.args.geometry_fallback: raise
                        if D.landmarks_for(D.key_of(jp)) is None: raise RuntimeError('Missing deity landmarks')
                        out=D._geometry_portrait(image,jp)
                        if out is None: raise RuntimeError('Geometry failed to detect face')
                        box['fallback']=True
                    box['image']=out  # retain original output resolution for export
                elif kind=='save': box['filename']=export_to_windows(image,self.args.export_port)
                elif kind=='print': box['job']=print_portrait(image,printer)
            except Exception as exc:
                box['error']=str(exc)
                print(f'[{kind}] {exc}',flush=True)
            finally: image.fill(0)
        self.worker=threading.Thread(target=work,daemon=True)
        self.goto(kind)
        self.worker.start()

    def handle(self,ev):
        if ev=='QUIT': self.running=False; return
        s=self.state
        if s=='home':
            choice=self.menu(HOME_OPTIONS,ev)
            if choice=='Start ritual': self.preview_only=False; self.open_birth()
            elif choice=='Camera preview': self.preview_only=True; self.open_camera()
            elif choice=='Exit application': self.goto('exit_confirm')
        elif s=='exit_confirm':
            choice=self.menu(['Cancel','Exit application'],ev)
            if choice=='Cancel': self.goto('home')
            elif choice=='Exit application': self.running=False
        elif s=='birth':
            rows=self.birth_rows()
            if self.edit:
                delta=1 if ev=='UP' else -1 if ev=='DOWN' else 0
                if self.edit=='year': self.year=min(D.YEAR_MAX,max(D.YEAR_MIN,self.year+delta))
                elif self.edit=='month' and delta: self.month=(self.month-1+delta)%12+1
                elif self.edit=='early' and delta: self.early=not self.early
                if ev=='CENTER':
                    self.edit=None
                    self.pad.reset()
            else:
                choice=self.menu(rows,ev)
                if choice in ('year','month','early'):
                    self.edit=choice
                    self.pad.reset()
                elif choice=='back':
                    self.year,self.month,self.early=self.birth_prior
                    self.goto('home')
                elif choice=='confirm':
                    self.guardian=guardian_for(self.year,self.month,self.early)
                    self.goto('guardian')
        elif s=='guardian':
            choice=self.menu(['Continue','Edit birth information','Back'],ev)
            if choice=='Continue': self.open_camera()
            elif choice=='Edit birth information': self.open_birth()
            elif choice=='Back': self.goto('home')
        elif s=='camera':
            choice=self.menu(['Capture','Back'],ev)
            if choice=='Capture' and self.live is not None:
                self.photo=self.live.copy(); self.close_camera(); self.goto('review')
            elif choice=='Back': self.close_camera(); self.goto('home' if self.preview_only else 'guardian')
        elif s=='review':
            choices=['Retake','Back'] if self.preview_only else ['Use this portrait','Retake','Back']
            choice=self.menu(choices,ev)
            if choice=='Use this portrait': self.start_work('generate')
            elif choice in ('Retake','Back'):
                if self.photo is not None: self.photo.fill(0); self.photo=None
                if choice=='Retake': self.open_camera()
                else: self.goto('home' if self.preview_only else 'guardian')
        elif s=='scan':
            if self.worker.is_alive(): return
            self.worker.join(); box=self.result; self.worker=None; self.result=None
            self.printers=box.get('printers',[])
            self.scan_error=box.get('error','')
            initial=self.printers.index(self.args.printer) if self.args.printer in self.printers else 0
            self.goto('printers',initial)
        elif s=='printers':
            choice=self.menu(self.printer_options(),ev)
            if choice:
                action,name=choice
                if action=='printer':
                    self.selected_printer=name; self.goto('print_confirm')
                elif action=='scan': self.scan_printers()
                elif action=='export': self.goto('export')
                elif action=='home': self.goto('release')
        elif s=='print_confirm':
            choice=self.menu(['Cancel','Print now','Back to Beginning'],ev)
            if choice=='Cancel': self.goto('printers',self.printers.index(self.selected_printer))
            elif choice=='Print now': self.start_work('print')
            elif choice=='Back to Beginning': self.goto('release')
        elif s=='export_done':
            choice=self.menu(DONE_OPTIONS,ev)
            if choice=='Back to Beginning': self.goto('release')
            elif choice=='Back to export menu': self.goto('export')
        elif s in ('generate','save','print'):
            if self.worker.is_alive(): return
            if s=='generate' and time.monotonic()-self.entered<D.SWAP_MIN_WAIT: return
            self.worker.join(); box=self.result; self.worker=None; self.result=None
            if 'error' in box:
                if s=='generate': self.notice('Transformation failed','See SSH terminal. Retry or retake.','review')
                elif s=='save': self.finish_export('Save failed','Check Windows export receiver.')
                else: self.finish_export('Print failed','Check printer or rescan.')
            elif s=='generate':
                self.portrait=box['image']; self.fallback=box.get('fallback',False)
                if self.photo is not None: self.photo.fill(0); self.photo=None
                self.goto('result')
            elif s=='save':
                print('[export] Saved on Windows:',box['filename'],flush=True)
                self.finish_export('Portrait saved','Saved in Windows exports folder.')
            else:
                print('[print]',box['job'],flush=True)
                self.finish_export('Print job submitted','Check printer for completion.')
        elif s=='result':
            # Explicit approval only; no timer or implicit export.
            choice=self.menu(RESULT_OPTIONS,ev)
            if choice=='Use this image':
                self.goto('export')
            elif choice=='Retake':
                # Preserve birth information and guardian, discard rejected result.
                if self.portrait is not None: self.portrait.fill(0)
                if self.photo is not None: self.photo.fill(0)
                self.portrait=self.photo=None
                self.fallback=False
                self.preview_only=False
                self.open_camera()
        elif s=='export':
            choice=self.menu(EXPORT_OPTIONS,ev)
            if choice=='Save to computer': self.start_work('save')
            elif choice=='Print out': self.scan_printers()
            elif choice in ('No thanks','Back to Beginning'): self.goto('release')
        elif s=='notice' and ev=='CENTER': self.goto(self.notice_target)
        elif s=='release' and time.monotonic()-self.entered>=D.FADE_OUT:
            self.clear_session(); self.goto('home')

    def draw(self):
        self.base(); s=self.state
        if s=='home':
            self.lotus(183); self.text('SELF-DIVINIZER',225,41,GOLD,True)
            self.text('R I T U A L   I N T E R F A C E',277,19,MUTED)
            for i,label in enumerate(HOME_OPTIONS): self.pill(label,374+i*76,i==self.selection)
            self.footer(y=632); self.text('V2.3',718,18,DIM)
        elif s=='exit_confirm':
            self.lotus(220); self.text('EXIT APPLICATION?',325,35,GOLD,True)
            self.text('Return to Raspberry Pi desktop',378,24,MUTED)
            for i,label in enumerate(['Cancel','Exit application']): self.pill(label,465+i*74,i==self.selection)
            self.footer(y=650)
        elif s=='birth':
            self.text('BIRTH INFORMATION',151,34,GOLD)
            if self.edit: self.text('Editing '+{'year':'year','month':'month','early':'February boundary'}[self.edit],198,22,GOLD)
            rows=self.birth_rows()
            labels={'year':f'Year   {self.year}','month':f'Month   {calendar.month_name[self.month]}','early':'Before Feb 4?   '+('Yes' if self.early else 'No'),'confirm':'Confirm','back':'Back'}
            for i,k in enumerate(rows):
                self.pill(labels[k]+('  *' if self.edit==k else ''),253+i*68,i==self.selection)
            self.footer('UP / DOWN  -  CHANGE' if self.edit else 'UP / DOWN  -  SELECT','CENTER  -  DONE' if self.edit else 'CENTER  -  OPEN',y=643)
        elif s=='guardian':
            branch,jp,sk,direction=self.guardian
            self.text('YOUR GUARDIAN',113,29,GOLD)
            self.image_disc(D.deity_image(jp),285,145)
            self.text(jp,459,36,GOLD,True)
            self.text(f'{branch}  /  {direction}',501,24,MUTED)
            for i,label in enumerate(['Continue','Edit birth information','Back']): self.pill(label,553+i*49,i==self.selection,390,43)
            self.footer(y=694,line1='UP / DOWN',line2='CENTER  -  OPEN')
        elif s=='camera':
            self.text('LIVE PREVIEW',111,30,GOLD)
            self.image_disc(self.live,350,213,True)
            for i,label in enumerate(['Capture','Back']): self.pill(label,607+i*55,i==self.selection,350,46)
            self.footer(y=700,line1='UP / DOWN',line2='CENTER  -  OPEN')
        elif s=='review':
            self.text('PORTRAIT CAPTURED',110,30,GOLD)
            self.image_disc(self.photo,333,193)
            choices=['Retake','Back'] if self.preview_only else ['Use this portrait','Retake','Back']
            for i,label in enumerate(choices): self.pill(label,569+i*51,i==self.selection,380,44)
            self.footer(y=705,line1='UP / DOWN',line2='CENTER  -  OPEN')
        elif s=='scan':
            self.lotus(295)
            self.text('FINDING PRINTERS',375,35,GOLD,True)
            self.text('Searching local CUPS and network',432,23,MUTED)
            self.text('.'*(1+int((time.monotonic()-self.entered)*2)%3),490,35,GOLD)
        elif s=='printers':
            self.text('SELECT PRINTER',136,35,GOLD,True)
            status=('Discovery unavailable - see SSH' if self.scan_error else
                    f'{len(self.printers)} printer(s) found' if self.printers else 'No printers found')
            self.text(status,192,24,MUTED)
            choices=self.printer_options()
            # Scroll a five-row window; all destinations remain selectable.
            first=max(0,min(self.selection-2,len(choices)-5))
            for i,(action,label) in enumerate(choices[first:first+5]):
                self.pill(label,270+i*65,self.selection==first+i,470,53)
            self.text(f'{self.selection+1} / {len(choices)}',610,19,DIM)
            self.footer(y=659)
        elif s=='print_confirm':
            self.lotus(195); self.text('CONFIRM PRINT',268,34,GOLD,True)
            self.text(self.selected_printer,330,27,WHITE,maxw=500)
            self.text('Monochrome portrait',375,23,MUTED)
            for i,label in enumerate(['Cancel','Print now','Back to Beginning']):
                self.pill(label,440+i*65,i==self.selection,440,54)
            self.footer(y=657)
        elif s=='export_done':
            self.lotus(244); self.text(self.done_title,320,35,GOLD,True)
            self.text(self.done_detail,383,24,WHITE)
            for i,label in enumerate(DONE_OPTIONS): self.pill(label,480+i*70,i==self.selection)
            self.footer(y=651)
        elif s in ('generate','save','print'):
            self.lotus(295)
            t=time.monotonic()-self.entered
            title={'generate':'Transforming your portrait','save':'Saving your portrait','print':'Preparing print'}[s]
            self.text(title,380,36,GOLD,True)
            self.text('.'*(1+int(t*2)%3),435,37,GOLD)
            self.text(f'{int(t)} s',489,23,MUTED)
            if s=='generate': self.text(self.guardian[1],550,27,WHITE)
        elif s=='result':
            self.text('YOUR DIVINIZED SELF',104,30,GOLD)
            self.text('Geometry fallback' if self.fallback else self.guardian[1],141,23,GOLD)
            self.image_disc(self.portrait,360,207)
            for i,label in enumerate(RESULT_OPTIONS):
                self.pill(label,603+i*54,i==self.selection,380,46)
            self.footer(y=705,line1='UP / DOWN  -  SELECT',line2='CENTER  -  CONFIRM')
        elif s=='export':
            self.text('IMAGE COMPLETE',112,33,GOLD,True)
            self.image_disc(self.portrait,269,121)
            for i,label in enumerate(EXPORT_OPTIONS): self.pill(label,435+i*59,i==self.selection,440,50)
            self.footer(y=684)
        elif s=='notice':
            self.lotus(280); self.text(self.message[0],365,36,GOLD,True)
            self.text(self.message[1],430,24,WHITE)
            self.pill('Continue',560,True,370); self.footer('', 'CENTER  -  CONTINUE',y=647)
        elif s=='release':
            self.image_disc(self.portrait,400,305)
            self.canvas.blit(self.mask,(0,0))
            shade=self.pg.Surface((SIZE,SIZE)); shade.fill((0,0,0))
            shade.set_alpha(int(255*min(1,(time.monotonic()-self.entered)/D.FADE_OUT)))
            self.canvas.blit(shade,(0,0))
        self.canvas.blit(self.mask,(0,0))
        w,h=self.screen.get_size(); side=min(w,h)
        self.screen.fill((0,0,0))
        self.screen.blit(self.canvas if side==SIZE else self.pg.transform.smoothscale(self.canvas,(side,side)),((w-side)//2,(h-side)//2))
        self.pg.display.flip()

    def run(self):
        try:
            print('Self-Divinizer v2.3: UP / DOWN / CENTER. Ctrl+C to quit.',flush=True)
            while self.running:
                if self.state=='camera':
                    try: self.live=self.cam.frame()
                    except Exception as exc:
                        print('[camera]',exc,flush=True); self.close_camera(); self.notice('Camera error','See SSH terminal','home')
                self.draw()
                self.handle(self.pad.poll(editing=self.state=='birth' and self.edit is not None))
        finally:
            try: self.clear_session()
            finally:
                self.pad.close(); self.pg.quit()
            if self.worker and self.worker.is_alive(): print('An already submitted server/print job may continue.',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host',default='127.0.0.1'); ap.add_argument('--port',type=int,default=18188)
    ap.add_argument('--export-port',type=int,default=18765)
    ap.add_argument('--printer',help='Optional preferred printer (preselected if discovered; still requires confirmation)')
    ap.add_argument('--geometry-fallback',action='store_true')
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--list-printers',action='store_true',help='Discover CUPS printers without starting the GUI')
    ap.add_argument('--test-buttons',action='store_true',help='Test raw and debounced GPIO input without server or display')
    args=ap.parse_args()
    if args.list_printers:
        try:
            names=discover_printers()
            print('\n'.join(names) if names else 'No printers found')
            return 0
        except Exception as exc:
            print('Printer discovery failed:',exc); return 1
    if args.test_buttons:
        test_buttons(); return 0
    legacy.configure(args)
    if not legacy.check(): return 1
    try:
        r=comfy.requests.get(f'http://127.0.0.1:{args.export_port}/health',timeout=2)
        r.raise_for_status(); assert r.json().get('service')=='self-divinizer-export'
        print('OK Windows export receiver')
    except Exception: print('NOTE: Windows export receiver unavailable; Save to computer will require it.')
    if args.check: return 0
    legacy.setup_display()
    import pygame as pg
    try: App(pg,args).run()
    except KeyboardInterrupt: pass
    return 0

if __name__=='__main__': raise SystemExit(main())
