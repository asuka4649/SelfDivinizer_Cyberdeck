#!/usr/bin/env python3
"""Self-Divinizer v2: three-button ritual UI, with optional Windows export and CUPS.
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
PINS = {'UP': 17, 'DOWN': 27, 'RIGHT': 23}  # LEFT and CENTER not required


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


def print_portrait(image, printer=None):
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


class Pad:
    def __init__(self, pg):
        from gpiozero import Button
        self.pg = pg
        self.buttons = {}
        self.queue = []
        try:
            for name, pin in PINS.items():
                self.buttons[name] = Button(pin, pull_up=True, bounce_time=.05)
        except BaseException:
            self.close()
            raise
        self.prev = {k: b.is_pressed for k,b in self.buttons.items()}
        self.repeat = {}
        self.clock = pg.time.Clock()
        self.keys = {pg.K_UP:'UP', pg.K_w:'UP', pg.K_DOWN:'DOWN', pg.K_s:'DOWN',
                     pg.K_RIGHT:'RIGHT', pg.K_d:'RIGHT', pg.K_RETURN:'RIGHT', pg.K_SPACE:'RIGHT',
                     pg.K_ESCAPE:'QUIT', pg.K_q:'QUIT'}

    def poll(self, editing=False):
        self.clock.tick(25)
        now = time.monotonic()
        for e in self.pg.event.get():
            if e.type == self.pg.QUIT:
                return 'QUIT'
            if e.type == self.pg.KEYDOWN and e.key in self.keys:
                k = self.keys[e.key]
                if k == 'QUIT': return k
                self.queue.append(k)
        for k,b in self.buttons.items():
            down = b.is_pressed
            if down and not self.prev[k]:
                self.queue.append(k)
                self.repeat[k] = now + .45
            elif down and editing and k in ('UP','DOWN') and now >= self.repeat.get(k, float('inf')):
                self.queue.append(k)
                self.repeat[k] = now + .095
            elif not down:
                self.repeat.pop(k, None)
            self.prev[k] = down
        return self.queue.pop(0) if self.queue else None

    def close(self):
        for b in self.buttons.values(): b.close()
        self.buttons.clear()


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
        self.birth_target = 'ritual'
        self.birth_prior = (self.year, self.month, self.early)
        self.preview_only = False
        self.message = ('','')
        self.notice_target = 'home'
        self.entered = time.monotonic()
        self.running = True
        self.fallback = False
        pg.display.init(); pg.font.init()
        try:
            self.screen = pg.display.set_mode((0,0), pg.FULLSCREEN)
            pg.display.set_caption('Self-Divinizer v2')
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
        self.pad.queue.clear()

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

    def footer(self, line1='UP / DOWN  -  SELECT', line2='RIGHT  -  CONFIRM', y=662):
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
        if ev=='UP': self.selection=(self.selection-1)%len(labels)
        elif ev=='DOWN': self.selection=(self.selection+1)%len(labels)
        elif ev=='RIGHT': return labels[self.selection]
        return None

    def birth_rows(self):
        rows=['year','month']
        if self.month==2: rows.append('early')
        return rows+['confirm','back']

    def open_birth(self,target):
        self.birth_target=target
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
        self.year,self.month,self.early=D.YEAR_START,1,False
        self.preview_only=False

    def start_work(self,kind):
        self.result={}
        box=self.result
        image=(self.photo if kind=='generate' else self.portrait).copy()
        guardian=self.guardian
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
                elif kind=='print': box['job']=print_portrait(image,self.args.printer)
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
            choice=self.menu(['Begin ritual','Birth information','Camera preview','Exit application'],ev)
            if choice=='Begin ritual': self.preview_only=False; self.open_birth('ritual')
            elif choice=='Birth information': self.open_birth('home')
            elif choice=='Camera preview': self.preview_only=True; self.open_camera()
            elif choice=='Exit application': self.running=False
        elif s=='birth':
            rows=self.birth_rows()
            if self.edit:
                delta=1 if ev=='UP' else -1 if ev=='DOWN' else 0
                if self.edit=='year': self.year=min(D.YEAR_MAX,max(D.YEAR_MIN,self.year+delta))
                elif self.edit=='month' and delta: self.month=(self.month-1+delta)%12+1
                elif self.edit=='early' and delta: self.early=not self.early
                if ev=='RIGHT': self.edit=None
            else:
                choice=self.menu(rows,ev)
                if choice in ('year','month','early'): self.edit=choice
                elif choice=='back':
                    self.year,self.month,self.early=self.birth_prior
                    self.goto('home')
                elif choice=='confirm':
                    self.guardian=guardian_for(self.year,self.month,self.early)
                    if self.birth_target=='home': self.goto('home')
                    else: self.goto('guardian')
        elif s=='guardian':
            choice=self.menu(['Continue','Edit birth information','Back'],ev)
            if choice=='Continue': self.open_camera()
            elif choice=='Edit birth information': self.open_birth('ritual')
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
        elif s in ('generate','save','print'):
            if self.worker.is_alive(): return
            if s=='generate' and time.monotonic()-self.entered<D.SWAP_MIN_WAIT: return
            self.worker.join(); box=self.result; self.worker=None; self.result=None
            if 'error' in box:
                if s=='generate': self.notice('Transformation failed','See SSH terminal. Retry or retake.','review')
                elif s=='save': self.notice('Save failed','Check Windows export receiver.','export')
                else: self.notice('Printer unavailable','Check CUPS and printer queue.','export')
            elif s=='generate':
                self.portrait=box['image']; self.fallback=box.get('fallback',False)
                if self.photo is not None: self.photo.fill(0); self.photo=None
                self.goto('result')
            elif s=='save':
                print('[export] Saved on Windows:',box['filename'],flush=True)
                self.notice('Portrait saved','Saved in Windows exports folder.','export')
            else:
                print('[print]',box['job'],flush=True)
                self.notice('Print job submitted','Check printer for completion.','export')
        elif s=='result':
            if ev=='RIGHT' or time.monotonic()-self.entered>=D.STABILIZE_HOLD: self.goto('export')
        elif s=='export':
            choice=self.menu(['Save to computer','Print out','No thanks','Back to portrait'],ev)
            if choice=='Save to computer': self.start_work('save')
            elif choice=='Print out': self.start_work('print')
            elif choice=='No thanks': self.goto('release')
            elif choice=='Back to portrait': self.goto('result')
        elif s=='notice' and ev=='RIGHT': self.goto(self.notice_target)
        elif s=='release' and time.monotonic()-self.entered>=D.FADE_OUT:
            self.clear_session(); self.goto('home')

    def draw(self):
        self.base(); s=self.state
        if s=='home':
            self.lotus(183); self.text('SELF-DIVINIZER',225,41,GOLD,True)
            self.text('R I T U A L   I N T E R F A C E',277,19,MUTED)
            for i,label in enumerate(['Begin ritual','Birth information','Camera preview','Exit application']): self.pill(label,352+i*68,i==self.selection)
            self.footer(y=632); self.text('V2.0',718,18,DIM)
        elif s=='birth':
            self.text('BIRTH INFORMATION',151,34,GOLD)
            rows=self.birth_rows()
            labels={'year':f'Year   {self.year}','month':f'Month   {calendar.month_name[self.month]}','early':'Before Feb 4?   '+('Yes' if self.early else 'No'),'confirm':'Confirm','back':'Back'}
            for i,k in enumerate(rows):
                self.pill(labels[k]+('  *' if self.edit==k else ''),253+i*68,i==self.selection)
            self.footer('UP / DOWN  -  CHANGE' if self.edit else 'UP / DOWN  -  SELECT','RIGHT  -  DONE' if self.edit else 'RIGHT  -  OPEN',y=643)
        elif s=='guardian':
            branch,jp,sk,direction=self.guardian
            self.text('YOUR GUARDIAN',113,29,GOLD)
            self.image_disc(D.deity_image(jp),285,145)
            self.text(jp,459,36,GOLD,True)
            self.text(f'{branch}  /  {direction}',501,24,MUTED)
            for i,label in enumerate(['Continue','Edit birth information','Back']): self.pill(label,553+i*49,i==self.selection,390,43)
            self.footer(y=704,line1='UP / DOWN',line2='RIGHT  -  OPEN')
        elif s=='camera':
            self.text('LIVE PREVIEW',111,30,GOLD)
            self.image_disc(self.live,350,213,True)
            for i,label in enumerate(['Capture','Back']): self.pill(label,607+i*55,i==self.selection,350,46)
            self.footer(y=715,line1='UP / DOWN',line2='RIGHT  -  OPEN')
        elif s=='review':
            self.text('PORTRAIT CAPTURED',110,30,GOLD)
            self.image_disc(self.photo,333,193)
            choices=['Retake','Back'] if self.preview_only else ['Use this portrait','Retake','Back']
            for i,label in enumerate(choices): self.pill(label,569+i*51,i==self.selection,380,44)
            self.footer(y=718,line1='UP / DOWN',line2='RIGHT  -  OPEN')
        elif s in ('generate','save','print'):
            self.lotus(295)
            t=time.monotonic()-self.entered
            title={'generate':'Transforming your portrait','save':'Saving your portrait','print':'Preparing print'}[s]
            self.text(title,380,36,GOLD,True)
            self.text('.'*(1+int(t*2)%3),435,37,GOLD)
            self.text(f'{int(t)} s',489,23,MUTED)
            if s=='generate': self.text(self.guardian[1],550,27,WHITE)
        elif s=='result':
            self.text('YOUR DIVINIZED SELF',108,30,GOLD)
            self.image_disc(self.portrait,390,273)
            self.text('Geometry fallback' if self.fallback else self.guardian[1],689,25,GOLD)
            self.text('RIGHT  -  EXPORT',732,20,MUTED,maxw=300)
        elif s=='export':
            self.text('IMAGE COMPLETE',112,33,GOLD,True)
            self.image_disc(self.portrait,269,121)
            for i,label in enumerate(['Save to computer','Print out','No thanks','Back to portrait']): self.pill(label,435+i*59,i==self.selection,440,50)
            self.footer(y=684)
        elif s=='notice':
            self.lotus(280); self.text(self.message[0],365,36,GOLD,True)
            self.text(self.message[1],430,24,WHITE)
            self.pill('Continue',560,True,370); self.footer('', 'RIGHT  -  CONTINUE',y=647)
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
            print('Self-Divinizer v2: UP / DOWN / RIGHT. Ctrl+C to quit.',flush=True)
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
    ap.add_argument('--printer',help='Optional CUPS printer queue name')
    ap.add_argument('--geometry-fallback',action='store_true')
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args(); legacy.configure(args)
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
