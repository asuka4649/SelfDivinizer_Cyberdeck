#!/usr/bin/env python3
"""Windows companion: receive an explicitly selected PNG over a loopback SSH tunnel.
Standard library only. No arbitrary client filenames or paths. Ctrl+C to stop.
"""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import uuid

MAX_BYTES = 32 * 1024 * 1024
PNG = b'\x89PNG\r\n\x1a\n'


def make_handler(directory):
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data):
            raw=json.dumps(data).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)))
            self.end_headers(); self.wfile.write(raw)
        def do_GET(self):
            if self.path=='/health': self.reply(200,{'service':'self-divinizer-export'})
            else: self.reply(404,{'error':'Not found'})
        def do_POST(self):
            if self.path!='/export': self.reply(404,{'error':'Not found'}); return
            if self.headers.get('Content-Type')!='image/png': self.reply(415,{'error':'Expected PNG'}); return
            try: n=int(self.headers.get('Content-Length','0'))
            except ValueError: n=0
            if not 8<n<=MAX_BYTES: self.reply(413,{'error':'Invalid image size'}); return
            self.connection.settimeout(20)
            try: data=self.rfile.read(n)
            except (TimeoutError,OSError): self.reply(408,{'error':'Upload interrupted'}); return
            if len(data)!=n or not data.startswith(PNG): self.reply(400,{'error':'Invalid PNG'}); return
            name=f"self_divinizer_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.png"
            dest=directory/name
            try:
                with dest.open('xb') as f: f.write(data)
            except OSError: self.reply(500,{'error':'Unable to save image'}); return
            print('Saved:',dest,flush=True)
            self.reply(201,{'filename':name})
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent/'exports')
    p.add_argument('--port',type=int,default=18765)
    a=p.parse_args(); directory=a.directory.resolve(); directory.mkdir(parents=True,exist_ok=True)
    with ThreadingHTTPServer(('127.0.0.1',a.port),make_handler(directory)) as server:
        print(f'Self-Divinizer export receiver: http://127.0.0.1:{a.port}',flush=True)
        print(f'Saving selected portraits to: {directory}',flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass

if __name__=='__main__': main()
