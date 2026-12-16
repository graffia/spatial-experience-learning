"""Loopback-only viewer. No file browsing, remote resources or uploads."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / 'index.html'


class Preview(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get('Host') != '127.0.0.1:8765':
            return self.send_error(403)
        if self.path in ('/', '/index.html'):
            body = PAGE.read_bytes()
        elif self.path in ('/mobile', '/desktop'):
            width, height = (390, 844) if self.path == '/mobile' else (1440, 960)
            body = (f'<!doctype html><title>Preview {width}</title>'
                    f'<style>body{{background:#394657;margin:0}}iframe{{border:0;'
                    f'transform-origin:top left;transform:scale(min(1,calc(100vw / {width}px)))}}</style>'
                    f'<iframe width="{width}" height="{height}" src="/"></iframe>').encode()
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Security-Policy', "default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-src 'self'; frame-ancestors 'self'")
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', 8765), Preview).serve_forever()
