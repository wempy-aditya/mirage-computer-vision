"""Lightweight local web UI for the Mirage vision model (Cactus-Compute).

Uses only the Python standard library for the HTTP server; the only runtime
dependency is `cactus-compute` (already installed in .venv).

Run:
    .venv/Scripts/python.exe app.py
Then open http://127.0.0.1:8000 (a browser tab opens automatically).

The server binds to localhost only. Images are processed locally and never
leave this machine.
"""

import json
import os
import sys
import threading
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Opt out of anonymous usage counts before importing the package.
os.environ.setdefault("CACTUS_TELEMETRY", "0")
os.environ.setdefault("DO_NOT_TRACK", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_HTML = os.path.join(BASE_DIR, "index.html")
SAMPLE_IMAGE = os.path.join(BASE_DIR, "samples", "overview.png")

# Lazily-loaded singleton model + a lock so inference is serialized.
_vision = None
_vision_lock = threading.Lock()
_infer_lock = threading.Lock()


def get_vision():
    global _vision
    if _vision is None:
        with _vision_lock:
            if _vision is None:
                import cactus  # imported lazily so server startup stays instant
                _vision = cactus.Mirage()
    return _vision


def _strip_masks(obj):
    """Recursively remove heavy segmentation `mask` arrays from a result."""
    if isinstance(obj, list):
        return [_strip_masks(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _strip_masks(v) for k, v in obj.items() if k != "mask"}
    return obj


def run_inference(image_bytes: bytes, mode: str, params: dict):
    """Call Mirage. Returns a JSON-serializable result."""
    vision = get_vision()
    with _infer_lock:
        if mode == "extract":
            raw_form = params.get("form", [""])[0]
            try:
                form = json.loads(raw_form)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Form JSON tidak valid: {exc}") from exc
            if not isinstance(form, dict):
                raise ValueError("Form harus berupa objek JSON, mis. {\"judul\": {\"type\": \"string\"}}.")
            return vision.extract(image_bytes, form)

        language = params.get("language", [""])[0].strip()
        keywords = params.get("keywords", [""])[0].strip()

        if mode == "live":
            # Continuous webcam frames: normal describe, but drop the large
            # per-object mask arrays to keep the HTTP payload small.
            kwargs = {}
            if language:
                kwargs["language"] = language
            result = vision.describe(image_bytes, **kwargs)
            return _strip_masks(result)

        # default: describe
        kwargs = {}
        if language:
            kwargs["language"] = language
        if keywords:
            kwargs["keywords"] = [k.strip() for k in keywords.split(",") if k.strip()]
        return vision.describe(image_bytes, **kwargs)


class Handler(BaseHTTPRequestHandler):
    server_version = "MirageUI/1.0"

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: str, content_type: str):
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            self._send_json(404, {"ok": False, "error": "File tidak ditemukan."})
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_file(INDEX_HTML, "text/html; charset=utf-8")
        elif path == "/api/sample":
            self._send_file(SAMPLE_IMAGE, "image/png")
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._send_json(404, {"ok": False, "error": "Rute tidak dikenal."})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/analyze":
            self._send_json(404, {"ok": False, "error": "Rute tidak dikenal."})
            return

        params = urllib.parse.parse_qs(parsed.query)
        mode = params.get("mode", ["describe"])[0]

        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except (TypeError, ValueError):
            length = 0
        image_bytes = self.rfile.read(length) if length > 0 else b""

        if not image_bytes:
            self._send_json(400, {"ok": False, "error": "Tidak ada data gambar yang dikirim."})
            return
        if mode not in ("describe", "extract", "live"):
            self._send_json(400, {"ok": False, "error": f"Mode tidak dikenal: {mode!r}."})
            return

        try:
            result = run_inference(image_bytes, mode, params)
        except ValueError as exc:
            # Kesalahan input klien: form JSON tidak valid atau bukan objek.
            self._send_json(400, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 - kegagalan inferensi atau server
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return

        self._send_json(200, {"ok": True, "mode": mode, "result": result})


def find_port(preferred: int) -> tuple[ThreadingHTTPServer, int]:
    candidates = [preferred]
    for p in (8000, 8010, 8020, 8080, 7860):
        if p not in candidates:
            candidates.append(p)
    last_err = None
    for port in candidates:
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            httpd.daemon_threads = True
            return httpd, port
        except OSError as exc:
            last_err = exc
            continue
    raise SystemExit(f"Tidak bisa membuka port. Error terakhir: {last_err}")


def main():
    no_browser = "--no-browser" in sys.argv
    port = 8000
    if "--port" in sys.argv:
        try:
            port = int(sys.argv[sys.argv.index("--port") + 1])
        except (IndexError, ValueError):
            pass

    httpd, actual_port = find_port(port)
    url = f"http://127.0.0.1:{actual_port}"
    print(f"Mirage UI berjalan di {url}")
    print("Tekan Ctrl+C untuk berhenti.")

    if not no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nBerhenti.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
