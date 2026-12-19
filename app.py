import argparse
import json
import os
import subprocess
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock, Timer
import webbrowser


WEB = Path(__file__).parent / "web"
ANALYSIS_LOCK = Lock()


class RoadIQHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB, **kwargs)

    def end_headers(self):
        if self.path.split("?", 1)[0] in {"/", "/index.html", "/app.js", "/style.css", "/score.js", "/track.js"}:
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/analyze":
            return self.send_error(404)
        if self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
            return self.send_json(403, {"error": "Откройте интерфейс RoadIQ по локальному адресу."})
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,10}", length) or not 0 < int(length) <= 500 * 1024**2:
            return self.send_json(413, {"error": "Выберите видео размером до 500 МБ."})
        if not ANALYSIS_LOCK.acquire(blocking=False):
            return self.send_json(409, {"error": "Сейчас уже анализируется другое видео."})
        try:
            with TemporaryDirectory(prefix="roadiq-") as work:
                video = Path(work) / "input.video"
                remaining = int(length)
                self.connection.settimeout(30)
                with video.open("wb") as stream:
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 1024**2))
                        if not chunk:
                            return self.send_json(400, {"error": "Видео передано не полностью."})
                        stream.write(chunk)
                        remaining -= len(chunk)
                root = WEB.parent
                env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", YOLO_CONFIG_DIR=work)
                result = subprocess.run(
                    [str(root / ".venv/Scripts/python.exe"), str(root / "analyze_video.py"), str(video)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900, env=env,
                    creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
                )
                if result.returncode:
                    self.log_error("%s", result.stderr[-1500:])
                    return self.send_json(422, {"error": "Не удалось проанализировать видео. Проверьте формат и длительность до 10 минут."})
                self.send_json(200, json.loads(result.stdout.splitlines()[-1]))
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            self.log_error("%s", error)
            self.send_json(500, {"error": "Не удалось запустить или завершить анализ."})
        finally:
            ANALYSIS_LOCK.release()

    def do_GET(self):
        request_range = self.headers.get("Range")
        if self.path != "/demo.mp4" or not request_range or not (WEB / "demo.mp4").is_file():
            return super().do_GET()
        with (WEB / "demo.mp4").open("rb") as video:
            size = video.seek(0, 2)
            match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", request_range)
            start, end = size, size - 1
            if match:
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), size - 1) if last else size - 1
                elif last:
                    start = max(0, size - int(last))
            if not 0 <= start <= end < size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            remaining = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(remaining))
            self.end_headers()
            video.seek(start)
            try:
                while remaining:
                    block = video.read(min(remaining, 64 * 1024))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass


def main():
    parser = argparse.ArgumentParser(description="Локальный интерфейс RoadIQ")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), RoadIQHandler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"RoadIQ: {url}", flush=True)
        if not args.no_browser:
            Timer(0.3, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
