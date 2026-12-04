"""A small local web server for the review page (Python standard library only).

It listens on 127.0.0.1, so only this computer can reach it. Nothing is
uploaded anywhere: the page, the audio and the correction log stay local.

    GET  /                 the review page
    GET  /api/state        transcript, corrections, timing
    GET  /audio            the recording (supports Range requests for seeking)
    POST /api/correct      {"target": {...}, "edited": "...", "add_to_glossary": false}
    POST /api/revert       {"id": 3}
    POST /api/activity     {"active": 5.0, "listening": 2.0}
    POST /api/export       writes <name>.reviewed.* and returns the paths
"""
from __future__ import annotations

import json
import mimetypes
import re
import shutil
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from .review import ReviewSession

# Formats every current browser plays; anything else is converted to MP3 once.
BROWSER_AUDIO = {".mp3", ".m4a", ".mp4", ".wav", ".ogg", ".opus", ".webm", ".flac", ".aac"}
MAX_BODY = 1 << 20


def playable_audio(src: Path, workdir: Path) -> Path:
    if src.suffix.lower() in BROWSER_AUDIO:
        return src
    dst = workdir / f"{src.stem}.mp3"
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
                        "-vn", "-ac", "1", "-b:a", "64k", str(dst)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"could not convert {src.name} for playback: {r.stderr.strip()[-200:]}")
    return dst


def make_handler(session: ReviewSession, audio: Path | None):
    page = resources.files("whisperplus").joinpath("review_ui/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "whisperplus-review"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, data):
            self._send(code, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("request too large")
            raw = self.rfile.read(n) if n else b"{}"
            data = json.loads(raw or b"{}")
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            return data

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if path == "/api/state":
                return self._json(200, session.state())
            if path == "/audio":
                return self._audio()
            if path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            self._json(404, {"error": "not found"})

        def _audio(self):
            if audio is None:
                return self._json(404, {"error": "no audio: start the review with --audio FILE"})
            size = audio.stat().st_size
            ctype = mimetypes.guess_type(audio.name)[0] or "application/octet-stream"
            if ctype == "audio/x-wav":
                ctype = "audio/wav"
            rng = self.headers.get("Range")
            m = re.match(r"bytes=(\d*)-(\d*)$", rng or "")
            if not m or (not m.group(1) and not m.group(2)):
                with audio.open("rb") as f:
                    return self._send(200, f.read(), ctype, {"Accept-Ranges": "bytes"})
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:  # "bytes=-500": the last 500 bytes
                start, end = max(size - int(m.group(2)), 0), size - 1
            end = min(end, size - 1)
            if start > end or start >= size:
                return self._send(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
            with audio.open("rb") as f:
                f.seek(start)
                chunk = f.read(end - start + 1)
            self._send(206, chunk, ctype, {"Accept-Ranges": "bytes",
                                           "Content-Range": f"bytes {start}-{end}/{size}"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                body = self._body()
                act = body.get("activity")
                if isinstance(act, dict) and path != "/api/activity":
                    # time the page hadn't reported yet: count it BEFORE the
                    # action, so time-to-first-edit includes it
                    session.record_activity(act.get("active", 0), act.get("listening", 0))
                if path == "/api/correct":
                    res = session.correct(body.get("target") or {}, body.get("edited", ""),
                                          bool(body.get("add_to_glossary", False)))
                    return self._json(200, {**res, "state": session.state()})
                if path == "/api/revert":
                    ok = session.revert(int(body.get("id", -1)))
                    return self._json(200 if ok else 404, {"reverted": ok, "state": session.state()})
                if path == "/api/activity":
                    t = session.record_activity(body.get("active", 0), body.get("listening", 0))
                    return self._json(200, {"timing": t})
                if path == "/api/export":
                    paths = session.export()
                    return self._json(200, {"written": [str(p) for p in paths],
                                            "timing": session.log["timing"],
                                            "gap_summary": session.gap_summary()})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self._json(400, {"error": str(e)})
            self._json(404, {"error": "not found"})

    return Handler


def serve(session: ReviewSession, port: int = 8765, open_browser: bool = True) -> None:
    import webbrowser

    workdir = Path(tempfile.mkdtemp(prefix="wp_review_"))
    try:
        audio = playable_audio(session.audio_path, workdir) if session.audio_path else None
        httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session, audio))
        url = f"http://127.0.0.1:{httpd.server_address[1]}/"
        print(f"Review page: {url}")
        print(f"Corrections are saved as you go to {session.log_path}")
        print("Press Ctrl+C to stop.")
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        import signal

        def _stop(*_):
            raise KeyboardInterrupt
        try:
            signal.signal(signal.SIGTERM, _stop)  # print the summary on kill too
        except ValueError:  # not in the main thread
            pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            t = session.log["timing"]
            print(f"\nActive review time: {t['active_seconds'] / 60:.1f} min "
                  f"(listening {t['listening_seconds'] / 60:.1f} min); "
                  f"{len(session.log['corrections'])} correction(s).")
            g = session.gap_summary()
            if g["skipped_stretches"]:
                print(f"Skipped stretches: {g['speech_confirmed']} speech confirmed, "
                      f"{g['no_speech']} no speech, {g['not_yet_reviewed']} not yet reviewed. "
                      f"Total gap time containing confirmed speech: "
                      f"{g['total_gap_time_containing_confirmed_speech_s']:.1f} s")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
