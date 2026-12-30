"""Local viewer: environment and agent side by side, plus a reward chart that updates live.

    python3 env/viewer.py            # then open http://localhost:8774

It streams results/live/events.jsonl. That file is written by
  - a live run:  .venv/bin/python env/run_eval.py diagnosis --live [--cases 5]
  - a replay of a saved run, started from the page (no API calls).
Runs on this machine only; nothing is uploaded.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from events import LOG, emit, reset

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PAGE = Path(__file__).resolve().parent / "viewer.html"
PORT = int(os.environ.get("PORT", 8774))
PACE = {"obs": 0.05, "action": 0.05, "reward": 0.05, "episode_start": 0.05, "episode_end": 0.05}  # the page paces display itself
_replay = {"stop": threading.Event(), "thread": None}


def model_of(filename, policy):
    if policy == "oracle":
        return None
    stem = Path(filename).stem
    return stem.split("results_", 1)[1] if "results_" in stem else "claude-opus-5-5"


def sources():
    out = []
    for f in sorted(RESULTS.glob("*_results*.json")):
        rows = json.load(open(f))
        env = "diagnosis"
        for p in dict.fromkeys(r["policy"] for r in rows):
            m = model_of(f.name, p)
            n = sum(r["policy"] == p for r in rows)
            out.append({"id": f"{f.name}|{p}", "label": f"{env}: {p}{' (' + m + ')' if m else ''}, {n} episodes"})
    return out


def diagnosis_intro(case_id):
    for name in ["data/samples/epilepsy/workup_cases.jsonl", "data/samples/workup_cases.jsonl"]:
        for line in open(ROOT / name):
            c = json.loads(line)
            if c["id"] == case_id:
                v = c["visible"]
                return (f"Patient: {v['demographics']}. Chief complaint: {v['chief_complaint']}. "
                        f"Task: {v['objective']}"), v["chief_complaint"]
    return case_id, case_id


def replay(source_id, speed):
    fname, policy = source_id.split("|")
    rows = [r for r in json.load(open(RESULTS / fname)) if r["policy"] == policy]
    env = "diagnosis"
    model = model_of(fname, policy)
    stop = _replay["stop"]

    def say(kind, **kw):
        if stop.is_set():
            raise StopIteration
        emit(kind, replay=True, **kw)
        time.sleep(PACE.get(kind, 0.5) / speed)

    try:
        for r in rows:
            intro, title = diagnosis_intro(r["case"])
            say("episode_start", env=env, policy=policy, model=model, case=r["case"], title=title)
            say("obs", text=intro)
            for s in r["steps"]:
                say("action", text=f"{s['action']['type'].upper()}: {s['action']['request']}")
                if s["observation"]:
                    say("obs", text=s["observation"])
            say("reward", value=r["reward"], detail={"correct": r["correct"], "truth": r["truth"], "tests": r["tests"]})
            say("episode_end", value=r["reward"])
    except StopIteration:
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/sources":
            return self._send(200, json.dumps(sources()))
        if url.path == "/events":
            return self.stream()
        self._send(404, "{}")

    def do_POST(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path == "/replay":
            self.stop_replay()
            _replay["stop"] = threading.Event()
            t = threading.Thread(target=replay, args=(q["source"][0], float(q.get("speed", ["1"])[0])), daemon=True)
            _replay["thread"] = t
            t.start()
            return self._send(200, "{}")
        if url.path == "/stop":
            self.stop_replay()
            return self._send(200, "{}")
        if url.path == "/clear":
            self.stop_replay()
            reset()
            return self._send(200, "{}")
        self._send(404, "{}")

    @staticmethod
    def stop_replay():
        _replay["stop"].set()
        if _replay["thread"]:
            _replay["thread"].join(timeout=3)

    def stream(self):
        """Server-sent events: every line of the log from the start, then new lines as they arrive."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        pos, buf = 0, ""
        try:
            while True:
                size = LOG.stat().st_size if LOG.exists() else 0
                if size < pos:  # log was cleared or a new live run started
                    pos, buf = 0, ""
                    self.wfile.write(b"event: reset\ndata: {}\n\n")
                if size > pos:
                    with open(LOG) as f:
                        f.seek(pos)
                        buf += f.read()
                        pos = f.tell()
                    *lines, buf = buf.split("\n")
                    for line in lines:
                        if line.strip():
                            self.wfile.write(f"data: {line}\n\n".encode())
                else:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
                time.sleep(0.25)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.touch()
    print(f"Viewer on http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
