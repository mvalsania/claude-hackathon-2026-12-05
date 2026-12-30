"""Step-by-step event log that the viewer (env/viewer.py) streams. One JSON object per line."""
import json
import threading
import time
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "results" / "live" / "events.jsonl"
_lock = threading.Lock()


def reset():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text("")


def emit(kind, **fields):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(LOG, "a") as f:
        f.write(json.dumps({"t": kind, "time": time.time(), **fields}, ensure_ascii=False) + "\n")
