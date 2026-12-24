"""Progress lines (completed steps, rate, ETA) for long-running loops."""
import json
import time
from pathlib import Path


class Progress:
    def __init__(self, path, total, label, interval_seconds=30.0, initial_completed=0):
        if total < 1 or not 0 <= initial_completed <= total:
            raise ValueError("Progress total must be positive")
        self.path, self.total, self.label, self.initial_completed = Path(path), total, label, initial_completed
        self.interval, self.started, self.last = interval_seconds, time.monotonic(), None

    def emit(self, completed, *, force=False):
        now = time.monotonic()
        if not force and self.last is not None and now - self.last < self.interval:
            return None
        if not 0 <= completed <= self.total:
            raise ValueError("Progress completed is outside total")
        elapsed = now - self.started
        rate = (completed-self.initial_completed) / elapsed if elapsed else 0.0
        event = {"label": self.label, "completed": completed, "total": self.total,
                 "elapsed_seconds": elapsed, "rate_per_second": rate,
                 "eta_seconds": ((self.total-completed)/rate if rate else None)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
        print(json.dumps({"progress": event}, sort_keys=True), flush=True)
        self.last = now
        return event
