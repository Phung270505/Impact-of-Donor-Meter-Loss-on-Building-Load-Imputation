"""Worker telemetry only; the coordinating process owns tqdm and the clock."""

import os
import time
import sys
import logging
from pathlib import Path
from tqdm import tqdm
from energy_gap.common import write_json

_state = {}
_last = 0.0


def publish_progress(force=False, **fields):
    global _last
    if fields.get("phase") and fields["phase"] != _state.get("phase"):
        for key in ("item", "completed", "total", "epoch", "val_nmae"):
            _state.pop(key, None)
    _state.update(fields)
    path = os.environ.get("ENERGY_GAP_PROGRESS")
    if path and (force or time.monotonic() - _last >= 1):
        try:
            write_json(Path(path), dict(_state, updated_at=time.time()))
            _last = time.monotonic()
        except OSError:
            pass  # Progress is optional; result/checkpoint writes are mandatory.


def duration(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}"


class StageDisplay:
    def __init__(self, label, stage):
        self.label, self.stage, self.heartbeat = label, stage, 0.0
        self.phase = None
        self.rate_start_elapsed = 0.0
        self.rate_start_completed = 0.0
        self.last_completed = None
        self.bar = tqdm(
            total=None,
            desc=label,
            unit="item",
            dynamic_ncols=True,
            disable=not sys.stderr.isatty(),
        )

    def update(self, info, elapsed):
        completed, total = info.get("completed"), info.get("total")
        phase = info.get("phase", self.stage)
        if phase != self.phase or (
            completed is not None
            and self.last_completed is not None
            and completed < self.last_completed
        ):
            self.phase = phase
            self.rate_start_elapsed = elapsed
            self.rate_start_completed = completed or 0.0
            self.bar.total, self.bar.n = None, 0
        self.last_completed = completed
        if total is not None and completed is not None:
            self.bar.total, self.bar.n = total, completed
        text = f'{info.get("phase", self.stage)} {info.get("item", "")} elapsed={duration(elapsed)}'
        if info.get("fit_started_at"):
            text += f' train={duration(time.time()-info["fit_started_at"])}'
        if info.get("epoch"):
            text += f' epoch={info["epoch"]}'
        advanced = (completed or 0) - self.rate_start_completed
        if total and advanced > 0 and elapsed > self.rate_start_elapsed:
            remaining = (
                (elapsed - self.rate_start_elapsed)
                / advanced
                * max(0, total - completed)
            )
            text += f" ETA={duration(remaining)}"
        self.bar.set_postfix_str(text, refresh=False)
        self.bar.refresh()
        if elapsed - self.heartbeat >= 10:
            if not sys.stderr.isatty():
                logging.info("%s | %s", self.label, text)
            self.heartbeat = elapsed

    def close(self):
        self.bar.close()
