from __future__ import annotations
import time
import uuid
import math
import json
import logging
import os
from pathlib import Path
from energy_gap.common import ROOT, digest, read_json, write_json
from energy_gap.paths import artifact_root


def _charged(job):
    return job["charged_seconds"] if "charged_seconds" in job else job["reserved_seconds"]


def _validate_ledger(data):
    try:
        if not isinstance(data["study"], str) or not isinstance(data["jobs"], list):
            raise ValueError("Invalid training ledger structure")
        ids = [job["id"] for job in data["jobs"]]
        if len(ids) != len(set(ids)) or any(
            not math.isfinite(_charged(job))
            or _charged(job) < 0
            or (job.get("reserved_seconds") is not None and job["reserved_seconds"] <= 0)
            or (
                job.get("reserved_seconds") is None
                and (job.get("limit_policy") != "tracking_only" or "charged_seconds" not in job)
            )
            for job in data["jobs"]
        ):
            raise ValueError("Invalid training ledger costs/jobs")
        sequence = data.get("ledger_sequence", 0)
        if type(sequence) is not int or sequence < 0:
            raise ValueError("Invalid training ledger sequence")
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid training ledger; refuse to reset or ignore it") from exc


def _preserve_costs(previous, updated):
    """Recovery must never drop an old job or decrease an already recorded cost."""
    if previous["study"] != updated["study"]:
        raise ValueError("Training journal belongs to another study")
    jobs = {job["id"]: job for job in updated["jobs"]}
    for job in previous["jobs"]:
        if job["id"] not in jobs or _charged(jobs[job["id"]]) < _charged(job):
            raise ValueError("Training journal would discard recorded training time")


def load_training_ledger(path=None, *, scope=None):
    """Read the latest durable state, including updates not checkpointed to JSON.

    Journals are append-only, checksummed and ordered. A process crash can leave
    an incomplete final line; only that uncommitted tail is ignored. Completed
    malformed/checksum-invalid records are rejected, never silently skipped.
    """
    path = Path(path) if path is not None else artifact_root() / "training_ledger.json"
    state, error = None, None
    try:
        state = read_json(path)
        _validate_ledger(state)
    except (OSError, ValueError) as exc:
        error = exc
        state = None
    initial_sequence = state.get("ledger_sequence", 0) if state is not None else -1
    events = {}
    for journal in sorted(path.with_suffix(".journal").glob("*.jsonl")):
        with journal.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                if not line.endswith(b"\n"):
                    logging.warning("Ignoring uncommitted training journal tail: %s:%s", journal, number)
                    break
                try:
                    record = json.loads(line)
                    event = record["event"]
                    sequence = event["sequence"]
                    if (
                        record.get("schema") != 1
                        or type(sequence) is not int or sequence <= 0
                        or event["kind"] not in {"snapshot", "update"}
                        or record["sha256"] != digest(event)
                    ):
                        raise ValueError("Invalid event/checksum")
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"Corrupt training journal: {journal}:{number}") from exc
                if sequence in events and events[sequence] != event:
                    raise ValueError("Conflicting training journal sequence; check concurrent writers")
                events[sequence] = event
    if state is None:
        snapshots = [e for e in events.values() if e["kind"] == "snapshot"]
        if snapshots:
            baseline = max(snapshots, key=lambda e: e["sequence"])
            state = baseline["payload"]
            if state.get("ledger_sequence") != baseline["sequence"]:
                raise ValueError("Training journal baseline sequence mismatch")
            _validate_ledger(state)
        elif isinstance(error, FileNotFoundError) and not events and scope is not None:
            state = dict(study=scope, jobs=[])
        else:
            raise ValueError("Training ledger unavailable and no complete journal baseline exists") from error
    for sequence, event in sorted(events.items()):
        previous_sequence = state.get("ledger_sequence", 0)
        if sequence <= previous_sequence:
            continue
        if event["kind"] == "snapshot":
            updated = event["payload"]
        else:
            if sequence != previous_sequence + 1:
                raise ValueError("Training journal sequence gap; refuse to lose training time")
            jobs = {job["id"]: job for job in state["jobs"]}
            for job in event["payload"]["jobs"]:
                jobs[job["id"]] = job
            updated = dict(event["payload"]["metadata"], jobs=list(jobs.values()))
        if updated.get("ledger_sequence") != sequence:
            raise ValueError("Training journal event sequence mismatch")
        _validate_ledger(updated)
        _preserve_costs(state, updated)
        state = updated
    _validate_ledger(state)
    if scope is not None and state["study"] != scope:
        raise ValueError("Existing training ledger belongs to a different study")
    state["used_seconds"] = sum(_charged(job) for job in state["jobs"])
    state["has_unmeasured_training_time"] = any(
        job.get("duration_is_lower_bound", False) for job in state["jobs"]
    )
    if state.get("ledger_sequence", 0) > initial_sequence and events:
        logging.info("Recovered training ledger from durable journal, sequence=%s", state["ledger_sequence"])
    return state


class TrainingBudget:
    """Durable cost tracking only: no job, cumulative or hard time limit."""

    def __init__(self, cfg, *, path=None):
        self.path = Path(path) if path is not None else artifact_root() / "training_ledger.json"
        scope = cfg.get("budget_scope", cfg["study"])
        self.data = load_training_ledger(self.path, scope=scope)
        self.journal_dir = self.path.with_suffix(".journal")
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self._journal_path = self.journal_dir / (uuid.uuid4().hex + ".jsonl")
        self._journal_started = False
        self._job_hashes = {}
        self._checkpoint_pending = False
        if "planned_hours" in self.data:
            self.data.setdefault(
                "historical_planned_hours", self.data.pop("planned_hours")
            )
        # The global process lock has already established that no old coordinator is alive.
        for job in self.data["jobs"]:
            if job["status"] == "reserved":
                if job.get("reserved_seconds") is not None:
                    job.update(
                        status="interrupted_charged_reservation",
                        charged_seconds=job["reserved_seconds"],
                    )
                else:
                    job.update(
                        status="interrupted_time_unknown",
                        duration_is_lower_bound=True,
                        unmeasured_tail_seconds=None,
                    )
        self.save()

    @property
    def used(self):
        return sum(self.charged(j) for j in self.data["jobs"])

    @staticmethod
    def charged(job):
        return _charged(job)

    def _append_event(self, event):
        encoded = (json.dumps(dict(schema=1, event=event, sha256=digest(event)),
                              ensure_ascii=False, default=str) + "\n").encode("utf-8")
        for attempt in range(2):
            try:
                with self._journal_path.open("ab", buffering=0) as stream:
                    if stream.write(encoded) != len(encoded):
                        raise OSError("Short training journal write")
                    os.fsync(stream.fileno())
                return
            except OSError:
                # Never append after a possibly torn write. A fresh segment
                # avoids locks on the old segment; exact duplicate events are safe.
                self._journal_path = self.journal_dir / (uuid.uuid4().hex + ".jsonl")
                if attempt:
                    raise

    def save(self):
        self.data.update(
            used_seconds=self.used,
            operating_seconds=None,
            hard_seconds=None,
            time_limit_policy="tracking_only",
            has_unmeasured_training_time=any(
                j.get("duration_is_lower_bound", False) for j in self.data["jobs"]
            ),
        )
        self.data["ledger_sequence"] = self.data.get("ledger_sequence", 0) + 1
        changed = [job for job in self.data["jobs"] if self._job_hashes.get(job["id"]) != digest(job)]
        event = dict(
            sequence=self.data["ledger_sequence"],
            kind="update" if self._journal_started else "snapshot",
            payload=(
                dict(metadata={k: v for k, v in self.data.items() if k != "jobs"}, jobs=changed)
                if self._journal_started else self.data
            ),
        )
        try:
            self._append_event(event)
        except OSError as journal_error:
            # A later retry must carry a full baseline even if both writes below
            # fail; it must not depend on an event that may never have committed.
            self._journal_started = False
            # Continue only if at least one durable representation was committed.
            try:
                write_json(self.path, self.data)
            except OSError as checkpoint_error:
                raise RuntimeError(
                    f"Cannot persist training time to ledger or journal: {self.path}; "
                    f"journal error: {journal_error}"
                ) from checkpoint_error
            self._checkpoint_pending = False
            logging.warning("Training journal unavailable; time preserved in atomic ledger snapshot")
            return
        self._journal_started = True
        self._job_hashes = {job["id"]: digest(job) for job in self.data["jobs"]}
        try:
            write_json(self.path, self.data, retry_seconds=0.5)
        except PermissionError:
            if not self._checkpoint_pending:
                logging.warning(
                    "Windows locked %s; training continues. Time is durably saved in %s "
                    "and will be recovered automatically on resume.", self.path, self.journal_dir,
                )
            self._checkpoint_pending = True
        else:
            if self._checkpoint_pending:
                logging.info("Training ledger checkpoint recovered after Windows file lock")
            self._checkpoint_pending = False

    @property
    def remaining(self):
        return None

    def reserve(self, run_id, label):
        if any(j["status"] == "reserved" for j in self.data["jobs"]):
            raise RuntimeError("A training job already owns the cumulative budget")
        job = dict(
            id=uuid.uuid4().hex,
            run_id=run_id,
            label=label,
            status="reserved",
            reserved_seconds=None,
            charged_seconds=0.0,
            limit_policy="tracking_only",
            started_at=time.time(),
        )
        component = (
            "error_heads"
            if "calibrat" in label.lower()
            else (
                "neural"
                if any(n in label.lower() for n in ("saits", "brits"))
                else "light"
            )
        )
        retried = any(
            j["run_id"] == run_id and j["label"] == label and j["status"] != "complete"
            for j in self.data["jobs"]
        )
        job["component"] = "retries" if retried else component
        self.data["jobs"].append(job)
        self.save()
        return job

    def heartbeat(self, job, seconds):
        job.update(charged_seconds=float(seconds), last_heartbeat_at=time.time())
        self.save()

    def finish(self, job, seconds, status):
        job.update(
            status=status,
            # Both success and a handled failure have a known elapsed time.
            # Unknown interrupted tails are explicitly flagged on recovery.
            charged_seconds=float(seconds),
            finished_at=time.time(),
        )
        self.save()
