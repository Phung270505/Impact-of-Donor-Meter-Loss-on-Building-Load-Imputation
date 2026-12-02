"""Run the complete Paper 1 study from the bundled Honda source files."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
RESULTS = ROOT / "results"
RUN_PATTERN = re.compile(r"donor_imputation_[0-9]{8}_[0-9]{6}_[0-9]{6}")


def environment_for_cli():
    sys.path.insert(0, str(CODE / "src"))
    os.environ["ENERGY_GAP_PAPER"] = "donor_imputation"
    os.environ.pop("ENERGY_GAP_SOURCE_RUN", None)
    os.environ.pop("PAPER1_REFERENCE_DIR", None)


def training_command(*args):
    from energy_gap.pipeline.study import stop_tree

    process = subprocess.Popen([sys.executable, "-u", "-B", str(CODE / "run.py"), *args], cwd=CODE)
    try:
        if process.wait():
            raise RuntimeError(f"Study subprocess failed ({process.returncode}). See the study logs under code/.")
    except BaseException:
        if process.poll() is None:
            stop_tree(process)
        raise


def run_stage(name, action, state, journal):
    from energy_gap.common import write_json

    if name in state["stages"]:
        print(f"Verified stage already recorded: {name}", flush=True)
        return
    state["stage"] = name
    write_json(journal, state)
    print(f"Starting {name}", flush=True)
    started = time.monotonic()
    action()
    elapsed = time.monotonic() - started
    state["stages"][name] = {"seconds": round(elapsed, 3)}
    write_json(journal, state)
    print(f"Finished {name} in {elapsed:.1f} s", flush=True)


def execute(args):
    from analysis.release import (build_reference, ensure_release, finalize, fingerprint,
                                  verify_data, verify_environment, verify_plotting, verify_reference)
    if args.verify:
        ensure_release(ROOT)
        return
    from energy_gap.common import read_json, write_json
    from energy_gap.pipeline.study import acquire_lock
    from energy_gap.paths import run_artifacts, run_output

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Run this study with Python 3.12. Install the pinned environment with code/setup.ps1.")
    RESULTS.mkdir(exist_ok=True)
    lock = RESULTS / ".study.lock"
    acquire_lock(lock)
    state = None
    try:
        verify_environment(ROOT)
        source = verify_data(ROOT)
        verify_plotting(ROOT)
        if args.check:
            training_command("--check")
            return
        run_id = args.resume or datetime.now(timezone.utc).strftime("donor_imputation_%Y%m%d_%H%M%S_%f")
        if RUN_PATTERN.fullmatch(run_id) is None:
            raise ValueError("Expected the run ID printed by the Paper 1 runner")
        work = RESULTS / "work" / run_id
        cache = work / "reference"
        journal = work / "state.json"
        os.environ["PAPER1_REFERENCE_DIR"] = str(cache)
        expected_fingerprint = fingerprint(ROOT)
        if args.resume:
            saved = read_json(journal)
            if saved["fingerprint"] != expected_fingerprint or saved["run_id"] != run_id:
                raise ValueError("Run inputs or environment changed. Start a fresh run.")
            state = saved
        else:
            work.mkdir(parents=True, exist_ok=False)
            state = {"run_id": run_id, "fingerprint": expected_fingerprint, "status": "running",
                     "stages": {}, "started_utc": datetime.now(timezone.utc).isoformat()}
        state.pop("error", None)
        state["status"] = "running"
        write_json(journal, state)
        print(f"Paper 1 run {run_id}", flush=True)
        run_stage("preflight", lambda: training_command("--check"), state, journal)
        run_stage("reference", lambda: build_reference(cache, source), state, journal)
        verify_reference(cache, source)
        art, out = run_artifacts(run_id), run_output(run_id)
        if "training_and_scoring" not in state["stages"]:
            training_flag = "--resume" if (art / "identity.json").is_file() else "--run-id"
            run_stage("training_and_scoring", lambda: training_command(training_flag, run_id), state, journal)
        run_stage("analysis_and_figures", lambda: finalize(ROOT, run_id, cache, state), state, journal)
        if read_json(RESULTS / "runs" / run_id / "complete.json")["run_id"] != run_id:
            raise ValueError("The completed report belongs to a different run")
        state.update(status="complete", stage="complete", finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(journal, state)
    except BaseException as exc:
        if state is not None:
            state.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
            write_json(journal, state)
        raise
    finally:
        lock.unlink(missing_ok=True)
    print(f"Complete: {RESULTS / 'runs' / run_id}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="verify Honda files and the CUDA environment")
    modes.add_argument("--resume", metavar="RUN_ID", help="resume the named run")
    modes.add_argument("--verify", action="store_true", help="check the latest completed release")
    args = parser.parse_args()
    try:
        if not args.verify:
            environment_for_cli()
        execute(args)
    except KeyboardInterrupt:
        print("Interrupted. Resume with the run ID shown above.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
