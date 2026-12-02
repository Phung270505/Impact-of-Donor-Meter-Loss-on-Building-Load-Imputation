from __future__ import annotations
import argparse
import copy
import logging
import os
import subprocess
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
import psutil
import numpy as np
from energy_gap.common import (
    ROOT,
    code_identity,
    digest,
    environment,
    file_digest,
    load_config,
    read_json,
    write_json,
)
from energy_gap.pipeline.budget import TrainingBudget
from energy_gap.pipeline.progress import duration, StageDisplay


def stop_tree(process):
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        parent.kill()
        psutil.wait_procs(children + [parent], timeout=5)
    except psutil.NoSuchProcess:
        pass
    process.wait(timeout=10)


class Coordinator:
    def __init__(self, cfg, run_id, artifact_dir, output_dir, fingerprint, budget=None):
        self.cfg, self.run_id = cfg, run_id
        self.artifacts, self.output = Path(artifact_dir), Path(output_dir)
        self.fingerprint, self.budget = fingerprint, budget
        self.science_code = code_identity()["science"]
        (self.artifacts / "jobs").mkdir(parents=True, exist_ok=True)
        (self.output / "logs").mkdir(parents=True, exist_ok=True)

    def run(self, label, stage, train=False, **fields):
        key = digest([label, stage, fields])[:20]
        descriptor = self.artifacts / "jobs" / f"{key}.json"
        receipt = self.artifacts / "jobs" / f"{key}.receipt.json"
        if receipt.exists():
            previous = read_json(receipt)
            if previous["status"] == "complete":
                if previous["fingerprint"] != self.fingerprint:
                    raise ValueError(f"Resume fingerprint mismatch: {label}")
                for name, checksum in previous.get("outputs", {}).items():
                    if not Path(name).is_file() or file_digest(name) != checksum:
                        raise ValueError(f"Resume output missing/corrupt: {name}")
                if not previous.get("outputs"):
                    raise ValueError(
                        f"No verifiable outputs for completed stage: {label}"
                    )
                logging.info("Resume verified: %s", label)
                return
        allocation = (
            self.budget.reserve(self.run_id, label)
            if train
            else None
        )
        telemetry = self.artifacts / "jobs" / f"{key}.progress.json"
        if telemetry.exists():
            telemetry.unlink()
        job = dict(
            config=self.cfg,
            stage=stage,
            artifact_dir=str(self.artifacts),
            output_dir=str(self.output),
            fingerprint=self.fingerprint,
            receipt=str(receipt),
            time_limit_policy="tracking_only",
            science_code=self.science_code,
            **fields,
        )
        write_json(descriptor, job)
        env = dict(
            os.environ,
            ENERGY_GAP_PROGRESS=str(telemetry),
            PYTHONUNBUFFERED="1",
            PYTHONIOENCODING="utf-8",
        )
        start = time.monotonic()
        last_budget_update = start
        peak_ram = 0
        process = None
        status = "failed"
        display = StageDisplay(label, stage)
        try:
            with open(
                self.output / "logs" / f"{key}.log", "a", encoding="utf-8"
            ) as log:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "energy_gap.pipeline.worker",
                        str(descriptor),
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                lock = artifact_root() / "study.lock"
                if lock.exists():
                    state = read_json(lock)
                    state["worker"] = dict(
                        pid=process.pid,
                        created=psutil.Process(process.pid).create_time(),
                    )
                    write_json(lock, state)
                while process.poll() is None:
                    try:
                        active = psutil.Process(process.pid)
                        peak_ram = max(
                            peak_ram,
                            sum(
                                p.memory_info().rss
                                for p in [active] + active.children(recursive=True)
                            ),
                        )
                    except psutil.NoSuchProcess:
                        pass
                    elapsed = time.monotonic() - start
                    if allocation and time.monotonic() - last_budget_update >= 10:
                        self.budget.heartbeat(allocation, elapsed)
                        last_budget_update = time.monotonic()
                    info = {}
                    if telemetry.exists():
                        try:
                            info = read_json(telemetry)
                        except (OSError, ValueError):
                            pass
                    display.update(info, elapsed)
                    time.sleep(0.5)
                process.wait()
            if (
                process.returncode != 0
                or not receipt.exists()
                or read_json(receipt)["status"] != "complete"
            ):
                failure = (
                    read_json(receipt).get("error", "worker failed")
                    if receipt.exists()
                    else "worker exited without receipt"
                )
                raise RuntimeError(
                    f"{label}: {failure}; log: {self.output / 'logs' / (key + '.log')}"
                )
            status = "complete"
            finished = read_json(receipt)
            finished["peak_ram_bytes"] = peak_ram
            write_json(receipt, finished)
            logging.info(
                "%s completed in %s", label, duration(time.monotonic() - start)
            )
        finally:
            if process is not None and process.poll() is None:
                stop_tree(process)
            if allocation is not None:
                self.budget.finish(allocation, time.monotonic() - start, status)
            display.close()


def checkpoint_metadata(out, checkpoint, fingerprint):
    path = out / "models" / checkpoint
    record = read_json(path.with_suffix(".json"))
    if record["fingerprint"] != fingerprint or file_digest(path) != record["sha256"]:
        raise ValueError(f"Invalid checkpoint: {checkpoint}")
    return record["metadata"]


from energy_gap.paths import (active_paper, study_root, artifact_root, output_root, run_artifacts, run_output, config_path, validate_run_id)


def conduct_single(coordinator):
    c, cfg = coordinator, coordinator.cfg
    c.run("Prepare benchmark for this run", "prepare")
    c.run("Fit support graph", "graph", train=True)
    c.run("Build fit-only training masks", "sample")
    if cfg.get("research", {}).get("controlled", {}).get("enabled"):
        c.run("Build controlled support challenge", "challenge")
    choices = {}
    matrix = []
    tuning_seed = cfg["seeds"][0]
    models = cfg["models"]
    from energy_gap.models.registry import REGISTRY, search_space

    for name in models:
        spec = REGISTRY[name]
        if spec.kind == "neural":
            normalization_trials = []
            for normalization in cfg["training"].get(
                "normalizations", ["train_standard", "observed_context"]
            ):
                checkpoint = f"{name}_pilot_{normalization}.joblib"
                c.run(
                    f"{name.upper()} normalization pilot {normalization}",
                    "fit",
                    train=True,
                    model=name,
                    seed=tuning_seed,
                    pilot=True,
                    params=dict(normalization=normalization),
                    checkpoint=checkpoint,
                )
                metadata = checkpoint_metadata(c.artifacts, checkpoint, c.fingerprint)
                normalization_trials.append(
                    (metadata["internal_selection_error"], normalization)
                )
            _, normalization = min(normalization_trials)
            choices[name] = dict(
                normalization=normalization, pilot_trials=normalization_trials
            )
            for seed in cfg["seeds"]:
                checkpoint = f"{name}_{seed}.joblib"
                c.run(
                    f"Fit {name.upper()} seed={seed}",
                    "fit",
                    train=True,
                    model=name,
                    seed=seed,
                    params=dict(normalization=normalization),
                    checkpoint=checkpoint,
                )
                matrix.append((name, seed, checkpoint))
        else:
            grid = search_space(name, cfg)
            trials = []
            seed = tuning_seed if spec.stochastic else None
            for index, params in enumerate(grid):
                checkpoint = (
                    f"{name}_{seed if seed is not None else 'det'}_trial{index}.joblib"
                )
                c.run(
                    f"Tune {name} {index + 1}/{len(grid)}",
                    "fit",
                    train=True,
                    model=name,
                    seed=seed,
                    params=params,
                    checkpoint=checkpoint,
                )
                loss = checkpoint_metadata(c.artifacts, checkpoint, c.fingerprint)[
                    "internal_selection_error"
                ]
                trials.append((loss, index, params, checkpoint))
            _, _, params, checkpoint = min(trials, key=lambda value: value[0])
            choices[name] = params
            matrix.append((name, seed, checkpoint))
            if spec.stochastic:
                for seed in cfg["seeds"][1:]:
                    checkpoint = f"{name}_{seed}.joblib"
                    c.run(
                        f"Fit {name} seed={seed}",
                        "fit",
                        train=True,
                        model=name,
                        seed=seed,
                        params=params,
                        checkpoint=checkpoint,
                    )
                    matrix.append((name, seed, checkpoint))
    validation_energy = {
        name: float(
            np.mean(
                [
                    checkpoint_metadata(c.artifacts, path, c.fingerprint)[
                        "internal_energy_error"
                    ]
                    for m, s, path in matrix
                    if m == name
                ]
            )
        )
        for name in models
    }
    validation_power = {name: float(np.mean([checkpoint_metadata(c.artifacts,path,c.fingerprint)['internal_power_error']
                         for m,s,path in matrix if m==name])) for name in models}
    best_energy = min(validation_energy,key=validation_energy.get)
    best_power = min(validation_power,key=validation_power.get)
    point_only = cfg["research"].get("analysis_scope") == "point"
    best = best_power if point_only else best_energy
    research = cfg.get("research", {})
    calibrated = list(
        dict.fromkeys(
            best if name == "best_fixed" else name
            for name in research.get("calibrated_models", ["best_fixed"])
        )
    )
    primary_point = research.get("primary_point_model", best)
    if primary_point == "best_fixed":
        primary_point = best
    if not point_only and (primary_point not in calibrated or any(
        name not in models for name in calibrated
    )):
        raise ValueError(
            "Calibrated models must include the declared primary point model"
        )
    write_json(
        c.artifacts / "selection.json",
        dict(
            best_fixed=best,
            internal_energy_errors=validation_energy,
            internal_power_errors=validation_power,
            best_fixed_energy=best_energy,
            best_fixed_power=best_power,
            tuned_parameters=choices,
            point_tuning_metric=cfg.get('point_selection_metric','power'),
            criterion=f"Independent {active_paper()} tuning, early stopping and backbone selection by {cfg['point_selection_metric']} validation error; seed averaging",
            execution_owner=active_paper(),
            matrix=matrix,
            model_registry={name: vars(REGISTRY[name]) for name in models},
            calibrated_point_models=calibrated,
            primary_point_model=primary_point,
            primary_track=research.get("primary_track", "empirical"),
            primary_method=research.get("primary_method", "path_full"),
            research_status=research.get("status", "development"),
        ),
    )
    if point_only and cfg.get("execution", {}).get("mode") == "pilot":
        write_json(c.output / "pilot_report.json", dict(status="complete", scope="development_only", selection=validation_power, test_scored=False))
        return
    if point_only:
        c.run("Cache test observable features", "features", splits=["test"], partition="test")
        for model, seed, checkpoint in matrix:
            c.run(f"Test predictions {model}/{seed}", "predict", model=model, seed=seed, checkpoint=checkpoint, splits=["test"], partition="test")
        c.run("Point reconstruction report", "point_report")
        return
    # Select from development; changing the research configuration creates a revision.
    c.run(
        "Cache development features",
        "features",
        splits=["meta", "calibration"],
        partition="development",
    )
    for model, seed, checkpoint in matrix:
        if model in calibrated:
            c.run(
                f"Development predictions {model}/{seed}",
                "predict",
                model=model,
                seed=seed,
                checkpoint=checkpoint,
                splits=["meta", "calibration"],
                partition="development",
            )
            c.run(
                f"Calibrate {model}/{seed}",
                "calibrate",
                train=True,
                model=model,
                seed=seed,
                checkpoint=f"{model}_{seed}.joblib",
            )
    if (
        cfg.get("research", {}).get("version") == "support_sensitivity_v4"
        and cfg.get("execution", {}).get("mode") == "pilot"
    ):
        for model, seed, checkpoint in matrix:
            if model in calibrated:
                c.run(
                    f"Development-only interval smoke {model}/{seed}",
                    "pilot_evaluate",
                    model=model,
                    seed=seed,
                    checkpoint=f"{model}_{seed}.joblib",
                    result=str(c.output / f"development_smoke_{model}_{seed}.parquet"),
                )
        c.run("Development-only pilot report", "pilot_report")
        return
    write_json(
        c.artifacts / "evaluation_setup.json",
        dict(
            fingerprint=c.fingerprint,
            selection=best,
            selected_using="internal_validation",
            config=cfg,
        ),
    )
    c.run(
        "Cache test observable features", "features", splits=["test"], partition="test"
    )
    for model, seed, checkpoint in matrix:
        c.run(
            f"Test predictions {model}/{seed}",
            "predict",
            model=model,
            seed=seed,
            checkpoint=checkpoint,
            splits=["test"],
            partition="test",
        )
        if model in calibrated:
            c.run(
                f"Intervals {model}/{seed}",
                "evaluate",
                model=model,
                seed=seed,
                checkpoint=f"{model}_{seed}.joblib",
                result=str(c.output / f"instances_{model}_{seed}.parquet"),
            )
    if cfg.get("research", {}).get("version") in (
        "conditional_support_v3",
        "support_sensitivity_v4",
    ):
        conduct_transfer(c, matrix, primary_point)
        c.run("Scientific diagnostics / simulation / triage", "science")
    c.run("Statistics / figures / manuscript", "report")


def conduct_transfer(c, matrix, primary_point):
    from energy_gap.evaluation.prediction import load_predictions
    import pandas as pd

    audit = []
    minimum = int(
        np.ceil(1 / min(c.cfg.get("calibration", {}).get("alphas", [c.cfg["alpha"]])))
        - 1
    )
    for model, seed, _checkpoint in matrix:
        if model != primary_point:
            continue
        development = load_predictions(
            c.artifacts / "predictions/development", model, seed, c.fingerprint
        )
        test = load_predictions(
            c.artifacts / "predictions/test", model, seed, c.fingerprint
        )
        for group in c.cfg.get("validation", {}).get("transfer_groups", []):
            remaining = development[~development.functional_group.eq(group)]
            cal = remaining[remaining.split.eq("calibration")]
            if c.cfg.get("research", {}).get("version") == "support_sensitivity_v4":
                cal = cal[cal.calibration_selected]
            counts = {}
            for reference in ("empirical", "controlled"):
                subset = cal[cal.track.eq(reference)]
                subset = (
                    subset[subset.condition.eq("empirical")]
                    if reference == "empirical"
                    else subset[subset.calibration_selected]
                )
                counts[reference] = int(subset.episode_id.nunique())
            feasible = (
                all(n >= minimum for n in counts.values())
                and remaining[remaining.split.eq("meta")].episode_id.nunique() >= 15
                and test.functional_group.eq(group).any()
            )
            row = dict(
                group=group,
                model=model,
                seed=seed,
                calibration_units=counts,
                status="planned" if feasible else "not_estimable_insufficient_units",
                minimum_calibration_units=minimum,
                scope="error-head/calibration transfer only; point imputer used that meter's past training",
            )
            if feasible:
                checkpoint = f"{model}_{seed}_heldout_{group}.joblib"
                imported = (
                    read_json(c.artifacts / "imported_point_cache.json")
                    if (c.artifacts / "imported_point_cache.json").exists()
                    else {}
                )
                path = c.artifacts / "calibrators" / checkpoint
                reuse = (
                    imported.get("reused_calibrators")
                    and path.exists()
                    and read_json(path.with_suffix(".json"))["metadata"].get(
                        "excluded_group"
                    )
                    == group
                )
                if reuse:
                    info = read_json(path.with_suffix(".json"))
                    if (
                        info["fingerprint"] != c.fingerprint
                        or file_digest(path) != info["sha256"]
                    ):
                        raise ValueError("Imported group calibrator corrupt")
                else:
                    c.run(
                        f"Calibrate heldout {group} {model}/{seed}",
                        "calibrate",
                        train=True,
                        model=model,
                        seed=seed,
                        checkpoint=checkpoint,
                        exclude_group=group,
                    )
                c.run(
                    f"Transfer intervals {group} {model}/{seed}",
                    "evaluate",
                    model=model,
                    seed=seed,
                    checkpoint=checkpoint,
                    only_group=group,
                    result=str(
                        c.output / "transfer" / f"{group}_{model}_{seed}.parquet"
                    ),
                )
                row["status"] = "complete"
            audit.append(row)
    pd.DataFrame(audit).to_json(
        c.artifacts / "transfer_plan.json", orient="records", indent=2
    )


def fold_config(cfg, fold, frame):
    from energy_gap.common import internal_bounds

    child = copy.deepcopy(cfg)
    child["split"] = fold["split"]
    child["validation"]["enabled"] = False
    child["validation"]["folds"] = []
    if child.get("research", {}).get("version") == "support_sensitivity_v4":
        child["research"]["controlled"]["minimum_test_blocks"] = cfg["validation"].get(
            "minimum_backtest_blocks", 20
        )
        child["research"]["inference_role"] = "secondary_temporal"
    base, cut = internal_bounds(frame, child)
    counts = base.loc[base.index < cut].notna().sum()
    child["panel_meters"] = list(counts[counts >= 2880].index)
    child["panel_exclusions"] = counts[counts < 2880].to_dict()
    if len(child["panel_meters"]) < 3:
        raise ValueError(
            f"Fold {fold['name']} has no sufficiently observed past-only panel"
        )
    return child


def conduct(coordinator):
    c = coordinator
    conduct_single(c)
    if (
        c.cfg.get("research", {}).get("version") == "support_sensitivity_v4"
        and c.cfg.get("execution", {}).get("mode") == "pilot"
    ):
        return
    validation = c.cfg.get("validation", {})
    if c.cfg.get("research", {}).get("version") not in (
        "conditional_support_v3",
        "support_sensitivity_v4",
    ):
        return
    if validation.get("enabled"):
        import pandas as pd

        frame = pd.read_parquet(Path(c.cfg["cache_dir"]) / "values.parquet")
        for fold in validation.get("folds", []):
            cfg = fold_config(c.cfg, fold, frame)
            fingerprint = digest([c.fingerprint, fold["name"], cfg])
            artifacts, output = (
                c.artifacts / "folds" / fold["name"],
                c.output / "folds" / fold["name"],
            )
            artifacts.mkdir(parents=True, exist_ok=True)
            record = dict(
                fingerprint=fingerprint,
                identity=dict(parent_fingerprint=c.fingerprint, config=digest(cfg)),
                code=code_identity(),
                revision=dict(mode="temporal_backtest", parent_run_id=c.run_id),
            )
            if (artifacts / "identity.json").exists() and read_json(
                artifacts / "identity.json"
            )["fingerprint"] != fingerprint:
                raise ValueError("Temporal fold identity changed")
            if not (artifacts / "identity.json").exists():
                write_json(artifacts / "identity.json", record)
                write_json(artifacts / "config.json", cfg)
            snapshot_sources(artifacts)
            child = Coordinator(
                cfg,
                c.run_id + "__" + fold["name"],
                artifacts,
                output,
                fingerprint,
                c.budget,
            )
            logging.info(
                "Temporal backtest %s; channels=%s; exclusions=%s",
                fold["name"],
                len(cfg["panel_meters"]),
                cfg["panel_exclusions"],
            )
            conduct_single(child)
    c.run("Aggregate temporal study / resources", "point_aggregate" if c.cfg["research"].get("analysis_scope") == "point" else "aggregate")


def acquire_lock(path):
    if path.exists():
        old = read_json(path)
        for key in ("coordinator", "worker"):
            entry = old.get(key)
            if entry and psutil.pid_exists(entry["pid"]):
                process = psutil.Process(entry["pid"])
                if abs(process.create_time() - entry["created"]) < 0.01:
                    if key == "worker":
                        command = process.cmdline()
                        descriptor = Path(command[-1]).resolve() if command else Path()
                        if (
                            "energy_gap.pipeline.worker" in command
                            and descriptor.is_relative_to(artifact_root())
                        ):
                            stop_tree(process)
                            logging.info(
                                "Stopped orphan research worker PID %s before resuming",
                                entry["pid"],
                            )
                            continue
                    raise RuntimeError(
                        f"Research process still active: PID {entry['pid']}; stop it before starting another run"
                    )
        path.unlink()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags)
    os.close(fd)
    write_json(
        path,
        dict(coordinator=dict(pid=os.getpid(), created=psutil.Process().create_time())),
    )


def resolve_run(requested, fingerprint, identity):
    """Changed settings start a linked revision, preserving every prior result."""
    if requested:
        old = read_json(run_artifacts(requested) / "identity.json")
        if old["fingerprint"] == fingerprint:
            return requested, None
        changes = [
            key
            for key in set(old["identity"]) | set(identity)
            if old["identity"].get(key) != identity.get(key)
        ]
        run_id = active_paper() + datetime.now().strftime("_%Y%m%d_%H%M%S_%f")
        revision = dict(
            parent_run_id=requested,
            parent_fingerprint=old["fingerprint"],
            changed_fields=sorted(changes),
        )
        logging.info(
            "Research settings changed (%s); starting revision %s from %s",
            ", ".join(sorted(changes)),
            run_id,
            requested,
        )
        return run_id, revision
    return active_paper() + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"), None


def snapshot_sources(artifacts):
    snapshot = artifacts / "source_snapshot"
    manifest = snapshot / "snapshot.json"
    if manifest.exists():
        for relative, sha in read_json(manifest)["sha256"].items():
            if file_digest(snapshot / relative) != sha:
                raise ValueError("Archived source snapshot changed")
        return
    code = code_identity()
    if code["science"] != read_json(artifacts / "identity.json")["code"]["science"]:
        raise ValueError("Scientific code changed before its source snapshot")
    files = list((ROOT / "src/energy_gap").rglob("*.py")) + [
        ROOT / name
        for name in (
            "run.py",
            "README.md",
            "pyproject.toml",
            "requirements.lock",
            "setup.ps1",
            "config/honda.yaml",
            "config/meters.yaml",
        )
    ]
    files += list(study_root().glob("config/*.yaml")) + [p for p in study_root().rglob("*.py") if "artifacts" not in p.relative_to(study_root()).parts]
    checksums = {}
    for source in files:
        if not source.is_file():
            continue
        relative = source.relative_to(ROOT)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        checksums[relative.as_posix()] = file_digest(target)
    write_json(manifest, dict(science=code["science"], sha256=checksums))


def prepare_reference_cache(cfg, *, force=False):
    """Bootstrap the audited reference before creating a scientific run identity."""
    seal = Path(cfg["cache_dir"]) / "integrity.json"
    if seal.is_file() and not force:
        return
    logging.info(
        "Rebuilding Honda reference from original sources; cache=%s", cfg["cache_dir"]
    )
    coordinator = Coordinator(
        cfg,
        "data_preparation",
        artifact_root() / "data_preparation",
        output_root() / "data_preparation",
        digest([cfg, code_identity()["science"], "data_preparation"]),
    )
    coordinator.run("Audit and prepare Honda data", "rebuild", nonce=time.time())


def main():
    parser = argparse.ArgumentParser(
        description="Honda outage-energy calibration study"
    )
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument('--run-id',help='Explicit unique identifier for a fresh run')
    parser.add_argument(
        "--reanalyze",
        metavar="RUN_ID",
        help="Reuse verified predictions and compatible calibrators; rebuild analysis reports",
    )
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="V4 development-only operational pilot; no test scoring or publication claims",
    )
    args = parser.parse_args()
    if args.run_id and (args.resume or args.reanalyze):parser.error('--run-id is for fresh runs only')
    if args.resume and (args.check or args.rebuild_data):
        parser.error("--resume cannot be combined with --check or --rebuild-data")
    if args.reanalyze and (args.resume or args.check or args.rebuild_data):
        parser.error("--reanalyze cannot be combined with other run modes")
    cfg = load_config()
    from energy_gap.pipeline.ownership import verify_independence
    verify_independence(cfg)
    if args.resume and not args.pilot:
        saved = read_json(run_artifacts(args.resume) / "config.json")
        args.pilot = saved.get("execution", {}).get("mode") == "pilot"
    cfg["execution"] = dict(mode="pilot" if args.pilot else "full")
    if args.pilot:
        cfg["seeds"] = [11]
        cfg["bootstrap_replicates"] = 200
        cfg["max_episodes_per_split"] = 24
        cfg["research"]["empirical_census"] = False
        cfg["research"]["controlled"]["max_source_episodes"] = 24
        cfg["training"].update(epochs=1, patience=1)
        cfg["tuning"].update(
            ridge_alphas=[1],
            xgboost_depths=[3],
            xgboost_trees=[50],
            extratrees_trees=[30],
            extratrees_min_leaf=[2],
            softimpute_shrinkage=[0.05],
        )
        cfg["calibration"].update(
            head_grid=[dict(n_estimators=30, max_depth=2, reg_lambda=10)],
            bootstrap_draws=60,
        )
        cfg["validation"]["simulation_replicates"] = 30
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    lock = artifact_root() / "study.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    acquire_lock(lock)
    output = None
    try:
        if args.check:
            if args.rebuild_data:
                prepare_reference_cache(cfg, force=True)
            c = Coordinator(
                cfg,
                "preflight",
                artifact_root() / "preflight",
                output_root() / "preflight",
                digest([cfg, code_identity()["science"], "preflight"]),
            )
            c.run("Check environment and Honda inputs", "check", nonce=time.time())
            return 0
        prepare_reference_cache(cfg, force=args.rebuild_data)
        # A matching seal/receipt does not prove that files on disk still match
        # it. Verify actual cache bytes even on a fully completed resume or a
        # calibration-only revision, before trusting any cached inputs.
        from energy_gap.data.reference import validate_cache

        validate_cache(cfg)
        cache = read_json(Path(cfg["cache_dir"]) / "integrity.json")
        code = code_identity()
        identity = dict(
            config=digest(cfg),
            registry=file_digest(cfg["registry"]),
            cache=digest(cache),
            science_code=code["science"],
            versions=environment()["versions"],
        )
        fingerprint = digest(identity)
        import torch

        run_id = (
            args.resume or args.reanalyze or active_paper() + datetime.now().strftime("_%Y%m%d_%H%M%S_%f")
        )
        if (
            Path(run_id).name != run_id
            or "/" in run_id
            or "\\" in run_id
            or run_id in (".", "..")
        ):
            raise ValueError("Invalid run ID")
        run_id, revision = resolve_run(args.resume, fingerprint, identity)
        if args.run_id:
            if Path(args.run_id).name!=args.run_id or '/' in args.run_id or '\\' in args.run_id:raise ValueError('Invalid fresh run ID')
            run_id=args.run_id
        validate_run_id(run_id)
        if args.reanalyze:
            validate_run_id(args.reanalyze)
            revision = dict(
                parent_run_id=args.reanalyze,
                mode="calibration_only",
                reason="Explicit reanalysis from verified point caches",
            )
        artifacts, output = run_artifacts(run_id), run_output(run_id)
        if not args.resume or revision is not None:
            artifacts.mkdir(parents=True, exist_ok=False)
            write_json(
                artifacts / "identity.json",
                dict(
                    fingerprint=fingerprint,
                    identity=identity,
                    code=code,
                    revision=revision,
                ),
            )
            write_json(artifacts / "config.json", cfg)
        snapshot_sources(artifacts)
        output.mkdir(parents=True, exist_ok=True)
        write_json(
            output / "status.json",
            dict(
                status="running",
                run_id=run_id,
                fingerprint=fingerprint,
                provenance_code=code,
                revision=revision,
            ),
        )
        logging.info(
            "Honda energy calibration %s; CUDA=%s; output=%s",
            run_id,
            torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
            output,
        )
        budget = TrainingBudget(cfg)
        coordinator = Coordinator(cfg, run_id, artifacts, output, fingerprint, budget)
        mode = read_json(artifacts / "identity.json").get("revision") or {}
        if (
            bool(set(cfg["models"]) & {"saits", "brits"})
            and mode.get("mode") != "calibration_only"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "CUDA unavailable; use the project CUDA environment for point fitting"
            )
        if mode.get("mode") == "calibration_only":
            from energy_gap.pipeline.analysis import conduct_analysis

            conduct_analysis(coordinator, mode["parent_run_id"])
        else:
            conduct(coordinator)
        write_json(
            output / "status.json",
            dict(
                status="complete",
                run_id=run_id,
                fingerprint=fingerprint,
                training_ledger=budget.data,
                execution_mode=cfg.get("execution", {}).get("mode", "full"),
            ),
        )
        logging.info("Completed: %s", output)
        return 0
    except BaseException as exc:
        if output is not None:
            write_json(
                output / "status.json",
                dict(
                    status="incomplete",
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )
        logging.error("%s: %s", type(exc).__name__, exc)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        if lock.exists():
            lock.unlink()
