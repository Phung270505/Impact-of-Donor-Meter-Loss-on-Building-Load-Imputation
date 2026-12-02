"""Reuse verified point predictions for a separate calibration/report revision."""

from __future__ import annotations
from energy_gap.paths import run_artifacts, run_output, artifact_root
import shutil
import logging
from pathlib import Path
from energy_gap.common import (
    ROOT,
    read_json,
    write_json,
    file_digest,
    code_identity,
    digest,
)
from energy_gap.evaluation.prediction import load_predictions

ANALYSIS_FILES = {
    "evaluation/storage.py",
    "calibration/conformal.py",
    "calibration/advanced.py",
    "calibration/sensitivity.py",
    "evaluation/diagnostics.py",
    "evaluation/science.py",
    "evaluation/reporting.py",
    "evaluation/statistics.py",
    "pipeline/analysis.py",
    "pipeline/study.py",
    "pipeline/progress.py",
}


def import_point_cache(coordinator, source_id, source_path=None):
    c = coordinator
    record_path = c.artifacts / "imported_point_cache.json"
    if record_path.exists():
        record = read_json(record_path)
        if record["source_run"] != source_id:
            raise ValueError("Reanalysis source changed")
        for relative, sha in record["imported_sha256"].items():
            if file_digest(c.artifacts / relative) != sha:
                raise ValueError("Imported point cache changed")
        return read_json(c.artifacts / "selection.json")
    if (
        Path(source_id).name != source_id
        or "/" in source_id
        or "\\" in source_id
        or source_id in (".", "..")
    ):
        raise ValueError("Invalid reanalysis source ID")
    source = (
        Path(source_path)
        if source_path is not None
        else run_artifacts(source_id)
    )
    if not source.resolve().is_relative_to((artifact_root() / "runs").resolve()):
        raise ValueError("Reanalysis source outside run artifacts")
    old = read_json(source / "identity.json")
    current = read_json(c.artifacts / "identity.json")
    for key in set(old["identity"]) | set(current["identity"]):
        if key not in ("science_code", "parent_fingerprint") and old["identity"].get(
            key
        ) != current["identity"].get(key):
            raise ValueError(
                f"Point inputs changed ({key}); run a fresh study instead of --reanalyze"
            )
    if digest(read_json(source / "config.json")) != digest(c.cfg):
        raise ValueError(
            "Reanalysis requires the same configuration as its point cache"
        )
    previous = old["code"]["files"]
    now = code_identity()["files"]
    changed = {p for p in set(previous) | set(now) if previous.get(p) != now.get(p)}
    if changed - ANALYSIS_FILES:
        raise ValueError(
            f"Point-related code changed: {sorted(changed-ANALYSIS_FILES)}; run fresh"
        )
    selection = read_json(source / "selection.json")
    cal_paths = [
        source / "calibrators" / f"{model}_{seed}.joblib"
        for model, seed, _ in selection["matrix"]
        if model in selection["calibrated_point_models"]
    ]
    reuse_calibrators = (
        previous.get("calibration/conformal.py") == now.get("calibration/conformal.py")
        and previous.get("calibration/advanced.py")
        == now.get("calibration/advanced.py")
        and previous.get("calibration/sensitivity.py") == now.get("calibration/sensitivity.py")
        and all(
            path.exists() and path.with_suffix(".json").exists() for path in cal_paths
        )
    )
    if reuse_calibrators:
        for path in (source / "calibrators").glob("*.joblib"):
            info = read_json(path.with_suffix(".json"))
            if (
                info["fingerprint"] != old["fingerprint"]
                or file_digest(path) != info["sha256"]
            ):
                raise ValueError("Source calibrator corrupt")
    for model, seed, _ in selection["matrix"]:
        load_predictions(source / "predictions/test", model, seed, old["fingerprint"])
        if model in selection["calibrated_point_models"]:
            load_predictions(
                source / "predictions/development", model, seed, old["fingerprint"]
            )
    for path in (source / "models").glob("*.json"):
        metadata = read_json(path)
        if (
            metadata["fingerprint"] != old["fingerprint"]
            or file_digest(path.with_suffix(".joblib")) != metadata["sha256"]
        ):
            raise ValueError("Source model metadata/checkpoint corrupt")
    for folder, lockname in (
        ("benchmark", "benchmark.json"),
        ("controlled", "controlled.json"),
    ):
        if (source / folder / lockname).exists():
            for name, sha in read_json(source / folder / lockname)["sha256"].items():
                if file_digest(source / folder / name) != sha:
                    raise ValueError("Source benchmark corrupt")
    copied = []
    folders = ("benchmark", "controlled", "predictions", "models") + (
        ("calibrators",) if reuse_calibrators else ()
    )
    for name in folders:
        original = source / name
        destination = c.artifacts / name
        if not original.exists():
            continue
        source_names = {
            p.relative_to(original) for p in original.rglob("*") if p.is_file()
        }
        if destination.exists() and any(
            p.relative_to(destination) not in source_names
            for p in destination.rglob("*")
            if p.is_file()
        ):
            raise ValueError(
                "Unexpected file in partial import; refuse to overwrite an unrelated cache"
            )
        shutil.copytree(original, destination, dirs_exist_ok=True)
        copied.extend(destination / name for name in source_names)
    for name in (
        "selection.json",
        "support.joblib",
        "support.json",
        "training_windows.parquet",
        "features_development.parquet",
        "features_test.parquet",
    ):
        if (source / name).exists():
            shutil.copy2(source / name, c.artifacts / name)
            copied.append(c.artifacts / name)
    # Chunk values and point weights are unchanged. Sidecars link both identities.
    for path in copied:
        if path.suffix == ".json":
            data = read_json(path)
            if isinstance(data, dict) and data.get("fingerprint") == old["fingerprint"]:
                data.update(
                    fingerprint=c.fingerprint,
                    origin_run=source_id,
                    origin_fingerprint=old["fingerprint"],
                )
                write_json(path, data)
    from energy_gap.pipeline.budget import load_training_ledger

    ledger = load_training_ledger()
    point_cost = sum(
        j.get("charged_seconds", 0)
        for j in ledger["jobs"]
        if j["run_id"] == source_id and not str(j["label"]).startswith("Calibrate")
    )
    if (source / "imported_point_cache.json").exists():
        point_cost += read_json(source / "imported_point_cache.json")[
            "reused_point_training_seconds"
        ]
    calibration_cost = (
        sum(
            j.get("charged_seconds", 0)
            for j in ledger["jobs"]
            if j["run_id"] == source_id and str(j["label"]).startswith("Calibrate")
        )
        if reuse_calibrators
        else 0.0
    )
    if reuse_calibrators and (source / "imported_point_cache.json").exists():
        calibration_cost += read_json(source / "imported_point_cache.json").get(
            "reused_calibration_training_seconds", 0.0
        )
    write_json(
        record_path,
        dict(
            source_run=source_id,
            source_fingerprint=old["fingerprint"],
            current_fingerprint=c.fingerprint,
            changed_analysis_files=sorted(changed),
            reused_point_training_seconds=point_cost,
            reused_calibrators=reuse_calibrators,
            reused_calibration_training_seconds=calibration_cost,
            policy="Same configuration, inputs, environment and point-related code; only analysis code may change. No point fit or prediction is rerun.",
            imported_sha256={
                p.relative_to(c.artifacts).as_posix(): file_digest(p) for p in copied
            },
        ),
    )
    return selection


def conduct_analysis(coordinator, source_id, source_path=None):
    c = coordinator
    selection = import_point_cache(c, source_id, source_path)
    imported = read_json(c.artifacts / "imported_point_cache.json")
    write_json(
        c.artifacts / "evaluation_setup.json",
        dict(
            fingerprint=c.fingerprint,
            selection=selection["best_fixed"],
            config=c.cfg,
            reused_point_run=source_id,
            selected_using="unchanged internal-validation choice in the verified source run",
        ),
    )
    for model, seed, _ in selection["matrix"]:
        if model not in selection["calibrated_point_models"]:
            continue
        if imported.get("reused_calibrators"):
            logging.info("Reused verified calibrator: %s/%s", model, seed)
        else:
            c.run(
                f"Calibrate {model}/{seed}",
                "calibrate",
                train=True,
                model=model,
                seed=seed,
                checkpoint=f"{model}_{seed}.joblib",
            )
        c.run(
            f"Intervals {model}/{seed}",
            "evaluate",
            model=model,
            seed=seed,
            checkpoint=f"{model}_{seed}.joblib",
            result=str(c.output / f"instances_{model}_{seed}.parquet"),
        )
    if c.cfg.get("research", {}).get("version") in ("conditional_support_v3", "support_sensitivity_v4"):
        from energy_gap.pipeline.study import conduct_transfer

        conduct_transfer(c, selection["matrix"], selection["primary_point_model"])
        c.run("Scientific diagnostics / simulation / triage", "science")
    c.run("Statistics / figures / manuscript", "report")
    if c.cfg.get("research", {}).get(
        "version"
    ) in ("conditional_support_v3", "support_sensitivity_v4") and c.cfg.get("validation", {}).get("enabled"):
        import pandas as pd
        from energy_gap.pipeline.study import Coordinator, fold_config, snapshot_sources

        frame = pd.read_parquet(Path(c.cfg["cache_dir"]) / "values.parquet")
        source = (
            Path(source_path)
            if source_path is not None
            else run_artifacts(source_id)
        )
        for fold in c.cfg["validation"].get("folds", []):
            cfg = fold_config(c.cfg, fold, frame)
            fingerprint = digest([c.fingerprint, fold["name"], cfg])
            artifacts, output = (
                c.artifacts / "folds" / fold["name"],
                c.output / "folds" / fold["name"],
            )
            artifacts.mkdir(parents=True, exist_ok=True)
            if not (artifacts / "identity.json").exists():
                write_json(
                    artifacts / "identity.json",
                    dict(
                        fingerprint=fingerprint,
                        identity=dict(
                            parent_fingerprint=c.fingerprint, config=digest(cfg)
                        ),
                        code=code_identity(),
                        revision=dict(mode="calibration_only", parent_run_id=source_id),
                    ),
                )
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
            conduct_analysis(
                child, source_id + "__" + fold["name"], source / "folds" / fold["name"]
            )
        c.run("Aggregate temporal study / resources", "aggregate")
