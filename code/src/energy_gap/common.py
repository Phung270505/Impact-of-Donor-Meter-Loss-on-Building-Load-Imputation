from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import uuid
import math
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str).encode()
    ).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value, *, retry_seconds=10.0):
    """Flush a complete JSON file before atomically replacing its destination.

    Windows readers/virus scanners may temporarily deny replacement. Retry with
    bounded backoff; never truncate the existing destination as a workaround.
    Ledger callers have a durable journal and use a shorter checkpoint retry.
    """
    if not math.isfinite(retry_seconds) or retry_seconds < 0:
        raise ValueError("retry_seconds must be finite and nonnegative")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        deadline = time.monotonic() + retry_seconds
        delay = 0.05
        while True:
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 1.0)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            # Cleanup must not hide the write error or turn a successful commit
            # into a failure if a Windows scanner still holds the temp file.
            pass


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def utc(value):
    if isinstance(value, (int, float, np.integer, np.floating)):
        return pd.Timestamp(float(value), unit="s", tz="UTC")
    value = pd.Timestamp(value)
    return value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")


def load_config():
    from energy_gap.paths import config_path, validate_ownership
    cfg = yaml.safe_load(config_path().read_text(encoding="utf-8"))
    validate_ownership(cfg)
    for field in ("data_root", "cache_dir", "registry"):
        cfg[field] = str((ROOT / cfg[field]).resolve())
    reference = os.environ.get("PAPER1_REFERENCE_DIR")
    if reference:
        cfg["cache_dir"] = str(Path(reference).resolve())
    cfg.setdefault(
        "models", ["linear", "seasonal", "seasonal_blend", "ridge", "xgboost", "saits"]
    )
    cfg.setdefault("internal_fit_fraction", 0.8)
    cfg.setdefault("sampling_seed", cfg["seeds"][0] if cfg.get("seeds") else 11)
    cfg.setdefault("tuning", {})
    cfg.setdefault("error_head", {})
    cfg.setdefault("research", {})
    cfg["training"].setdefault("layers", 2)
    cfg["training"].setdefault("heads", 4)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    """Validate usable inputs; research choices are editable, not fixed constants."""
    if cfg["frequency"] != "15min":
        raise ValueError(
            "The Honda reference cache currently supports 15min; changing frequency requires a new data adapter"
        )
    from energy_gap.models.registry import REGISTRY

    supported = set(REGISTRY)
    if (
        not cfg["models"]
        or len(set(cfg["models"])) != len(cfg["models"])
        or not set(cfg["models"]) <= supported
    ):
        raise ValueError(
            f"models must be a nonempty unique subset of {sorted(supported)}"
        )
    seeds = cfg["seeds"]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
    ):
        raise ValueError("seeds must contain unique nonnegative 32-bit integers")
    for key in ("sampling_seed", "manifest_seed"):
        if type(cfg[key]) is not int or not 0 <= cfg[key] < 2**32:
            raise ValueError(f"{key} must be a nonnegative 32-bit integer")
    positive = (
        "window_steps",
        "context_steps",
        "min_gap_steps",
        "max_gap_steps",
        "stride_steps",
        "max_episodes_per_split",
        "support_top_k",
        "support_min_pairs",
        "bootstrap_replicates",
        "min_group_episodes",
        "prediction_chunk",
    )
    for key in positive:
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if (
        cfg["min_gap_steps"] > cfg["max_gap_steps"]
        or cfg["max_gap_steps"] + 2 * cfg["context_steps"] > cfg["window_steps"]
    ):
        raise ValueError("Gap bounds and context must fit inside window_steps")
    for key in ("alpha", "support_threshold", "internal_fit_fraction"):
        if not math.isfinite(cfg[key]) or not 0 < cfg[key] < 1:
            raise ValueError(f"{key} must be between 0 and 1")
    if not 0 < cfg["train_min_valid_fraction"] <= 1:
        raise ValueError("train_min_valid_fraction must be in (0,1]")
    previous_end = None
    for role in ("train", "meta", "calibration", "test"):
        start, end = map(utc, cfg["split"][role])
        if not start < end or (previous_end is not None and start < previous_end):
            raise ValueError("Splits must be chronological and non-overlapping")
        previous_end = end
    training = cfg["training"]
    neural_names = {"saits", "brits"}
    devices = training.get("model_devices", {})
    if not set(devices) <= neural_names or any(
        d not in ("cpu", "cuda") for d in devices.values()
    ):
        raise ValueError("model_devices supports cpu/cuda for SAITS and BRITS")
    for key in ("model_cpu_threads", "model_inference_batch"):
        mapping = training.get(key, {})
        if not set(mapping) <= neural_names or any(
            type(n) is not int or n <= 0 for n in mapping.values()
        ):
            raise ValueError(f"Invalid training.{key}")
    normalizations = training.get(
        "normalizations", ["train_standard", "observed_context"]
    )
    if (
        not normalizations
        or len(set(normalizations)) != len(normalizations)
        or len(normalizations) > 4
        or not set(normalizations)
        <= {"train_standard", "observed_context", "legacy_meanabs"}
    ):
        raise ValueError(
            "Declare unique supported normalization candidates (at most four)"
        )
    for key in (
        "epochs",
        "patience",
        "batch_size",
        "hidden",
        "layers",
        "heads",
        "cpu_threads",
    ):
        if type(training[key]) is not int or training[key] <= 0:
            raise ValueError(f"training.{key} must be a positive integer")
    if (
        training["hidden"] % training["heads"]
        or not 0 <= training["dropout"] < 1
        or not math.isfinite(training["learning_rate"])
        or training["learning_rate"] <= 0
    ):
        raise ValueError(
            "SAITS needs hidden divisible by heads, dropout in [0,1), and positive learning_rate"
        )
    budget = cfg["budget"]
    if budget.get("tracking_only") is not True:
        raise ValueError("budget.tracking_only must be true; training time is recorded without limits")
    obsolete = {"operating_hours", "hard_hours", "planned_hours", "light_fit_seconds", "saits_pilot_seconds", "saits_fit_seconds", "error_fit_seconds"} & set(budget)
    if obsolete:
        raise ValueError(f"Remove obsolete training time limits: {sorted(obsolete)}")
    tuning = cfg["tuning"]
    for key in ("ridge_alphas", "xgboost_depths", "xgboost_trees"):
        if key in tuning and (
            not tuning[key] or any(not math.isfinite(v) or v <= 0 for v in tuning[key])
        ):
            raise ValueError(f"tuning.{key} must contain positive values")
    if "seasonal_blend_weights" in tuning and (
        not tuning["seasonal_blend_weights"]
        or any(not 0 <= v <= 1 for v in tuning["seasonal_blend_weights"])
    ):
        raise ValueError("Blend weights must be in [0,1]")
    for key in ("xgboost_depths", "xgboost_trees"):
        if any(type(v) is not int for v in tuning.get(key, [])):
            raise ValueError(f"tuning.{key} requires integers")
    if (
        not math.isfinite(tuning.get("xgboost_learning_rate", 0.05))
        or tuning.get("xgboost_learning_rate", 0.05) <= 0
    ):
        raise ValueError("tuning.xgboost_learning_rate must be positive")
    allowed_head = {
        "n_estimators",
        "max_depth",
        "learning_rate",
        "reg_lambda",
        "min_child_weight",
    }
    head = cfg["error_head"]
    if not set(head) <= allowed_head:
        raise ValueError(f"error_head supports {sorted(allowed_head)}")
    for key, value in head.items():
        if (
            not math.isfinite(value)
            or value < 0
            or (key in ("n_estimators", "max_depth", "learning_rate") and value == 0)
        ):
            raise ValueError(f"Invalid error_head.{key}")
        if key in ("n_estimators", "max_depth") and type(value) is not int:
            raise ValueError(f"error_head.{key} requires an integer")
    research = cfg.get("research", {})
    if research:
        if not isinstance(research.get("status"), str) or not research["status"].strip():
            raise ValueError("research.status must describe the current protocol")
        if type(research.get("prior_test_exposure")) is not bool:
            raise ValueError("research.prior_test_exposure must be a boolean")
        if research.get("primary_point_model") not in cfg["models"] + ["best_fixed"]:
            raise ValueError("primary_point_model must be in models")
        calibrated = research.get("calibrated_models", [])
        point_only = research.get('analysis_scope') == 'point'
        if (not calibrated and not point_only) or any(
            name != "best_fixed" and name not in cfg["models"] for name in calibrated
        ):
            raise ValueError(
                "calibrated_models must name configured models or best_fixed"
            )
        if not point_only and research.get("primary_point_model") not in calibrated:
            raise ValueError(
                "Include primary_point_model explicitly in calibrated_models"
            )
        from energy_gap.calibration.conformal import METHODS

        if research.get("version") == "conditional_support_v3":
            from energy_gap.calibration.advanced import EXTRA_METHODS

            METHODS = METHODS + EXTRA_METHODS

        if research.get("version") == "support_sensitivity_v4":
            from energy_gap.calibration.sensitivity import SensitivityCalibrationSuite

            METHODS = SensitivityCalibrationSuite.methods
        comparisons = research.get("primary_comparators", [])
        primary = research.get("primary_method", "path_full")
        if (
            len(comparisons) != 2
            or len(set(comparisons)) != 2
            or primary not in METHODS
            or any(name not in METHODS or name == primary for name in comparisons)
        ):
            raise ValueError(
                "Declare an implemented primary method and two distinct comparators"
            )
        if research.get("primary_track") not in ("empirical", "controlled"):
            raise ValueError("Unknown primary track")
        control = research["controlled"]
        if (
            control["max_source_episodes"] < 1
            or not control["gap_steps"]
            or any(
                type(n) is not int
                or n < 2
                or n + 2 * cfg["context_steps"] > cfg["window_steps"]
                for n in control["gap_steps"]
            )
        ):
            raise ValueError("Controlled gap grid must fit the window with context")
        if not 0 < control["minimum_baseline_support"] <= 1:
            raise ValueError("minimum_baseline_support must be in (0,1]")
        if control.get("design") == "balanced_meter_blocks":
            if (
                not 0 < control.get("max_meter_fraction", 0.1) <= 1
                or type(control.get("max_targets_per_block", 5)) is not int
                or control.get("max_targets_per_block", 5) < 1
            ):
                raise ValueError("Invalid balanced controlled sampling quotas")
    calibration = cfg.get("calibration", {})
    if any(not 0 < a < 1 for a in calibration.get("alphas", [])):
        raise ValueError("calibration.alphas must be in (0,1)")
    for key in (
        "bootstrap_draws",
        "residual_block_steps",
        "minimum_tuning_units",
        "local_minimum_ess",
    ):
        if key in calibration and (
            type(calibration[key]) is not int or calibration[key] < 1
        ):
            raise ValueError(f"calibration.{key} must be a positive integer")
    for key in ("local_bandwidth", "covariance_ridge"):
        if key in calibration and (
            not math.isfinite(calibration[key]) or calibration[key] <= 0
        ):
            raise ValueError(f"calibration.{key} must be positive")
    for params in calibration.get("head_grid", []):
        if not set(params) <= allowed_head or any(
            not math.isfinite(v) or v <= 0 for v in params.values()
        ):
            raise ValueError("Invalid calibration.head_grid")
    folds = cfg.get("validation", {}).get("folds", [])
    if len({f["name"] for f in folds}) != len(folds):
        raise ValueError("Temporal fold names must be unique")
    for fold in folds:
        if not fold["name"].replace("_", "").isalnum():
            raise ValueError("Unsafe fold name")
        child = dict(cfg, split=fold["split"], validation={})
        validate_config(child)


def split_for_interval(start, end, cfg, source=False):
    for name, (a, b) in cfg["split"].items():
        a = cfg.get("mask_train_start", a) if source and name == "train" else a
        if utc(a) <= utc(start) < utc(end) <= utc(b):
            return name
    return None


def internal_bounds(frame, cfg):
    a, b = map(utc, cfg["split"]["train"])
    base = frame.loc[(frame.index >= a) & (frame.index < b)]
    n_fit = int(len(base) * cfg.get("internal_fit_fraction", 0.8))
    if n_fit < cfg["window_steps"] or len(base) - n_fit < 2 * cfg["window_steps"]:
        raise ValueError(
            "internal_fit_fraction/base period leaves too few fit or validation samples after one-window embargo"
        )
    cut = base.index[n_fit]
    return base, cut


def registry(cfg):
    path = Path(cfg["registry"])
    return _registry(str(path), path.stat().st_mtime_ns)


@lru_cache(maxsize=8)
def _registry(path, mtime):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def ranges(mask):
    edge = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def environment():
    versions = {}
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "xgboost",
        "torch",
        "pypots",
        "pyarrow",
        "tqdm",
        "energy-gap",
        "statsmodels",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(python=sys.version, platform=platform.platform(), versions=versions)


def code_identity():
    from energy_gap.paths import study_root, active_paper
    all_files = {
        p.relative_to(PACKAGE).as_posix(): file_digest(p)
        for p in sorted(PACKAGE.rglob("*.py"))
    }
    science = {k: v for k, v in all_files.items() if k != "pipeline/progress.py"}
    private = {p.relative_to(study_root()).as_posix(): file_digest(p)
               for p in sorted(study_root().rglob('*.py'))
               if 'artifacts' not in p.relative_to(study_root()).parts}
    return {
        "science": digest([active_paper(), science, private, file_digest(ROOT/'run.py')]),
        "all_code": digest(all_files),
        "files": all_files,
        "private_files": private,
        "readme_sha256": file_digest(ROOT / "README.md"),
        "entrypoint_sha256": file_digest(ROOT / "run.py"),
    }
