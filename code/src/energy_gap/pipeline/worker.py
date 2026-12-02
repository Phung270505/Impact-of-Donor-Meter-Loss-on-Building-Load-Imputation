"""Private subprocess stages. Public execution is exclusively run.py."""

from __future__ import annotations
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from energy_gap.common import (
    read_json,
    write_json,
    file_digest,
    environment,
    internal_bounds,
    code_identity,
)
from energy_gap.data.reference import validate_cache, rebuild_cache, validate_raw_inputs
from energy_gap.data.benchmark import make_benchmark
from energy_gap.data.controlled import make_controlled, evaluation_data
from energy_gap.data.sampling import training_samples
from energy_gap.data.support import SupportGraph
from energy_gap.models.classical import make_model, validation_metrics
from energy_gap.calibration.conformal import EnergyCalibrator
from energy_gap.evaluation.prediction import (
    cache_predictions,
    load_predictions,
    instances,
    observable_records,
)
from energy_gap.evaluation.metrics import verify_energy_units, interval_metrics
from energy_gap.pipeline.progress import publish_progress


def save_object(path, obj, fingerprint, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    joblib.dump(obj, temporary)
    temporary.replace(path)
    write_json(
        path.with_suffix(".json"),
        dict(
            fingerprint=fingerprint, sha256=file_digest(path), metadata=metadata or {}
        ),
    )


def load_object(path, fingerprint):
    path = Path(path)
    status = read_json(path.with_suffix(".json"))
    if status["fingerprint"] != fingerprint or file_digest(path) != status["sha256"]:
        raise ValueError(f"Checkpoint fingerprint/hash mismatch: {path}")
    return joblib.load(path)


def execute(job):
    from energy_gap.paths import validate_ownership, assert_owned_input
    validate_ownership(job['config'])
    for key in ('artifact_dir','output_dir'):
        assert_owned_input(job[key])
    current_code = code_identity()
    if job.get("science_code") != current_code["science"]:
        raise ValueError(
            "Scientific code changed while the run was active; start a new run"
        )
    cfg = job["config"]
    stage = job["stage"]
    out = Path(job["artifact_dir"])
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = job["fingerprint"]
    publish_progress(force=True, phase=stage, completed=0, total=None)
    if stage == "rebuild":
        rebuild_cache(cfg)
        return
    if stage == "check":
        from energy_gap.pipeline.ownership import verify_independence
        write_json(out/'independence.json',verify_independence(cfg))
        raw = validate_raw_inputs(cfg)
        frame = validate_cache(cfg, verify_sources=True) if raw["cache_ready"] else None
        verify_energy_units()
        from energy_gap.calibration.conformal import aggregate_factor

        for n in (1, 4, 24, 288):
            if not np.isclose(aggregate_factor(range(n), 0), 1 / n):
                raise ValueError("Independent error aggregation failed")
        if not aggregate_factor([0, 1], 0.8) > aggregate_factor([0, 4], 0.8):
            raise ValueError("Disjoint score geometry was ignored")
        from energy_gap.evaluation.science import theory_checks

        theory_checks()
        import torch

        if set(cfg["models"]) & {"saits", "brits"} and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; activate the project .venv")
        for neural_name in sorted(set(cfg["models"]) & {"saits", "brits"}):
            model = make_model(neural_name, cfg["seeds"][0], cfg)
            model.steps, model.n_features, model.device = (
                cfg["window_steps"],
                len(frame.columns) if frame is not None else raw["electrical_source_channels"],
                model.params.get("device", "cuda"),
            )
            model._build()
            model.net.eval()
            with torch.no_grad():
                x = torch.zeros((1, model.steps, model.n_features), device=model.device)
                prediction, _ = model._forward(x)
                if not torch.isfinite(prediction).all():
                    raise ValueError(f"{neural_name} forward preflight failed")
        contracts = None
        if cfg.get("research", {}).get("version") == "support_sensitivity_v4":
            from energy_gap.evaluation.invariants import verify_runtime_contracts

            contracts = verify_runtime_contracts()
        if frame is not None:
            publish_progress(force=True, phase="Check audited benchmark")
            make_benchmark(frame, cfg, out / f"benchmark_{fingerprint[:12]}")
        write_json(
            out / "preflight.json",
            dict(
                status="passed",
                raw_inputs=raw,
                shape=frame.shape if frame is not None else None,
                benchmark_check="passed" if frame is not None else "deferred_until_data_preparation",
                runtime_contracts=contracts,
                fitting_performed=False,
                cuda=(
                    torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
                ),
                environment=environment(),
            ),
        )
        return
    if stage == "prepare":
        frame = rebuild_cache(cfg) if job.get("rebuild") else validate_cache(cfg)
        make_benchmark(frame, cfg, out / "benchmark")
        return
    if stage == "sample":
        frame = validate_cache(cfg)
        graph = load_object(out / "support.joblib", fingerprint)
        samples = training_samples(frame, cfg, seed=cfg["sampling_seed"], graph=graph)
        save_object(out / "training_data.joblib", samples, fingerprint)
        pd.DataFrame(samples[3]).to_parquet(
            out / "training_windows.parquet", index=False
        )
        return
    if stage == "challenge":
        frame = validate_cache(cfg)
        graph = load_object(out / "support.joblib", fingerprint)
        make_controlled(frame, cfg, out / "controlled", graph)
        return
    if stage == "graph":
        frame = validate_cache(cfg)
        base, cut = internal_bounds(frame, cfg)
        graph = SupportGraph().fit(
            base.loc[base.index < cut],
            cfg["timezone"],
            cfg["support_top_k"],
            cfg["support_min_pairs"],
            cfg.get("calibration", {}).get("covariance_ridge", 0.05),
        )
        save_object(out / "support.joblib", graph, fingerprint)
        return
    if stage == "features":
        graph = load_object(out / "support.joblib", fingerprint)
        frame = validate_cache(cfg)
        manifest, masks = evaluation_data(out)
        manifest = manifest[manifest.split.isin(job["splits"])]
        rows = []
        for number, (row, *_rest) in enumerate(
            instances(frame, manifest, masks, graph, cfg)
        ):
            rows.append(
                {
                    k: v
                    for k, v in row.items()
                    if k.startswith(("f_", "r_"))
                    or k in ("instance_id", "energy_scale_kwh", "feature_seconds")
                }
            )
            publish_progress(
                phase="observable features",
                completed=number + 1,
                total=len(manifest)
                + 2
                * int(
                    (
                        manifest.split.eq("meta") & manifest.condition.eq("empirical")
                    ).sum()
                ),
            )
        path = out / f"features_{job['partition']}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        return
    if stage == "fit":
        fit_frame, samples, validation, audit = load_object(
            out / "training_data.joblib", fingerprint
        )
        name, seed = job["model"], job["seed"]
        params = dict(job.get("params", {}))
        if job.get("pilot"):
            # Pilot deliberately small and development-only, but still fully charged.
            def spread(items, cap):
                return [
                    items[i]
                    for i in np.unique(
                        np.linspace(0, len(items) - 1, min(cap, len(items))).astype(int)
                    )
                ]

            samples, validation = spread(samples, 32), spread(validation, 12)
            params["epochs"] = min(cfg["training"]["epochs"], 3)
        model = make_model(
            name,
            seed if seed is not None else cfg["seeds"][0],
            cfg,
            **dict(
                params,
                **(
                    {"support_graph": load_object(out / "support.joblib", fingerprint)}
                    if name in ("ridge", "xgboost", "extratrees")
                    else {}
                ),
            ),
        )
        started = time.monotonic()
        publish_progress(
            force=True,
            phase="point fitting",
            fit_started_at=time.time(),
            item=f"{name}/seed={seed}",
        )
        model.fit(fit_frame, samples, validation)
        values = validation_metrics(model, validation)
        metadata = dict(
            model=name,
            seed=seed,
            internal_energy_error=values['energy'],
            internal_power_error=values['power'],
            internal_selection_error=values[cfg.get('point_selection_metric', 'power')],
            selection_metric=cfg.get('point_selection_metric', 'power'),
            parameters=params,
            fit_seconds=time.monotonic() - started,
            training_status=getattr(model, "training_status", {}),
            history=getattr(model, "history", []),
            pilot=job.get("pilot", False),
        )
        save_object(out / "models" / job["checkpoint"], model, fingerprint, metadata)
        return
    if stage == "predict":
        model = load_object(out / "models" / job["checkpoint"], fingerprint)
        graph = load_object(out / "support.joblib", fingerprint)
        frame = validate_cache(cfg)
        manifest, masks = evaluation_data(out)
        manifest = manifest[manifest.split.isin(job["splits"])]
        cache_predictions(
            model,
            job["model"],
            job["seed"],
            frame,
            manifest,
            masks,
            graph,
            cfg,
            out / "predictions" / job["partition"],
            fingerprint,
            feature_cache=pd.read_parquet(
                out / f"features_{job['partition']}.parquet"
            ).set_index("instance_id"),
        )
        return
    if stage == "calibrate":
        records = load_predictions(
            out / "predictions/development", job["model"], job["seed"], fingerprint
        )
        publish_progress(
            force=True, phase="error heads / calibration", fit_started_at=time.time()
        )
        if cfg.get("research", {}).get("version") == "support_sensitivity_v4":
            from energy_gap.calibration.sensitivity import SensitivityCalibrationSuite

            factory = SensitivityCalibrationSuite
        elif cfg.get("research", {}).get("version") == "conditional_support_v3":
            from energy_gap.calibration.advanced import CalibrationSuite

            factory = CalibrationSuite
        else:
            factory = EnergyCalibrator
        excluded = job.get("exclude_group")
        if excluded:
            records = records[~records.functional_group.eq(excluded)]
        calibrator = factory(
            cfg, job["seed"] if job["seed"] is not None else cfg["seeds"][0]
        ).fit(
            records[records.split.eq("meta")], records[records.split.eq("calibration")]
        )
        sanity = records[
            records.split.eq("calibration") & records.condition.eq("empirical")
        ]
        for method in calibrator.methods:
            low, high, _ = calibrator.predict_interval(
                sanity.energy_estimate, sanity, method
            )
            scores = interval_metrics(
                sanity.energy_reference,
                low,
                high,
                sanity.energy_scale_kwh,
                cfg["alpha"],
            )
            if any(not np.isfinite(values).all() for values in scores.values()):
                raise ValueError("Nonfinite calibration sanity metrics")
        save_object(
            out / "calibrators" / job["checkpoint"],
            calibrator,
            fingerprint,
            dict(
                quantiles={str(k): v for k, v in calibrator.quantiles.items()},
                fit=calibrator.fit_metadata,
                excluded_group=job.get("exclude_group"),
            ),
        )
        return
    if stage in ("evaluate", "pilot_evaluate"):
        calibrator = load_object(out / "calibrators" / job["checkpoint"], fingerprint)
        records = load_predictions(
            out
            / (
                "predictions/development"
                if stage == "pilot_evaluate"
                else "predictions/test"
            ),
            job["model"],
            job["seed"],
            fingerprint,
        )
        if stage == "pilot_evaluate":
            records = records[records.split.eq("calibration")].copy()
        if set(records.split) != (
            {"calibration"} if stage == "pilot_evaluate" else {"test"}
        ):
            raise ValueError("Final scoring must only access test")
        if job.get("only_group"):
            records = records[records.functional_group.eq(job["only_group"])]
        if records.empty:
            raise ValueError("No test records for the requested evaluation group")
        results = []
        all_records = records
        alphas = getattr(calibrator, "alphas", [cfg["alpha"]])
        for alpha in alphas:
            for reference in ("empirical", "canonical-support-block", "controlled"):
                if alpha != cfg["alpha"] and reference == "canonical-support-block":
                    continue
                if (reference, "pooled_kwh") not in calibrator.quantiles:
                    continue
                records = all_records[
                    all_records.track.eq(
                        "controlled" if reference == "controlled" else "empirical"
                    )
                ]
                if records.empty:
                    continue
                methods = (
                    calibrator.methods
                    if alpha == cfg["alpha"]
                    else cfg.get("calibration", {}).get(
                        "secondary_level_methods", ["path_full", "cqr"]
                    )
                )
                for method in methods:
                    start = time.perf_counter()
                    kwargs = dict(alpha=alpha) if hasattr(calibrator, "alphas") else {}
                    features = observable_records(records)
                    low, high, fallback = calibrator.predict_interval(
                        records.energy_estimate, features, method, reference, **kwargs
                    )
                    row = records.copy()
                    row["calibrator"] = method
                    row["calibration_reference"] = reference
                    row["alpha"] = alpha
                    row["transfer_group"] = job.get("only_group", "none")
                    center = (
                        calibrator.center(features, method, **kwargs)
                        if hasattr(calibrator, "alphas")
                        else calibrator.center(features, method)
                    )
                    row["interval_center_kwh"] = (
                        records.energy_estimate.to_numpy()
                        + records.energy_scale_kwh.to_numpy() * center
                    )
                    row["point_branch"] = (
                        "bias_corrected" if method.startswith("bias_") else "original"
                    )
                    row["lower_kwh"], row["upper_kwh"], row["pooled_fallback"] = (
                        low,
                        high,
                        fallback,
                    )
                    row["calibration_inference_seconds"] = (
                        time.perf_counter() - start
                    ) / len(row)
                    for key, values in interval_metrics(
                        row.energy_reference, low, high, row.energy_scale_kwh, alpha
                    ).items():
                        row[key] = values
                    results.append(row)
        destination = Path(job["result"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        combined = pd.concat(results, ignore_index=True)
        if cfg.get("research", {}).get("version") == "support_sensitivity_v4":
            from energy_gap.evaluation.metrics import weighted_interval_metrics

            combined["wis"] = np.nan
            combined["wis_nesting_adjusted"] = False
            combined["median_kwh"] = np.nan
            for (reference, method), group in combined.groupby(
                ["calibration_reference", "calibrator"]
            ):
                if set(group.alpha) != set(alphas):
                    continue
                ordered = group[group.alpha.eq(cfg["alpha"])].sort_values("instance_id")
                if ordered.empty:
                    continue
                bounds = {}
                for alpha in alphas:
                    level = (
                        group[group.alpha.eq(alpha)]
                        .set_index("instance_id")
                        .loc[ordered.instance_id]
                    )
                    bounds[alpha] = (
                        level.lower_kwh.to_numpy(),
                        level.upper_kwh.to_numpy(),
                    )
                median = calibrator.median(observable_records(ordered))
                wis, changed = weighted_interval_metrics(
                    ordered.energy_reference, median, bounds, ordered.energy_scale_kwh
                )
                combined.loc[ordered.index, "wis"] = wis
                combined.loc[ordered.index, "wis_nesting_adjusted"] = changed
                combined.loc[ordered.index, "median_kwh"] = median
        combined.to_parquet(destination, index=False)
        return
    if stage == "pilot_report":
        selection = read_json(out / "selection.json")
        paths = [
            Path(job["output_dir"]) / f"development_smoke_{m}_{s}.parquet"
            for m, s, _ in selection["matrix"]
            if m in selection["calibrated_point_models"]
        ]
        from energy_gap.calibration.sensitivity import MAIN_METHODS

        for path in paths:
            frame = pd.read_parquet(path)
            if set(frame.split) != {"calibration"} or not set(MAIN_METHODS).issubset(
                set(frame.calibrator)
            ):
                raise ValueError("Pilot touched test or omitted a calibration method")
            required = frame[
                frame.alpha.eq(cfg["alpha"])
                & frame.calibration_reference.ne("canonical-support-block")
                & frame.calibrator.isin(MAIN_METHODS)
            ]
            if (
                not np.isfinite(required[["interval_score", "coverage", "wis"]])
                .all()
                .all()
            ):
                raise ValueError("Pilot interval/WIS contract failed")
        write_json(
            Path(job["output_dir"]) / "pilot_report.json",
            dict(
                status="passed",
                execution_mode="pilot",
                scientific_evidence=False,
                test_scored=False,
                folds_fitted=False,
                point_matrix=selection["matrix"],
                calibrated_models=selection["calibrated_point_models"],
                smoke_sha256={p.name: file_digest(p) for p in paths},
            ),
        )
        return
    if stage in ('point_report', 'point_aggregate'):
        from energy_gap.evaluation.point_report import generate_report, aggregate_study
        fn = generate_report if stage == 'point_report' else aggregate_study
        fn(out, Path(job['output_dir']), cfg, fingerprint)
        return
    if stage == "science":
        from energy_gap.evaluation.science import science_report

        science_report(out, Path(job["output_dir"]), cfg, fingerprint)
        return
    if stage == "aggregate":
        from energy_gap.evaluation.science import aggregate_study

        aggregate_study(out, Path(job["output_dir"]), cfg, fingerprint)
        return
    if stage == "report":
        from energy_gap.evaluation.reporting import generate_report

        generate_report(out, Path(job["output_dir"]), cfg, fingerprint)
        return
    raise ValueError(stage)


def main():
    job = read_json(sys.argv[1])
    start = time.monotonic()
    try:
        execute(job)
        out = Path(job["artifact_dir"])
        stage = job["stage"]
        paths = []
        if stage in ("prepare", "check"):
            paths.extend(
                (
                    out
                    / (
                        "benchmark"
                        if stage == "prepare"
                        else f"benchmark_{job['fingerprint'][:12]}"
                    )
                ).glob("*")
            )
            if stage == "check":
                paths.extend([out / "preflight.json", out / "independence.json"])
        elif stage == "sample":
            paths.extend(
                [
                    out / "training_data.joblib",
                    out / "training_data.json",
                    out / "training_windows.parquet",
                ]
            )
        elif stage == "challenge":
            paths.extend((out / "controlled").glob("*"))
        elif stage == "rebuild":
            paths.append(Path(job["config"]["cache_dir"]) / "integrity.json")
        elif stage == "graph":
            paths.extend([out / "support.joblib", out / "support.json"])
        elif stage == "features":
            paths.append(out / f"features_{job['partition']}.parquet")
        elif stage in ("fit", "calibrate"):
            path = (
                out
                / ("models" if stage == "fit" else "calibrators")
                / job["checkpoint"]
            )
            paths.extend([path, path.with_suffix(".json")])
        elif stage == "predict":
            prefix = (
                f"{job['model']}_{job['seed'] if job['seed'] is not None else 'det'}"
            )
            paths.extend((out / "predictions" / job["partition"]).glob(prefix + "*"))
        elif stage in ("evaluate", "pilot_evaluate"):
            paths.append(Path(job["result"]))
        elif stage == "pilot_report":
            paths.append(Path(job["output_dir"]) / "pilot_report.json")
        elif stage in ("science", "aggregate", "point_aggregate"):
            catalog = read_json(
                Path(job["output_dir"])
                / (
                    "science_manifest.json"
                    if stage == "science"
                    else "suite_manifest.json"
                )
            )
            paths.extend(Path(job["output_dir"]) / name for name in catalog["sha256"])
            paths.append(
                Path(job["output_dir"])
                / (
                    "science_manifest.json"
                    if stage == "science"
                    else "suite_manifest.json"
                )
            )
        elif stage in ("report", "point_report"):
            paths.extend(
                p
                for p in Path(job["output_dir"]).iterdir()
                if p.is_file() and p.name != "status.json"
            )
        checksums = {str(p): file_digest(p) for p in paths if p.is_file()}
        if not checksums:
            raise RuntimeError("Stage produced no verifiable outputs")
        write_json(
            job["receipt"],
            dict(
                status="complete",
                seconds=time.monotonic() - start,
                fingerprint=job["fingerprint"],
                outputs=checksums,
                runtime_science=code_identity()["science"],
            ),
        )
    except Exception as exc:
        write_json(
            job["receipt"],
            dict(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                seconds=time.monotonic() - start,
            ),
        )
        raise


if __name__ == "__main__":
    main()
