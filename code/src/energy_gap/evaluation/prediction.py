from __future__ import annotations
import copy
import json
import time
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from energy_gap.common import digest, file_digest, read_json, write_json
from energy_gap.evaluation.metrics import energy, energy_scale
from energy_gap.pipeline.progress import publish_progress
from energy_gap.models.registry import UNIVARIATE


def observable_records(records):
    forbidden = {
        "energy_reference",
        "energy_error_kwh",
        "normalized_energy_error",
        "nmae",
        "residual_rms",
        "residual_mean",
        "residual_variance",
        "residual_lag1",
        "residual_adjacent_pairs",
        "label_residual_path",
        "mae_w",
        "rmse_w",
        "signed_energy_bias_kwh",
        "interval_score",
        "coverage",
        "normalized_width",
        "width_kwh",
        "under_penalty",
        "over_penalty",
        "wis",
        "wis_nesting_adjusted",
    }
    return records.drop(
        columns=[c for c in records if c in forbidden or c.startswith("label_")]
    )


def instances(frame, manifest, masks, graph, cfg, feature_cache=None):
    """Evaluator owns reference. Models only receive obs/timestamps from yielded items."""
    length = cfg["window_steps"]
    random_graph = copy.deepcopy(graph).randomize(cfg["manifest_seed"])
    for row in manifest.to_dict("records"):
        pos, target = int(row["position"]), int(row["target_index"])
        reference = frame.iloc[pos : pos + length].to_numpy(dtype=float)
        dates = frame.index[pos : pos + length]
        original = masks[int(row["mask_index"])]
        variants = [(row, original)]
        if row["split"] == "meta" and row["condition"] == "empirical":
            neighbors = np.flatnonzero(graph.weights[target] > 0)
            rng = np.random.default_rng(int(digest(row["episode_id"])[:8], 16))
            order = rng.permutation(neighbors)
            for fraction in (0.5, 1.0):
                mask = original.copy()
                count = int(np.ceil(len(order) * fraction))
                score = np.flatnonzero(original[:, target])
                mask[np.ix_(score, order[:count])] = True
                aug = dict(
                    row,
                    instance_id=digest([row["instance_id"], fraction])[:20],
                    condition=f"augmentation-support-{int(fraction * 100)}",
                    augmentation=True,
                )
                variants.append((aug, mask))
        for metadata, mask in variants:
            score = mask[:, target]
            if not np.isfinite(reference[score, target]).all():
                raise ValueError("Invalid scoring reference")
            observed = reference.copy()
            observed[mask] = np.nan
            if feature_cache is not None:
                features = feature_cache.loc[metadata["instance_id"]].to_dict()
            else:
                started = time.perf_counter()
                features = {
                    f"f_{k}": v
                    for k, v in graph.features(
                        observed, score, target, dates, cfg
                    ).items()
                }
                features.update(
                    {
                        f"r_{k}": v
                        for k, v in random_graph.features(
                            observed, score, target, dates, cfg
                        ).items()
                    }
                )
                features["energy_scale_kwh"] = energy_scale(
                    score.sum(), graph.scale[target]
                )
                features["feature_seconds"] = time.perf_counter() - started
            features["score_offsets"] = json.dumps(np.flatnonzero(score).tolist())
            yield dict(metadata, **features), observed, dates, reference, score


def cache_predictions(
    model,
    model_name,
    seed,
    frame,
    manifest,
    masks,
    graph,
    cfg,
    out,
    fingerprint,
    feature_cache=None,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{model_name}_{seed if seed is not None else 'det'}"
    lockfile = out / f"{prefix}.json"
    if lockfile.exists():
        lock = read_json(lockfile)
        if lock["fingerprint"] != fingerprint:
            raise ValueError("Prediction fingerprint mismatch")
        for name, checksum in lock["sha256"].items():
            if file_digest(out / name) != checksum:
                raise ValueError("Prediction chunk hash mismatch")
        return
    records, values, files = [], [], {}
    univariate_targets = {}
    chunk = 0
    total = len(manifest) + 2 * int(
        (manifest.split.eq("meta") & manifest.condition.eq("empirical")).sum()
    )
    partial = out / f"{prefix}.partial.json"
    resumed = 0
    if partial.exists():
        previous = read_json(partial)
        if previous["fingerprint"] != fingerprint or previous["total"] != total:
            raise ValueError("Partial prediction fingerprint/geometry changed")
        resumed, chunk = previous["records"], previous["next_chunk"]
        if not 0 <= resumed <= total:
            raise ValueError("Invalid partial prediction count")
        files = previous["sha256"]
        for name, checksum in files.items():
            if file_digest(out / name) != checksum:
                raise ValueError("Partial prediction chunk corrupt")
    flushed = resumed

    def peak_vram():
        if getattr(model, "device", None) == "cuda":
            import torch

            return torch.cuda.max_memory_allocated()
        return 0

    if getattr(model, "device", None) == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()

    def flush():
        nonlocal records, values, chunk, flushed
        if not records:
            return
        name = f"{prefix}_{chunk:04}.parquet"
        pd.DataFrame(records).to_parquet(out / name, index=False)
        files[name] = file_digest(out / name)
        prediction_name = f"{prefix}_{chunk:04}.npz"
        offsets = np.r_[0, np.cumsum([len(v) for v in values])]
        np.savez_compressed(
            out / prediction_name,
            target_prediction=np.concatenate(values),
            offsets=offsets,
        )
        files[prediction_name] = file_digest(out / prediction_name)
        flushed += len(records)
        records, values = [], []
        chunk += 1
        write_json(
            partial,
            dict(
                fingerprint=fingerprint,
                total=total,
                records=flushed,
                next_chunk=chunk,
                sha256=files,
                peak_vram_bytes=peak_vram(),
            ),
        )

    v4 = cfg.get("research", {}).get("version") == "support_sensitivity_v4"
    selected = (
        read_json(Path(out).parents[1] / "selection.json")["calibrated_point_models"]
        if v4
        else []
    )

    def prepared():
        stream = itertools.islice(
            instances(frame, manifest, masks, graph, cfg, feature_cache), resumed, None
        )
        while True:
            group = list(
                itertools.islice(
                    stream,
                    model.params.get("inference_batch_size", 8)
                    if hasattr(model, "impute_batch")
                    else 1,
                )
            )
            if not group:
                return
            started = time.perf_counter()
            predictions = (
                model.impute_batch([x[1] for x in group])
                if hasattr(model, "impute_batch")
                else [model.impute(group[0][1], group[0][2])]
            )
            seconds = (time.perf_counter() - started) / len(group)
            diagnostics = dict(getattr(model, "last_diagnostics", {}))
            if v4 and model_name in selected:
                from energy_gap.evaluation.sensitivity import (
                    plan_probes,
                    evaluate_probe_plans,
                )

                plans = []
                for (row, obs, dates, reference, score), prediction in zip(
                    group, predictions
                ):
                    target = int(row["target_index"])
                    plans.append(
                        plan_probes(
                            model,
                            model_name,
                            obs,
                            dates,
                            target,
                            score,
                            graph,
                            energy(prediction[score, target]),
                            row["energy_scale_kwh"],
                            row["instance_id"],
                        )
                    )
                for item, features in zip(group, evaluate_probe_plans(model, plans)):
                    item[0].update(features)
            for item, prediction in zip(group, predictions):
                item[0]["prediction_converged"] = diagnostics.get("converged", True)
                yield (*item, prediction, seconds)

    for number, (
        row,
        observed,
        dates,
        reference,
        score,
        prediction,
        seconds,
    ) in enumerate(prepared(), start=resumed):
        publish_progress(
            phase="prediction",
            item=f"{model_name}/seed={seed}/{row['split']}",
            completed=number,
            total=total,
        )
        good = np.isfinite(observed)
        if (
            prediction.shape != observed.shape
            or not np.isfinite(prediction).all()
            or not np.array_equal(prediction[good], observed[good])
        ):
            raise ValueError(
                "Prediction changed observed values or returned invalid output"
            )
        target = int(row["target_index"])
        predicted = prediction[score, target]
        if model_name in UNIVARIATE:
            if row["pair_id"] in univariate_targets and not np.array_equal(
                predicted, univariate_targets[row["pair_id"]]
            ):
                raise ValueError(
                    "Support-mask negative control changed target predictions"
                )
            univariate_targets[row["pair_id"]] = predicted.copy()
        true = reference[score, target]
        residual = (true - predicted) / graph.scale[target]
        adjacent = np.diff(np.flatnonzero(score)) == 1
        left, right = residual[:-1][adjacent], residual[1:][adjacent]
        denominator = float(np.sqrt(np.sum(left**2) * np.sum(right**2)))
        lag1 = float(np.sum(left * right) / denominator) if denominator > 1e-12 else 0.0
        estimate, actual = energy(predicted), energy(true)
        if cfg.get("research", {}).get("version") == "support_sensitivity_v4":
            row["normalization"] = model.params.get("normalization", "fit_only")
            row["model_resource_limited"] = getattr(model, "training_status", {}).get(
                "resource_limited", False
            )
            row["load_shift_ratio"] = (
                float(
                    np.mean(np.abs(observed[np.isfinite(observed[:, target]), target]))
                    / graph.scale[target]
                )
                if np.isfinite(observed[:, target]).any()
                else np.nan
            )
        row.update(
            model=model_name,
            seed=seed,
            energy_estimate=estimate,
            energy_reference=actual,
            energy_error_kwh=abs(estimate - actual),
            normalized_energy_error=abs(estimate - actual) / row["energy_scale_kwh"],
            nmae=float(np.abs(predicted - true).mean() / graph.scale[target]),
            mae_w=float(np.abs(predicted - true).mean()),
            rmse_w=float(np.sqrt(np.mean((predicted - true) ** 2))),
            signed_energy_bias_kwh=estimate - actual,
            residual_rms=float(np.sqrt(np.mean(residual**2))),
            residual_mean=float(residual.mean()),
            residual_variance=float(residual.var()),
            label_residual_path=(
                json.dumps(residual.tolist()) if row["split"] == "meta" else ""
            ),
            residual_lag1=float(np.clip(lag1, -0.95, 0.995)),
            residual_adjacent_pairs=int(adjacent.sum()),
            point_inference_seconds=seconds,
            inference_seconds=seconds + row.get("probe_seconds", 0),
        )
        records.append(row)
        values.append(predicted.astype("float32"))
        if len(records) >= cfg["prediction_chunk"]:
            flush()
    flush()
    if flushed != total:
        raise ValueError("Prediction stream did not cover the declared manifest")
    write_json(
        lockfile,
        dict(
            fingerprint=fingerprint,
            sha256=files,
            records=total,
            model=model_name,
            seed=seed,
            peak_vram_bytes=peak_vram(),
            resumed_records=resumed,
        ),
    )
    partial.unlink(missing_ok=True)


def load_predictions(out, model_name, seed, fingerprint, columns=None):
    out = Path(out)
    prefix = f"{model_name}_{seed if seed is not None else 'det'}"
    lock = read_json(out / f"{prefix}.json")
    if lock["fingerprint"] != fingerprint:
        raise ValueError("Prediction fingerprint mismatch")
    frames = []
    for name, checksum in lock["sha256"].items():
        if file_digest(out / name) != checksum:
            raise ValueError(f"Prediction cache corrupt: {name}")
        if name.endswith(".parquet"):
            if columns is None:
                frames.append(pd.read_parquet(out / name))
            else:
                from energy_gap.evaluation.storage import read_analysis
                required = ["instance_id", "augmentation", "pair_id", "energy_estimate"]
                frames.append(read_analysis(out / name, list(columns) + required))
    frame = pd.concat(frames, ignore_index=True)
    if len(frame) != lock["records"] or not frame.instance_id.is_unique:
        raise ValueError("Prediction cache incomplete or duplicated")
    if model_name in UNIVARIATE:
        negative = (
            frame[~frame.augmentation]
            .groupby("pair_id")
            .energy_estimate.agg(lambda x: float(x.max() - x.min()))
        )
        if (negative > 1e-9).any():
            raise ValueError(
                "Univariate negative control failed: support mask changed target prediction"
            )
    return frame
