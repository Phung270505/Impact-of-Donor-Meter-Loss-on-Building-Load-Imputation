"""Descriptive diagnostics and explicitly secondary paired analyses."""

import hashlib
import numpy as np
import pandas as pd
from energy_gap.common import read_json, write_json
from energy_gap.evaluation.statistics import cluster_contrast
from energy_gap.pipeline.progress import publish_progress


def unit_values(frame, groups, metrics):
    return (
        frame.groupby(groups + ["episode_id", "target"], dropna=False)[metrics]
        .mean()
        .groupby(level=list(range(len(groups) + 1)), dropna=False)
        .mean()
        .reset_index()
    )


def summarize(frame, groups, metrics):
    units = unit_values(frame, groups, metrics)
    mean = units.groupby(groups, dropna=False)[metrics].mean()
    mean["units"] = units.groupby(groups, dropna=False).episode_id.nunique()
    return mean.reset_index()


def generate_diagnostics(artifacts, output, cfg, selection, point, intervals, comparisons):
    metrics = [
        "mae_w",
        "rmse_w",
        "nmae",
        "energy_error_kwh",
        "normalized_energy_error",
        "signed_energy_bias_kwh",
        "point_inference_seconds",
        "probe_seconds",
        "inference_seconds",
    ]
    metrics = [m for m in metrics if m in point]
    point["cohort"] = np.where(
        point.get("target_role", pd.Series("anchor", index=point.index)).eq(
            "supplemental"
        ),
        "supplemental",
        "anchor",
    )
    groups = ["track", "condition", "model", "cohort"]
    summary = summarize(point, groups, metrics)
    units = unit_values(point, groups, metrics)
    p90 = (
        units.groupby(groups, dropna=False)
        .energy_error_kwh.quantile(0.9)
        .rename("energy_error_p90_kwh")
        .reset_index()
    )
    summary.merge(p90, on=groups).to_csv(output / "point_metrics.csv", index=False)
    aligned = intervals[
        intervals.calibration_reference.eq(intervals.track)
        & (intervals.track.eq("controlled") | intervals.condition.eq("empirical"))
    ].copy()
    primary = aligned[aligned.alpha.eq(cfg["alpha"])].copy()
    imetrics = [
        "interval_score",
        "coverage",
        "normalized_width",
        "width_kwh",
        "under_penalty",
        "over_penalty",
        "wis",
        "wis_nesting_adjusted",
    ]
    summarize(primary, ["track", "model", "calibrator"], imetrics).to_csv(
        output / "interval_metrics.csv", index=False
    )
    summarize(
        aligned,
        ["track", "model", "calibrator", "alpha"],
        ["coverage", "interval_score", "normalized_width"],
    ).to_csv(output / "multilevel_metrics.csv", index=False)
    ablations = []
    main = primary[
        primary.model.eq(selection["primary_point_model"])
        & primary.track.eq("controlled")
    ].rename(columns={"model": "point_model", "calibrator": "model"})
    for other in (
        "sensitivity_one",
        "sensitivity_no_availability",
        "sensitivity_random",
        "cqr_conditional",
    ):
        subset = main.copy()
        left = (
            "sensitivity_matched"
            if other == "sensitivity_random"
            else "sensitivity_cqr"
        )
        if other == "sensitivity_random":
            valid = subset[
                (subset.model == other) & ~subset.pooled_fallback
            ].instance_id
            subset = subset[subset.instance_id.isin(valid)]
        if subset.episode_id.nunique() < 2 or not {left, other}.issubset(
            set(subset.model)
        ):
            ablations.append(
                dict(
                    right=other,
                    status="not_estimable",
                    sources=int(subset.episode_id.nunique()),
                )
            )
            continue
        publish_progress(phase="Ablation bootstrap", item=other)
        row = cluster_contrast(
            subset,
            left,
            other,
            cfg["bootstrap_replicates"],
            cfg["manifest_seed"],
            "interval_score",
        )
        row.update(
            status="secondary_exploratory",
            matched_subset_only=other == "sensitivity_random",
        )
        ablations.append(row)
    write_json(output / "ablation_inference.json", ablations)
    # Compare donor-loss effects directly; different individual p-values do not
    # demonstrate a difference between point models.
    arms = point[
        point.track.eq("controlled")
        & point.condition.isin(["matched-support-loss", "random-loss"])
    ]
    keys = ["pair_id", "episode_id", "target", "recipient_week", "source_week", "model"]
    effects = (
        arms.groupby(keys + ["condition"])
        .normalized_energy_error.mean()
        .unstack("condition")
        .dropna()
        .reset_index()
    )
    interactions = []
    if {"matched-support-loss", "random-loss"}.issubset(effects):
        effects["donor_effect"] = (
            effects["matched-support-loss"] - effects["random-loss"]
        )
        effects["instance_id"] = effects.pair_id
        for left in ("saits", "brits", "kalman"):
            if {left, "xgboost"}.issubset(set(effects.model)):
                row = cluster_contrast(
                    effects,
                    left,
                    "xgboost",
                    cfg["bootstrap_replicates"],
                    cfg["manifest_seed"],
                    "donor_effect",
                )
                row.update(
                    analysis_status="secondary_exploratory",
                    estimand="difference of matched-minus-random donor-loss effects",
                )
                interactions.append(row)
    write_json(output / "donor_interactions.json", interactions)
    # Observable load shift strata are fixed before scoring, not derived from error.
    primary["load_shift_group"] = pd.cut(
        primary.load_shift_ratio,
        [0, 0.5, 2, np.inf],
        labels=["<0.5", "0.5-2", ">2"],
        include_lowest=True,
    ).astype(str)
    summarize(
        primary, ["track", "model", "calibrator", "load_shift_group"], imetrics
    ).to_csv(output / "load_shift_metrics.csv", index=False)
    cohort_frames = []
    empirical = primary[primary.track.eq("empirical")]
    for label, table in (
        ("anchor", empirical[empirical.target_role.eq("anchor")]),
        ("expanded", empirical),
    ):
        result = summarize(table, ["model", "calibrator"], imetrics)
        result["cohort"] = label
        cohort_frames.append(result)
    pd.concat(cohort_frames, ignore_index=True).to_csv(
        output / "empirical_cohort_metrics.csv", index=False
    )
    fingerprints = []
    for model, seed, _ in selection["matrix"]:
        prefix = f"{model}_{seed if seed is not None else 'det'}"
        lock = read_json(artifacts / "predictions/test" / (prefix + ".json"))
        h = hashlib.sha256()
        for name in sorted(lock["sha256"]):
            if name.endswith(".npz"):
                with np.load(artifacts / "predictions/test" / name) as stored:
                    h.update(stored["target_prediction"].tobytes())
                    h.update(stored["offsets"].tobytes())
        fingerprints.append(
            dict(model=model, seed=seed, target_prediction_float32_sha256=h.hexdigest())
        )
    write_json(
        output / "prediction_equivalence.json",
        dict(
            records=fingerprints,
            distinct_prediction_streams=len(
                {r["target_prediction_float32_sha256"] for r in fingerprints}
            ),
            definition="Exact cached float32 target vectors and offsets in the common manifest order; seed streams are not architectures",
        ),
    )
    diagnostics = (
        point.groupby(["model"], dropna=False)[
            [
                c
                for c in (
                    "prediction_converged",
                    "model_resource_limited",
                    "probe_random_feasible",
                    "probe_unique_passes",
                )
                if c in point
            ]
        ]
        .mean()
        .reset_index()
    )
    diagnostics.to_csv(output / "runtime_diagnostics.csv", index=False)
    write_json(
        output / "evidence.json",
        dict(
            version="support_sensitivity_v4",
            primary_point_model=selection["primary_point_model"],
            primary_comparisons=comparisons,
            prior_test_exposure=cfg["research"]["prior_test_exposure"],
            historical_episode_exclusions=False,
            independent_confirmation=False,
            normalization="selected independently per neural architecture on development only",
            weighting="seed/scenario mean, target mean within episode, equal episode means",
            wis="common meta-only median; outward-nested 80/90/95 intervals; raw primary intervals unchanged",
            random_ablation="matched-feasible subset only; excluded count and fallback reported",
            model_count=len(cfg["models"]),
        ),
    )
