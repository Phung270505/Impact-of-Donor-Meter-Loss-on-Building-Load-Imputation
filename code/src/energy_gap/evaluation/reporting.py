"""Post-pilot research tables, paired inference and explicit evidence limits."""

from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from energy_gap.common import ROOT, read_json, write_json
from energy_gap.data.controlled import evaluation_data
from energy_gap.evaluation.prediction import load_predictions
from energy_gap.evaluation.statistics import cluster_contrast, holm, bootstrap_vectors
from energy_gap.pipeline.progress import publish_progress
from energy_gap.evaluation.storage import (
    POINT_COLUMNS, read_analysis, concatenate_parquet,
)

METRICS = [
    "interval_score",
    "coverage",
    "normalized_width",
    "width_kwh",
    "energy_error_kwh",
    "nmae",
    "pooled_fallback",
]
KEYS = [
    "instance_id",
    "episode_id",
    "source_week",
    "recipient_week",
    "target",
    "functional_group",
    "track",
    "condition",
    "model",
    "calibrator",
    "calibration_reference",
]


def macro(table, groups, metrics):
    units = table.groupby(groups + ["episode_id", "target"], dropna=False)[
        metrics
    ].mean()
    episodes = units.groupby(level=list(range(len(groups)+1)),dropna=False).mean()
    return episodes.groupby(level=list(range(len(groups))),dropna=False).mean().reset_index()


def contrast(table, left, right, cfg, metric="interval_score"):
    return cluster_contrast(
        table,
        left,
        right,
        cfg["bootstrap_replicates"],
        seed=cfg["manifest_seed"],
        metric=metric,
    )


def generate_report(artifacts, output, cfg, fingerprint):
    selection = read_json(artifacts / "selection.json")
    expected = [
        output / f"instances_{m}_{s}.parquet"
        for m, s, _ in selection["matrix"]
        if m in selection["calibrated_point_models"]
    ]
    if any(not p.exists() for p in expected):
        raise ValueError("Interval model/seed matrix incomplete")
    result_rows = concatenate_parquet(expected, output / "per_instance_results.parquet")
    all_levels = read_analysis(output / "per_instance_results.parquet")
    results = (
        all_levels[all_levels.alpha.eq(cfg["alpha"])].copy()
        if "alpha" in all_levels
        else all_levels
    )
    point = pd.concat(
        [
            load_predictions(artifacts / "predictions/test", m, s, fingerprint, columns=POINT_COLUMNS)
            for m, s, _ in selection["matrix"]
        ],
        ignore_index=True,
    )
    point_sources = []
    for model, seed, _ in selection["matrix"]:
        prefix = f"{model}_{seed if seed is not None else 'det'}"
        lock = read_json(artifacts / "predictions/test" / (prefix + ".json"))
        point_sources.extend(artifacts / "predictions/test" / name for name in lock["sha256"] if name.endswith(".parquet"))
    concatenate_parquet(point_sources, output / "point_results.parquet")
    averaged = results.groupby(KEYS, dropna=False)[METRICS].mean().reset_index()
    summary = macro(
        averaged,
        ["track", "calibration_reference", "condition", "model", "calibrator"],
        METRICS,
    )
    summary.to_csv(output / "interval_summary.csv", index=False)
    pm = ["energy_error_kwh", "normalized_energy_error", "nmae", "inference_seconds"]
    pa = (
        point.groupby(
            ["instance_id", "episode_id", "target", "track", "condition", "model"],
            dropna=False,
        )[pm]
        .mean()
        .reset_index()
    )
    macro(pa, ["track", "condition", "model"], pm).to_csv(
        output / "point_summary.csv", index=False
    )
    primary_point = selection["primary_point_model"]
    track = selection["primary_track"]
    primary_method = cfg["research"].get("primary_method", "path_full")
    main = results[
        results.model.eq(primary_point)
        & results.track.eq(track)
        & results.calibration_reference.eq(track)
    ].copy()
    if track == "empirical":
        main = main[main.condition.eq("empirical")]
    primary_average = (
        main.groupby(["instance_id", "episode_id", "target", "calibrator"])[METRICS]
        .mean()
        .reset_index()
    )
    macro(primary_average, ["calibrator"], METRICS).to_csv(
        output / "primary_summary.csv", index=False
    )
    inference = main.rename(columns={"model": "point_model", "calibrator": "model"})
    comparisons = []
    for right in cfg["research"]["primary_comparators"]:
        publish_progress(
            phase="primary clustered bootstrap",
            item=right,
            total=cfg["bootstrap_replicates"],
        )
        row = contrast(inference, primary_method, right, cfg)
        cov = contrast(inference, primary_method, right, cfg, "coverage")
        row.update(
            coverage_difference=cov["difference"],
            coverage_ci95=cov["ci95"],
            coverage_noninferiority_margin=-0.02,
            track=track,
            point_model=primary_point,
            analysis_status=cfg["research"]["status"],
        )
        comparisons.append(row)
    for row, p in zip(comparisons, holm([r["p_bootstrap"] for r in comparisons])):
        row["p_holm"] = p
        row["supports_improvement"] = bool(
            row["inference_status"] == "primary"
            and row["ci95"][1] < 0
            and p < 0.05
            and row["coverage_ci95"][0] > -0.02
        )
        control = cfg["research"]["controlled"]
        if track == "controlled" and control.get("design") == "balanced_meter_blocks":
            units = main[["episode_id", "target", "recipient_week"]].drop_duplicates()
            row["design_gate_passed"] = bool(
                units.target.nunique() >= control.get("minimum_test_targets", 20)
                and units.recipient_week.nunique()
                >= control.get("minimum_test_blocks", 30)
                and units.target.value_counts(normalize=True).max()
                <= control.get("max_meter_fraction", 0.1) + 1 / len(units)
            )
            row["supports_improvement"] &= row["design_gate_passed"]
        if cfg.get("execution", {}).get("mode") == "pilot":
            row["supports_improvement"] = False
    write_json(output / "primary_inference.json", comparisons)
    pd.DataFrame(comparisons).to_csv(output / "primary_inference.csv", index=False)
    secondary = []
    extra = (
        ("cqr", "path_gap", "conditional_random", "local_weighted", "block_bootstrap")
        if primary_method != "path_full"
        else ()
    )
    for right in ("path_iid", "path_random", "full_pooled", "pooled_scale") + extra:
        publish_progress(phase="secondary clustered bootstrap", item=right)
        row = contrast(inference, primary_method, right, cfg)
        row["analysis_status"] = "secondary_exploratory"
        secondary.append(row)
    empirical = results[
        results.model.eq(primary_point)
        & results.track.eq("empirical")
        & results.condition.eq("empirical")
        & results.calibration_reference.eq("empirical")
    ].rename(columns={"model": "point_model", "calibrator": "model"})
    for right in ("cqr", "path_gap"):
        row = contrast(empirical, primary_method, right, cfg)
        row.update(track="empirical", analysis_status="secondary_exploratory")
        secondary.append(row)
    write_json(output / "secondary_inference.json", secondary)
    conditional = averaged.merge(
        results[["instance_id", "f_support_mean", "f_gap_steps"]].drop_duplicates(
            "instance_id"
        ),
        on="instance_id",
        validate="many_to_one",
    )
    conditional = conditional[conditional.calibration_reference.eq(conditional.track)]
    conditional["support_group"] = conditional.f_support_mean.map(
        lambda x: "unknown" if not np.isfinite(x) else ("low" if x < 0.5 else "high")
    )
    conditional["gap_group"] = pd.cut(
        conditional.f_gap_steps,
        [0, 4, 24, 96, 288],
        labels=["<=1h", "1-6h", "6-24h", "24-72h"],
    )
    rows = []
    for grouping in ("support_group", "gap_group", "functional_group"):
        for key, table in conditional.groupby(
            ["track", "condition", "model", "calibrator", grouping],
            observed=True,
            dropna=False,
        ):
            values = table.groupby(["episode_id", "target"])[METRICS].mean().mean()
            row = dict(
                zip(
                    ["track", "condition", "point_model", "calibrator", "group"],
                    map(str, key),
                )
            )
            row.update(
                grouping=grouping,
                **values.to_dict(),
                source_episodes=table.episode_id.nunique(),
                source_weeks=table.source_week.nunique(),
                recipient_weeks=table.recipient_week.nunique(),
            )
            rows.append(row)
    pd.DataFrame(rows).to_csv(output / "conditional_coverage.csv", index=False)
    cc = []
    selected = conditional[
        conditional.model.eq(primary_point)
        & conditional.track.eq(track)
        & conditional.calibrator.isin(
            list(
                dict.fromkeys(
                    [primary_method, "cqr"] + cfg["research"]["primary_comparators"]
                )
            )
        )
    ]
    for grouping in ("gap_group", "support_group"):
        for label, table in selected.groupby(grouping, observed=True, dropna=False):
            keys = [
                "instance_id",
                "episode_id",
                "target",
                "source_week",
                "recipient_week",
            ]
            wide = table.pivot_table(
                index=keys,
                columns="calibrator",
                values=["coverage", "interval_score"],
                observed=True,
            ).dropna()
            columns = [a + "__" + b for a, b in wide.columns]
            wide.columns = columns
            wide = wide.reset_index()
            if not len(wide):
                continue
            publish_progress(
                phase="conditional clustered bootstrap", item=f"{grouping}/{label}"
            )
            value, draws, ne, nw = bootstrap_vectors(
                wide, columns, cfg["bootstrap_replicates"], cfg["manifest_seed"]
            )
            bounds = np.nanquantile(draws, [0.025, 0.975], axis=0)
            for i, column in enumerate(columns):
                metric, method = column.split("__")
                cc.append(
                    dict(
                        grouping=grouping,
                        group=str(label),
                        calibrator=method,
                        metric=metric,
                        value=value[i],
                        low=bounds[0, i],
                        high=bounds[1, i],
                        source_episodes=ne,
                        recipient_weeks=nw,
                        source_weeks=wide.source_week.nunique(),
                        analysis_status="descriptive_cluster_ci",
                    )
                )
    pd.DataFrame(cc).to_csv(output / "conditional_intervals.csv", index=False)
    manifest, _ = evaluation_data(artifacts)
    counts = []
    for key, table in manifest.groupby(["track", "split", "condition"]):
        row = dict(zip(["track", "split", "condition"], key))
        row.update(
            instances=len(table),
            source_episodes=table.episode_id.nunique(),
            source_weeks=table.source_week.nunique(),
            recipient_weeks=table.recipient_week.nunique(),
            multi_meter_sources=table[
                table.source_meter_count > 1
            ].episode_id.nunique(),
            long_gap_sources=table[table.scored_points > 4].episode_id.nunique(),
            selected_calibration_scores=(
                int(table.calibration_selected.sum()) if key[1] == "calibration" else 0
            ),
        )
        counts.append(row)
    pd.DataFrame(counts).to_csv(output / "independent_counts.csv", index=False)
    macro(
        results,
        ["track", "calibration_reference", "condition", "model", "calibrator", "seed"],
        METRICS,
    ).to_csv(output / "seed_variability.csv", index=False)
    controls = []
    for m, table in point.groupby("model"):
        support_arm = (
            "matched-support-loss"
            if cfg["research"]["controlled"].get("design") == "balanced_meter_blocks"
            else "support-100"
        )
        table = table[
            table.track.eq("controlled")
            & table.condition.isin([support_arm, "random-loss"])
        ].copy()
        table["instance_id"] = table.pair_id
        table["model"] = table.condition
        if table.model.nunique() == 2:
            row = contrast(
                table, support_arm, "random-loss", cfg, "normalized_energy_error"
            )
            row.update(point_model=m, analysis_status="secondary_exploratory")
            controls.append(row)
    write_json(output / "control_contrasts.json", controls)
    from energy_gap.pipeline.budget import load_training_ledger

    ledger = load_training_ledger()
    jobs = [read_json(p) for p in (artifacts / "jobs").glob("*.receipt.json")]
    ledger_run_id = (
        artifacts.parent.parent.name + "__" + artifacts.name
        if artifacts.parent.name == "folds"
        else artifacts.name
    )
    charged = [j for j in ledger["jobs"] if j["run_id"] == ledger_run_id]
    resource = dict(
        ledger_run_id=ledger_run_id,
        global_training_ledger=ledger,
        run_training_seconds=sum(j.get("charged_seconds", 0) for j in charged),
        run_point_and_graph_seconds=sum(
            j.get("charged_seconds", 0)
            for j in charged
            if not str(j.get("label", "")).startswith("Calibrate")
        ),
        run_calibration_seconds=sum(
            j.get("charged_seconds", 0)
            for j in charged
            if str(j.get("label", "")).startswith("Calibrate")
        ),
        peak_worker_ram_bytes=max(
            (r.get("peak_ram_bytes", 0) for r in jobs), default=0
        ),
        fit_metadata={
            p.stem: dict(read_json(p)["metadata"],checkpoint_size_bytes=p.with_suffix(".joblib").stat().st_size)
            for p in (artifacts / "models").glob("*.json")
        },
        calibration_metadata={
            p.stem: dict(read_json(p)["metadata"],checkpoint_size_bytes=p.with_suffix(".joblib").stat().st_size)
            for p in (artifacts / "calibrators").glob("*.json")
        },
        prediction_peak_vram_bytes={f"{m}_{seed}":read_json(artifacts/"predictions/test"/f"{m}_{seed if seed is not None else 'det'}.json").get("peak_vram_bytes",0) for m,seed,_ in selection["matrix"]},
        point_inference_total_seconds=float(point.inference_seconds.sum()),
        test_inference_timing_by_model={
            str(name): dict(
                median_seconds=float(group.inference_seconds.median()),
                p90_seconds=float(group.inference_seconds.quantile(0.9)),
                total_seconds=float(group.inference_seconds.sum()),
            )
            for name, group in point.groupby("model")
        },
        provenance="Cumulative budget includes pilot, tuning, failed fits and retries. Honda is one facility.",
    )
    imported_path = artifacts / "imported_point_cache.json"
    imported_path = imported_path if imported_path.exists() else None
    imported = read_json(imported_path) if imported_path else None
    resource["point_cache_reuse"] = imported
    resource["reused_point_training_seconds"] = (
        imported["reused_point_training_seconds"] if imported else 0.0
    )
    resource["effective_point_pool_plus_this_calibration_seconds"] = (
        resource["run_training_seconds"] + resource["reused_point_training_seconds"]
    )
    resource["reused_calibration_training_seconds"] = (
        imported.get("reused_calibration_training_seconds", 0.0) if imported else 0.0
    )
    resource["effective_complete_method_training_seconds"] = (
        resource["effective_point_pool_plus_this_calibration_seconds"]
        + resource["reused_calibration_training_seconds"]
    )
    write_json(output / "resources.json", resource)
    create_figures(
        artifacts, output, results, summary, comparisons, controls, selection, cfg
    )
    supported = all(row["supports_improvement"] for row in comparisons)
    if cfg["research"].get("version") == "support_sensitivity_v4":
        from energy_gap.evaluation.diagnostics import generate_diagnostics

        generate_diagnostics(artifacts, output, cfg, selection, point, all_levels, comparisons)
    write_json(
        output / "report_complete.json",
        dict(
            status="complete",
            fingerprint=fingerprint,
            analysis_status=cfg["research"]["status"],
            primary_claim_supported=supported,
            independent_confirmation=False,
            q3_submission_ready=False,
            result_rows=result_rows,
            execution_mode=cfg.get("execution", {}).get("mode", "full"),
            primary_method=primary_method,
        ),
    )


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def create_figures(
    artifacts, output, results, summary, comparisons, controls, selection, cfg
):
    episodes = pd.read_parquet(artifacts / "benchmark/episodes.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(np.log10(np.maximum(episodes.duration_steps * 0.25, 0.25)), bins=40)
    axes[0].set(xlabel="log10 logged source span (h)", ylabel="Source episodes")
    axes[1].hist(
        episodes.meter_count, bins=np.arange(1, episodes.meter_count.max() + 2) - 0.5
    )
    axes[1].set(xlabel="Meters per logged episode", ylabel="Source episodes")
    save(fig, output / "figure_1_logged_outages.png")
    main = results[
        results.model.eq(selection["primary_point_model"])
        & results.track.eq(selection["primary_track"])
        & results.calibration_reference.eq(selection["primary_track"])
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    primary = cfg["research"].get("primary_method", "path_full")
    path_rows = main[main.calibrator.eq(primary)]
    order = (
        [
            "support-0",
            "support-50",
            "support-100",
            "matched-support-loss",
            "random-loss",
        ]
        if selection["primary_track"] == "controlled"
        else ["empirical", "desynchronized", "reassigned", "canonical-support-block"]
    )
    for ax, metric in zip(axes, ("coverage", "interval_score")):
        heat = path_rows.pivot_table(
            index="f_gap_steps", columns="condition", values=metric, aggfunc="mean"
        )
        heat = heat.reindex(columns=[c for c in order if c in heat.columns])
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#e8e8e8")
        im = ax.imshow(
            heat.to_numpy(),
            aspect="auto",
            vmin=0,
            cmap=cmap,
            vmax=1 if metric == "coverage" else None,
        )
        for i, gap in enumerate(heat.index):
            for j, condition in enumerate(heat.columns):
                value = heat.loc[gap, condition]
                count = path_rows[
                    path_rows.f_gap_steps.eq(gap) & path_rows.condition.eq(condition)
                ].episode_id.nunique()
                label = (
                    "N/A"
                    if not np.isfinite(value)
                    else (
                        (f"{value:.1%}" if metric == "coverage" else f"{value:.3f}")
                        + f"\nn={count}"
                    )
                )
                ax.text(
                    j, i, label, ha="center", va="center", fontsize=8, color="black"
                )
        ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=25)
        ax.set_yticks(range(len(heat.index)), [f"{v*.25:g}h" for v in heat.index])
        fig.colorbar(im, ax=ax, label=metric)
        ax.set_title(f"{selection['primary_track'].title()}: {primary}")
    save(fig, output / "figure_2_controlled_grid.png")
    for filename, rows in (("figure_3_donor_loss.png", controls),):
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, row in enumerate(rows):
            lo, hi = row["ci95"]
            d = row["difference"]
            ax.errorbar(d, i, xerr=[[max(0, d - lo)], [max(0, hi - d)]], fmt="o")
        ax.set_yticks(
            range(len(rows)), [r.get("point_model", r["right"]) for r in rows]
        )
        ax.axvline(0, color="gray", ls="--")
        ax.set_xlabel("Paired normalized error/score difference (95% CI)")
        save(fig, output / filename)
    fig, axes = plt.subplots(1, len(comparisons), figsize=(10, 3.5), squeeze=False)
    for ax, row in zip(axes.ravel(), comparisons):
        lo, hi = row["ci95"]
        d = row["difference"]
        ax.errorbar(d, 0, xerr=[[max(0, d - lo)], [max(0, hi - d)]], fmt="o", capsize=4)
        ax.axvline(0, color="gray", ls="--")
        ax.set_yticks([])
        ax.set(
            title=f"{row['left']} minus {row['right']}",
            xlabel="Normalized score difference (95% CI)",
        )
    fig.suptitle(
        f"{comparisons[0]['episodes']} analysis units; {comparisons[0]['weeks']} recipient weeks (exploratory)"
    )
    save(fig, output / "figure_4_primary_ci.png")
    table = (
        main.groupby(["episode_id", "calibrator"])[
            ["coverage", "normalized_width", "interval_score"]
        ]
        .mean()
        .groupby("calibrator")
        .mean()
    )
    table = table.sort_values("interval_score")
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True)
    for ax, metric in zip(axes, ("interval_score", "normalized_width", "coverage")):
        ax.scatter(table[metric], np.arange(len(table)))
        ax.set_yticks(np.arange(len(table)), table.index)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlabel(metric.replace("_", " "))
        if metric == "coverage":
            ax.axvline(1 - cfg["alpha"], color="gray", ls="--")
            ax.set_xlim(0, 1)
        else:
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    axes[0].invert_yaxis()
    fig.suptitle(
        f"Equal analysis-unit weighting; lower score/width is better; nominal coverage = {1-cfg['alpha']:.0%}"
    )
    save(fig, output / "figure_5_calibration_comparison.png")
    pivot = main.groupby(["instance_id", "calibrator"]).interval_score.mean().unstack()
    difference = (pivot[primary] - pivot.cqr).sort_values()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    chosen = []
    for ax, q in zip(axes, (0.1, 0.5, 0.9)):
        iid = difference.index[int(round((len(difference) - 1) * q))]
        table = (
            main[main.instance_id.eq(iid)]
            .groupby("calibrator")[
                ["energy_estimate", "energy_reference", "lower_kwh", "upper_kwh"]
            ]
            .mean()
        )
        for i, method in enumerate(("cqr", primary)):
            row = table.loc[method]
            ax.vlines(i, row.lower_kwh, row.upper_kwh, linewidth=3)
            ax.scatter(i, row.energy_estimate, zorder=3)
        ax.axhline(table.energy_reference.iloc[0], color="black", ls="--")
        ax.set_xticks([0, 1], ["CQR", primary])
        ax.set(title=f"Difference quantile {q:.0%}", ylabel="Energy (kWh)")
        chosen.append(
            dict(quantile=q, instance_id=iid, difference=float(difference.loc[iid]))
        )
    save(fig, output / "figure_6_representative_intervals.png")
    write_json(
        output / "representative_selection.json",
        dict(
            rule=f"10/50/90 percentiles of {primary} minus CQR score; no cases excluded",
            cases=chosen,
        ),
    )
