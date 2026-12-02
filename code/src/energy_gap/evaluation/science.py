"""Scientific diagnostics, transfer, triage, analytic simulations and fold audit."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from energy_gap.common import ROOT, read_json, write_json, file_digest, digest
from energy_gap.calibration.conformal import aggregate_factor
from energy_gap.data.support import SupportGraph
from energy_gap.evaluation.statistics import bootstrap_vectors, cluster_contrast
from energy_gap.evaluation.prediction import load_predictions
from energy_gap.evaluation.metrics import interval_metrics
from energy_gap.pipeline.progress import publish_progress
from energy_gap.evaluation.storage import read_analysis, POINT_COLUMNS


def theory_checks():
    graph = SupportGraph()
    graph.covariance = np.array([[1.0, 0.6, 0.5], [0.6, 1.0, 0.4], [0.5, 0.4, 1.0]])
    graph.covariance_ridge = 0.05
    graph._conditional_cache = {}
    ratios = [graph.conditional_variance(0, s) for s in ([], [1], [1, 2])]
    if not (1 >= ratios[0] >= ratios[1] >= ratios[2] >= 0):
        raise ValueError("Conditional variance monotonicity invariant failed")
    for rho in (-0.9, 0.0, 0.5, 0.995):
        geometry = [0, 1, 5, 12]
        kernel = np.power(rho, np.abs(np.subtract.outer(geometry, geometry)))
        if np.linalg.eigvalsh(kernel).min() < -1e-10 or not np.isclose(
            aggregate_factor(geometry, rho), kernel.mean()
        ):
            raise ValueError("PSD aggregate energy variance invariant failed")
    probe = pd.DataFrame(
        dict(
            episode_id=list("abcdef"),
            target=["meter"] * 6,
            recipient_week=["w1"] * 3 + ["w2"] * 3,
            source_week=["w1"] * 3 + ["w2"] * 3,
            value=[0.0] * 3 + [1.0] * 3,
        )
    )
    point, draws, _, _ = bootstrap_vectors(probe, ["value"], 200, 11)
    if not np.isclose(point[0], 0.5) or np.nanstd(draws) < 0.1:
        raise ValueError("Recipient multiplicities disappeared from bootstrap")
    return dict(
        status="passed",
        conditional_variance_ratios=ratios,
        bootstrap_nonzero_variation=float(np.nanstd(draws)),
        interpretation="Algebraic working-model properties only. Neither actual MAE monotonicity nor temporal-shift coverage is guaranteed.",
    )


def simulations(cfg):
    repetitions = cfg.get("validation", {}).get("simulation_replicates", 200)
    rng = np.random.default_rng(np.random.SeedSequence([cfg["manifest_seed"], 811]))
    rows = []
    for strength in (0.0, 0.8):
        loadings = np.zeros((11, 2))
        loadings[0] = strength / np.sqrt(2)
        loadings[1:6, 0] = strength
        loadings[6:, 1] = strength
        covariance = loadings @ loadings.T + (1 - strength**2) * np.eye(11)
        graph = SupportGraph()
        graph.covariance = covariance
        graph.covariance_ridge = 0.05
        graph._conditional_cache = {}
        for support, available in (
            ("all", list(range(1, 11))),
            ("lose_one_factor", list(range(6, 11))),
            ("matched_count_mixed", [1, 2, 6, 7, 8]),
            ("none", []),
        ):
            variance = graph.conditional_variance(0, available)
            for rho in (0.0, 0.5, 0.9):
                for n in (4, 24, 288):
                    for bias in (0.0, 0.2):
                        x = rng.normal(size=(repetitions, n))
                        for t in range(1, n):
                            x[:, t] = (
                                rho * x[:, t - 1] + np.sqrt(1 - rho * rho) * x[:, t]
                            )
                        truth = bias + np.sqrt(variance) * x.mean(1)
                        oracle = np.sqrt(variance * aggregate_factor(range(n), rho))
                        for method, center, scale in (
                            ("oracle_dependence", bias, oracle),
                            ("iid_assumption", bias, np.sqrt(variance / n)),
                            ("bias_ignored", 0.0, oracle),
                        ):
                            radius = norm.ppf(1 - cfg["alpha"] / 2) * scale
                            metrics = interval_metrics(
                                truth,
                                center - radius,
                                center + radius,
                                1.0,
                                cfg["alpha"],
                            )
                            rows.append(
                                dict(
                                    strength=strength,
                                    support=support,
                                    rho=rho,
                                    gap_steps=n,
                                    bias=bias,
                                    method=method,
                                    conditional_variance=variance,
                                    replicates=repetitions,
                                    **{k: float(v.mean()) for k, v in metrics.items()},
                                )
                            )
    return pd.DataFrame(rows)


def curve_table(records, cfg):
    rows = []
    for key, table in records.groupby(["track", "model", "calibrator", "alpha"]):
        table = (
            table.groupby(
                ["instance_id", "episode_id", "target", "recipient_week", "source_week"]
            )[["coverage", "normalized_width", "interval_score"]]
            .mean()
            .reset_index()
        )
        value, draws, ne, nw = bootstrap_vectors(
            table,
            ["coverage", "normalized_width", "interval_score"],
            cfg["bootstrap_replicates"],
            cfg["manifest_seed"],
        )
        bounds = np.nanquantile(draws, [0.025, 0.975], axis=0)
        row = dict(zip(["track", "model", "calibrator", "alpha"], key))
        row.update(
            nominal=1 - key[3],
            units=ne,
            recipient_weeks=nw,
            targets=table.target.nunique(),
        )
        for i, metric in enumerate(("coverage", "normalized_width", "interval_score")):
            row.update(
                {
                    metric: value[i],
                    metric + "_low": bounds[0, i],
                    metric + "_high": bounds[1, i],
                }
            )
        rows.append(row)
        publish_progress(phase="calibration curve", item=f"{key[0]}/{key[2]}/{key[3]}")
    return pd.DataFrame(rows)


def triage(records, meta, cfg):
    rows, thresholds = [], {}
    primary = cfg["research"].get("primary_method", "path_full")
    methods = [primary, "path_full", "cqr", "full_pooled", "local_weighted"]
    for track, table in records.groupby("track"):
        table = table[
            table.alpha.eq(cfg["alpha"])
            & table.model.eq(cfg["research"]["primary_point_model"])
        ]
        if track == "controlled":
            table = table[table.calibration_selected]
        if cfg.get("research",{}).get("version") == "support_sensitivity_v4" and track == "empirical":
            table = table[table.target_role.eq("anchor")]
        if table.empty:
            continue
        dev = meta[meta.track.eq(track) & ~meta.augmentation]
        dev = (
            dev[dev.calibration_selected]
            if track == "controlled"
            else dev[dev.condition.eq("empirical")]
        )
        if cfg.get("research",{}).get("version") == "support_sensitivity_v4" and track == "empirical":
            dev = dev[dev.target_role.eq("anchor")]
        dev = (
            dev.groupby(["instance_id", "episode_id"])
            .normalized_energy_error.mean()
            .reset_index()
        )
        if dev.empty:
            raise ValueError("Triage threshold has no meta units")
        weights = (
            1 / dev.groupby("episode_id").episode_id.transform("size")
        ).to_numpy()
        order = np.argsort(dev.normalized_energy_error.to_numpy())
        threshold = float(
            dev.normalized_energy_error.to_numpy()[order][
                np.searchsorted(
                    np.cumsum(weights[order]),
                    cfg["validation"].get("large_error_quantile", 0.9) * weights.sum(),
                )
            ]
        )
        thresholds[track] = dict(
            normalized_error_threshold=threshold,
            source="meta only",
            quantile=cfg["validation"].get("large_error_quantile", 0.9),
            units=dev.episode_id.nunique(),
        )
        keys = ["instance_id", "episode_id", "target", "recipient_week", "source_week"]
        base = (
            table.groupby(keys)[
                ["normalized_energy_error", "f_gap_steps", "energy_scale_kwh"]
            ]
            .mean()
            .reset_index()
        )
        base["large"] = (base.normalized_energy_error > threshold).astype(float)
        rankers = {
            "gap_length": base.f_gap_steps.to_numpy(),
            "load_scale": base.energy_scale_kwh.to_numpy(),
            "random": np.array(
                [
                    int(digest([iid, cfg["manifest_seed"]])[:12], 16)
                    for iid in base.instance_id
                ]
            ),
        }
        for method in methods:
            widths = (
                table[table.calibrator.eq(method)]
                .groupby("instance_id")
                .normalized_width.mean()
            )
            if len(widths):
                rankers[method] = widths.reindex(base.instance_id).to_numpy()
        for name, values in rankers.items():
            if not np.isfinite(values).all():
                raise ValueError("Triage methods do not share identical instances")
            order = np.lexsort((base.instance_id.to_numpy(), -values))
            for fraction in sorted(
                set(
                    cfg["validation"].get("review_fractions", [0.05, 0.1, 0.2])
                    + [0.0, 0.3, 0.4, 0.5]
                )
            ):
                reviewed = np.zeros(len(base))
                reviewed[order[: int(np.ceil(fraction * len(base)))]] = 1
                probe = base.copy()
                probe["captured"] = reviewed * probe.large
                probe["remaining_errors"] = (1 - reviewed) * probe.large
                probe["remaining_cases"] = 1 - reviewed
                value, draws, ne, nw = bootstrap_vectors(
                    probe,
                    ["large", "captured", "remaining_errors", "remaining_cases"],
                    cfg["bootstrap_replicates"],
                    cfg["manifest_seed"],
                )
                capture = value[1] / value[0] if value[0] > 0 else np.nan
                risk = value[2] / value[3] if value[3] > 0 else np.nan
                capture_draws = np.divide(
                    draws[:, 1],
                    draws[:, 0],
                    out=np.full(len(draws), np.nan),
                    where=draws[:, 0] > 0,
                )
                risk_draws = np.divide(
                    draws[:, 2],
                    draws[:, 3],
                    out=np.full(len(draws), np.nan),
                    where=draws[:, 3] > 0,
                )
                capture_ci = (
                    np.nanquantile(capture_draws, [0.025, 0.975])
                    if np.isfinite(capture_draws).any()
                    else [np.nan, np.nan]
                )
                risk_ci = (
                    np.nanquantile(risk_draws, [0.025, 0.975])
                    if np.isfinite(risk_draws).any()
                    else [np.nan, np.nan]
                )
                rows.append(
                    dict(
                        track=track,
                        ranker=name,
                        review_fraction=fraction,
                        actual_review_fraction=float(reviewed.mean()),
                        retained_fraction=float(1 - reviewed.mean()),
                        large_error_capture=capture,
                        capture_low=capture_ci[0],
                        capture_high=capture_ci[1],
                        retained_large_error_rate=risk,
                        risk_low=risk_ci[0],
                        risk_high=risk_ci[1],
                        units=ne,
                        recipient_weeks=nw,
                    )
                )
    return pd.DataFrame(rows), thresholds


def science_report(artifacts, output, cfg, fingerprint):
    selection = read_json(artifacts / "selection.json")
    import copy
    cfg = copy.deepcopy(cfg)
    cfg["research"]["primary_point_model"] = selection["primary_point_model"]
    results = pd.concat(
        [
            read_analysis(output / f"instances_{m}_{s}.parquet")
            for m, s, _ in selection["matrix"]
            if m in selection["calibrated_point_models"]
        ],
        ignore_index=True,
    )
    aligned = results[results.calibration_reference.eq(results.track)]
    aligned = aligned[
        aligned.track.eq("controlled") | aligned.condition.eq("empirical")
    ]
    curve = curve_table(aligned, cfg)
    curve.to_csv(output / "calibration_curve.csv", index=False)
    checks = theory_checks()
    write_json(output / "theory_checks.json", checks)
    simulation = simulations(cfg)
    simulation.to_csv(output / "science_simulation.csv", index=False)
    development = pd.concat(
        [
            load_predictions(artifacts / "predictions/development", m, s, fingerprint, columns=POINT_COLUMNS)
            for m, s, _ in selection["matrix"]
            if m == selection["primary_point_model"]
        ],
        ignore_index=True,
    )
    risk, thresholds = triage(aligned, development[development.split.eq("meta")], cfg)
    risk.to_csv(output / "triage_risk_coverage.csv", index=False)
    write_json(output / "triage_thresholds.json", thresholds)
    transfers = [read_analysis(p) for p in (output / "transfer").glob("*.parquet")]
    transfer_rows, transfer_contrasts = [], []
    if transfers:
        transfer = pd.concat(transfers, ignore_index=True)
        transfer = transfer[transfer.calibration_reference.eq(transfer.track)]
        transfer = transfer[
            transfer.track.eq("controlled") | transfer.condition.eq("empirical")
        ]
        keys = ["transfer_group", "track", "model", "calibrator", "alpha"]
        summary = (
            transfer.groupby(keys + ["episode_id"])[
                ["coverage", "interval_score", "normalized_width"]
            ]
            .mean()
            .groupby(keys)
            .mean()
            .reset_index()
        )
        transfer_rows = summary.to_dict("records")
        primary = cfg["research"].get("primary_method", "path_full")
        for (group, track), table in transfer[
            transfer.alpha.eq(cfg["alpha"]) & transfer.calibrator.eq(primary)
        ].groupby(["transfer_group", "track"]):
            reference = aligned[
                aligned.alpha.eq(cfg["alpha"])
                & aligned.calibrator.eq(primary)
                & aligned.model.eq(selection["primary_point_model"])
                & aligned.instance_id.isin(table.instance_id)
            ]
            pair = pd.concat(
                [
                    table.assign(model="heldout_calibration"),
                    reference.assign(model="full_calibration"),
                ]
            )
            row = cluster_contrast(
                pair,
                "heldout_calibration",
                "full_calibration",
                cfg["bootstrap_replicates"],
                cfg["manifest_seed"],
                "interval_score",
            )
            row.update(
                group=group,
                track=track,
                interpretation="calibrator transfer; point imputer retains past data for heldout meter",
            )
            transfer_contrasts.append(row)
    pd.DataFrame(
        transfer_rows,
        columns=[
            "transfer_group",
            "track",
            "model",
            "calibrator",
            "alpha",
            "coverage",
            "interval_score",
            "normalized_width",
        ],
    ).to_csv(output / "transfer_summary.csv", index=False)
    write_json(output / "science_transfer_contrasts.json", transfer_contrasts)
    bias = aligned[aligned.alpha.eq(cfg["alpha"])].copy()
    bias["normalized_signed_center_error"] = (
        bias.energy_reference - bias.interval_center_kwh
    ) / bias.energy_scale_kwh
    bias["normalized_absolute_center_error"] = bias.normalized_signed_center_error.abs()
    bias.groupby(["track", "model", "calibrator", "point_branch", "episode_id"])[
        ["normalized_signed_center_error", "normalized_absolute_center_error"]
    ].mean().groupby(["track", "model", "calibrator", "point_branch"]).mean().to_csv(
        output / "science_bias.csv"
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    primary = cfg["research"].get("primary_method", "path_full")
    for track, table in curve[
        curve.model.eq(selection["primary_point_model"]) & curve.calibrator.eq(primary)
    ].groupby("track"):
        table = table.sort_values("nominal")
        axes[0].plot(table.nominal, table.coverage, marker="o", label=track)
    axes[0].plot([0.75, 1], [0.75, 1], "--", color="gray")
    axes[0].set(xlabel="Nominal coverage", ylabel="Empirical coverage")
    axes[0].legend()
    for name, table in risk[
        risk.track.eq("controlled")
        & risk.ranker.isin([primary, "random", "gap_length"])
    ].groupby("ranker"):
        axes[1].plot(
            table.actual_review_fraction,
            table.retained_large_error_rate,
            marker="o",
            label=name,
        )
    axes[1].set(
        xlabel="Fraction flagged for review",
        ylabel="Large-error rate in retained cases",
    )
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "science_reliability_triage.png", dpi=170)
    plt.close(fig)
    write_json(
        output / "science_summary.json",
        dict(
            fingerprint=fingerprint,
            execution_mode=cfg.get("execution", {}).get("mode", "full"),
            theory_checks=checks,
            calibration_levels=sorted(curve.nominal.unique().tolist()),
            transfer_plan=read_json(artifacts / "transfer_plan.json"),
            triage="Threshold from meta only; one scenario per controlled unit. Offline semi-synthetic prioritization, not a claim that manual review recovers truth.",
            simulation="Analytic Gaussian factor/AR(1) oracle and negative controls, not Honda or external validation.",
            covariance="Pairwise fit-only seasonal residual covariance projected PSD and shrunk. Conditional variance is a working proxy, not an actual-error guarantee.",
        ),
    )
    names = [
        "calibration_curve.csv",
        "theory_checks.json",
        "science_simulation.csv",
        "triage_risk_coverage.csv",
        "triage_thresholds.json",
        "transfer_summary.csv",
        "science_transfer_contrasts.json",
        "science_bias.csv",
        "science_reliability_triage.png",
        "science_summary.json",
    ]
    write_json(
        output / "science_manifest.json",
        dict(sha256={name: file_digest(output / name) for name in names}),
    )


def aggregate_study(artifacts, output, cfg, fingerprint):
    runs = [("primary_2023", artifacts, output)]
    if cfg.get("validation", {}).get("enabled"):
        runs += [
            (
                fold["name"],
                artifacts / "folds" / fold["name"],
                output / "folds" / fold["name"],
            )
            for fold in cfg["validation"].get("folds", [])
        ]
    rows, audit = [], []
    effective_training = 0.0
    from energy_gap.pipeline.budget import load_training_ledger

    ledger = load_training_ledger()
    total = sum(
        j.get("charged_seconds", 0)
        for j in ledger["jobs"]
        if j["run_id"] == artifacts.name
        or j["run_id"].startswith(artifacts.name + "__")
    )
    for name, art, out in runs:
        complete = read_json(out / "report_complete.json")
        science = read_json(out / "science_summary.json")
        resources = read_json(out / "resources.json")
        effective_training += resources["effective_complete_method_training_seconds"]
        if (
            complete["status"] != "complete"
            or science["fingerprint"] != complete["fingerprint"]
        ):
            raise ValueError("Declared temporal matrix incomplete")
        for row in read_json(out / "primary_inference.json"):
            rows.append(dict(fold=name, **row))
        audit.append(
            dict(
                fold=name,
                panel_exclusions=read_json(art / "config.json").get(
                    "panel_exclusions", {}
                ),
                primary_claim_supported=complete["primary_claim_supported"],
                report_sha256=file_digest(out / "report_complete.json"),
                science_sha256=file_digest(out / "science_summary.json"),
            )
        )
    pd.DataFrame(rows).to_csv(output / "temporal_comparisons.csv", index=False)
    write_json(
        output / "study_complete.json",
        dict(
            status="complete",
            fingerprint=fingerprint,
            execution_mode=cfg.get("execution", {}).get("mode", "full"),
            declared_runs=len(runs),
            completed_runs=len(audit),
            folds=audit,
            study_training_seconds=total,
            study_new_training_seconds=total,
            effective_complete_training_seconds=effective_training,
            ledger_used_seconds=ledger["used_seconds"],
            independent_confirmation=False,
            prior_test_exposure=cfg["research"]["prior_test_exposure"],
            historical_episode_exclusions=False,
            q3_submission_ready=False,
            all_fold_primary_gates=all(r["primary_claim_supported"] for r in audit),
            interpretation="Full chronological refits on one Honda facility, without historical episode exclusions. Prior test exposure remains; folds are dependent. Effects are reported separately, not pooled as independent studies.",
        ),
    )
    names = ["temporal_comparisons.csv", "study_complete.json"]
    write_json(
        output / "suite_manifest.json",
        dict(sha256={name: file_digest(output / name) for name in names}),
    )
