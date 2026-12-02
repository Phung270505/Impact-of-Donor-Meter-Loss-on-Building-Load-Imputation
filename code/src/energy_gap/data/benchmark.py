from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from energy_gap.common import (
    digest,
    file_digest,
    read_json,
    write_json,
    utc,
    split_for_interval,
    internal_bounds,
)
from energy_gap.data.reference import group_episodes
from energy_gap.data.masking import canonical, desynchronize, reassign, shifted_episode
from energy_gap.pipeline.progress import publish_progress

CONDITIONS = ("empirical", "desynchronized", "reassigned", "canonical-support-block")


def check_controls(original, variants, target, truth):
    good = np.isfinite(truth)
    for condition, mask in variants.items():
        if not np.array_equal(mask[:, target], original[:, target]):
            raise ValueError(f"{condition}: target mask changed")
        if condition in ("desynchronized", "canonical-support-block"):
            if not np.array_equal(mask.sum(0), original.sum(0)) or not np.array_equal(
                (mask & good).sum(0), (original & good).sum(0)
            ):
                raise ValueError(f"{condition}: per-channel counts changed")
        if condition == "reassigned":
            if not np.array_equal(mask.sum(1), original.sum(1)) or not np.array_equal(
                (mask & good).sum(1), (original & good).sum(1)
            ):
                raise ValueError("Reassignment changed concurrency")


def make_benchmark(frame, cfg, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "benchmark.json").exists():
        lock = read_json(out / "benchmark.json")
        for name, checksum in lock["sha256"].items():
            if file_digest(out / name) != checksum:
                raise ValueError(f"Locked benchmark changed: {name}")
        if lock["recipe"] != digest(cfg):
            raise ValueError("Locked benchmark recipe changed")
        manifest = pd.read_parquet(out / "manifest.parquet")
        validate_manifest(manifest, frame, cfg, out)
        return manifest
    issues = pd.read_parquet(Path(cfg["cache_dir"]) / "issues.parquet")
    from energy_gap.common import registry

    electrical = {
        meter for meters in registry(cfg)["groups"].values() for meter in meters
    }
    issues = issues[issues.meter.isin(electrical)]
    episodes = group_episodes(issues, cfg)
    for tolerance in (5, 15, 30):
        group_episodes(issues, cfg, tolerance).to_parquet(
            out / f"episodes_{tolerance}min.parquet", index=False
        )
    episodes.to_parquet(out / "episodes.parquet", index=False)
    names = list(frame.columns)
    inventory = pd.read_parquet(Path(cfg["cache_dir"]) / "inventory.parquet").set_index(
        "meter"
    )
    groups = [str(inventory.loc[m, "group"]) for m in names]
    base, cut = internal_bounds(frame, cfg)
    scale = np.maximum(base.loc[base.index < cut].abs().mean().to_numpy(), 1)
    length, context = cfg["window_steps"], cfg["context_steps"]
    delta = pd.Timedelta(cfg["frequency"])
    data = frame.to_numpy()
    local = frame.index.tz_convert(cfg["timezone"])
    rows, masks, rejected = [], [], []
    selected_counts = {}
    research = cfg.get("research", {})
    development_pilot = research.get("version") == "support_sensitivity_v4" and cfg.get("execution",{}).get("mode") == "pilot"
    for split in (("meta","calibration") if development_pilot else ("meta", "calibration", "test")):
        pool = episodes[episodes.split.eq(split)].copy()
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [cfg["manifest_seed"], list(cfg["split"]).index(split)]
            )
        )
        candidates = pool.iloc[rng.permutation(len(pool))]
        accepted = 0
        for number, ep in enumerate(candidates.to_dict("records")):
            if (
                not research.get("empirical_census")
                and accepted >= cfg["max_episodes_per_split"]
            ):
                break
            publish_progress(
                phase="benchmark",
                item=f"{split}; accepted={accepted}",
                completed=number if research.get("empirical_census") else accepted,
                total=(
                    len(candidates)
                    if research.get("empirical_census")
                    else cfg["max_episodes_per_split"]
                ),
            )
            span = int(ep["duration_steps"])
            source_names = {r["meter"] for r in json.loads(ep["intervals"])}
            if not cfg["min_gap_steps"] <= span <= cfg[
                "max_gap_steps"
            ] or not source_names.issubset(names):
                rejected.append(
                    dict(
                        episode_id=ep["episode_id"],
                        split=split,
                        reason="span_or_channel_outside_panel",
                    )
                )
                continue
            offset = (length - span) // 2
            original = shifted_episode(ep, names, offset, length, cfg["frequency"])
            targets = np.flatnonzero(original.any(0))
            source_local = utc(ep["start"]).tz_convert(cfg["timezone"])
            a, b = map(utc, cfg["split"][split])
            # Match season, weekday/weekend and onset hour; never inspect model errors.
            possible = np.flatnonzero(
                (frame.index >= a) & (frame.index + length * delta <= b)
            )
            possible = possible[possible + length <= len(frame)]
            starts = local[possible + offset]
            possible = possible[
                (starts.hour == source_local.hour)
                & (((starts.month - 1) // 3) == (source_local.month - 1) // 3)
                & ((starts.dayofweek >= 5) == (source_local.dayofweek >= 5))
            ]
            choice = None
            for target in rng.permutation(targets):
                score = original[:, target]
                locations = np.flatnonzero(score)
                if locations[0] < context or locations[-1] >= length - context:
                    continue
                for pos in rng.permutation(possible):
                    truth = data[pos : pos + length]
                    if (
                        np.isfinite(truth).mean() < cfg["train_min_valid_fraction"]
                        or not np.isfinite(truth[score, target]).all()
                    ):
                        continue
                    pre = truth[locations[0] - context : locations[0], target]
                    post = truth[
                        locations[-1] + 1 : locations[-1] + 1 + context, target
                    ]
                    if np.isfinite(pre).mean() < 0.9 or np.isfinite(post).mean() < 0.9:
                        continue
                    choice = (int(target), int(pos), truth)
                    break
                if choice is not None:
                    break
            if choice is None:
                rejected.append(
                    dict(
                        episode_id=ep["episode_id"],
                        split=split,
                        reason="no_matched_reference_window",
                    )
                )
                continue
            target, pos, truth = choice
            variants = {"empirical": original}
            for condition, transform in (
                ("desynchronized", lambda: desynchronize(original, target, rng, truth)),
                (
                    "reassigned",
                    lambda: reassign(original, target, groups, scale, rng, truth)[0],
                ),
                (
                    "canonical-support-block",
                    lambda: canonical(original, rng, True, target, truth),
                ),
            ):
                try:
                    variants[condition] = transform()
                except ValueError as exc:
                    rejected.append(
                        dict(
                            episode_id=ep["episode_id"],
                            split=split,
                            condition=condition,
                            reason=str(exc),
                        )
                    )
            check_controls(original, variants, target, truth)
            window_id = digest([frame.index[pos], length])[:20]
            pair_id = digest([ep["episode_id"], window_id, names[target]])[:20]
            for condition, mask in variants.items():
                instance_id = digest([pair_id, condition])[:20]
                masks.append(mask)
                rows.append(
                    dict(
                        instance_id=instance_id,
                        pair_id=pair_id,
                        episode_id=ep["episode_id"],
                        source_week=utc(ep["start"]).strftime("%G-W%V"),
                        source_start=ep["start"],
                        source_end=ep["end"],
                        window_id=window_id,
                        window_start=frame.index[pos],
                        window_end=frame.index[pos] + length * delta,
                        recipient_week=frame.index[pos].strftime("%G-W%V"),
                        position=pos,
                        target=names[target],
                        target_index=target,
                        functional_group=groups[target],
                        condition=condition,
                        split=split,
                        mask_index=len(masks) - 1,
                        scored_points=int(mask[:, target].sum()),
                        gap_span=int(
                            np.flatnonzero(mask[:, target])[-1]
                            - np.flatnonzero(mask[:, target])[0]
                            + 1
                        ),
                        episode_span_steps=span,
                        source_meter_count=ep["meter_count"],
                        augmentation=False,
                        track="empirical",
                        calibration_selected=True,
                    )
                )
            accepted += 1
        selected_counts[split] = accepted
    manifest = pd.DataFrame(rows)
    if research.get("version") == "support_sensitivity_v4":
        manifest = expand_targets(manifest, masks, frame, cfg, groups, scale, rejected)
    if manifest.empty or any(selected_counts[s] == 0 for s in selected_counts):
        raise ValueError(f"Empty benchmark split: {selected_counts}")
    manifest.to_parquet(out / "manifest.parquet", index=False)
    np.savez_compressed(out / "masks.npz", masks=np.stack(masks))
    write_json(out / "rejections.json", rejected)
    eligible = episodes.duration_steps.between(
        cfg["min_gap_steps"], cfg["max_gap_steps"]
    )
    summary = dict(
        recipe=digest(cfg),
        source_counts=episodes.groupby("split").size().to_dict(),
        selected_counts=selected_counts,
        independent_episode_count=manifest.episode_id.nunique(),
        source_weeks=manifest.groupby("split").source_week.nunique().to_dict(),
        recipient_weeks=manifest.groupby("split").recipient_week.nunique().to_dict(),
        span_eligible_fraction=float(eligible.mean()),
        span_duration_covered_fraction=float(
            episodes.loc[eligible, "duration_steps"].sum()
            / max(1, episodes.duration_steps.sum())
        ),
        rejected=len(rejected),
        note="Replay is semi-synthetic, issue-derived co-missingness; no hardware-cause or MNAR claim.",
        research_status=research.get("status", "pilot"),
        source_selection_policy="all_eligible_episodes_without_historical_exclusions",
        prior_test_exposure=research.get("prior_test_exposure", False),
        empirical_census=research.get("empirical_census", False),
    )
    selected = episodes.episode_id.isin(manifest.episode_id.unique())
    summary["selected_episode_fraction_all_source"] = float(selected.mean())
    summary["selected_span_duration_fraction_all_source"] = float(
        episodes.loc[selected, "duration_steps"].sum()
        / max(1, episodes.duration_steps.sum())
    )
    summary["selected_episode_fraction_by_split"] = {
        split: float(selected[episodes.split.eq(split)].mean())
        for split in ("meta", "calibration", "test")
    }
    summary["feasible_condition_counts"] = (
        manifest.groupby(["split", "condition"])
        .size()
        .rename_axis(["split", "condition"])
        .reset_index(name="count")
        .to_dict("records")
    )
    summary["sha256"] = {
        name: file_digest(out / name)
        for name in ("manifest.parquet", "masks.npz", "episodes.parquet")
    }
    write_json(out / "benchmark.json", summary)
    validate_manifest(manifest, frame, cfg, out)
    return manifest


def validate_manifest(manifest, frame, cfg, out):
    masks = np.load(Path(out) / "masks.npz")["masks"]
    if not manifest.instance_id.is_unique:
        raise ValueError("Duplicate instance IDs")
    for key in ("episode_id", "window_id"):
        if (manifest.groupby(key).split.nunique() > 1).any():
            raise ValueError(f"{key} crosses data splits")
    for _, paired in manifest.groupby("pair_id"):
        row = paired.iloc[0]
        if paired.target.nunique() != 1 or paired.window_id.nunique() != 1:
            raise ValueError("Controls are not paired")
        if split_for_interval(row.window_start, row.window_end, cfg) != row.split:
            raise ValueError("Recipient crosses split boundary")
        if (
            split_for_interval(row.source_start, row.source_end, cfg, source=True)
            != row.split
        ):
            raise ValueError("Source episode crosses split boundary")
        truth = frame.iloc[
            int(row.position) : int(row.position) + cfg["window_steps"]
        ].to_numpy()
        variants = {r.condition: masks[int(r.mask_index)] for r in paired.itertuples()}
        check_controls(variants["empirical"], variants, int(row.target_index), truth)
        score = variants["empirical"][:, int(row.target_index)]
        if (
            not score.any()
            or not np.isfinite(truth[score, int(row.target_index)]).all()
        ):
            raise ValueError("Scoring positions lack valid reference")
        span = int(np.flatnonzero(score)[-1] - np.flatnonzero(score)[0] + 1)
        if (paired.scored_points != int(score.sum())).any() or (
            paired.gap_span != span
        ).any():
            raise ValueError(
                "Target count/span metadata differs from its actual scoring mask"
            )
    if cfg.get("research",{}).get("version") != "support_sensitivity_v4" and (manifest.groupby("episode_id").pair_id.nunique() > 1).any():
        raise ValueError("More than one target/recipient per source episode")
    if cfg.get("research",{}).get("version") == "support_sensitivity_v4":
        if (manifest.groupby("episode_id").window_id.nunique() > 1).any() or (manifest.groupby("episode_id").target.nunique() > 3).any():
            raise ValueError("Expanded empirical cohort changed recipient or target cap")
        anchors = manifest[(manifest.target_role == "anchor") & manifest.condition.eq("empirical")]
        if not anchors.episode_id.is_unique or not anchors.calibration_selected.all():
            raise ValueError("Empirical calibration must retain one anchor target per source")
        if manifest.loc[manifest.target_role.eq("supplemental"),"calibration_selected"].any():
            raise ValueError("Supplemental targets cannot multiply calibration scores")


def expand_targets(manifest, masks, frame, cfg, groups, scale, rejected):
    """Keep every anchor unchanged; add up to two available targets in its window."""
    manifest["target_role"] = "anchor"
    extra = []
    length, context = cfg["window_steps"], cfg["context_steps"]
    for row in manifest[manifest.condition.eq("empirical")].to_dict("records"):
        original = masks[int(row["mask_index"])]
        truth = frame.iloc[int(row["position"]):int(row["position"])+length].to_numpy()
        candidates = [int(j) for j in np.flatnonzero(original.any(0)) if j != row["target_index"]]
        rng = np.random.default_rng(int(digest([row["episode_id"],"supplemental_v4"])[:8],16))
        accepted = 0
        for target in rng.permutation(candidates):
            score = original[:,target]
            points = np.flatnonzero(score)
            if points[0] < context or points[-1] >= length-context or not np.isfinite(truth[score,target]).all():
                continue
            if np.isfinite(truth[points[0]-context:points[0],target]).mean() < .9 or np.isfinite(truth[points[-1]+1:points[-1]+1+context,target]).mean() < .9:
                continue
            variants = {"empirical":original}
            for condition, transform in (("desynchronized",lambda:desynchronize(original,target,rng,truth)),("reassigned",lambda:reassign(original,target,groups,scale,rng,truth)[0]),("canonical-support-block",lambda:canonical(original,rng,True,target,truth))):
                try:
                    variants[condition] = transform()
                except ValueError as exc:
                    rejected.append(dict(episode_id=row["episode_id"],target=str(frame.columns[target]),condition=condition,reason=str(exc),target_role="supplemental"))
            check_controls(original,variants,target,truth)
            pair = digest([row["episode_id"],row["window_id"],frame.columns[target]])[:20]
            for condition, mask in variants.items():
                masks.append(mask.copy())
                extra.append(dict(row,instance_id=digest([pair,condition])[:20],pair_id=pair,target=frame.columns[target],target_index=int(target),functional_group=groups[target],condition=condition,mask_index=len(masks)-1,scored_points=int(score.sum()),gap_span=int(points[-1]-points[0]+1),calibration_selected=False,target_role="supplemental"))
            accepted += 1
            if accepted >= 2:
                break
    return pd.concat([manifest,pd.DataFrame(extra)],ignore_index=True) if extra else manifest
