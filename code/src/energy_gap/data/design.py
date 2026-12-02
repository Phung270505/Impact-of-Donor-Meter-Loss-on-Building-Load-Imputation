"""Availability-only, balanced synthetic interventions on disjoint time blocks."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from energy_gap.common import digest, file_digest, read_json, write_json, utc, registry
from energy_gap.pipeline.progress import publish_progress


def matched_losses(truth, target, neighbors, score, scales, rng):
    """Maximum-cardinality matching, retaining only exactly matched donor pairs.

    Both arms lose the same K donors and the same effective count at EVERY bin.
    Unmatched donors stay observed in both arms; this is not a 100%-loss control.
    """
    outside = [j for j in range(truth.shape[1]) if j != target and j not in neighbors]
    cost = np.full((len(neighbors), len(outside) + len(neighbors)), 1e6)
    for a, j in enumerate(neighbors):
        for b, k in enumerate(outside):
            ratio = scales[k] / scales[j]
            if 0.25 <= ratio <= 4 and np.array_equal(
                np.isfinite(truth[score, j]), np.isfinite(truth[score, k])
            ):
                cost[a, b] = abs(np.log(ratio)) + 0.01 * rng.random()
    rows, cols = linear_sum_assignment(cost)
    selected = [
        (neighbors[a], outside[b])
        for a, b in zip(rows, cols)
        if b < len(outside) and cost[a, b] < 1e6
    ]
    if not selected:
        raise ValueError("No effective-count-matched support donor")
    masks = []
    for arm in (0, 1):
        mask = np.zeros(truth.shape, dtype=bool)
        mask[score, target] = True
        for pair in selected:
            mask[score, pair[arm]] = True
        masks.append(mask)
    good = np.isfinite(truth)
    if not np.array_equal(masks[0].sum(1), masks[1].sum(1)) or not np.array_equal(
        (masks[0] & good).sum(1), (masks[1] & good).sum(1)
    ):
        raise ValueError("Matched donor arms changed effective concurrency")
    return masks, len(selected)


def balanced_controlled(frame, cfg, out, graph):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    control = cfg["research"]["controlled"]
    recipe = digest(
        dict(
            config=cfg,
            graph=graph.weights.tolist(),
            covariance=graph.covariance.tolist(),
        )
    )
    if (out / "controlled.json").exists():
        lock = read_json(out / "controlled.json")
        if lock["recipe"] != recipe:
            raise ValueError("Controlled design changed")
        for name, checksum in lock["sha256"].items():
            if file_digest(out / name) != checksum:
                raise ValueError("Controlled design cache corrupt")
        return pd.read_parquet(out / "manifest.parquet")
    length, context = cfg["window_steps"], cfg["context_steps"]
    grid = sorted(set(control["gap_steps"]))
    longest = max(grid)
    values = frame.to_numpy()
    good = np.isfinite(values)
    prefix = np.vstack([np.zeros((1, len(frame.columns))), good.cumsum(0)])
    weights = graph.weights
    availability = (good @ weights.T) / np.where(
        weights.sum(1) > 0, weights.sum(1), np.nan
    )
    support_prefix = np.vstack(
        [np.zeros((1, len(frame.columns))), np.nan_to_num(availability).cumsum(0)]
    )
    categories = {
        m: group for group, meters in registry(cfg)["groups"].items() for m in meters
    }
    groups = [categories.get(m, "unknown") for m in frame.columns]
    load_strata = pd.qcut(
        pd.Series(np.log1p(graph.scale)), 4, labels=False, duplicates="drop"
    ).to_numpy()
    rows, masks, rejected, design_rows = [], [], [], []
    development_pilot = cfg.get("research",{}).get("version") == "support_sensitivity_v4" and cfg.get("execution",{}).get("mode") == "pilot"
    for split_no, split in enumerate(("meta","calibration") if development_pilot else ("meta", "calibration", "test")):
        rng = np.random.default_rng(
            np.random.SeedSequence([cfg["manifest_seed"], 303, split_no])
        )
        a, b = map(utc, cfg["split"][split])
        starts = np.arange(
            frame.index.searchsorted(a),
            frame.index.searchsorted(b) - length + 1,
            length,
        )
        offsets = np.arange(context, length - longest - context + 1, 12)
        blocks = []
        for pos in starts:
            eligible = {}
            for offset in offsets:
                lo, hi = pos + offset, pos + offset + longest
                valid = (
                    prefix[hi + context] - prefix[lo - context]
                ) == longest + 2 * context
                valid &= (support_prefix[hi] - support_prefix[lo]) / longest >= control[
                    "minimum_baseline_support"
                ]
                valid &= weights.sum(1) > 0
                for j in np.flatnonzero(valid):
                    eligible.setdefault(int(j), []).append(int(offset))
            if eligible:
                blocks.append(
                    dict(position=int(pos), eligible=eligible, selected=set())
                )
        counts, strata_counts = Counter(), Counter()
        cap = int(control["max_source_episodes"])
        per_block = int(control.get("max_targets_per_block", 5))
        per_meter = max(1, int(np.ceil(cap * control.get("max_meter_fraction", 0.1))))
        accepted = 0
        order = rng.permutation(len(blocks))
        # Cover every available time block before drawing another target in a block.
        for _round in range(per_block):
            for index in order:
                if accepted >= cap:
                    break
                block = blocks[index]
                available = [
                    j
                    for j in block["eligible"]
                    if j not in block["selected"] and counts[j] < per_meter
                ]
                if not available:
                    continue
                ties = {j: rng.random() for j in available}
                j = min(
                    available,
                    key=lambda k: (
                        counts[k],
                        strata_counts[(groups[k], int(load_strata[k]))],
                        ties[k],
                    ),
                )
                pos = block["position"]
                onset = int(rng.choice(block["eligible"][j]))
                truth = values[pos : pos + length]
                dates = frame.index[pos : pos + length]
                neighbors = np.flatnonzero(weights[j] > 0)
                neighbors = neighbors[np.argsort(-weights[j, neighbors])]
                unit = digest(
                    ["recipient_meter_block_v3", split, dates[0], frame.columns[j]]
                )[:20]
                window_id = digest([dates[0], length])[:20]
                variants = []
                for gap in grid:
                    score = np.arange(onset, onset + gap)
                    for fraction in (0, 0.5, 1):
                        mask = np.zeros(truth.shape, dtype=bool)
                        mask[score, j] = True
                        mask[
                            np.ix_(
                                score,
                                neighbors[: int(np.ceil(len(neighbors) * fraction))],
                            )
                        ] = True
                        variants.append((gap, f"support-{int(fraction*100)}", mask, 0))
                    try:
                        matched, n = matched_losses(
                            truth, j, neighbors, score, graph.scale, rng
                        )
                        variants.extend(
                            [
                                (gap, "matched-support-loss", matched[0], n),
                                (gap, "random-loss", matched[1], n),
                            ]
                        )
                    except ValueError as exc:
                        rejected.append(
                            dict(episode_id=unit, gap_steps=gap, reason=str(exc))
                        )
                selected = int(rng.integers(len(variants)))
                for k, (gap, condition, mask, n) in enumerate(variants):
                    pair = digest([unit, gap])[:20]
                    rows.append(
                        dict(
                            instance_id=digest([pair, condition])[:20],
                            pair_id=pair,
                            episode_id=unit,
                            source_episode_id=None,
                            source_week=dates[0].strftime("%G-W%V"),
                            source_start=dates[onset],
                            source_end=dates[onset]
                            + longest * pd.Timedelta(cfg["frequency"]),
                            window_id=window_id,
                            window_start=dates[0],
                            window_end=dates[0]
                            + length * pd.Timedelta(cfg["frequency"]),
                            recipient_week=dates[0].strftime("%G-W%V"),
                            recipient_block=window_id,
                            position=pos,
                            target=frame.columns[j],
                            target_index=j,
                            functional_group=groups[j],
                            load_stratum=int(load_strata[j]),
                            condition=condition,
                            split=split,
                            mask_index=len(masks),
                            scored_points=gap,
                            gap_span=gap,
                            episode_span_steps=longest,
                            source_meter_count=0,
                            augmentation=False,
                            track="controlled",
                            calibration_selected=k == selected,
                            matched_donors=n,
                            unit_type="recipient_meter_block",
                            intervention_provenance="synthetic_intervention_not_a_logged_source_outage",
                        )
                    )
                    masks.append(mask)
                block["selected"].add(j)
                counts[j] += 1
                strata_counts[(groups[j], int(load_strata[j]))] += 1
                accepted += 1
                publish_progress(
                    phase="balanced controlled",
                    item=split,
                    completed=accepted,
                    total=cap,
                )
        if not accepted:
            raise ValueError(f"No controlled recipient units for {split}")
        design_rows.append(
            dict(
                split=split,
                units=accepted,
                targets=len(counts),
                eligible_blocks=len(blocks),
                selected_blocks=sum(bool(b["selected"]) for b in blocks),
                max_target_share=max(counts.values()) / accepted,
                target_counts={frame.columns[j]: n for j, n in counts.items()},
            )
        )
    manifest = pd.DataFrame(rows)
    validate_balanced(manifest, masks, frame, cfg)
    manifest.to_parquet(out / "manifest.parquet", index=False)
    np.savez_compressed(out / "masks.npz", masks=np.stack(masks))
    write_json(out / "rejections.json", rejected)
    write_json(
        out / "design_audit.json",
        dict(
            splits=design_rows,
            sampling="availability-only round robin over disjoint 7-day recipient blocks, target counts, functional group / fit-load strata; one calibration scenario per recipient-meter unit",
            inference="Recipient blocks and meters remain dependent; synthetic units are not natural outages.",
        ),
    )
    names = ["manifest.parquet", "masks.npz", "rejections.json", "design_audit.json"]
    write_json(
        out / "controlled.json",
        dict(
            recipe=recipe,
            design="balanced_meter_blocks",
            instances=len(manifest),
            source_counts=manifest.groupby("split").episode_id.nunique().to_dict(),
            sha256={name: file_digest(out / name) for name in names},
        ),
    )
    return manifest


def validate_balanced(manifest, masks, frame, cfg):
    if (
        not manifest.instance_id.is_unique
        or (manifest.groupby("episode_id").split.nunique() > 1).any()
    ):
        raise ValueError("Controlled identity overlap")
    for split, table in manifest.groupby("split"):
        selected = table[table.calibration_selected]
        if (
            not selected.episode_id.is_unique
            or len(selected) != table.episode_id.nunique()
        ):
            raise ValueError(
                "Calibration must contain one scenario per recipient-meter unit"
            )
        windows = (
            table[["window_start", "window_end"]]
            .drop_duplicates()
            .sort_values("window_start")
        )
        if (
            len(windows) > 1
            and (
                windows.window_start.iloc[1:].to_numpy()
                < windows.window_end.iloc[:-1].to_numpy()
            ).any()
        ):
            raise ValueError("Controlled time blocks overlap")
        a, b = map(utc, cfg["split"][split])
        if windows.window_start.min() < a or windows.window_end.max() > b:
            raise ValueError("Controlled window crosses split")
    for _, pair in manifest.groupby("pair_id"):
        target = int(pair.iloc[0].target_index)
        original = masks[int(pair.iloc[0].mask_index)][:, target]
        for row in pair.itertuples():
            mask = masks[int(row.mask_index)]
            if not np.array_equal(original, mask[:, target]):
                raise ValueError("Controlled target score changed")
            reference = frame.iloc[
                row.position : row.position + cfg["window_steps"]
            ].to_numpy()
            if not np.isfinite(reference[original, target]).all():
                raise ValueError("Controlled score has no direct reference")
        lookup = {r.condition: masks[int(r.mask_index)] for r in pair.itertuples()}
        if "random-loss" in lookup:
            good = np.isfinite(reference)
            left, right = lookup["matched-support-loss"], lookup["random-loss"]
            if not np.array_equal(left.sum(1), right.sum(1)) or not np.array_equal(
                (left & good).sum(1), (right & good).sum(1)
            ):
                raise ValueError("Matched intervention concurrency changed")
