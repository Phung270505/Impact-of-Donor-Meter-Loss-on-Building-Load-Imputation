"""A declared synthetic intervention grid, kept separate from logged replay."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from energy_gap.common import (
    digest,
    file_digest,
    read_json,
    write_json,
    utc,
    split_for_interval,
)
from energy_gap.pipeline.progress import publish_progress


def randomized_loss(mask, target, neighbors, truth, scales, rng):
    """Same lost-meter count and effective per-time count; donors outside graph."""
    lost = [j for j in neighbors if mask[:, j].any()]
    available = [j for j in range(mask.shape[1]) if j != target and j not in neighbors]
    cost = np.full((len(lost), len(available)), np.inf)
    good = np.isfinite(truth)
    for row, j in enumerate(lost):
        points = np.flatnonzero(mask[:, j])
        for col, k in enumerate(available):
            ratio = scales[k] / scales[j]
            if 0.25 <= ratio <= 4 and np.array_equal(good[points, j], good[points, k]):
                cost[row, col] = abs(np.log(ratio)) + rng.random() * 0.1
    try:
        rows, cols = linear_sum_assignment(cost)
    except ValueError as exc:
        raise ValueError(
            "No effective-count-matched random donor loss outside support graph"
        ) from exc
    result = np.zeros_like(mask)
    result[:, target] = mask[:, target]
    for row, col in zip(rows, cols):
        result[:, available[col]] = mask[:, lost[row]]
    if not np.array_equal(result.sum(1), mask.sum(1)) or not np.array_equal(
        (result & good).sum(1), (mask & good).sum(1)
    ):
        raise ValueError("Random donor control failed concurrency conservation")
    return result


def make_controlled(frame, cfg, out, graph):
    if cfg["research"]["controlled"].get("design") == "balanced_meter_blocks":
        from energy_gap.data.design import balanced_controlled

        return balanced_controlled(frame, cfg, out, graph)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    recipe = digest(dict(config=cfg, graph=graph.weights.tolist()))
    if (out / "controlled.json").exists():
        record = read_json(out / "controlled.json")
        if record["recipe"] != recipe:
            raise ValueError("Controlled recipe changed; use a revision")
        for name, sha in record["sha256"].items():
            if file_digest(out / name) != sha:
                raise ValueError("Controlled benchmark corrupt")
        return pd.read_parquet(out / "manifest.parquet")
    base = pd.read_parquet(out.parent / "benchmark/manifest.parquet")
    base = base[base.condition.eq("empirical")]
    control = cfg["research"]["controlled"]
    length = cfg["window_steps"]
    delta = pd.Timedelta(cfg["frequency"])
    grid = sorted(set(control["gap_steps"]))
    longest = max(grid)
    offset = (length - longest) // 2
    values = frame.to_numpy()
    local = frame.index.tz_convert(cfg["timezone"])
    names = list(frame.columns)
    rows = []
    masks = []
    rejected = []
    counts = {}
    for split in ("meta", "calibration", "test"):
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [cfg["manifest_seed"], 911, list(cfg["split"]).index(split)]
            )
        )
        table = base[base.split.eq(split)]
        # Round robin over logged single/multi strata, then fill from remaining sources.
        single = (
            table[table.source_meter_count.eq(1)]
            .iloc[rng.permutation(int(table.source_meter_count.eq(1).sum()))]
            .to_dict("records")
        )
        multi = (
            table[table.source_meter_count.gt(1)]
            .iloc[rng.permutation(int(table.source_meter_count.gt(1).sum()))]
            .to_dict("records")
        )
        candidates = []
        while single or multi:
            if multi:
                candidates.append(multi.pop())
            if single:
                candidates.append(single.pop())
        accepted = 0
        a, b = map(utc, cfg["split"][split])
        possible = np.flatnonzero(
            (frame.index >= a) & (frame.index + length * delta <= b)
        )
        possible = possible[possible + length <= len(frame)]
        for source in candidates:
            if accepted >= control["max_source_episodes"]:
                break
            j = int(source["target_index"])
            neighbors = np.flatnonzero(graph.weights[j] > 0)
            if not len(neighbors):
                rejected.append(
                    dict(
                        episode_id=source["episode_id"], reason="support_graph_unknown"
                    )
                )
                continue
            source_local = utc(source["source_start"]).tz_convert(cfg["timezone"])
            onset = local[possible + offset]
            pool = possible[
                (onset.hour == source_local.hour)
                & ((onset.dayofweek >= 5) == (source_local.dayofweek >= 5))
                & (((onset.month - 1) // 3) == (source_local.month - 1) // 3)
            ]
            pos = None
            for p in rng.permutation(pool):
                truth = values[p : p + length]
                target = truth[:, j]
                region = target[
                    offset
                    - cfg["context_steps"] : offset
                    + longest
                    + cfg["context_steps"]
                ]
                if not np.isfinite(region).all():
                    continue
                support = (
                    np.isfinite(truth[offset : offset + longest])
                    @ graph.weights[j]
                    / graph.weights[j].sum()
                )
                if support.mean() < control["minimum_baseline_support"]:
                    continue
                pos = int(p)
                break
            if pos is None:
                rejected.append(
                    dict(
                        episode_id=source["episode_id"],
                        reason="no_full_reference_and_support_window",
                    )
                )
                continue
            truth = values[pos : pos + length]
            order = neighbors[np.argsort(-graph.weights[j, neighbors])]
            variants = []
            for gap in grid:
                start = (length - gap) // 2
                for fraction in (0.0, 0.5, 1.0):
                    mask = np.zeros((length, len(names)), dtype=bool)
                    mask[start : start + gap, j] = True
                    n = int(np.ceil(len(order) * fraction))
                    mask[start : start + gap, order[:n]] = True
                    condition = f"support-{int(fraction*100)}"
                    variants.append((gap, condition, mask))
                    if fraction == 1.0:
                        try:
                            variants.append(
                                (
                                    gap,
                                    "random-loss",
                                    randomized_loss(
                                        mask, j, neighbors, truth, graph.scale, rng
                                    ),
                                )
                            )
                        except ValueError as exc:
                            rejected.append(
                                dict(
                                    episode_id=source["episode_id"],
                                    gap_steps=gap,
                                    reason=str(exc),
                                )
                            )
            # Exactly one calibration score per source in this track, chosen independently of errors.
            chosen = int(rng.integers(len(variants)))
            window_id = digest([frame.index[pos], length])[:20]
            for index, (gap, condition, mask) in enumerate(variants):
                row = dict(source)
                pair_id = digest(["controlled", source["episode_id"], window_id, gap])[
                    :20
                ]
                row.update(
                    instance_id=digest([pair_id, condition])[:20],
                    pair_id=pair_id,
                    track="controlled",
                    condition=condition,
                    mask_index=len(masks),
                    position=pos,
                    window_id=window_id,
                    window_start=frame.index[pos],
                    window_end=frame.index[pos] + length * delta,
                    recipient_week=frame.index[pos].strftime("%G-W%V"),
                    scored_points=gap,
                    gap_span=gap,
                    calibration_selected=index == chosen,
                    augmentation=False,
                    intervention_provenance="synthetic_support_intervention_not_a_new_logged_outage",
                )
                masks.append(mask)
                rows.append(row)
            accepted += 1
            publish_progress(
                phase="controlled benchmark",
                item=split,
                completed=accepted,
                total=control["max_source_episodes"],
            )
        counts[split] = accepted
    manifest = pd.DataFrame(rows)
    if manifest.empty or any(v == 0 for v in counts.values()):
        raise ValueError(f"Controlled benchmark lacks sources: {counts}")
    for split, table in manifest.groupby("split"):
        selected = table[table.calibration_selected]
        if (
            not selected.episode_id.is_unique
            or len(selected) != table.episode_id.nunique()
        ):
            raise ValueError("Controlled calibration duplicates source episodes")
    for _, pair in manifest.groupby("pair_id"):
        target = int(pair.iloc[0].target_index)
        original = masks[int(pair.iloc[0].mask_index)][:, target]
        if any(
            not np.array_equal(masks[int(r.mask_index)][:, target], original)
            for r in pair.itertuples()
        ):
            raise ValueError("Controlled target mask changed")
    if (manifest.groupby("episode_id").split.nunique() > 1).any():
        raise ValueError("Controlled source crosses splits")
    for row in manifest.itertuples():
        if split_for_interval(row.window_start, row.window_end, cfg) != row.split:
            raise ValueError("Controlled recipient crosses split")
    manifest.to_parquet(out / "manifest.parquet", index=False)
    np.savez_compressed(out / "masks.npz", masks=np.stack(masks))
    write_json(out / "rejections.json", rejected)
    write_json(
        out / "controlled.json",
        dict(
            recipe=recipe,
            source_counts=counts,
            instances=len(rows),
            calibration_sampling="one uniformly chosen feasible scenario per source; remaining scenarios are not extra calibration observations",
            provenance="Synthetic gap/support grid; source IDs anchor clustering, not evidence of natural outage frequency",
            sha256={
                name: file_digest(out / name)
                for name in ("manifest.parquet", "masks.npz")
            },
        ),
    )
    return manifest


def evaluation_data(artifacts):
    artifacts = Path(artifacts)
    manifests = []
    arrays = []
    offset = 0
    for folder in ("benchmark", "controlled"):
        if not (artifacts / folder / "manifest.parquet").exists():
            continue
        table = pd.read_parquet(artifacts / folder / "manifest.parquet")
        masks = np.load(artifacts / folder / "masks.npz")["masks"]
        table["mask_index"] = table.mask_index + offset
        offset += len(masks)
        manifests.append(table)
        arrays.append(masks)
    return pd.concat(manifests, ignore_index=True), np.concatenate(arrays)
