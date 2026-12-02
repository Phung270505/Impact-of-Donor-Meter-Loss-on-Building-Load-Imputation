"""Paired inference with equal source weighting and crossed time/meter clusters."""

from __future__ import annotations
import numpy as np
import pandas as pd


def bootstrap_vectors(table, columns, replicates, seed):
    # Cluster multiplicities must survive averaging a single-window episode.
    keys = ["episode_id", "target", "recipient_week"]
    if "source_week" in table:
        keys.append("source_week")
    units = table.groupby(keys, dropna=False)[columns].mean().reset_index()
    ei, episodes = pd.factorize(units.episode_id)
    wi, weeks = pd.factorize(units.recipient_week)
    ti, targets = pd.factorize(units.target)
    em = units[["episode_id", "target"]].drop_duplicates().groupby("episode_id").size()
    emw = units.groupby(["episode_id", "target"]).size()
    base = np.array(
        [1 / (em[e] * emw[e, t]) for e, t in zip(units.episode_id, units.target)]
    )
    values = units[columns].to_numpy(dtype=float)
    same_blocks = "source_week" in units and np.array_equal(
        units.source_week.to_numpy(), units.recipient_week.to_numpy()
    )
    source_blocks = None
    if "source_week" in units and not same_blocks:
        mapping = (
            units.drop_duplicates("episode_id")
            .set_index("episode_id")
            .source_week.reindex(episodes)
        )
        source_blocks = [
            np.flatnonzero(mapping.to_numpy() == w) for w in mapping.unique()
        ]
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, len(columns)))
    for r in range(replicates):
        if same_blocks:
            ew = np.ones(len(episodes))
        elif source_blocks is None:
            ew = np.bincount(
                rng.integers(len(episodes), size=len(episodes)), minlength=len(episodes)
            )
        else:
            ew = np.zeros(len(episodes))
            for index in rng.integers(len(source_blocks), size=len(source_blocks)):
                block = source_blocks[index]
                ew += np.bincount(
                    rng.choice(block, size=len(block), replace=True),
                    minlength=len(episodes),
                )
        ww = np.bincount(
            rng.integers(len(weeks), size=len(weeks)), minlength=len(weeks)
        )
        tw = np.bincount(
            rng.integers(len(targets), size=len(targets)), minlength=len(targets)
        )
        weight = base * ew[ei] * ww[wi] * tw[ti]
        draws[r] = weight @ values / weight.sum() if weight.sum() else np.nan
    return np.average(values, weights=base, axis=0), draws, len(episodes), len(weeks)


def cluster_contrast(frame, left, right, replicates=5000, seed=11, metric="nmae"):
    keys = ["instance_id", "episode_id", "recipient_week", "target"]
    if "source_week" in frame:
        keys.append("source_week")
    average = frame.groupby(keys + ["model"])[metric].mean().unstack("model")
    if left not in average or right not in average:
        raise ValueError("Missing paired methods")
    pair = average[[left, right]].dropna().reset_index()
    if pair.empty:
        raise ValueError("No common paired instances")
    pair["difference"] = pair[left] - pair[right]
    point, draws, episodes, weeks = bootstrap_vectors(
        pair, ["difference"], replicates, seed
    )
    observed = float(point[0])
    draws = draws[np.isfinite(draws[:, 0]), 0]
    if not len(draws):
        raise ValueError("All bootstrap replicates were empty")
    ci = np.quantile(draws, [0.025, 0.975]).tolist()
    p = float(
        (1 + (np.abs(draws - observed) >= abs(observed)).sum()) / (len(draws) + 1)
    )
    source_weeks = int(pair.source_week.nunique()) if "source_week" in pair else None
    enough = (
        episodes >= 20 and weeks >= 10 and (source_weeks is None or source_weeks >= 10)
    )
    return dict(
        left=left,
        right=right,
        metric=metric,
        difference=observed,
        ci95=ci,
        p_bootstrap=p,
        episodes=episodes,
        weeks=weeks,
        paired_instances=len(pair),
        source_weeks=source_weeks,
        targets=int(pair.target.nunique()),
        bootstrap="source-week/episode (empirical), recipient-block (controlled), crossed meter multiplicities; seeds averaged",
        inference_status=(
            "primary" if enough else "exploratory_few_independent_clusters"
        ),
    )


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1.0)
    return result.tolist()
