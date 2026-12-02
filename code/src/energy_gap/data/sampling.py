from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from energy_gap.common import internal_bounds, registry
from energy_gap.data.reference import group_episodes
from energy_gap.data.masking import shifted_episode, canonical
from energy_gap.pipeline.progress import publish_progress


def training_samples(frame, cfg, seed=11, graph=None):
    base, cut = internal_bounds(frame, cfg)
    length = cfg["window_steps"]
    delta = pd.Timedelta(cfg["frequency"])
    fit = base.loc[base.index < cut]
    issues = pd.read_parquet(Path(cfg["cache_dir"]) / "issues.parquet")
    electrical = {
        meter for meters in registry(cfg)["groups"].values() for meter in meters
    }
    issues = issues[issues.meter.isin(electrical)]
    episodes = group_episodes(issues, cfg)
    episodes = episodes[
        episodes.split.eq("train")
        & (episodes.end <= cut)
        & episodes.duration_steps.between(cfg["min_gap_steps"], cfg["max_gap_steps"])
    ]
    names = list(frame.columns)
    sources = [
        e
        for e in episodes.to_dict("records")
        if {v["meter"] for v in json.loads(e["intervals"])}.issubset(names)
    ]
    if not sources:
        raise ValueError("No eligible empirical source masks for internal fit")
    samples, validation, audit = [], [], []
    positions = range(0, len(base) - length + 1, cfg["stride_steps"])
    for number, pos in enumerate(positions):
        publish_progress(
            phase="training windows", completed=number, total=len(positions)
        )
        dates = base.index[pos : pos + length]
        role = (
            "fit"
            if dates[-1] + delta <= cut
            else ("validation" if dates[0] >= cut + length * delta else None)
        )
        if role is None:
            continue
        truth = base.iloc[pos : pos + length].to_numpy(dtype="float32")
        if np.isfinite(truth).mean() < cfg["train_min_valid_fraction"]:
            continue
        rng = np.random.default_rng(np.random.SeedSequence([seed, pos]))
        ep = sources[int(rng.integers(len(sources)))]
        offset = (length - int(ep["duration_steps"])) // 2
        mask = shifted_episode(ep, names, offset, length, cfg["frequency"])
        kind = "empirical"
        if rng.random() < 0.5:
            control = cfg.get("research", {}).get("controlled", {})
            if graph is not None and control.get("enabled"):
                kind = "synthetic_support_block"
                gap = int(rng.choice(control["gap_steps"]))
                start = (length - gap) // 2
                eligible = np.flatnonzero(
                    np.isfinite(truth[start : start + gap]).mean(0) >= 0.9
                )
                if not len(eligible):
                    continue
                target = int(rng.choice(eligible))
                neighbors = np.flatnonzero(graph.weights[target] > 0)
                order = rng.permutation(neighbors)
                count = int(np.ceil(len(order) * float(rng.choice([0.0, 0.5, 1.0]))))
                mask = np.zeros_like(truth, dtype=bool)
                mask[start : start + gap, target] = True
                mask[start : start + gap, order[:count]] = True
            else:
                kind = "canonical"
                mask = canonical(mask, rng, block=bool(rng.integers(2)))
        hidden = mask & np.isfinite(truth)
        if not hidden.any():
            continue
        obs = truth.copy()
        obs[hidden] = np.nan
        (samples if role == "fit" else validation).append((obs, truth, hidden, dates))
        audit.append(
            dict(
                role=role,
                start=dates[0],
                end=dates[-1] + delta,
                source_episode=ep["episode_id"] if kind == "empirical" else None,
                source_end=ep["end"] if kind == "empirical" else None,
                mask_type=kind,
            )
        )
    if not samples or not validation:
        raise ValueError("Insufficient internal-fit/validation windows")
    if max(s[3][-1] for s in samples) + length * delta > min(
        s[3][0] for s in validation
    ):
        raise ValueError(f"Missing {length}-step embargo")
    if cfg.get("execution", {}).get("mode") == "pilot":

        def spread(items, cap):
            return [
                items[i]
                for i in np.unique(
                    np.linspace(0, len(items) - 1, min(cap, len(items))).astype(int)
                )
            ]

        samples, validation = spread(samples, 24), spread(validation, 6)
    return fit, samples, validation, audit
