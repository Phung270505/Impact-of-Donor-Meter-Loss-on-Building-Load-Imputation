from __future__ import annotations
import json
import numpy as np
import pandas as pd
from energy_gap.common import ranges, utc


def desynchronize(mask, target, rng, observed=None):
    result = mask.copy()
    t = len(mask)
    good = np.ones_like(mask) if observed is None else np.isfinite(observed)
    for j in range(mask.shape[1]):
        if j == target or not mask[:, j].any():
            continue
        positions = np.flatnonzero(mask[:, j])
        lo, hi = -positions.min(), t - 1 - positions.max()
        choices = np.setdiff1d(np.arange(lo, hi + 1), [0])
        if len(choices):
            effective = int(good[positions, j].sum())
            choices = choices[
                good[positions[None, :] + choices[:, None], j].sum(axis=1) == effective
            ]
        if not len(choices):
            raise ValueError("Cannot shift without clipping")
        shift = int(rng.choice(choices))
        result[:, j] = False
        result[positions + shift, j] = True
    if target is not None:
        assert np.array_equal(result[:, target], mask[:, target])
    for j in range(mask.shape[1]):
        assert [b - a for a, b in ranges(mask[:, j])] == [
            b - a for a, b in ranges(result[:, j])
        ]
    assert np.array_equal((result & good).sum(axis=0), (mask & good).sum(axis=0))
    return result


def reassign(mask, target, groups, scale, rng, observed=None):
    """Move complete channel patterns outside the source functional group.

    Target unchanged, simultaneous counts unchanged, global gap-length multiset
    unchanged. Per-meter missing counts deliberately are not invariant.
    """
    affected = [j for j in range(mask.shape[1]) if j != target and mask[:, j].any()]
    result = np.zeros_like(mask)
    result[:, target] = mask[:, target]
    available = [j for j in range(mask.shape[1]) if j != target]
    good = np.ones_like(mask) if observed is None else np.isfinite(observed)
    assignment = {}
    from scipy.optimize import linear_sum_assignment

    cost = np.full((len(affected), len(available)), np.inf)
    for row, j in enumerate(affected):
        positions = np.flatnonzero(mask[:, j])
        for col, k in enumerate(available):
            ratio = scale[k] / max(scale[j], 1.0)
            if (
                k != j
                and groups[k] != groups[j]
                and 0.25 <= ratio <= 4.0
                and np.array_equal(good[positions, j], good[positions, k])
            ):
                cost[row, col] = abs(np.log(ratio)) + float(rng.random()) * 0.1
    try:
        rows, cols = linear_sum_assignment(cost)
    except ValueError as e:
        raise ValueError(
            "No group-distinct, scale-compatible effective-count-matched reassignment"
        ) from e
    for row, col in zip(rows, cols):
        j, k = affected[row], available[col]
        assignment[j] = k
        result[:, k] = mask[:, j]
    assert np.array_equal(result[:, target], mask[:, target])
    assert np.array_equal(result.sum(axis=1), mask.sum(axis=1))
    assert np.array_equal((result & good).sum(axis=1), (mask & good).sum(axis=1))
    assert sorted(
        b - a for j in range(mask.shape[1]) for a, b in ranges(mask[:, j])
    ) == sorted(b - a for j in range(mask.shape[1]) for a, b in ranges(result[:, j]))
    return result, assignment


def canonical(mask, rng, block=False, target=None, observed=None):
    result = np.zeros_like(mask)
    good = np.ones_like(mask) if observed is None else np.isfinite(observed)
    for j in range(mask.shape[1]):
        if target is not None and j == target:
            result[:, j] = mask[:, j]
            continue
        k = int(mask[:, j].sum())
        if k == 0:
            continue
        if block:
            starts = np.arange(len(mask) - k + 1)
            counts = np.convolve(good[:, j].astype(int), np.ones(k, dtype=int), "valid")
            starts = starts[counts == int((mask[:, j] & good[:, j]).sum())]
            if not len(starts):
                raise ValueError(
                    "No canonical block preserving effective observed count"
                )
            a = int(rng.choice(starts))
            result[a : a + k, j] = True
        else:
            effective = int((mask[:, j] & good[:, j]).sum())
            result[
                rng.choice(np.flatnonzero(good[:, j]), size=effective, replace=False), j
            ] = True
            result[
                rng.choice(
                    np.flatnonzero(~good[:, j]), size=k - effective, replace=False
                ),
                j,
            ] = True
    assert np.array_equal(result.sum(axis=0), mask.sum(axis=0))
    assert np.array_equal((result & good).sum(axis=0), (mask & good).sum(axis=0))
    return result


def shifted_episode(ep, names, start_step, length, freq, remap=None):
    mask = np.zeros((length, len(names)), dtype=bool)
    base = utc(ep["start"])
    step = pd.Timedelta(freq)
    for item in json.loads(ep["intervals"]):
        meter = remap.get(item["meter"]) if remap is not None else item["meter"]
        if meter not in names:
            continue
        a = start_step + int((utc(item["start"]).floor(freq) - base) / step)
        b = start_step + int((utc(item["end"]).ceil(freq) - base) / step)
        if a < 0 or b > length or b <= a:
            raise ValueError("Invalid or clipped source gap")
        mask[a:b, names.index(meter)] = True
    return mask
