"""Reference-free probe planning and batched execution across recipient windows."""

import json
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from energy_gap.common import digest
from energy_gap.models.registry import UNIVARIATE
from energy_gap.evaluation.metrics import energy


def plan_probes(
    model,
    model_name,
    observed,
    dates,
    target,
    score,
    graph,
    estimate,
    scale,
    instance_id,
):
    started = time.perf_counter()
    good = np.isfinite(observed)
    neighbors = np.flatnonzero(graph.weights[target] > 0)
    neighbors = neighbors[np.argsort(-graph.weights[target, neighbors], kind="stable")]
    available = [int(j) for j in neighbors if good[score, j].any()]
    count = len(available)
    recipes = {}

    def add(prefix, order):
        for label, n in (
            ("one", min(1, count)),
            ("half", int(np.ceil(count / 2))),
            ("all", count),
        ):
            recipes[f"{prefix}_{label}"] = tuple(sorted(order[:n]))

    add("s", available)
    outside = [
        j for j in range(observed.shape[1]) if j != target and j not in neighbors
    ]
    feasible, matched = count == 0, []
    if count and len(outside) >= count:
        cost = np.full((count, len(outside)), 1e9)
        rng = np.random.default_rng(int(digest(instance_id)[:8], 16))
        for a, j in enumerate(available):
            for b, k in enumerate(outside):
                ratio = graph.scale[k] / graph.scale[j]
                if 0.25 <= ratio <= 4 and np.array_equal(
                    good[score, j], good[score, k]
                ):
                    cost[a, b] = abs(np.log(ratio)) + rng.random() * 1e-6
        rows, cols = linear_sum_assignment(cost)
        feasible = len(rows) == count and bool((cost[rows, cols] < 1e8).all())
        if feasible:
            mapping = dict(zip(rows, cols))
            matched = [outside[mapping[a]] for a in range(count)]
    if feasible:
        add("sr", matched)
    unique = (
        []
        if model_name in UNIVARIATE
        else list(dict.fromkeys(chosen for chosen in recipes.values() if chosen))
    )
    return dict(
        observed=observed,
        dates=dates,
        target=target,
        score=score,
        estimate=estimate,
        scale=scale,
        count=count,
        recipes=recipes,
        unique=unique,
        feasible=feasible,
        context=model.prepare_context(observed)
        if hasattr(model, "prepare_context")
        else None,
        planning_seconds=time.perf_counter() - started,
    )


def evaluate_probe_plans(model, plans):
    started = time.perf_counter()
    inputs, contexts, owners, dates = [], [], [], []
    for index, plan in enumerate(plans):
        for chosen in plan["unique"]:
            altered = plan["observed"].copy()
            altered[np.ix_(np.flatnonzero(plan["score"]), chosen)] = np.nan
            inputs.append(altered)
            contexts.append(plan["context"])
            owners.append((index, chosen))
            dates.append(plan["dates"])
    outputs = (
        model.impute_batch(inputs, contexts=contexts)
        if inputs and hasattr(model, "impute_batch")
        else [model.impute(x, t, context=c) for x, t, c in zip(inputs, dates, contexts)]
    )
    elapsed = time.perf_counter() - started
    changes = [{} for _ in plans]
    for (index, chosen), altered, predicted in zip(owners, inputs, outputs):
        if not np.array_equal(
            predicted[np.isfinite(altered)], altered[np.isfinite(altered)]
        ):
            raise ValueError("Support probe changed an observed value")
        plan = plans[index]
        changes[index][chosen] = (
            energy(predicted[plan["score"], plan["target"]]) - plan["estimate"]
        ) / plan["scale"]
    result = []
    for plan, memo in zip(plans, changes):
        features = dict(
            f_probe_available_count=plan["count"],
            f_probe_no_support=float(plan["count"] == 0),
        )
        for prefix in ("s", "sr"):
            if prefix == "sr" and not plan["feasible"]:
                features.update(
                    {
                        f"sr_{suffix}": np.nan
                        for suffix in ("one", "half", "all", "meanabs", "maxabs", "std")
                    }
                )
                continue
            values = [
                memo.get(plan["recipes"][f"{prefix}_{label}"], 0.0)
                for label in ("one", "half", "all")
            ]
            features.update(
                {
                    f"{prefix}_{label}": float(value)
                    for label, value in zip(("one", "half", "all"), values)
                }
            )
            features.update(
                {
                    f"{prefix}_meanabs": float(np.abs(values).mean()),
                    f"{prefix}_maxabs": float(np.abs(values).max()),
                    f"{prefix}_std": float(np.std(values)),
                }
            )
        features.update(
            probe_random_feasible=plan["feasible"],
            probe_recipe=json.dumps(plan["recipes"], sort_keys=True),
            probe_unique_passes=len(memo),
            probe_seconds=plan["planning_seconds"]
            + elapsed * len(memo) / max(len(inputs), 1),
        )
        result.append(features)
    return result


def donor_probes(
    model,
    model_name,
    observed,
    dates,
    target,
    score,
    graph,
    estimate,
    scale,
    instance_id,
):
    plan = plan_probes(
        model,
        model_name,
        observed,
        dates,
        target,
        score,
        graph,
        estimate,
        scale,
        instance_id,
    )
    return evaluate_probe_plans(model, [plan])[0]
