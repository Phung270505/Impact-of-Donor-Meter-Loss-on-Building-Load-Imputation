"""Draw the five additional figures from the sealed Paper 1 run."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from energy_gap.publication.common import sha, style


ARMS = ("matched-support-loss", "random-loss")
ARM_LABELS = ("Ranked donors masked", "Matched comparison channels masked")
MODELS = (("linear", None, "Linear", "#0072b2", "--"),
          ("xgboost", 11, "XGBoost", "#bd540c", ":"),
          ("brits", 11, "BRITS", "#8c4994", "-."))
STEMS = ("honda_coverage_and_gaps", "honda_window_and_masks", "classical_imputer_workflows",
         "saits_and_brits_architectures", "paired_reconstruction_examples")
INK = "#1b3344"
ACCENT = "#146b80"
GAP = "#f5eacb"


def save(fig, target, stem):
    fig.savefig(target / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(target / f"{stem}.pdf", dpi=300, facecolor="white",
                metadata={"CreationDate": None, "ModDate": None})
    from matplotlib import pyplot as plt
    plt.close(fig)


def coverage(plt, cache, benchmark, target, data):
    observed = pd.read_parquet(cache / "observed.parquet").tz_convert("Europe/Berlin")
    inventory = pd.read_parquet(cache / "inventory.parquet").set_index("meter")
    groups = inventory.loc[observed.columns, "group"].sort_values(kind="stable")
    monthly = observed[groups.index].resample("MS").mean().mul(100)
    if monthly.shape != (72, 57):
        raise ValueError(f"Unexpected Honda coverage shape: {monthly.shape}")
    monthly.to_csv(data / "coverage_by_month.csv", index_label="local_month", float_format="%.4f")
    episodes = pd.read_parquet(benchmark / "episodes.parquet")
    episodes = episodes.loc[episodes.split.eq("test"), ["episode_id", "duration_steps"]].copy()
    manifest = pd.read_parquet(benchmark / "manifest.parquet")
    replay = manifest.loc[manifest.split.eq("test") & manifest.condition.eq("empirical") & manifest.target_role.eq("anchor")
                          & ~manifest.augmentation, "episode_id"]
    episodes["replay"] = episodes.episode_id.isin(replay)
    if episodes.empty or episodes.episode_id.duplicated().any() or not replay.is_unique or not replay.isin(episodes.episode_id).all():
        raise ValueError("Replay episodes must map one-to-one to the source-episode denominator")
    episodes["duration_hours"] = episodes.duration_steps / 4
    episodes.to_csv(data / "gap_durations.csv", index=False)

    fig, (ax, cdf) = plt.subplots(1, 2, figsize=(6.65, 3.36), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.25, 1]})
    heat = ax.imshow(monthly.T, aspect="auto", vmin=0, vmax=100, cmap="cividis", interpolation="none")
    sizes = groups.groupby(groups, sort=False).size()
    boundaries = sizes.cumsum().to_numpy()
    ax.set_yticks(boundaries - (sizes.to_numpy() + 1) / 2,
                  [label.replace("_", " ").capitalize() for label in sizes.index], fontsize=7.1)
    for endpoint in boundaries[:-1]:
        ax.axhline(endpoint - .5, color="white", alpha=.7, linewidth=.55)
    ax.set_xticks(range(0, 72, 12), [str(d.year) for d in monthly.index[::12]])
    ax.set_title("(a) Monthly coverage by meter", loc="left", weight="bold")
    fig.colorbar(heat, ax=ax, orientation="horizontal", label="Observed bins (%)", fraction=.08, pad=.14)

    for sample, label, color, ls in (
        (episodes, "All source episodes", INK, "-"),
        (episodes.loc[episodes.replay], "Replay subset", ACCENT, "--"),
    ):
        values = np.sort(sample.duration_hours.to_numpy())
        cdf.step(values, 100 * np.arange(1, len(values) + 1) / len(values), where="post",
                 color=color, linestyle=ls, linewidth=1.5, label=f"{label} (n={len(values):,})")
    cdf.set(xscale="log", ylim=(0, 102), xlabel="Source episode span (h)",
            ylabel="Cumulative share (%)")
    cdf.set_title("(b) Source duration in 2023", loc="left", weight="bold")
    cdf.grid(axis="y", alpha=.22)
    cdf.legend(frameon=False, loc="lower right", fontsize=7)
    save(fig, target, STEMS[0])


def load_cases(run, run_output, cache):
    manifest = pd.read_parquet(run / "controlled/manifest.parquet")
    matched = manifest.loc[manifest.split.eq("test") & manifest.scored_points.eq(96)
                           & manifest.condition.isin(ARMS)].copy()
    groups = matched.groupby("pair_id", sort=False)
    if len(groups) < 2 or not groups.condition.nunique().eq(2).all() or not groups.size().eq(2).all():
        raise ValueError("Expected complete 24-hour donor-loss pairs")
    first = matched.sort_values(["window_start", "target", "pair_id"]).iloc[0].pair_id

    point = pd.read_parquet(run_output / "point_results.parquet",
                            columns=["instance_id", "pair_id", "model", "seed", "condition", "nmae", "mae_w"])
    brits = point.loc[point.pair_id.isin(groups.groups) & point.model.eq("brits")
                      & point.condition.isin(ARMS)]
    if not brits.groupby(["pair_id", "condition"]).seed.nunique().eq(3).all():
        raise ValueError("Archived BRITS pairs must have all three seeds")
    ordered = brits.groupby(["pair_id", "condition"]).nmae.mean().unstack()
    ordered["delta"] = ordered[ARMS[0]] - ordered[ARMS[1]]
    ordered = ordered.reset_index().sort_values(["delta", "pair_id"])
    if len(ordered) != len(groups) or not np.isfinite(ordered.delta).all():
        raise ValueError("Paired BRITS outcomes do not match the manifest")
    outcomes = {}
    for quantile in (.1, .9):
        row = ordered.iloc[int(np.floor(quantile * (len(ordered) - 1) + .5))]
        outcomes[row.pair_id] = (int(100 * quantile), float(row.delta))

    values = pd.read_parquet(cache / "values.parquet")
    cases = {}
    with np.load(run / "controlled/masks.npz") as archive:
        masks = archive["masks"]
        for key in dict.fromkeys([first, *outcomes]):
            rows = groups.get_group(key).set_index("condition").loc[list(ARMS)]
            left, right = rows.iloc[0], rows.iloc[1]
            if (left.window_id, left.position, left.target_index) != (right.window_id, right.position, right.target_index):
                raise ValueError(f"Pair does not share its recipient and target: {key}")
            window = values.iloc[int(left.position):int(left.position) + 672]
            if window.index[0] != left.window_start or window.columns[int(left.target_index)] != left.target:
                raise ValueError(f"Reference does not align with manifest: {key}")
            arms = masks[rows.mask_index.to_numpy(dtype=int)]
            meter = int(left.target_index)
            score = np.flatnonzero(arms[0, :, meter])
            seen = np.isfinite(window.to_numpy())
            counts = (arms & seen).sum(axis=2)
            if (score.size != 96 or not np.array_equal(score, np.arange(score[0], score[0] + 96))
                    or not np.array_equal(arms[0, :, meter], arms[1, :, meter])
                    or not seen[score, meter].all() or not np.array_equal(counts[0], counts[1])
                    or not np.array_equal(arms[0].sum(axis=1), arms[1].sum(axis=1))):
                raise ValueError(f"Target or matched availability invariant failed: {key}")
            cases[key] = dict(rows=rows, window=window, arms=arms, meter=meter, score=score, counts=counts)
    return cases[first], [(key, cases[key], *outcomes[key]) for key in outcomes], point


def window_and_masks(plt, case, target, data):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    window, arms, meter, score, counts = (case[k] for k in ("window", "arms", "meter", "score", "counts"))
    ranked = np.flatnonzero(arms[0].any(axis=0) & ~arms[1].any(axis=0))
    comparison = np.flatnonzero(arms[1].any(axis=0) & ~arms[0].any(axis=0))
    visible = np.isfinite(window.iloc[score].to_numpy())
    matches = [(-int(visible[:, j].sum()), int(j), int(k))
               for j in ranked for k in comparison
               if visible[:, j].any() and np.array_equal(visible[:, j], visible[:, k])]
    if not matches:
        raise ValueError("Expected a ranked donor and comparison channel with visible values in the gap")
    _, donor, control = min(matches)
    channels = [meter, donor, control]
    labels = ["Target", "Ranked donor", "Comparison"]
    hours = np.arange(len(window)) / 4
    first, last = score[0] / 4, (score[-1] + 1) / 4
    trace = window.iloc[:, channels].to_numpy()
    states = []
    for mask in arms:
        view = np.where(np.isfinite(trace.T), 0, 1)
        active = mask[:, channels].T & np.isfinite(trace.T)
        view[active] = 3
        view[0, active[0]] = 2
        states.append(view)
    frame = pd.DataFrame({"timestamp_utc": window.index.astype(str), "hour": hours,
                          "withheld_ranked_arm": counts[0], "withheld_comparison_arm": counts[1]})
    for i, channel in enumerate(channels):
        name = window.columns[channel]
        frame[f"{name}_power_w"] = trace[:, i]
        frame[f"{name}_ranked_mask_state"] = states[0][i]
        frame[f"{name}_comparison_mask_state"] = states[1][i]
    frame.to_csv(data / "masked_window.csv", index=False)

    fig = plt.figure(figsize=(6.65, 5.25), layout="constrained")
    grid = fig.add_gridspec(6, 2, height_ratios=[1, 1, 1, .98, .24, .8])
    axes = []
    for i, (label, channel, color) in enumerate(zip(labels, channels, (INK, ACCENT, "#a35e17"))):
        ax = fig.add_subplot(grid[i, :], sharex=axes[0] if axes else None)
        axes.append(ax)
        ax.axvspan(first, last, color=GAP, zorder=0)
        ax.plot(hours, trace[:, i] / 1000, color=color, linewidth=.85)
        ax.set_ylabel("kW", fontsize=8)
        ax.set_title(f"{label}  {window.columns[channel]}", loc="left", fontsize=8.5, pad=1)
        ax.tick_params(labelbottom=False)
    colors = ["#f6f7f8", "#9aabb9", "#b34d20", "#1d7986"]
    norm = BoundaryNorm(np.arange(-.5, 4), len(colors))
    for i, (label, view) in enumerate(zip(ARM_LABELS, states)):
        ax = fig.add_subplot(grid[3, i])
        ax.imshow(view, cmap=ListedColormap(colors), norm=norm, aspect="auto",
                  extent=(0, 168, 2.5, -.5), interpolation="nearest")
        for end in (first, last):
            ax.axvline(end, color=INK, linewidth=.55, linestyle=":")
        ax.set_title(label, fontsize=8.2, loc="left")
        ax.set_yticks(range(3), labels, fontsize=7)
        ax.set_xticks([0, 48, 96, 144, 168])
        ax.tick_params(labelsize=7)
    key = fig.add_subplot(grid[4, :])
    key.set_axis_off()
    key.legend(handles=[Patch(facecolor=color, edgecolor="#697c88", linewidth=.4, label=text)
                        for color, text in zip(colors, ("Visible", "Natural gap", "Target withheld", "Other withheld"))],
               ncol=4, loc="center", frameon=False, fontsize=7.7)
    ax = fig.add_subplot(grid[5, :])
    ax.axvspan(first, last, color=GAP, zorder=0)
    ax.step(hours, counts[0], where="post", color=INK, linewidth=1.5, label="Ranked donor arm")
    ax.step(hours, counts[1], where="post", color="#db7933", linewidth=1, linestyle="--",
            label="Comparison arm")
    ax.set(xlim=(0, 168), xlabel="Hours from start of recipient window", ylabel="Values\nwithheld")
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=7)
    axes[0].set(xlim=(0, 168))
    save(fig, target, STEMS[1])
    return {"pair_id": case["rows"].pair_id.iloc[0], "window_start": str(window.index[0]),
            "channels": [window.columns[i] for i in channels],
            "mask_state_keys": ["visible", "natural_gap", "target_withheld", "other_withheld"]}


def archived_traces(run, examples, point):
    folder = run / "predictions/test"
    required = {str(row.instance_id): (key, case, arm)
                for key, case, _, _ in examples for arm, row in case["rows"].iterrows()}
    evidence, sources = [], set()
    for model, seed, label, _, _ in MODELS:
        stem = f"{model}_{seed if seed is not None else 'det'}"
        lock_path = folder / f"{stem}.json"
        lock = json.loads(lock_path.read_text("utf-8"))
        sources.add(lock_path)
        metrics = point.loc[point.model.eq(model) & point.instance_id.isin(required)
                            & (point.seed.isna() if seed is None else point.seed.eq(seed))].set_index("instance_id")
        if not metrics.index.is_unique or set(metrics.index) != set(required):
            raise ValueError(f"Missing or duplicate scoring rows for {stem}")
        found = set()
        for parquet in sorted(folder.glob(f"{stem}_*.parquet")):
            indices = pq.read_table(parquet, columns=["instance_id", "score_offsets"]).to_pandas()
            hits = indices.loc[indices.instance_id.isin(required)]
            if hits.empty:
                continue
            chunk = parquet.with_suffix(".npz")
            for path in (parquet, chunk):
                if sha(path) != lock["sha256"].get(path.name):
                    raise ValueError(f"Archive hash mismatch: {path.name}")
                sources.add(path)
            with np.load(chunk) as selected:
                offsets = selected["offsets"]
                predictions = selected["target_prediction"]
                for i, row in hits.iterrows():
                    key, case, arm = required[row.instance_id]
                    score = case["score"]
                    pred = predictions[offsets[i]:offsets[i+1]].astype(float)
                    reference = case["window"].iloc[score, case["meter"]].to_numpy()
                    if (row.instance_id in found or not np.array_equal(score, json.loads(row.score_offsets))
                            or len(pred) != 96 or not np.isfinite(pred).all()
                            or not np.isclose(np.mean(np.abs(reference - pred)),
                                              metrics.loc[row.instance_id, "mae_w"], rtol=1e-6, atol=.01)):
                        raise ValueError(f"Prediction and score do not align: {row.instance_id} / {stem}")
                    found.add(row.instance_id)
                    evidence.append(pd.DataFrame(dict(
                        pair_id=key, instance_id=row.instance_id, arm=arm, model=label, seed=seed,
                        hour=np.arange(96)/4, time_utc=case["window"].index[score].astype(str),
                        reference_w=reference, prediction_w=pred, nmae=metrics.loc[row.instance_id, "nmae"],
                    )))
            if found == set(required):
                break
        if found != set(required):
            raise ValueError(f"Missing cached traces for {stem}")
    return pd.concat(evidence, ignore_index=True), sources


def reconstructions(plt, traces, examples, target):
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(6.65, 4.82), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, .18])
    for row_no, (key, case, quantile, _) in enumerate(examples):
        score, window = case["score"], case["window"]
        start, stop = max(0, score[0]-16), min(len(window), score[-1]+17)
        hours = (np.arange(start, stop)-score[0])/4
        reference = window.iloc[start:stop, case["meter"]].to_numpy()/1000
        pair_trace = traces.loc[traces.pair_id.eq(key)]
        extent = np.r_[reference[np.isfinite(reference)], pair_trace.prediction_w.to_numpy()/1000]
        lo, hi = extent.min(), extent.max()
        pad = max((hi-lo)*.085, .01)
        for col, (arm, title) in enumerate(zip(ARMS, ARM_LABELS)):
            ax = fig.add_subplot(gs[row_no, col])
            ax.axvspan(0, 24, color=GAP, zorder=0)
            ax.plot(hours, reference, color="#202528", linewidth=1.25, zorder=2)
            errors = []
            subset = pair_trace.loc[pair_trace.arm.eq(arm)]
            for _, _, model, color, ls in MODELS:
                frame = subset.loc[subset.model.eq(model)]
                ax.plot(frame.hour, frame.prediction_w / 1000, color=color,
                        linestyle=ls, linewidth=1.4, zorder=3)
                errors.append(frame.nmae.iloc[0])
            ax.set_title(f"Q{quantile} · {title}", fontsize=8.5, loc="left", weight="bold", pad=14)
            ax.set(xlim=(-4, 28), ylim=(lo-pad,hi+pad), xticks=[0, 6, 12, 18, 24])
            if not col:
                ax.set_ylabel(f"{window.columns[case['meter']]}\nPower (kW)", fontsize=8)
            else:
                ax.tick_params(labelleft=False)
            if row_no == 1:
                ax.set_xlabel("Hours from start of withheld gap", fontsize=8)
            else:
                ax.tick_params(labelbottom=False)
            ax.grid(axis="y", linewidth=.42, alpha=.35)
            ax.text(0, 1.012, "nMAE  " + "  |  ".join(f"{v:.3f}" for v in errors),
                    transform=ax.transAxes, va="bottom", color=INK, fontsize=7.45)
    legend = fig.add_subplot(gs[2, :])
    legend.set_axis_off()
    legend.legend(handles=[Line2D([], [], color="#202528", label="Reference")]
                  + [Line2D([], [], color=color, label=model, ls=ls) for _, _, model, color, ls in MODELS],
                  ncol=4, loc="center", frameon=False)
    save(fig, target, STEMS[4])


def build_figures(run, run_output, cache, target, data, model_source):
    plt, font = style()
    target.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    coverage(plt, cache, run / "benchmark", target, data)
    case, examples, point = load_cases(run, run_output, cache)
    mask_case = window_and_masks(plt, case, target, data)
    traces, prediction_files = archived_traces(run, examples, point)
    traces.to_csv(data / "reconstruction_traces.csv", index=False)
    reconstructions(plt, traces, examples, target)
    sources = prediction_files | {
        cache / name for name in ("inventory.parquet", "values.parquet", "observed.parquet")
    }
    sources.update(run / name for name in ("controlled/masks.npz", "controlled/manifest.parquet",
                                           "benchmark/episodes.parquet", "benchmark/manifest.parquet",
                                           "config.json"))
    sources.update(model_source / name
                   for name in ("classical.py", "structured.py", "neural.py"))
    sources.add(run_output / "point_results.parquet")
    return {
        "sources_sha256": {path.as_posix(): sha(path) for path in sorted(sources)},
        "font": Path(font).name, "mask_example": mask_case,
        "prediction_examples": [{"pair_id": key, "quantile": quantile, "brits_delta_seed_mean": delta,
                                 "target": case["window"].columns[case["meter"]],
                                 "window_start": str(case["window"].index[0])}
                                for key, case, quantile, delta in examples],
    }
