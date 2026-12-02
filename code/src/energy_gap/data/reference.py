from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from energy_gap.common import (
    digest,
    registry,
    split_for_interval,
    utc,
    write_json,
    file_digest,
    environment,
)
from energy_gap.common import internal_bounds, read_json
from energy_gap.pipeline.progress import publish_progress

CACHE_FILES = (
    "values.parquet",
    "observed.parquet",
    "inventory.parquet",
    "issues.parquet",
    "audit.json",
    "preparation.json",
    "rejected_issues.json",
    "source_gap_exclusions.json",
    "internal_fit_exclusions.json",
)
REFERENCE_RULE = "W; UTC; 15-min means requiring all 15 observed minute slots; no filling; conflicting duplicates and P issue intervals plus 15-min buffer excluded; no corrected/reduced values; >=30 days internal-fit observations"


def validate_raw_inputs(cfg):
    """Check downloaded inputs without rebuilding or fitting a model."""
    root = Path(cfg["data_root"])
    for name in ("data", "manual_issues", "automatic_issues"):
        if not (root / name).is_dir():
            raise FileNotFoundError(f"Missing Honda source directory: {root / name}")
    if not (root / "README.md").is_file():
        raise FileNotFoundError(f"Missing Honda source README: {root / 'README.md'}")
    meters = sorted({m for group in registry(cfg)["groups"].values() for m in group})
    sources = []
    for meter in meters:
        for suffix in ("harmonized", "raw"):
            source = root / "data" / meter / f"{meter}.P_{suffix}.csv.gz"
            if source.is_file():
                if source.stat().st_size == 0:
                    raise ValueError(f"Empty Honda power source: {source}")
                with source.open("rb") as stream:
                    if stream.read(2) != b"\x1f\x8b":
                        raise ValueError(f"Invalid gzip Honda power source: {source}")
                sources.append(source)
                break
    if len(sources) < 3:
        raise ValueError("Honda needs at least three uncorrected electrical P sources")
    issue_files = [
        path
        for folder in ("manual_issues", "automatic_issues")
        for path in (root / folder).glob("*.yaml")
        if "template" not in path.name.lower()
    ]
    if not issue_files:
        raise ValueError("Honda issue logs are missing")
    return dict(
        electrical_source_channels=len(sources),
        issue_files=len(issue_files),
        reference_rule=REFERENCE_RULE,
        cache_ready=(Path(cfg["cache_dir"]) / "integrity.json").is_file(),
    )


def validate_cache(cfg, verify_sources=False):
    out = Path(cfg["cache_dir"])
    seal = read_json(out / "integrity.json")
    for name, expected in seal["cache_sha256"].items():
        publish_progress(phase="verify cache", item=name)
        if file_digest(out / name) != expected:
            raise ValueError(f"Cache hash mismatch: {name}; use --rebuild-data")
    if seal["reference_rule"] != REFERENCE_RULE:
        raise ValueError("Cache reference rule changed; rebuild required")
    if verify_sources:
        for name, expected in seal["source_sha256"].items():
            publish_progress(phase="verify source", item=name)
            if file_digest(Path(cfg["data_root"]) / name) != expected:
                raise ValueError(f"Source changed: {name}; use --rebuild-data")
    frame = pd.read_parquet(out / "values.parquet")
    observed = pd.read_parquet(out / "observed.parquet")
    if (
        str(frame.index.tz) != "UTC"
        or not frame.index.is_unique
        or not frame.index.is_monotonic_increasing
    ):
        raise ValueError("Reference timestamps must be ordered unique UTC")
    if not (np.diff(frame.index.asi8) == pd.Timedelta(cfg["frequency"]).value).all():
        raise ValueError("Reference is not a regular 15-minute grid")
    if not observed.index.equals(frame.index) or not observed.columns.equals(
        frame.columns
    ):
        raise ValueError("Reference/observed axes differ")
    if not np.array_equal(observed.to_numpy(), np.isfinite(frame.to_numpy())):
        raise ValueError("Observed mask differs from finite reference values")
    if list(frame.columns) != seal["meters"] or list(frame.shape) != seal["shape"]:
        raise ValueError("Reference panel/order changed")
    if cfg.get("panel_meters"):
        if not set(cfg["panel_meters"]) <= set(frame.columns):
            raise ValueError("Fold panel contains unknown channels")
        frame = frame[cfg["panel_meters"]]
    base, cut = internal_bounds(frame, cfg)
    if (base.loc[base.index < cut].notna().sum() < 2880).any():
        raise ValueError("Insufficient internal-fit observations")
    return frame


def seal_cache(cfg, migrated_from=None):
    out = Path(cfg["cache_dir"])
    inventory = pd.read_parquet(out / "inventory.parquet")
    root = Path(cfg["data_root"])
    paths = set()
    for source in inventory.get("source", []):
        if pd.notna(source):
            path = Path(source)
            if not path.is_absolute():
                path = Path.cwd() / path
            paths.add(path.resolve())
    for folder in ("manual_issues", "automatic_issues"):
        paths.update((root / folder).glob("*.yaml"))
    paths.add(root / "README.md")
    sources = {}
    for i, path in enumerate(sorted(paths)):
        publish_progress(
            phase="hash Honda sources", item=path.name, completed=i, total=len(paths)
        )
        sources[str(path.relative_to(root))] = file_digest(path)
    frame = pd.read_parquet(out / "values.parquet")
    write_json(
        out / "integrity.json",
        dict(
            version=1,
            shape=list(frame.shape),
            meters=list(frame.columns),
            cache_sha256={name: file_digest(out / name) for name in CACHE_FILES},
            source_sha256=sources,
            reference_rule=REFERENCE_RULE,
            migrated_from=migrated_from,
            environment=environment(),
        ),
    )
    return validate_cache(cfg)


def rebuild_cache(cfg):
    validate_raw_inputs(cfg)
    out = Path(cfg["cache_dir"])
    out.mkdir(parents=True, exist_ok=True)
    reg = registry(cfg)
    groups = {m: g for g, meters in reg["groups"].items() for m in meters}
    issues, rejected = read_issues(cfg["data_root"])
    _, excluded = exclude_invalid_source_gaps(issues)
    rows, columns = [], {}
    raw_root = Path(cfg["data_root"])
    roster_file = raw_root.parent / "source_manifest.json"
    if roster_file.is_file():
        roster = read_json(roster_file)["meter_roster"]
        if roster != sorted(set(roster)) or any(Path(meter).name != meter for meter in roster):
            raise ValueError("Invalid Honda meter roster")
        folders = [raw_root / "data" / meter for meter in roster]
    else:
        folders = sorted(folder for folder in (raw_root / "data").iterdir() if folder.is_dir())
    for i, folder in enumerate(folders):
        meter = folder.name
        publish_progress(
            phase="read Honda", item=meter, completed=i, total=len(folders)
        )
        row = dict(
            meter=meter,
            group=groups.get(meter, "non_electrical_or_unknown"),
            eligible=False,
        )
        if meter in groups:
            path = folder / f"{meter}.P_harmonized.csv.gz"
            if not path.exists():
                path = folder / f"{meter}.P_raw.csv.gz"
            if path.exists():
                values, info = observed_power(
                    path, issues[issues.meter.eq(meter) & issues.affects_p], cfg
                )
                row.update(info)
                columns[meter] = values
            else:
                row["exclusion"] = "no_uncorrected_total_P"
        rows.append(row)
    if not columns:
        raise ValueError("No electrical P references found")
    frame = pd.DataFrame(columns).sort_index()
    frame = frame.reindex(
        pd.date_range(frame.index.min(), frame.index.max(), freq=cfg["frequency"])
    )
    base, cut = internal_bounds(frame, cfg)
    eligible = base.loc[base.index < cut].notna().sum() >= 2880
    excluded_meters = list(frame.columns[~eligible])
    frame = frame.loc[:, eligible]
    if frame.empty:
        raise ValueError("No eligible internal-fit meters")
    inventory = pd.DataFrame(rows)
    inventory["eligible"] = inventory.meter.isin(frame.columns)
    inventory.loc[inventory.meter.isin(excluded_meters), "exclusion"] = (
        "insufficient_internal_fit_observations"
    )
    frame.to_parquet(out / "values.parquet")
    frame.notna().to_parquet(out / "observed.parquet")
    inventory.to_parquet(out / "inventory.parquet", index=False)
    issues.to_parquet(out / "issues.parquet", index=False)
    write_json(out / "rejected_issues.json", rejected)
    write_json(out / "source_gap_exclusions.json", excluded)
    write_json(out / "internal_fit_exclusions.json", excluded_meters)
    write_json(
        out / "audit.json",
        dict(
            shape=frame.shape,
            observed_fraction=float(frame.notna().to_numpy().mean()),
            reference_rule=REFERENCE_RULE,
        ),
    )
    write_json(out / "preparation.json", dict(config=cfg, environment=environment()))
    return seal_cache(cfg)


def read_issues(root):
    rows, rejected = [], []
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    for folder, origin in [
        ("manual_issues", "manual"),
        ("automatic_issues", "automatic"),
    ]:
        for file in sorted((Path(root) / folder).glob("*.yaml")):
            if "template" in file.name.lower():
                continue
            owner = file.name.split("_issues_")[0]
            content = yaml.load(file.read_text(encoding="utf-8"), Loader=loader) or {}
            for key, issue in content.items():
                if not isinstance(issue, dict):
                    continue
                try:
                    start, end = utc(issue["time_start"]), utc(issue["time_end"])
                    if pd.isna(start) or pd.isna(end) or end < start:
                        raise ValueError("Invalid interval")
                except (ValueError, TypeError, KeyError) as e:
                    rejected.append({"file": str(file), "issue": key, "error": str(e)})
                    continue
                reason = str(issue.get("reason", "unknown"))
                reference = str(issue.get("reference") or owner)
                # reference can be another meter used for a correction, not the owner.
                measurement = (
                    reference[len(owner) + 1 :]
                    if reference.startswith(owner + ".")
                    else "all"
                )
                affects_p = measurement in ("P", "all") or reason in (
                    "transformer_factor",
                    "lasting_leap",
                    "errors",
                )
                rows.append(
                    dict(
                        issue_id=str(key),
                        meter=owner,
                        start=start,
                        end=end,
                        reason=reason,
                        measurement=measurement,
                        affects_p=affects_p,
                        origin=origin,
                        file=str(file),
                        correction=str(issue.get("correction", "")),
                    )
                )
    columns = [
        "issue_id",
        "meter",
        "start",
        "end",
        "reason",
        "measurement",
        "affects_p",
        "origin",
        "file",
        "correction",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    if len(frame):
        frame = frame.sort_values("origin").drop_duplicates(
            ["meter", "start", "end", "reason", "measurement"]
        )
    return frame, rejected


def group_episodes(issues, cfg, tolerance=None):
    """Bounded onset clusters with overlap; no transitive chain spanning arbitrary time."""
    tolerance = cfg["onset_minutes"] if tolerance is None else tolerance
    tol = pd.Timedelta(minutes=tolerance)
    delta = pd.Timedelta(cfg["frequency"])
    groups = []
    active = []
    issues, _ = exclude_invalid_source_gaps(issues)
    for r in (
        issues.loc[
            (issues.reason == "gap") & issues.affects_p & (issues.end > issues.start)
        ]
        .sort_values("start")
        .to_dict("records")
    ):
        matching = next(
            (
                g
                for g in reversed(active)
                if r["start"] - g["start"] <= tol and r["start"] < g["end"]
            ),
            None,
        )
        if matching is None:
            matching = {"start": r["start"], "end": r["end"], "intervals": []}
            groups.append(matching)
            active.append(matching)
        matching["end"] = max(matching["end"], r["end"])
        matching["intervals"].append(
            {
                "meter": r["meter"],
                "start": r["start"].isoformat(),
                "end": r["end"].isoformat(),
                "issue_id": r["issue_id"],
            }
        )
        active = [g for g in active if r["start"] - g["start"] <= tol]
    rows = []
    for g in groups:
        start, end = g["start"].floor(cfg["frequency"]), g["end"].ceil(cfg["frequency"])
        if end <= start:
            end = start + delta
        payload = sorted(g["intervals"], key=lambda x: (x["meter"], x["start"]))
        split = split_for_interval(start, end, cfg, source=True)
        rows.append(
            {
                "episode_id": digest(payload)[:20],
                "start": start,
                "end": end,
                "duration_steps": int((end - start) / delta),
                "meter_count": len({r["meter"] for r in payload}),
                "intervals": json.dumps(payload),
                "split": split,
                "onset_minutes": tolerance,
                "provenance": "issue_log_co_missingness",
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "episode_id",
            "start",
            "end",
            "duration_steps",
            "meter_count",
            "intervals",
            "split",
            "onset_minutes",
            "provenance",
        ],
    )


def exclude_invalid_source_gaps(issues):
    """A logged gap on a known unreliable/removed device is not a valid outage source.

    Conservative, metadata-only rule, applied before seeing model errors. A gap
    overlapping a manual power-invalid interval is excluded whole, never split
    into independent episodes. Other issue records remain for reference auditing.
    """
    if "origin" not in issues:
        return issues, []
    invalid = issues[
        issues.origin.eq("manual")
        & issues.affects_p
        & issues.reason.isin(["transformer_factor", "lasting_leap", "errors"])
    ]
    excluded = []
    for meter, bad in invalid.groupby("meter"):
        gaps = issues[issues.meter.eq(meter) & issues.reason.eq("gap")]
        for r in gaps.itertuples():
            if ((bad.start < r.end) & (bad.end > r.start)).any():
                excluded.append(r.issue_id)
    return (
        issues[~(issues.reason.eq("gap") & issues.issue_id.isin(excluded))].copy(),
        excluded,
    )


def invalid_intervals(index, intervals, buffer_minutes=0):
    marks = np.zeros(len(index) + 1, dtype=np.int32)
    buffer = pd.Timedelta(minutes=buffer_minutes)
    for start, end in intervals:
        a = index.searchsorted(start - buffer, side="left")
        # Issues include boundaries conservatively for the reference pool.
        b = index.searchsorted(end + buffer, side="right")
        marks[a] += 1
        marks[b] -= 1
    return np.cumsum(marks[:-1]) > 0


def observed_power(path, bad_issues, cfg):
    """Only observed minute slots. No forward fill/interpolation, including CoV files."""
    raw = pd.read_csv(path, compression="gzip")
    t = pd.to_datetime(raw.iloc[:, 0], utc=True, errors="coerce")
    x = pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
    s = (
        pd.Series(x, index=pd.DatetimeIndex(t))
        .loc[lambda v: ~v.index.isna()]
        .sort_index()
    )
    duplicate_count = int(s.index.duplicated().sum())
    # Conflicting observations at an identical timestamp are invalid, not averaged.
    conflicts = s.groupby(level=0).nunique() > 1
    s = s[~s.index.duplicated(keep="first")]
    s.loc[conflicts[conflicts].index] = np.nan
    if len(bad_issues):
        s.iloc[
            invalid_intervals(
                s.index,
                zip(bad_issues.start, bad_issues.end),
                cfg["issue_buffer_minutes"],
            )
        ] = np.nan
    # First average actual observations within a minute, then require every minute
    # of a bin. This remains a conservative sample-based reference, not exact truth.
    minute = s.resample("1min").mean()
    freq = cfg["frequency"]
    expected = int(pd.Timedelta(freq) / pd.Timedelta("1min"))
    count = minute.resample(freq).count()
    values = minute.resample(freq).mean().where(count == expected)
    info = dict(
        records=len(raw),
        duplicate_timestamps=duplicate_count,
        conflicting_timestamps=int(conflicts.sum()),
        start=s.index.min(),
        end=s.index.max(),
        reference_valid_bins=int(values.notna().sum()),
        total_bins=len(values),
        reference_rule="all_minute_slots_observed_no_value_corrections",
        logging_mode="unknown_observed_slots_only",
        unit="W",
        source=str(path),
    )
    return values.astype("float32"), info
