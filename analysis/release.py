"""Input audit and publication assembly for the standalone Paper 1 runner."""
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import shutil
import time


DIAGRAMS = {
    "fig2": "fig01_intervention",
    "fig5": "fig03_model_information",
    "fig6": "classical_imputer_workflows",
    "fig7": "saits_and_brits_architectures",
}
ORDER = (
    "honda_coverage_and_gaps", "fig01_intervention", "honda_window_and_masks",
    "fig02_composition", "fig03_model_information", "classical_imputer_workflows",
    "saits_and_brits_architectures", "fig04_power_grid", "fig05_donor_effects",
    "paired_reconstruction_examples", "fig06_robustness",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_path(base, name):
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Path outside the package: {name}")
    return path


def verify_data(root):
    from tqdm import tqdm

    source = read(root / "data/source_manifest.json")
    raw = root / "data/honda"
    for name, expected in tqdm(source["files"].items(), desc="Verify Honda source", unit="file"):
        if sha(checked_path(raw, name)) != expected:
            raise ValueError(f"Honda source checksum mismatch: {name}")
    actual = {"README.md"}
    for directory in ("manual_issues", "automatic_issues"):
        actual.update(p.relative_to(raw).as_posix() for p in (raw / directory).glob("*.yaml"))
    actual.update(p.relative_to(raw).as_posix() for p in (raw / "data").glob("*/*.P_*.csv.gz"))
    if actual != set(source["files"]):
        raise ValueError("Unexpected power inputs or issue logs under data/honda")
    return source


def verify_environment(root):
    from importlib.metadata import PackageNotFoundError, version

    differences = []
    for line in (root / "code/requirements.lock").read_text(encoding="utf-8").splitlines():
        if "==" not in line or line.startswith(("#", "--")):
            continue
        package, expected = line.strip().split("==", 1)
        try:
            actual = version(package)
        except PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            differences.append(f"{package}={actual} (expected {expected})")
    if differences:
        raise RuntimeError("Install code/requirements.lock before running: " + ", ".join(differences))


def verify_plotting(root):
    from matplotlib import font_manager
    from .figures import drawio_provenance

    font_manager.findfont("Arial", fallback_to_default=False)
    folder = root / "analysis/diagrams"
    lock = read(folder / "manifest.json")
    artwork = drawio_provenance(folder / "fig.drawio", DIAGRAMS)
    if artwork != lock["drawio"]:
        raise ValueError("Draw.io source differs from the bundled diagram exports")
    for name, expected in lock["files"].items():
        if sha(checked_path(folder, name)) != expected:
            raise ValueError(f"Changed diagram export: {name}")


def code_files(root):
    fixed = ("run.py", "README.md", "requirements.txt", "code/run.py", "code/README.md",
             "code/setup.ps1", "code/requirements.lock", "code/pyproject.toml",
             "code/references.bib", "code/config/meters.yaml", "data/source_manifest.json")
    paths = [root / name for name in fixed]
    paths.extend((root / "analysis").glob("*.py"))
    paths.extend((root / "analysis/diagrams").glob("*"))
    paths.extend((root / "code/src/energy_gap").rglob("*.py"))
    paths.extend((root / "code/paper_donor_imputation/config").glob("*.yaml"))
    return sorted(paths)


def fingerprint(root):
    from energy_gap.common import digest, environment

    files = {p.relative_to(root).as_posix(): sha(p) for p in code_files(root) if p.name != "README.md"}
    return digest({"files": files, "environment": environment()})


def verify_reference(cache, source):
    import numpy as np
    import pandas as pd
    from energy_gap.common import load_config
    from energy_gap.data.reference import validate_cache

    cfg = load_config()
    cfg["cache_dir"] = str(cache)
    panel = validate_cache(cfg)
    seal = read(cache / "integrity.json")
    raw_hashes = {PureWindowsPath(name).as_posix(): value for name, value in seal["source_sha256"].items()}
    if raw_hashes != source["files"] or seal["reference_rule"] != source["reference_rule"]:
        raise ValueError("The derived panel was built with different Honda inputs or reference rules")
    observed = pd.read_parquet(cache / "observed.parquet")
    x = np.array(panel.to_numpy(), dtype="<f4", order="C", copy=True)
    x[np.isnan(x)] = np.nan
    reference = {
        "shape": list(panel.shape),
        "meters": list(panel.columns),
        "timestamp_sha256": sha256(panel.index.asi8.astype("<i8").tobytes()).hexdigest(),
        "values_sha256": sha256(x.tobytes()).hexdigest(),
        "observed_sha256": sha256(np.ascontiguousarray(observed.to_numpy(), dtype=np.uint8).tobytes()).hexdigest(),
    }
    changed = [key for key, expected in source["reference"].items() if reference[key] != expected]
    if changed:
        raise ValueError(f"Rebuilt Honda reference differs in {', '.join(changed)}")
    print(f"Validated rebuilt Honda panel: {panel.shape[0]:,} timestamps by {panel.shape[1]} meters.", flush=True)


def build_reference(cache, source):
    from tqdm import tqdm
    from energy_gap.common import load_config
    from energy_gap.data import reference

    tracker = tqdm(total=len(source["meter_roster"]), desc="Build Honda panel", unit="meter")
    original = reference.publish_progress
    last_log = time.monotonic()

    def progress(phase, **info):
        nonlocal last_log
        if phase == "read Honda":
            tracker.set_postfix_str(info["item"], refresh=False)
            tracker.update(info["completed"] + 1 - tracker.n)
        now = time.monotonic()
        if now - last_log >= 10:
            print(f"{phase}: {info.get('item', '')} ({info.get('completed', 0)}/{info.get('total', '?')})",
                  flush=True)
            last_log = now
        original(phase=phase, **info)

    reference.publish_progress = progress
    try:
        reference.rebuild_cache(load_config())
    finally:
        reference.publish_progress = original
        tracker.close()
    verify_reference(cache, source)


def verify_period(art, out, year):
    import numpy as np
    import pandas as pd
    from energy_gap.models.registry import REGISTRY

    cfg = read(art / "config.json")
    selection = read(art / "selection.json")
    score = pd.read_parquet(out / "point_results.parquet", columns=["instance_id", "model", "seed", "nmae"])
    mask_ids = []
    for name in ("benchmark", "controlled"):
        table = pd.read_parquet(art / name / "manifest.parquet", columns=["instance_id", "split"])
        mask_ids.extend(table.loc[table.split.eq("test"), "instance_id"])
    if len(mask_ids) != len(set(mask_ids)) or not mask_ids:
        raise ValueError(f"Invalid test manifests for {year}")
    expected = {(name, str(seed) if seed is not None else "det")
                for name in cfg["models"]
                for seed in (cfg["seeds"] if REGISTRY[name].stochastic else [None])}
    keys = {(model, str(seed) if seed is not None else "det") for model, seed, _ in selection["matrix"]}
    if keys != expected or len(keys) != len(selection["matrix"]) or selection["calibrated_point_models"]:
        raise ValueError(f"Wrong point-model matrix for {year}")
    score["seed_key"] = score.seed.map(lambda v: "det" if pd.isna(v) else str(int(v)))
    blocks = score.groupby(["model", "seed_key"], sort=False)
    if set(blocks.groups) != expected or not np.isfinite(score.nmae).all():
        raise ValueError(f"Model/seed scores incomplete for {year}")
    for key, rows in blocks:
        if not rows.instance_id.is_unique or set(rows.instance_id) != set(mask_ids):
            raise ValueError(f"Score/manifest mismatch for {year}: {key}")
    return {"streams": len(expected), "instances": len(mask_ids), "score_rows": len(score)}


def relative_metadata(value, root):
    if isinstance(value, dict):
        return {relative_metadata(k, root): relative_metadata(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [relative_metadata(x, root) for x in value]
    if isinstance(value, str) and Path(value).is_absolute():
        path = Path(value)
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
    return value


def copy_record(src, dst, root):
    from energy_gap.common import write_json

    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".json":
        write_json(dst, relative_metadata(read(src), root))
    else:
        shutil.copyfile(src, dst)


def collect_periods(root, periods, destination):
    from energy_gap.common import write_json

    published, counts = [], {}
    for year, art, out in periods:
        counts[year] = verify_period(art, out, year)
        target = destination / "periods" / year
        for name in ("selection.json", "config.json", "identity.json", "support.json"):
            copy_record(art / name, target / name, root)
        for name in ("point_results.parquet", "point_metrics.csv", "runtime_diagnostics.csv",
                     "prediction_equivalence.json", "report_complete.json"):
            copy_record(out / name, target / name, root)
        for name in ("benchmark", "controlled"):
            for path in sorted((art / name).iterdir()):
                if not path.is_file():
                    continue
                if path.name == "episodes_15min.parquet" and sha(path) == sha(path.with_name("episodes.parquet")):
                    continue
                copy_record(path, target / name / path.name, root)
        copy_record(art / "source_snapshot/snapshot.json", target / "source_snapshot.json", root)
        model_hashes = [
            {"model": name, "seed": seed, "file_sha256": sha(art / "models" / file)}
            for name, seed, file in read(art / "selection.json")["matrix"]
        ]
        write_json(target / "model_checksums.json", model_hashes)
        published.append((year, target, target))
    return published, counts


def copy_reference(cache, target, root):
    import pandas as pd
    from energy_gap.common import write_json

    target.mkdir(parents=True, exist_ok=True)
    seal = read(cache / "integrity.json")
    for name in seal["cache_sha256"]:
        src, dst = cache / name, target / name
        columns = {"inventory.parquet": "source", "issues.parquet": "file"}
        if name in columns:
            data = pd.read_parquet(src)
            data[columns[name]] = data[columns[name]].map(lambda value: relative_metadata(value, root))
            data.to_parquet(dst, index=False)
        else:
            copy_record(src, dst, root)
    seal["cache_sha256"] = {name: sha(target / name) for name in seal["cache_sha256"]}
    write_json(target / "integrity.json", seal)


def make_figures(root, run_id, raw_period, published, destination):
    from PIL import Image
    from energy_gap.common import write_json
    from . import figures, visual_review

    target = root / "analysis/generated" / run_id
    chart_dir = target / "figures"
    chart_dir.mkdir(parents=True, exist_ok=True)
    diagrams = root / "analysis/diagrams"
    verify_plotting(root)
    for stem in DIAGRAMS.values():
        for ext in ("png", "pdf"):
            shutil.copyfile(diagrams / f"{stem}.{ext}", chart_dir / f"{stem}.{ext}")
    figures.build(destination / "tables", destination / "evidence", chart_dir)
    _, raw_art, raw_out = raw_period
    _, public_art, public_out = published
    provenance = visual_review.build_figures(raw_art, raw_out, destination / "reference", chart_dir,
                                              target / "figure_data", root / "code/src/energy_gap/models")
    mapped = {}
    for name, expected in provenance["sources_sha256"].items():
        path = Path(name)
        if path.is_relative_to(raw_art):
            rel = path.relative_to(raw_art)
            retained = public_art / rel
            if rel.is_relative_to("predictions"):
                copy_record(path, retained, root)
        elif path.is_relative_to(raw_out):
            retained = public_out / path.relative_to(raw_out)
        else:
            retained = path
        mapped[retained.relative_to(root).as_posix()] = sha(retained)
        if path.suffix != ".json" and mapped[retained.relative_to(root).as_posix()] != expected:
            raise ValueError(f"Figure source changed while exporting: {path.name}")
    provenance.update(sources_sha256=mapped, run_id=run_id, figure_order=list(ORDER),
                      drawio=figures.drawio_provenance(diagrams / "fig.drawio", DIAGRAMS))
    for stem in ORDER:
        if (chart_dir / f"{stem}.pdf").stat().st_size == 0:
            raise ValueError(f"Empty figure: {stem}")
        with Image.open(chart_dir / f"{stem}.png") as image:
            image.verify()
    write_json(target / "figure_provenance.json", provenance)
    return target


def finalize(root, run_id, cache, state):
    from energy_gap.common import environment, write_json
    from energy_gap.publication.common import period_paths
    from energy_gap.paths import run_output
    from . import analyze, point_export, softimpute

    started = time.monotonic()
    if state["fingerprint"] != fingerprint(root):
        raise ValueError("Package source changed during the study")
    run = root / "results/runs" / run_id
    work = root / "results/work" / run_id
    overall = read(run_output(run_id) / "status.json")
    if overall.get("status") != "complete" or overall.get("run_id") != run_id:
        raise ValueError("Training and scoring have not completed for this run")
    original = list(period_paths(run_id))
    published, counts = collect_periods(root, original, run)
    for name in ("study_complete.json", "resources.json", "suite_manifest.json"):
        copy_record(run_output(run_id) / name, run / name, root)
    copy_reference(cache, run / "reference", root)
    verify_reference(run / "reference", read(root / "data/source_manifest.json"))
    point_export.export(run_id, published, run / "evidence", root)
    analyze.analyze(run_id, published, run / "tables", root)
    _, art, out = original[-1]
    audit = work / "softimpute"
    print("Run the SoftImpute 50 versus 500 iteration audit", flush=True)
    softimpute.experiment(art, out, cache, audit, root)
    audit_receipt = read(audit / "complete.json")
    if sha(audit / "instances.csv") != audit_receipt["csv_sha256"]:
        raise ValueError("SoftImpute output failed its receipt")
    target = run / "tables/softimpute_iterations"
    copy_record(audit / "instances.csv", target / "instances.csv", root)
    audit_receipt["recipe"]["inputs"] = {
        "trained_softimpute_sha256": next(value for name, value in audit_receipt["recipe"]["inputs"].items()
                                         if name.endswith(".joblib")),
        **{p.relative_to(root).as_posix(): sha(p) for p in (
            published[-1][1] / "controlled/manifest.parquet", published[-1][1] / "controlled/masks.npz",
            published[-1][2] / "point_results.parquet", run / "reference/values.parquet")},
    }
    write_json(target / "complete.json", audit_receipt)
    chart_dir = make_figures(root, run_id, original[-1], published[-1], run)
    write_json(run / "complete.json", {
        "run_id": run_id, "status": "complete", "periods": counts,
        "prior_test_exposure": True, "numeric_tables": 10, "figures": len(ORDER),
        "figure_directory": chart_dir.relative_to(root).as_posix(),
        "stages": {**state["stages"], "analysis_and_figures": {"seconds": round(time.monotonic() - started, 3)}},
        "environment": environment(), "execution_mode": overall["execution_mode"],
        "source_fingerprint": state["fingerprint"],
    })
    sources = read(root / "data/source_manifest.json")
    files = [*code_files(root), *(root / "data/honda" / name for name in sources["files"])]
    files.extend(path for folder in (run, chart_dir) for path in folder.rglob("*") if path.is_file())
    write_json(root / "checksums.json", {
        "run_id": run_id, "files": {p.relative_to(root).as_posix(): sha(p) for p in sorted(files)},
    })
    ensure_release(root)


def ensure_release(root):
    manifest = read(root / "checksums.json")
    run_id = manifest["run_id"]
    for name, digest in manifest["files"].items():
        path = checked_path(root, name)
        if sha(path) != digest:
            raise ValueError(f"Published file checksum mismatch: {name}")
    complete = checked_path(root, f"results/runs/{run_id}/complete.json")
    if read(complete)["status"] != "complete":
        raise ValueError(f"Incomplete release: {run_id}")
    print(f"Verified {run_id}: {len(manifest['files'])} files.", flush=True)
    return manifest
