"""Fast execution-time contracts; never train or create a separate test suite."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
from energy_gap.evaluation.metrics import (
    energy,
    interval_metrics,
    weighted_interval_metrics,
)
from energy_gap.evaluation.sensitivity import donor_probes
from energy_gap.models.neural import SAITSImputer, time_deltas


def verify_runtime_contracts():
    import torch

    if energy([1000] * 4) != 1 or energy([-1000] * 4) != -1:
        raise ValueError("Signed-energy check failed")
    m = interval_metrics([0.0, 2.0], [1.0, 0.0], [3.0, 1.0], [1.0, 1.0])
    if not np.allclose(
        m["interval_score"],
        m["normalized_width"] + m["under_penalty"] + m["over_penalty"],
    ):
        raise ValueError("Interval decomposition failed")
    wis, adjusted = weighted_interval_metrics(
        [0.0],
        [0.0],
        {0.2: ([-0.5], [0.5]), 0.1: ([-0.2], [0.2]), 0.05: ([-1.0], [1.0])},
        [1.0],
    )
    if not np.isfinite(wis).all() or not adjusted.all():
        raise ValueError("WIS nesting contract failed")
    mask = torch.tensor([[[1.0], [0.0], [0.0], [1.0]]])
    if not torch.equal(time_deltas(mask), torch.tensor([[[0.0], [1.0], [2.0], [3.0]]])):
        raise ValueError("BRITS elapsed-step contract failed")
    neural = SAITSImputer(normalization="observed_context")
    neural.center, neural.std, neural.scale = (
        np.array([0.0, 10.0]),
        np.array([1.0, 2.0]),
        np.array([1.0, 10.0]),
    )
    obs = np.array([[0.0, np.nan], [0.0, np.nan], [-1.0, np.nan]])
    mu, sd = neural.prepare_context(obs)
    good = np.isfinite(obs)
    if (
        not np.allclose((((obs - mu) / sd) * sd + mu)[good], obs[good])
        or not np.isfinite(sd).all()
        or (sd <= 0).any()
    ):
        raise ValueError("Observed-only normalization failed")

    class ProbeModel:
        def prepare_context(self, x):
            return None

        def impute(self, x, dates, context=None):
            y = np.nan_to_num(x.copy())
            y[:, 0] = np.where(np.isfinite(x[:, 0]), x[:, 0], np.nan_to_num(x[:, 1]))
            return y

    dates = pd.date_range("2020-01-01", periods=4, freq="15min", tz="UTC")
    observed = np.array(
        [[1.0, 2.0, 3.0], [np.nan, 2.0, 3.0], [np.nan, 2.0, 3.0], [1.0, 2.0, 3.0]]
    )
    graph = SimpleNamespace(
        weights=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        scale=np.ones(3),
    )
    f = donor_probes(
        ProbeModel(),
        "xgboost",
        observed,
        dates,
        0,
        np.array([False, True, True, False]),
        graph,
        0.001,
        0.001,
        "contract",
    )
    if (
        f["s_all"] != -1
        or f["probe_unique_passes"] != 2
        or not f["probe_random_feasible"]
    ):
        raise ValueError("Probe deduplication/effective-count matching failed")
    observed[1:3, 1] = np.nan
    f = donor_probes(
        ProbeModel(),
        "xgboost",
        observed,
        dates,
        0,
        np.array([False, True, True, False]),
        graph,
        0.0,
        0.001,
        "contract_empty",
    )
    if f["f_probe_no_support"] != 1 or f["s_maxabs"] != 0:
        raise ValueError("No-support zero-sensitivity flag failed")
    verify_prediction_resume()
    return dict(
        status="passed",
        contracts=[
            "signed_kwh",
            "score_decomposition",
            "wis_nesting",
            "brits_deltas",
            "normalization",
            "observable_probes",
            "no_support_flag",
            "prediction_interrupt_resume_and_corruption",
        ],
    )


def verify_prediction_resume():
    """Fault injection on synthetic observations, without fitting any model."""
    import tempfile
    from pathlib import Path
    from energy_gap.common import ROOT, write_json
    from energy_gap.evaluation.prediction import cache_predictions, load_predictions

    class SyntheticGraph:
        scale = np.ones(3)

        def randomize(self, seed):
            return self

    class SyntheticImputer:
        params = {}

        def __init__(self, interrupt=None):
            self.calls, self.interrupt = 0, interrupt

        def impute(self, x, dates, context=None):
            self.calls += 1
            if self.calls == self.interrupt:
                raise RuntimeError("synthetic interrupted inference")
            return np.where(np.isfinite(x), x, 1.0)

    from energy_gap.paths import artifact_root
    parent = (artifact_root() / "preflight").resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="prediction_contract_", dir=parent
    ) as folder:
        folder = Path(folder).resolve()
        if not folder.is_relative_to(parent):
            raise ValueError("Temporary cleanup target escaped preflight")
        out = folder / "predictions/development"
        write_json(folder / "selection.json", dict(calibrated_point_models=[]))
        frame = pd.DataFrame(
            np.ones((20, 3)),
            index=pd.date_range("2020-01-01", periods=20, freq="15min", tz="UTC"),
            columns=["a", "b", "c"],
        )
        rows = []
        masks = []
        for i in range(5):
            mask = np.zeros((4, 3), dtype=bool)
            mask[1, 0] = True
            masks.append(mask)
            rows.append(
                dict(
                    instance_id=f"i{i}",
                    episode_id=f"e{i}",
                    pair_id=f"p{i}",
                    position=i * 3,
                    target_index=0,
                    target="a",
                    mask_index=i,
                    split="test",
                    condition="support-0",
                    augmentation=False,
                )
            )
        manifest = pd.DataFrame(rows)
        features = pd.DataFrame(
            [
                dict(
                    instance_id=f"i{i}",
                    energy_scale_kwh=0.00025,
                    feature_seconds=0.0,
                    f_support_mean=1.0,
                    f_gap_steps=1,
                )
                for i in range(5)
            ]
        ).set_index("instance_id")
        cfg = dict(
            window_steps=4,
            manifest_seed=11,
            prediction_chunk=2,
            research=dict(version="support_sensitivity_v4"),
        )
        try:
            cache_predictions(
                SyntheticImputer(3),
                "linear",
                None,
                frame,
                manifest,
                np.stack(masks),
                SyntheticGraph(),
                cfg,
                out,
                "contract",
                features,
            )
        except RuntimeError as error:
            if "synthetic interrupted" not in str(error):
                raise
        else:
            raise ValueError("Fault injection failed to interrupt")
        resumed = SyntheticImputer()
        cache_predictions(
            resumed,
            "linear",
            None,
            frame,
            manifest,
            np.stack(masks),
            SyntheticGraph(),
            cfg,
            out,
            "contract",
            features,
        )
        records = load_predictions(out, "linear", None, "contract")
        if (
            resumed.calls != 3
            or len(records) != 5
            or (out / "linear_det.partial.json").exists()
        ):
            raise ValueError(
                "Partial resume recomputed completed chunks or lost records"
            )
        chunk = out / "linear_det_0000.npz"
        chunk.write_bytes(b"intentional synthetic corruption")
        try:
            load_predictions(out, "linear", None, "contract")
        except ValueError:
            pass
        else:
            raise ValueError("Corrupt prediction chunk was accepted")
