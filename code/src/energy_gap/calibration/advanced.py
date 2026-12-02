"""V3 working-model extensions. Static calibration never reads test labels."""

from __future__ import annotations

import copy
import json
import math
import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss
from energy_gap.calibration.conformal import EnergyCalibrator, METHODS, aggregate_factor
from energy_gap.pipeline.progress import publish_progress

EXTRA_METHODS = (
    "conditional_path",
    "conditional_scalar",
    "conditional_random",
    "block_bootstrap",
    "local_weighted",
    "covariance_zero",
    "bias_covariance",
    "bias_scalar",
)


def unit_weights(frame):
    return (1 / frame.groupby("episode_id").episode_id.transform("size")).to_numpy()


def meta_partition(frame, cfg):
    starts = pd.to_datetime(frame.window_start, utc=True)
    cut = starts.sort_values().iloc[int(0.75 * (len(starts) - 1))]
    end = pd.to_datetime(frame.window_end, utc=True)
    embargo = pd.Timedelta(cfg["frequency"]) * cfg["window_steps"]
    return (end <= cut - embargo).to_numpy(), (starts >= cut).to_numpy()


class AdvancedEnergyCalibrator(EnergyCalibrator):
    methods = METHODS + EXTRA_METHODS

    def fit(self, meta_records, calibration_records):
        self.options = self.cfg.get("calibration", {})
        meta = meta_records[
            meta_records.condition.eq("empirical")
            | meta_records.augmentation
            | meta_records.track.eq("controlled")
        ].copy()
        self.tuning_metadata = self._tune(meta)
        super().fit(meta_records, calibration_records)
        self.fit_metadata.update(
            tuning=self.tuning_metadata,
            bias_crossfit=self.bias_metadata,
            working_model="conditional donor variance; PSD temporal AR(1) plus persistent rank-one component",
            local_weighting="static Gaussian covariate weights with query mass; heuristic adaptation, not a replication of LCP or KOWCPI",
            bootstrap="source/unit-balanced circular moving blocks inside one sampled meta residual path per draw",
        )
        return self

    def _tune(self, meta):
        columns = sorted(
            c for c in meta if c.startswith("f_") and not c.startswith("f_conditional_")
        )
        train, valid = meta_partition(meta, self.cfg)
        minimum = self.options.get("minimum_tuning_units", 15)
        if (
            meta.loc[train, "episode_id"].nunique() < minimum
            or meta.loc[valid, "episode_id"].nunique() < 5
        ):
            return dict(
                status="default_insufficient_temporal_meta",
                fit_units=int(meta.loc[train, "episode_id"].nunique()),
                validation_units=int(meta.loc[valid, "episode_id"].nunique()),
            )
        grid = self.options.get(
            "head_grid", [dict(n_estimators=100, max_depth=2, reg_lambda=10)]
        )
        c = meta.energy_scale_kwh.to_numpy()
        signed = (
            meta.energy_reference.to_numpy() - meta.energy_estimate.to_numpy()
        ) / c
        targets = [
            np.log(np.abs(signed) + 1e-3),
            np.log(meta.residual_rms.to_numpy() + 1e-3),
        ]
        losses = []
        for index, params in enumerate(grid):
            self.head_settings = params
            self.cqr_settings = params
            regression = 0.0
            for y in targets:
                head = self._head().fit(
                    meta.loc[train, columns],
                    y[train],
                    sample_weight=unit_weights(meta.loc[train]),
                )
                regression += np.average(
                    np.abs(head.predict(meta.loc[valid, columns]) - y[valid]),
                    weights=unit_weights(meta.loc[valid]),
                ) / max(float(np.std(y[train])), 0.1)
            pinball = 0.0
            for q in (self.cfg["alpha"] / 2, 1 - self.cfg["alpha"] / 2):
                head = self._head(objective="reg:quantileerror", quantile_alpha=q).fit(
                    meta.loc[train, columns],
                    signed[train],
                    sample_weight=unit_weights(meta.loc[train]),
                )
                pinball += mean_pinball_loss(
                    signed[valid],
                    head.predict(meta.loc[valid, columns]),
                    alpha=q,
                    sample_weight=unit_weights(meta.loc[valid]),
                )
            losses.append(
                dict(
                    params=params, regression=float(regression), pinball=float(pinball)
                )
            )
            publish_progress(
                phase="meta temporal tuning", completed=index + 1, total=len(grid)
            )
        self.head_settings = min(losses, key=lambda r: r["regression"])["params"]
        self.cqr_settings = min(losses, key=lambda r: r["pinball"])["params"]
        return dict(
            status="selected_on_embargoed_meta_only",
            trials=losses,
            head=self.head_settings,
            cqr=self.cqr_settings,
            fit_units=int(meta.loc[train, "episode_id"].nunique()),
            validation_units=int(meta.loc[valid, "episode_id"].nunique()),
        )

    def _fit_extra(self, meta, weights):
        self.conditional_columns = sorted(c for c in meta if c.startswith("f_"))
        self.random_columns = sorted(c for c in meta if c.startswith("r_"))
        self.conditional_heads = {}
        c = meta.energy_scale_kwh.to_numpy()
        signed = (
            meta.energy_reference.to_numpy() - meta.energy_estimate.to_numpy()
        ) / c
        valid = (meta.residual_adjacent_pairs >= 8) & np.isfinite(meta.residual_lag1)
        for name, columns in (
            ("full", self.conditional_columns),
            ("random", self.random_columns),
        ):
            x = meta[columns]
            sigma = self._head().fit(
                x, np.log(meta.residual_rms.to_numpy() + 1e-3), sample_weight=weights
            )
            risk = self._head().fit(
                x, np.log(np.abs(signed) + 1e-3), sample_weight=weights
            )
            rho = None
            if meta.loc[valid, "episode_id"].nunique() >= 20:
                rho = self._head().fit(
                    x.loc[valid],
                    np.arctanh(
                        meta.loc[valid, "residual_lag1"].to_numpy().clip(-0.95, 0.995)
                    ),
                    sample_weight=unit_weights(meta.loc[valid]),
                )
            self.conditional_heads[name] = (sigma, rho, risk)
        self.bias_head = self._head().fit(
            meta[self.conditional_columns], signed, sample_weight=weights
        )
        self._fit_bias_covariance(meta, signed)
        self.local_columns = self.columns["gap"] + [
            c
            for c in self.conditional_columns
            if c.startswith(("f_support_", "f_conditional_"))
        ]
        x = meta[self.local_columns].to_numpy(dtype=float)
        self.local_center = np.nanmedian(x, axis=0)
        self.local_center = np.nan_to_num(self.local_center)
        self.local_scale = np.nanstd(x, axis=0)
        self.local_scale = np.where(
            np.isfinite(self.local_scale) & (self.local_scale > 1e-6),
            self.local_scale,
            1,
        )
        self.bootstrap_paths = []
        for _unit, table in meta.groupby("episode_id"):
            paths = []
            for row in table.itertuples():
                path = np.asarray(json.loads(row.label_residual_path), dtype=float)
                offsets = np.asarray(json.loads(row.score_offsets))
                # Disjoint masks are split into contiguous observed-reference runs.
                for run in np.split(path, np.flatnonzero(np.diff(offsets) != 1) + 1):
                    if len(run):
                        paths.append(run)
            if paths:
                self.bootstrap_paths.append(paths)
        if not self.bootstrap_paths:
            raise ValueError("Residual bootstrap has no meta paths")
        self.bootstrap_cache = {}

    def _fit_bias_covariance(self, meta, signed):
        starts = pd.to_datetime(meta.window_start, utc=True)
        ends = pd.to_datetime(meta.window_end, utc=True)
        boundaries = sorted(starts.unique())
        oof = np.full(len(meta), np.nan)
        folds = []
        embargo = pd.Timedelta(self.cfg["frequency"]) * self.cfg["window_steps"]
        for fraction, end_fraction in ((0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
            cut = boundaries[min(len(boundaries) - 1, int(len(boundaries) * fraction))]
            upper = (
                boundaries[
                    min(len(boundaries) - 1, int(len(boundaries) * end_fraction))
                ]
                if end_fraction < 1
                else starts.max() + pd.Timedelta(days=1)
            )
            train = (ends <= cut - embargo).to_numpy()
            valid = ((starts >= cut) & (starts < upper)).to_numpy()
            if meta.loc[train, "episode_id"].nunique() < 10 or not valid.any():
                continue
            head = self._head().fit(
                meta.loc[train, self.conditional_columns],
                signed[train],
                sample_weight=unit_weights(meta.loc[train]),
            )
            oof[valid] = head.predict(meta.loc[valid, self.conditional_columns])
            folds.append(
                dict(
                    fit_units=int(meta.loc[train, "episode_id"].nunique()),
                    validation_units=int(meta.loc[valid, "episode_id"].nunique()),
                    fit_end=str(ends.loc[train].max()),
                    validation_start=str(starts.loc[valid].min()),
                )
            )
        ok = np.isfinite(oof)
        self.bias_metadata = dict(
            folds=folds,
            out_of_fold_units=int(meta.loc[ok, "episode_id"].nunique()),
            burnin_rows=int((~ok).sum()),
            fallback=meta.loc[ok, "episode_id"].nunique() < 15,
        )
        self.covariance_heads = None
        if self.bias_metadata["fallback"]:
            return
        sub = meta.loc[ok]
        variance, rho = [], []
        for text in sub.label_residual_path:
            path = np.asarray(json.loads(text))
            centered = path - path.mean()
            variance.append(float(np.mean(centered**2)))
        for row in sub.itertuples():
            path = np.asarray(json.loads(row.label_residual_path))
            path = path - path.mean()
            adjacent = np.diff(json.loads(row.score_offsets)) == 1
            a, b = path[:-1][adjacent], path[1:][adjacent]
            denominator = np.sqrt((a * a).sum() * (b * b).sum())
            rho.append(
                float(np.clip((a * b).sum() / denominator, 0, 0.995))
                if denominator > 1e-10 and adjacent.sum() >= 8
                else 0.0
            )
        variance, rho = np.asarray(variance), np.asarray(rho)
        factors = np.array(
            [aggregate_factor(json.loads(v), r) for v, r in zip(sub.score_offsets, rho)]
        )
        error = signed[ok] - oof[ok]
        persistent = np.maximum(error**2 - variance * factors, 1e-6)
        targets = (
            np.log(np.sqrt(np.maximum(variance, 1e-6))),
            np.arctanh(rho),
            np.log(np.sqrt(persistent)),
            np.log(np.abs(error) + 1e-3),
        )
        self.covariance_heads = [
            self._head().fit(
                sub[self.conditional_columns], y, sample_weight=unit_weights(sub)
            )
            for y in targets
        ]

    def _bootstrap_radius(self, offsets):
        offsets = tuple(offsets)
        if offsets not in self.bootstrap_cache:
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [self.seed, len(offsets), max(offsets) - min(offsets), 519]
                )
            )
            draws = self.options.get("bootstrap_draws", 300)
            block = self.options.get("residual_block_steps", 8)
            positions = np.array(offsets) - min(offsets)
            horizon = int(positions.max() + 1)
            means = []
            for _ in range(draws):
                paths = self.bootstrap_paths[
                    int(rng.integers(len(self.bootstrap_paths)))
                ]
                path = paths[int(rng.integers(len(paths)))]
                take = int(math.ceil(horizon / block))
                starts = rng.integers(len(path), size=take)
                sample = path[
                    ((starts[:, None] + np.arange(block)) % len(path)).ravel()
                ][:horizon]
                means.append(float(sample[positions].mean()))
            self.bootstrap_cache[offsets] = max(
                float(np.quantile(np.abs(means), 1 - self.cfg["alpha"])), 1e-3
            )
        return self.bootstrap_cache[offsets]

    def _extra_scales(self, frame):
        c = frame.energy_scale_kwh.to_numpy(dtype=float)
        geometry = [json.loads(v) for v in frame.score_offsets]
        result = {}
        for name, columns in (
            ("full", self.conditional_columns),
            ("random", self.random_columns),
        ):
            sigma, rho, risk = self.conditional_heads[name]
            s = np.maximum(
                np.exp(np.clip(sigma.predict(frame[columns]).astype(float), -20, 20)),
                1e-3,
            )
            r = (
                np.zeros(len(frame))
                if rho is None
                else np.tanh(rho.predict(frame[columns]).astype(float))
            )
            factors = np.array([aggregate_factor(g, v) for g, v in zip(geometry, r)])
            result["conditional_path" if name == "full" else "conditional_random"] = (
                c * s * np.sqrt(factors)
            )
            if name == "full":
                result["conditional_scalar"] = c * np.maximum(
                    np.exp(
                        np.clip(risk.predict(frame[columns]).astype(float), -20, 20)
                    ),
                    1e-3,
                )
        result["block_bootstrap"] = c * np.array(
            [self._bootstrap_radius(g) for g in geometry]
        )
        result["local_weighted"] = c
        if self.covariance_heads is None:
            covariance = result["conditional_path"]
            scalar = result["conditional_scalar"]
        else:
            sigma, rho, persistent, risk = self.covariance_heads
            x = frame[self.conditional_columns]
            s = np.exp(np.clip(sigma.predict(x).astype(float), -20, 20))
            r = np.tanh(rho.predict(x).astype(float)).clip(0, 0.995)
            p = np.exp(np.clip(persistent.predict(x).astype(float), -20, 20))
            factors = np.array([aggregate_factor(g, v) for g, v in zip(geometry, r)])
            covariance = c * np.sqrt(s * s * factors + p * p)
            scalar = c * np.maximum(
                np.exp(np.clip(risk.predict(x).astype(float), -20, 20)), 1e-3
            )
        result.update(
            covariance_zero=covariance, bias_covariance=covariance, bias_scalar=scalar
        )
        return result

    def center(self, frame, method):
        return (
            self.bias_head.predict(frame[self.conditional_columns]).astype(float)
            if method.startswith("bias_")
            else np.zeros(len(frame))
        )

    def _query_quantiles(self, frame, method, reference, rule):
        if method != "local_weighted":
            return super()._query_quantiles(frame, method, reference, rule)
        cal = self.calibration_frames[reference]

        def standardize(table):
            x = table[self.local_columns].to_numpy(dtype=float)
            return (
                np.where(np.isfinite(x), x, self.local_center) - self.local_center
            ) / self.local_scale

        xcal, query = standardize(cal), standardize(frame)
        scores = cal.energy_error_kwh.to_numpy() / cal.energy_scale_kwh.to_numpy()
        order = np.argsort(scores)
        sorted_scores = scores[order]
        bandwidth = self.options.get("local_bandwidth", 2.0)
        min_ess = self.options.get("local_minimum_ess", 30)
        q, fallback = [], []
        for x in query:
            distance = np.mean((xcal - x) ** 2, axis=1)
            weights = np.exp(-distance / (2 * bandwidth**2))
            ess = weights.sum() ** 2 / max(float((weights**2).sum()), 1e-12)
            threshold = (1 - self.cfg["alpha"]) * (weights.sum() + 1.0)
            index = np.searchsorted(np.cumsum(weights[order]), threshold)
            fail = ess < min_ess or index >= len(scores)
            q.append(rule["pooled"] if fail else sorted_scores[index])
            fallback.append(fail)
        return np.asarray(q), np.asarray(fallback, dtype=bool)


class CalibrationSuite:
    methods = AdvancedEnergyCalibrator.methods

    def __init__(self, cfg, seed=11):
        self.cfg, self.seed = cfg, seed

    def fit(self, meta_records, calibration_records):
        self.alphas = sorted(
            set([self.cfg["alpha"]] + self.cfg.get("calibration", {}).get("alphas", []))
        )
        self.levels = {}
        for alpha in self.alphas:
            settings = copy.deepcopy(self.cfg)
            settings["alpha"] = alpha
            self.levels[alpha] = AdvancedEnergyCalibrator(settings, self.seed).fit(
                meta_records, calibration_records
            )
        self.quantiles = self.levels[self.cfg["alpha"]].quantiles
        self.fit_metadata = {
            str(alpha): model.fit_metadata for alpha, model in self.levels.items()
        }
        return self

    def predict_interval(
        self,
        estimate,
        features,
        method="conditional_path",
        calibration_reference="empirical",
        alpha=None,
    ):
        return self.levels[
            self.cfg["alpha"] if alpha is None else alpha
        ].predict_interval(estimate, features, method, calibration_reference)

    def center(self, frame, method, alpha=None):
        return self.levels[self.cfg["alpha"] if alpha is None else alpha].center(
            frame, method
        )
