"""Episode calibration using a power-error aggregation working model."""

from __future__ import annotations
import json
import math
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

METHODS = (
    "pooled_kwh",
    "pooled_scale",
    "gap_context",
    "support_group",
    "full_pooled",
    "random_graph",
    "cqr",
    "path_full",
    "path_gap",
    "path_iid",
    "path_random",
)


def corrected_quantile(values, alpha):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Conformal scores require finite calibration data")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    if rank > len(values):
        raise ValueError("Too few independent episodes for finite corrected quantile")
    return float(np.partition(values, rank - 1)[rank - 1])


def support_group(value, threshold=0.5):
    return (
        "unknown"
        if not np.isfinite(value)
        else ("low" if value < threshold else "high")
    )


@lru_cache(maxsize=2048)
def distance_counts(offsets):
    points = np.asarray(offsets, dtype=int)
    if not len(points) or len(np.unique(points)) != len(points):
        raise ValueError("Invalid observable score geometry")
    distances = np.abs(points[:, None] - points[None, :])
    return np.bincount(distances.ravel()).astype(float) / len(points) ** 2


def aggregate_factor(offsets, rho):
    """Second-moment factor of the mean over the actual (possibly disjoint) mask."""
    counts = distance_counts(tuple(offsets))
    rho = float(np.clip(rho, -0.95, 0.995))
    value = float(counts @ np.power(rho, np.arange(len(counts))))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Nonpositive aggregate second-moment scale")
    return value


class EnergyCalibrator:
    """Heads fit on meta only. AR(1) is an approximation, not a coverage theorem."""

    def __init__(self, cfg, seed=11):
        self.cfg, self.seed = cfg, seed

    methods = METHODS

    def _fit_extra(self, meta, weights):
        pass

    def _extra_scales(self, frame):
        return {}

    def center(self, frame, method):
        return np.zeros(len(frame))

    def _head(self, **extra):
        settings = dict(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            reg_lambda=10,
            min_child_weight=5,
        )
        settings.update(self.cfg.get("error_head", {}))
        settings.update(
            getattr(
                self,
                (
                    "cqr_settings"
                    if extra.get("objective") == "reg:quantileerror"
                    else "head_settings"
                ),
                {},
            )
        )
        return XGBRegressor(
            **settings,
            n_jobs=self.cfg["training"]["cpu_threads"],
            random_state=self.seed,
            tree_method="hist",
            **extra,
        )

    def fit(self, meta_records, calibration_records):
        if set(meta_records.split) != {"meta"} or set(calibration_records.split) != {
            "calibration"
        }:
            raise ValueError("Error-head fitting/calibration split leakage")
        if set(meta_records.episode_id) & set(calibration_records.episode_id):
            raise ValueError("Meta/calibration source overlap")
        self.columns = {
            "full": sorted(
                c
                for c in meta_records
                if c.startswith("f_") and not c.startswith("f_conditional_")
            ),
            "gap": sorted(
                c
                for c in meta_records
                if c.startswith("f_")
                and not c.startswith(
                    (
                        "f_support_",
                        "f_concurrent_",
                        "f_missing_rate",
                        "f_parent_",
                        "f_siblings_",
                        "f_topology_",
                        "f_conditional_",
                        "f_probe_",
                    )
                )
            ),
            "random": sorted(
                c
                for c in meta_records
                if c.startswith("r_") and not c.startswith("r_conditional_")
            ),
        }
        if any(
            "meter" in c or "target" in c
            for cols in self.columns.values()
            for c in cols
        ):
            raise ValueError("Meter ID may not enter an error head")
        meta = meta_records[
            meta_records.condition.eq("empirical")
            | meta_records.augmentation
            | meta_records.track.eq("controlled")
        ].copy()
        weights = (
            1 / meta.groupby("episode_id").episode_id.transform("size")
        ).to_numpy()
        c = meta.energy_scale_kwh.to_numpy(dtype=float)
        y = np.log(meta.energy_error_kwh.to_numpy() / c + 1e-3)
        self.heads, self.path_heads, self.rho_heads = {}, {}, {}
        self.fit_metadata = {
            "source_episodes": int(meta.episode_id.nunique()),
            "meta_instances": len(meta),
            "source_weight_policy": "total one per source, including interventions and augmentations",
        }
        for name, columns in self.columns.items():
            x = meta[columns].astype(float)
            self.heads[name] = self._head().fit(x, y, sample_weight=weights)
            self.path_heads[name] = self._head().fit(
                x, np.log(meta.residual_rms.to_numpy() + 1e-3), sample_weight=weights
            )
            valid = (meta.residual_adjacent_pairs >= 8) & np.isfinite(
                meta.residual_lag1
            )
            if meta.loc[valid, "episode_id"].nunique() >= 20:
                sub = meta.loc[valid]
                sw = (
                    1 / sub.groupby("episode_id").episode_id.transform("size")
                ).to_numpy()
                target = np.arctanh(sub.residual_lag1.to_numpy().clip(-0.95, 0.995))
                self.rho_heads[name] = self._head().fit(
                    sub[columns].astype(float), target, sample_weight=sw
                )
            else:
                self.rho_heads[name] = None
        self.fit_metadata["dependence_label_sources"] = int(
            meta.loc[meta.residual_adjacent_pairs >= 8, "episode_id"].nunique()
        )
        self.fit_metadata["rho_fallback"] = {
            name: head is None for name, head in self.rho_heads.items()
        }
        signed = (
            meta.energy_reference.to_numpy() - meta.energy_estimate.to_numpy()
        ) / c
        self.cqr = [
            self._head(objective="reg:quantileerror", quantile_alpha=q).fit(
                meta[self.columns["full"]].astype(float), signed, sample_weight=weights
            )
            for q in (self.cfg["alpha"] / 2, 1 - self.cfg["alpha"] / 2)
        ]
        self._fit_extra(meta, weights)
        self.quantiles = {}
        self.calibration_frames = {}
        for reference in ("empirical", "canonical-support-block", "controlled"):
            if reference == "controlled":
                cal = calibration_records[
                    calibration_records.track.eq("controlled")
                    & calibration_records.calibration_selected
                ].copy()
            else:
                cal = calibration_records[
                    calibration_records.track.eq("empirical")
                    & calibration_records.condition.eq(reference)
                ].copy()
            if cal.empty:
                continue
            if not cal.episode_id.is_unique:
                raise ValueError(
                    "Calibration requires ONE scenario per source episode in each track"
                )
            self.calibration_frames[reference] = cal
            scales = self._scales(cal)
            for method in self.methods:
                if self._is_cqr(method):
                    low, high = self._cqr_bounds(cal, method)
                    signed = (
                        cal.energy_reference.to_numpy() - cal.energy_estimate.to_numpy()
                    ) / cal.energy_scale_kwh.to_numpy()
                    score = np.maximum.reduce(
                        [low - signed, signed - high, np.zeros(len(cal))]
                    )
                else:
                    error = (
                        cal.energy_reference.to_numpy()
                        - cal.energy_estimate.to_numpy()
                        - cal.energy_scale_kwh.to_numpy() * self.center(cal, method)
                    )
                    score = np.abs(error) / scales[method]
                pooled = corrected_quantile(score, self.cfg["alpha"])
                groups = {}
                if method in ("support_group", "random_graph"):
                    feature = (
                        "r_support_mean"
                        if method == "random_graph"
                        else "f_support_mean"
                    )
                    labels = cal[feature].map(
                        lambda x: support_group(x, self.cfg["support_threshold"])
                    )
                    for group in ("low", "high"):
                        subset = labels.eq(group).to_numpy()
                        if subset.sum() >= self.cfg["min_group_episodes"]:
                            groups[group] = corrected_quantile(
                                score[subset], self.cfg["alpha"]
                            )
                self.quantiles[(reference, method)] = dict(
                    pooled=pooled,
                    groups=groups,
                    calibration_episodes=len(cal),
                    group_counts=cal.f_support_mean.map(
                        lambda x: support_group(x, self.cfg["support_threshold"])
                    )
                    .value_counts()
                    .to_dict(),
                )
            for method in (
                m
                for m in (
                    "path_full",
                    "cqr",
                    "conditional_path",
                    "bias_covariance",
                    "block_bootstrap",
                )
                if m in self.methods
            ):
                low, high, _ = self.predict_interval(
                    cal.energy_estimate, cal, method, reference
                )
                covered = int(
                    (
                        (cal.energy_reference.to_numpy() >= low)
                        & (cal.energy_reference.to_numpy() <= high)
                    ).sum()
                )
                rank = math.ceil((len(cal) + 1) * (1 - self.cfg["alpha"]))
                if covered < rank:
                    raise ValueError(
                        f"Numerical calibration-rank check failed: {reference}/{method}: {covered} < {rank}"
                    )
                self.fit_metadata.setdefault("calibration_rank_checks", {})[
                    reference + "/" + method
                ] = dict(n=len(cal), rank=rank, covered=covered)
        return self

    def _is_cqr(self, method):
        return method == "cqr"

    def _cqr_bounds(self, frame, method="cqr"):
        predictions = np.array(
            [h.predict(frame[self.columns["full"]].astype(float)) for h in self.cqr],
            dtype=np.float64,
        )
        return predictions.min(0), predictions.max(0)

    def _scales(self, frame):
        columns = [
            c
            for c in frame
            if c.startswith(("f_", "r_"))
            or c in ("score_offsets", "energy_scale_kwh", "scored_points")
        ]
        key = hashlib.sha256(
            pd.util.hash_pandas_object(frame[columns], index=False).to_numpy().tobytes()
        ).hexdigest()
        if getattr(self, "_scale_cache_key", None) != key:
            self._scale_cache_value = self._compute_scales(frame)
            self._scale_cache_key = key
        return self._scale_cache_value

    def _compute_scales(self, frame):
        c = frame.energy_scale_kwh.to_numpy(dtype=float)
        if not np.isfinite(c).all() or (c <= 0).any():
            raise ValueError("Invalid energy scale")
        risk = {
            name: np.maximum(
                np.exp(
                    np.clip(
                        head.predict(frame[self.columns[name]].astype(float)), -20, 20
                    )
                ),
                1e-3,
            )
            for name, head in self.heads.items()
        }
        scales = dict(
            pooled_kwh=np.ones(len(frame)),
            pooled_scale=c,
            gap_context=c * risk["gap"],
            support_group=c * risk["full"],
            full_pooled=c * risk["full"],
            random_graph=c * risk["random"],
        )
        geometry = [json.loads(v) for v in frame.score_offsets]
        for name in ("full", "gap", "random"):
            sigma = np.maximum(
                np.exp(
                    np.clip(
                        self.path_heads[name].predict(
                            frame[self.columns[name]].astype(float)
                        ),
                        -20,
                        20,
                    )
                ),
                1e-3,
            )
            head = self.rho_heads[name]
            rho = (
                np.zeros(len(frame))
                if head is None
                else np.tanh(head.predict(frame[self.columns[name]].astype(float)))
            )
            factors = np.array([aggregate_factor(g, r) for g, r in zip(geometry, rho)])
            scales["path_" + name] = c * sigma * np.sqrt(factors)
            if name == "full":
                scales["path_iid"] = c * sigma / np.sqrt(frame.scored_points.to_numpy())
        scales.update(self._extra_scales(frame))
        return scales

    def _query_quantiles(self, frame, method, reference, rule):
        feature = "r_support_mean" if method == "random_graph" else "f_support_mean"
        labels = frame[feature].map(
            lambda x: support_group(x, self.cfg["support_threshold"])
        )
        fallback = np.array(
            [
                method in ("support_group", "random_graph") and g not in rule["groups"]
                for g in labels
            ]
        )
        return (
            np.array([rule["groups"].get(g, rule["pooled"]) for g in labels]),
            fallback,
        )

    def predict_interval(
        self,
        energy_estimate,
        observable_features,
        method="path_full",
        calibration_reference="empirical",
    ):
        frame = (
            pd.DataFrame([observable_features])
            if isinstance(observable_features, dict)
            else pd.DataFrame(observable_features)
        )
        rule = self.quantiles[(calibration_reference, method)]
        estimate = np.broadcast_to(
            np.asarray(energy_estimate, dtype=float), (len(frame),)
        )
        fallback = np.zeros(len(frame), dtype=bool)
        if self._is_cqr(method):
            low, high = self._cqr_bounds(frame, method)
            c = frame.energy_scale_kwh.to_numpy()
            lower, upper = estimate + c * (low - rule["pooled"]), estimate + c * (
                high + rule["pooled"]
            )
        else:
            scales = self._scales(frame)[method]
            q, fallback = self._query_quantiles(
                frame, method, calibration_reference, rule
            )
            radius = scales * q
            adjusted = estimate + frame.energy_scale_kwh.to_numpy() * self.center(
                frame, method
            )
            lower, upper = adjusted - radius, adjusted + radius
        # Float32 tree outputs must not round a corrected-quantile boundary inward.
        tolerance = (
            8
            * np.finfo(float).eps
            * np.maximum.reduce(
                [
                    np.abs(estimate),
                    np.abs(lower),
                    np.abs(upper),
                    frame.energy_scale_kwh.to_numpy(dtype=float),
                ]
            )
        )
        lower, upper = lower - tolerance, upper + tolerance
        if (
            not np.isfinite(lower).all()
            or not np.isfinite(upper).all()
            or (lower > upper).any()
        ):
            raise ValueError("Invalid prediction interval")
        return lower, upper, fallback
