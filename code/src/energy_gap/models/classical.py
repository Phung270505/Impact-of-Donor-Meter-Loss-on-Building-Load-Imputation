from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from energy_gap.pipeline.progress import publish_progress

from energy_gap.models.registry import DETERMINISTIC as DETERMINISTIC, REGISTRY

MODELS = tuple(REGISTRY)


def preserve(observed, reconstructed):
    result = np.asarray(reconstructed, dtype=float)
    if result.shape != observed.shape or not np.isfinite(result).all():
        raise ValueError("Imputer returned nonfinite values or wrong shape")
    return np.where(np.isfinite(observed), observed, result)


def validation_metrics(model, validation):
    """Equal weight per masked meter/window for both development objectives."""
    energy, power = [], []
    import itertools

    stream = iter(validation)
    seen = 0
    while True:
        group = list(
            itertools.islice(
                stream,
                model.params.get("inference_batch_size", 8)
                if hasattr(model, "impute_batch")
                else 1,
            )
        )
        if not group:
            break
        predictions = (
            model.impute_batch([item[0] for item in group])
            if hasattr(model, "impute_batch")
            else [model.impute(group[0][0], group[0][3])]
        )
        for (obs, truth, hidden, dates), p in zip(group, predictions):
            seen += 1
            publish_progress(
                phase="internal validation", completed=seen, total=len(validation)
            )
            for j in np.flatnonzero(hidden.any(0)):
                score = hidden[:, j]
                residual = (p[score, j] - truth[score, j]) / model.scale[j]
                energy.append(
                    abs(float((p[score, j] - truth[score, j]).sum()))
                    / (score.sum() * model.scale[j])
                )
                power.append(float(np.abs(residual).mean()))
    if not energy:
        raise ValueError("No internal validation targets")
    return dict(energy=float(np.mean(energy)), power=float(np.mean(power)))


def validation_energy(model, validation):
    return validation_metrics(model, validation)['energy']


def validation_loss(model, validation):
    metric = model.params.get('selection_metric', 'power')
    if metric not in ('power', 'energy'):
        raise ValueError('Unknown validation selection metric')
    return validation_metrics(model, validation)[metric]


class ClassicalImputer:
    """Per-meter residual regression, anchored to the observable linear bridge.

    The old global model used one ordinal target index with common coefficients.
    This revision fits independent target regressions, standardized on fit only.
    """

    def __init__(self, name, seed=11, **params):
        self.name, self.seed, self.params = name, seed, params

    def fit(self, frame, samples=(), validation=()):
        self.names = list(frame.columns)
        self.scale = np.maximum(frame.abs().mean().to_numpy(dtype=float), 1)
        self.center = frame.mean().to_numpy(dtype=float)
        if not np.isfinite(self.scale).all() or not np.isfinite(self.center).all():
            raise ValueError("Invalid training scale")
        self.timezone = self.params.get("timezone", "Europe/Berlin")
        local = frame.index.tz_convert(self.timezone)
        key = local.dayofweek * 1440 + local.hour * 60 + local.minute
        self.profile = frame.groupby(key).median()
        self.alpha, self.residual_weight = 0.5, 1.0
        if self.name == "seasonal_blend":
            grid = self.params.get("seasonal_blend_weights", np.linspace(0, 1, 11))
            losses = []
            for a in grid:
                self.alpha = float(a)
                losses.append(validation_loss(self, validation))
            self.alpha = float(grid[int(np.argmin(losses))])
        if self.name in ("ridge", "xgboost", "extratrees"):
            graph = self.params.pop("support_graph", None)
            if graph is None:
                raise ValueError("Residual models require the fit-only support graph")
            self.neighbors = [np.flatnonzero(w > 0) for w in graph.weights]
            rows = [[] for _ in self.names]
            labels = [[] for _ in self.names]
            rng = np.random.default_rng(self.seed)
            for number, (obs, truth, hidden, dates) in enumerate(samples):
                publish_progress(
                    phase="per-meter residual features",
                    completed=number,
                    total=len(samples),
                )
                temporal = self.linear(obs)
                seasonal = self.seasonal(dates)
                for j in np.flatnonzero(hidden.any(0)):
                    positions = np.flatnonzero(hidden[:, j])
                    if len(positions) > 256:
                        positions = rng.choice(positions, 256, replace=False)
                    rows[j].append(
                        self.features(obs, dates, positions, j, temporal, seasonal)
                    )
                    labels[j].append(
                        (
                            truth[positions, j]
                            - (
                                0
                                if self.name == "extratrees"
                                else temporal[positions, j]
                            )
                        )
                        / self.scale[j]
                    )
            self.estimators, self.fit_counts, fallback = {}, {}, []
            for j in range(len(self.names)):
                count = sum(len(v) for v in labels[j])
                self.fit_counts[self.names[j]] = count
                if count < self.params.get("min_target_labels", 64) or not len(
                    self.neighbors[j]
                ):
                    fallback.append(self.names[j])
                    continue
                x, y = np.concatenate(rows[j]), np.concatenate(labels[j])
                cap = self.params.get("max_target_labels", 12000)
                if len(y) > cap:
                    take = rng.choice(len(y), cap, replace=False)
                    x, y = x[take], y[take]
                estimator = (
                    make_pipeline(
                        StandardScaler(), Ridge(alpha=self.params.get("alpha", 1))
                    )
                    if self.name == "ridge"
                    else XGBRegressor(
                        n_estimators=self.params.get("trees", 200),
                        max_depth=self.params.get("depth", 3),
                        learning_rate=self.params.get("xgboost_learning_rate", 0.05),
                        reg_lambda=10,
                        subsample=0.9,
                        tree_method="hist",
                        random_state=self.seed,
                        n_jobs=self.params.get("cpu_threads", 6),
                    )
                )
                if self.name == "extratrees":
                    estimator = ExtraTreesRegressor(
                        n_estimators=self.params.get("trees", 200),
                        min_samples_leaf=self.params.get("min_leaf", 2),
                        random_state=self.seed,
                        n_jobs=self.params.get("cpu_threads", 6),
                    )
                estimator.fit(x, y)
                self.estimators[j] = estimator
                publish_progress(
                    phase="fit target regressors",
                    item=self.names[j],
                    completed=j + 1,
                    total=len(self.names),
                )
            grid = (
                [1]
                if self.name == "extratrees"
                else self.params.get("residual_blend_weights", [0, 0.25, 0.5, 0.75, 1])
            )
            losses = []
            for weight in grid:
                self.residual_weight = float(weight)
                losses.append(validation_loss(self, validation))
            self.residual_weight = float(grid[int(np.argmin(losses))])
            self.training_status = dict(
                implementation="per_meter_standardized_residual_v2",
                target_label_counts=self.fit_counts,
                linear_fallback_meters=fallback,
                residual_weight=self.residual_weight,
                shrinkage_validation_losses=losses,
            )
        return self

    def seasonal(self, dates):
        local = dates.tz_convert(self.timezone)
        keys = local.dayofweek * 1440 + local.hour * 60 + local.minute
        p = self.profile.reindex(keys).to_numpy()
        return np.where(np.isfinite(p), p, self.center)

    def linear(self, obs):
        result = np.empty_like(obs, dtype=float)
        for j in range(obs.shape[1]):
            good = np.flatnonzero(np.isfinite(obs[:, j]))
            result[:, j] = (
                np.interp(np.arange(len(obs)), good, obs[good, j])
                if len(good)
                else self.center[j]
            )
        return result

    def features(self, obs, dates, positions, target, temporal=None, seasonal=None):
        temporal = self.linear(obs) if temporal is None else temporal
        seasonal = self.seasonal(dates) if seasonal is None else seasonal
        j = target
        neighbors = self.neighbors[j]
        local = dates.tz_convert(self.timezone)
        donor = obs[np.ix_(positions, neighbors)]
        donor_bridge = seasonal[np.ix_(positions, neighbors)]
        good = np.isfinite(donor)
        residual = np.where(good, (donor - donor_bridge) / self.scale[neighbors], 0.0)
        return np.c_[
            residual,
            good.astype(float),
            temporal[positions, j] / self.scale[j],
            (seasonal[positions, j] - temporal[positions, j]) / self.scale[j],
            np.sin(2 * np.pi * local.hour[positions] / 24),
            np.cos(2 * np.pi * local.hour[positions] / 24),
            local.dayofweek[positions] / 6,
            np.full(
                len(positions),
                (
                    np.nanstd(obs[:, j]) / self.scale[j]
                    if np.isfinite(obs[:, j]).any()
                    else 0.0
                ),
            ),
        ].astype("float32")

    def prepare_context(self, observed):
        return None

    def impute(self, observed, timestamps, context=None):
        obs = np.asarray(observed, dtype=float)
        temporal = self.linear(obs)
        if self.name == "linear":
            prediction = temporal
        elif self.name == "seasonal":
            prediction = self.seasonal(timestamps)
        elif self.name == "seasonal_blend":
            prediction = self.alpha * temporal + (1 - self.alpha) * self.seasonal(
                timestamps
            )
        else:
            prediction = temporal.copy()
            if self.residual_weight:
                seasonal = self.seasonal(timestamps)
                for j, estimator in self.estimators.items():
                    positions = np.flatnonzero(~np.isfinite(obs[:, j]))
                    if not len(positions):
                        continue
                    x = self.features(obs, timestamps, positions, j, temporal, seasonal)
                    correction = (
                        estimator.predict(x) * self.scale[j] * self.residual_weight
                    )
                    available = np.isfinite(
                        obs[np.ix_(positions, self.neighbors[j])]
                    ).any(1)
                    if self.name == "extratrees":
                        prediction[positions, j] = correction
                    else:
                        prediction[positions, j] += np.where(available, correction, 0.0)
        return preserve(obs, prediction)


def make_model(name, seed, cfg, **params):
    from energy_gap.models.registry import create_model

    return create_model(name, seed, cfg, **params)
