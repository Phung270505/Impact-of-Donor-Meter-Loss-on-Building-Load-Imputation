from __future__ import annotations
import numpy as np
from energy_gap.common import registry


class SupportGraph:
    def fit(self, frame, timezone, top_k=10, min_pairs=1000, covariance_ridge=0.05):
        self.names = list(frame.columns)
        self.timezone = timezone
        self.scale = np.maximum(frame.abs().mean().to_numpy(dtype=float), 1.0)
        if not np.isfinite(self.scale).all():
            raise ValueError("Training channel without any observed values")
        local = frame.index.tz_convert(timezone)
        key = local.dayofweek * 1440 + local.hour * 60 + local.minute
        profile = frame.groupby(key).transform("median")
        residual = frame - profile
        corr = residual.corr(method="spearman", min_periods=min_pairs).to_numpy()
        self.weights = np.zeros_like(corr)
        for i in range(len(corr)):
            ids = [
                j
                for j in np.argsort(-np.nan_to_num(np.abs(corr[i])))
                if j != i and np.isfinite(corr[i, j]) and abs(corr[i, j]) > 0
            ][:top_k]
            self.weights[i, ids] = np.abs(corr[i, ids])
        # Pairwise observed covariance can be indefinite. Project to PSD and
        # shrink before conditioning; never fill the reference matrix itself.
        covariance = (residual / self.scale).cov(min_periods=min_pairs).to_numpy()
        covariance = np.nan_to_num(covariance)
        covariance = (covariance + covariance.T) / 2
        values, vectors = np.linalg.eigh(covariance)
        covariance = (vectors * np.maximum(values, 1e-8)) @ vectors.T
        diagonal = np.diag(np.maximum(np.diag(covariance), 1e-8))
        self.covariance = 0.9 * covariance + 0.1 * diagonal
        self.covariance_ridge = float(covariance_ridge)
        self._conditional_cache = {}
        self.covariance_metadata = dict(
            observations=len(frame),
            min_pairs=min_pairs,
            estimator="pairwise directly observed seasonal residuals / fit-only scales; PSD projection and 10% diagonal shrinkage",
            minimum_eigenvalue=float(np.linalg.eigvalsh(self.covariance).min()),
        )
        return self

    def conditional_variance(self, target, available):
        """Noisy-donor Gaussian working variance; not a bound on actual MAE."""
        available = tuple(sorted(int(j) for j in available if j != target))
        key = (int(target), available)
        if key not in self._conditional_cache:
            c = self.covariance
            prior = max(float(c[target, target]), 1e-8)
            value = prior
            if available:
                ids = list(available)
                cross = c[target, ids]
                noise = self.covariance_ridge * np.maximum(np.diag(c)[ids], 1e-8)
                value -= float(
                    cross @ np.linalg.solve(c[np.ix_(ids, ids)] + np.diag(noise), cross)
                )
            if value < -1e-7 * max(1, prior) or value > prior * (1 + 1e-7):
                raise ValueError("Conditional covariance violated PSD bounds")
            self._conditional_cache[key] = float(np.clip(value / prior, 0, 1))
        return self._conditional_cache[key]

    def randomize(self, seed=11):
        rng = np.random.default_rng(seed)
        w = self.weights.copy()
        for i, row in enumerate(w):
            values = row[row > 0].copy()
            w[i] = 0
            ids = rng.choice(
                np.delete(np.arange(len(row)), i), size=len(values), replace=False
            )
            w[i, ids] = values
        self.weights = w
        self._conditional_cache = {}
        return self

    def features(self, observed, score, target, timestamps, cfg):
        # This interface receives only the actually observable matrix and target mask.
        good = np.isfinite(observed)
        gap = np.flatnonzero(score)
        if not len(gap):
            raise ValueError("Empty scoring region")
        a, b = gap.min(), gap.max() + 1
        w = self.weights[target]
        support = good[gap] @ w / w.sum() if w.sum() else np.full(len(gap), np.nan)
        valid_target = np.flatnonzero(good[:, target])
        before = valid_target[valid_target < a]
        after = valid_target[valid_target >= b]
        context = observed[good[:, target], target] / self.scale[target]
        local = timestamps[a].tz_convert(self.timezone)
        reg = registry(cfg)
        parent = reg.get("parents", {}).get(self.names[target])
        parent_index = self.names.index(parent) if parent in self.names else None
        siblings = [
            self.names.index(m)
            for m, p in reg.get("parents", {}).items()
            if p == parent
            and parent is not None
            and m in self.names
            and m != self.names[target]
        ]
        missing = (~good[gap]).sum(axis=1)
        neighbors = np.flatnonzero(w > 0)
        conditional = np.full(len(gap), np.nan)
        if len(neighbors):
            states, inverse = np.unique(
                good[np.ix_(gap, neighbors)], axis=0, return_inverse=True
            )
            ratios = [
                self.conditional_variance(target, neighbors[state]) for state in states
            ]
            conditional = np.asarray(ratios)[inverse]
        result = {
            "gap_steps": len(gap),
            "gap_span": int(b - a),
            "gap_fraction": len(gap) / len(observed),
            "missing_rate": float((~good).mean()),
            "concurrent_missing_mean": float(missing.mean() / len(self.names)),
            "concurrent_missing_max": float(missing.max() / len(self.names)),
            "support_mean": (
                float(np.nanmean(support)) if np.isfinite(support).any() else np.nan
            ),
            "support_min": (
                float(np.nanmin(support)) if np.isfinite(support).any() else np.nan
            ),
            "support_zero_fraction": (
                float((support == 0).mean()) if w.sum() else np.nan
            ),
            "support_unknown": float(w.sum() == 0),
            "before_distance": (
                float(a - before[-1]) if len(before) else float(len(observed))
            ),
            "after_distance": (
                float(after[0] - b + 1) if len(after) else float(len(observed))
            ),
            "context_mean": float(context.mean()) if len(context) else np.nan,
            "context_std": float(context.std()) if len(context) else np.nan,
            "hour_sin": float(np.sin(local.hour * 2 * np.pi / 24)),
            "hour_cos": float(np.cos(local.hour * 2 * np.pi / 24)),
            "weekend": float(local.dayofweek >= 5),
            "season_sin": float(np.sin(local.month * 2 * np.pi / 12)),
            "season_cos": float(np.cos(local.month * 2 * np.pi / 12)),
            "parent_available": (
                float(good[gap, parent_index].mean())
                if parent_index is not None
                else np.nan
            ),
            "siblings_available": (
                float(good[np.ix_(gap, siblings)].mean()) if siblings else np.nan
            ),
            "topology_unknown": float(parent_index is None and not siblings),
        }
        result.update(
            conditional_variance_mean=(
                float(np.nanmean(conditional)) if len(neighbors) else np.nan
            ),
            conditional_variance_max=(
                float(np.nanmax(conditional)) if len(neighbors) else np.nan
            ),
            conditional_gain_mean=(
                float(np.nanmean(1 - conditional)) if len(neighbors) else np.nan
            ),
            conditional_unknown=float(not len(neighbors)),
        )
        return result
