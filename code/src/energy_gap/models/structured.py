"""Retrospective seasonal state-space and nuclear-norm baselines."""

from threadpoolctl import threadpool_limits
import numpy as np
from energy_gap.models.classical import ClassicalImputer, preserve
from energy_gap.pipeline.progress import publish_progress


class KalmanImputer(ClassicalImputer):
    def fit(self, frame, samples=(), validation=()):
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        super().fit(frame)
        residual = (frame.to_numpy() - self.seasonal(frame.index)) / self.scale
        self.state_parameters, fallback = {}, []
        ratio = self.params.get("noise_ratio", 0.01)
        for j, name in enumerate(self.names):
            publish_progress(
                phase="Kalman robust noise moments",
                item=name,
                completed=j,
                total=len(self.names),
            )
            valid = np.isfinite(residual[:-1, j]) & np.isfinite(residual[1:, j])
            differences = np.diff(residual[:, j])[valid]
            if len(differences) < 32:
                fallback.append(name)
                continue
            mad = np.median(np.abs(differences - np.median(differences)))
            observation_variance = max(float((mad / 0.6744897501960817) ** 2 / 2), 1e-6)
            model = UnobservedComponents(
                residual[:, j], level=self.params.get("level", "local level")
            )
            noise = {
                "sigma2.irregular": observation_variance,
                "sigma2.level": max(observation_variance * ratio, 1e-8),
                "sigma2.trend": max(observation_variance * ratio * 0.01, 1e-10),
            }
            if not set(model.param_names).issubset(noise):
                raise ValueError("Unexpected state-space noise parameterization")
            self.state_parameters[j] = np.array([noise[n] for n in model.param_names])
        self.training_status = dict(
            source="statsmodels state-space smoothing with fit-only robust first-difference noise moments; no MLE",
            level=self.params.get("level"),
            noise_ratio=ratio,
            noise_estimator="MAD(first differences)/normal_consistency; observation variance divided by two; fixed positive floors",
            linear_fallback_meters=fallback,
            parameter_estimation="deterministic_moments",
            converged=None,
        )
        return self

    def impute(self, observed, timestamps, context=None):
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        seasonal = self.seasonal(timestamps)
        result = self.linear(observed)
        for j, params in self.state_parameters.items():
            if np.isfinite(observed[:, j]).all():
                continue
            residual = (observed[:, j] - seasonal[:, j]) / self.scale[j]
            model = UnobservedComponents(
                residual, level=self.params.get("level", "local level")
            )
            fitted = model.smooth(params)
            result[:, j] = seasonal[:, j] + self.scale[j] * fitted.smoothed_state[0]
        return preserve(observed, result)


class SoftImputeImputer(ClassicalImputer):
    def fit(self, frame, samples=(), validation=()):
        super().fit(frame)
        self.std = np.maximum(frame.std().to_numpy(dtype=float), 1.0)
        self.training_status = dict(
            source="Mazumder et al. SOFT-IMPUTE fixed-point soft-thresholded SVD; full rank",
            shrinkage=self.params.get("shrinkage", 0.05),
            max_iterations=int(self.params.get('softimpute_max_iterations',500)),
            tolerance=1e-4,
        )
        return self

    def impute(self, observed, timestamps, context=None):
        with threadpool_limits(limits=1, user_api="blas"):
            return self._impute(observed, timestamps)

    def _impute(self, observed, timestamps):
        seasonal = self.seasonal(timestamps)
        good = np.isfinite(observed)
        residual = np.where(good, (observed - seasonal) / self.std, 0.0)
        current = residual.copy()
        singular = np.linalg.svd(current, compute_uv=False)
        threshold = self.params.get("shrinkage", 0.05) * (
            singular[0] if len(singular) else 0.0
        )
        converged = False
        for iteration in range(int(self.params.get('softimpute_max_iterations',500))):
            filled = np.where(good, residual, current)
            u, s, vt = np.linalg.svd(filled, full_matrices=False)
            updated = (u * np.maximum(s - threshold, 0)) @ vt
            difference = np.linalg.norm((updated - current)[~good]) / max(
                np.linalg.norm(current[~good]), 1e-8
            )
            current = updated
            if difference <= 1e-4:
                converged = True
                break
        self.last_diagnostics = dict(
            iterations=iteration + 1, converged=converged, fallback=False
        )
        return preserve(observed, seasonal + current * self.std)
