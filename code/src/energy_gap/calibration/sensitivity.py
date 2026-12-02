"""V4: identical point predictions, observable sensitivity and split CQR."""

import copy
import numpy as np
from sklearn.metrics import mean_pinball_loss
from energy_gap.calibration.advanced import (
    AdvancedEnergyCalibrator,
    CalibrationSuite,
    unit_weights,
    meta_partition,
)
from energy_gap.calibration.conformal import corrected_quantile
from energy_gap.pipeline.progress import publish_progress

NEW_METHODS = (
    "cqr_gap",
    "cqr_conditional",
    "sensitivity_cqr",
    "sensitivity_one",
    "sensitivity_no_availability",
    "sensitivity_random",
    "sensitivity_matched",
)
MAIN_METHODS = (
    "pooled_scale",
    "cqr_gap",
    "cqr",
    "cqr_conditional",
    "path_full",
    "conditional_path",
    "block_bootstrap",
    "local_weighted",
    "sensitivity_cqr",
)


class SensitivityEnergyCalibrator(AdvancedEnergyCalibrator):
    methods = AdvancedEnergyCalibrator.methods + NEW_METHODS

    def _is_cqr(self, method):
        return method == "cqr" or method in NEW_METHODS

    def _fit_extra(self, meta, weights):
        self.cqr_settings = getattr(self, "cqr_settings", dict(self.cfg["error_head"]))
        super()._fit_extra(meta, weights)
        base = self.columns["full"]
        sensitivity = sorted(c for c in meta if c.startswith("s_"))
        if len(sensitivity) != 6:
            raise ValueError("V4 requires all six observable sensitivity features")
        self.variant_columns = {
            "cqr_gap": self.columns["gap"],
            "cqr_conditional": self.conditional_columns,
            "sensitivity_cqr": base + sensitivity,
            "sensitivity_one": base + ["s_one"],
            "sensitivity_no_availability": self.columns["gap"] + sensitivity,
            "sensitivity_random": base + sorted(c for c in meta if c.startswith("sr_")),
            "sensitivity_matched": base + sensitivity,
        }
        signed = (
            meta.energy_reference.to_numpy() - meta.energy_estimate.to_numpy()
        ) / meta.energy_scale_kwh.to_numpy()
        train, valid = meta_partition(meta, self.cfg)
        self.variant_heads, self.variant_tuning = {}, {}
        for method, columns in self.variant_columns.items():
            eligible = np.ones(len(meta), dtype=bool)
            if method in ("sensitivity_random", "sensitivity_matched"):
                eligible &= meta.probe_random_feasible.to_numpy(dtype=bool)
            # Constant probe columns add no information; expose degeneration explicitly.
            columns = [
                c
                for c in columns
                if c not in sensitivity or meta[c].nunique(dropna=True) > 1
            ]
            self.variant_columns[method] = columns
            if eligible.sum() < 10:
                self.variant_heads[method] = None
                self.variant_tuning[method] = dict(
                    status="fallback_insufficient_meta", eligible=int(eligible.sum())
                )
                continue
            losses = []
            for params in self.options.get("head_grid", [self.cqr_settings]):
                loss = 0.0
                if (
                    meta.loc[train & eligible, "episode_id"].nunique()
                    < self.options.get("minimum_tuning_units", 15)
                    or meta.loc[valid & eligible, "episode_id"].nunique() < 5
                ):
                    break
                previous = self.cqr_settings
                self.cqr_settings = params
                for q in (self.cfg["alpha"] / 2, 1 - self.cfg["alpha"] / 2):
                    head = self._head(
                        objective="reg:quantileerror", quantile_alpha=q
                    ).fit(
                        meta.loc[train & eligible, columns],
                        signed[train & eligible],
                        sample_weight=unit_weights(meta.loc[train & eligible]),
                    )
                    loss += mean_pinball_loss(
                        signed[valid & eligible],
                        head.predict(meta.loc[valid & eligible, columns]),
                        alpha=q,
                        sample_weight=unit_weights(meta.loc[valid & eligible]),
                    )
                self.cqr_settings = previous
                losses.append(dict(params=params, pinball=float(loss)))
            chosen = (
                min(losses, key=lambda x: x["pinball"])["params"]
                if losses
                else dict(self.cfg["error_head"])
            )
            previous = self.cqr_settings
            self.cqr_settings = chosen
            self.variant_heads[method] = [
                self._head(objective="reg:quantileerror", quantile_alpha=q).fit(
                    meta.loc[eligible, columns],
                    signed[eligible],
                    sample_weight=unit_weights(meta.loc[eligible]),
                )
                for q in (self.cfg["alpha"] / 2, 1 - self.cfg["alpha"] / 2)
            ]
            self.cqr_settings = previous
            self.variant_tuning[method] = dict(
                status="selected_on_embargoed_meta_only"
                if losses
                else "default_insufficient_temporal_meta",
                trials=losses,
                selected=chosen,
                features=columns,
                eligible_sources=int(meta.loc[eligible, "episode_id"].nunique()),
            )
            publish_progress(phase="V4 CQR heads", item=method)
        self.median_head = self._head(
            objective="reg:quantileerror", quantile_alpha=0.5
        ).fit(meta[base], signed, sample_weight=weights)

    def _cqr_bounds(self, frame, method="cqr"):
        if method == "cqr" or self.variant_heads.get(method) is None:
            return super()._cqr_bounds(frame)
        values = np.asarray(
            [
                h.predict(frame[self.variant_columns[method]])
                for h in self.variant_heads[method]
            ],
            dtype=float,
        )
        if method in ("sensitivity_random", "sensitivity_matched"):
            good = frame.probe_random_feasible.to_numpy(dtype=bool)
            lo, hi = super()._cqr_bounds(frame)
            values[:, ~good] = np.array([lo, hi])[:, ~good]
        return values.min(0), values.max(0)

    def fit(self, meta_records, calibration_records):
        # Supplemental targets never become extra independent calibration scores.
        calibration_records = calibration_records[
            calibration_records.calibration_selected
        ].copy()
        super().fit(meta_records, calibration_records)
        self.random_rules_available = {}
        for reference, cal in self.calibration_frames.items():
            subset = cal[cal.probe_random_feasible.astype(bool)]
            enough = (
                len(subset) >= int(np.ceil(1 / self.cfg["alpha"]) - 1)
                and self.variant_heads["sensitivity_random"] is not None
            )
            self.random_rules_available[reference] = enough
            for method in ("sensitivity_random", "sensitivity_matched"):
                if enough:
                    lo, hi = self._cqr_bounds(subset, method)
                    residual = (
                        subset.energy_reference - subset.energy_estimate
                    ) / subset.energy_scale_kwh
                    score = np.maximum.reduce(
                        [lo - residual, residual - hi, np.zeros(len(subset))]
                    )
                    self.quantiles[(reference, method)]["pooled"] = corrected_quantile(
                        score, self.cfg["alpha"]
                    )
                self.quantiles[(reference, method)]["matched_calibration_sources"] = (
                    len(subset)
                )
        self.fit_metadata["sensitivity"] = dict(
            recipe="top1/top-half/all currently observed fit-graph donors; frozen original-window normalization",
            variant_tuning=self.variant_tuning,
            random_rules_available=self.random_rules_available,
            reference_access="meta labels for quantile heads; calibration labels for corrected quantile; no test labels",
        )
        return self

    def predict_interval(
        self,
        energy_estimate,
        observable_features,
        method="sensitivity_cqr",
        calibration_reference="empirical",
    ):
        lo, hi, fallback = super().predict_interval(
            energy_estimate, observable_features, method, calibration_reference
        )
        if method in ("sensitivity_random", "sensitivity_matched"):
            good = (
                observable_features.probe_random_feasible.to_numpy(dtype=bool)
                & self.random_rules_available[calibration_reference]
            )
            base_lo, base_hi, _ = super().predict_interval(
                energy_estimate, observable_features, "cqr", calibration_reference
            )
            lo, hi, fallback = (
                np.where(good, lo, base_lo),
                np.where(good, hi, base_hi),
                ~good,
            )
        return lo, hi, fallback

    def median(self, features):
        return (
            features.energy_estimate.to_numpy()
            + features.energy_scale_kwh.to_numpy()
            * self.median_head.predict(features[self.columns["full"]])
        )


class SensitivityCalibrationSuite(CalibrationSuite):
    methods = SensitivityEnergyCalibrator.methods

    def fit(self, meta_records, calibration_records):
        self.alphas = sorted(
            set([self.cfg["alpha"]] + self.cfg.get("calibration", {}).get("alphas", []))
        )
        self.levels = {}
        for alpha in self.alphas:
            settings = copy.deepcopy(self.cfg)
            settings["alpha"] = alpha
            self.levels[alpha] = SensitivityEnergyCalibrator(settings, self.seed).fit(
                meta_records, calibration_records
            )
        self.quantiles = self.levels[self.cfg["alpha"]].quantiles
        self.fit_metadata = {str(a): m.fit_metadata for a, m in self.levels.items()}
        return self

    def median(self, features):
        return self.levels[self.cfg["alpha"]].median(features)
