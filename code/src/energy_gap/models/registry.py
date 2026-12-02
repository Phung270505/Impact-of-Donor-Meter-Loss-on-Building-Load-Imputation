"""Point-model capabilities and development-only search spaces."""

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class ModelSpec:
    kind: str
    stochastic: bool = False
    uses_support: bool = False
    univariate: bool = False


REGISTRY = {
    "linear": ModelSpec("temporal", univariate=True),
    "seasonal": ModelSpec("temporal", univariate=True),
    "seasonal_blend": ModelSpec("temporal", univariate=True),
    "ridge": ModelSpec("regression", stochastic=True, uses_support=True),
    "xgboost": ModelSpec("regression", stochastic=True, uses_support=True),
    "extratrees": ModelSpec("regression", stochastic=True, uses_support=True),
    "kalman": ModelSpec("state_space", univariate=True),
    "softimpute": ModelSpec("low_rank"),
    "saits": ModelSpec("neural", stochastic=True),
    "brits": ModelSpec("neural", stochastic=True),
}
DETERMINISTIC = tuple(n for n, s in REGISTRY.items() if not s.stochastic)
UNIVARIATE = tuple(n for n, s in REGISTRY.items() if s.univariate)


def search_space(name, cfg):
    t = cfg["tuning"]
    if name == "ridge":
        return [dict(alpha=a) for a in t.get("ridge_alphas", [0.1, 1, 10, 100])]
    if name == "xgboost":
        return [
            dict(depth=d, trees=n)
            for d, n in product(
                t.get("xgboost_depths", [3, 5]), t.get("xgboost_trees", [200, 400])
            )
        ]
    if name == "extratrees":
        return [
            dict(trees=n, min_leaf=l)
            for n, l in product(
                t.get("extratrees_trees", [200, 400]),
                t.get("extratrees_min_leaf", [2, 10]),
            )
        ]
    if name == "kalman":
        levels = (
            ("local level",)
            if cfg.get("execution", {}).get("mode") == "pilot"
            else ("local level", "local linear trend")
        )
        ratios = (
            [0.01] if cfg.get("execution", {}).get("mode") == "pilot" else [0.001, 0.01]
        )
        return [dict(level=k, noise_ratio=r) for k, r in product(levels, ratios)]
    if name == "softimpute":
        return [
            dict(shrinkage=r)
            for r in t.get("softimpute_shrinkage", [0.01, 0.05, 0.1, 0.2])
        ]
    return [{}]


def create_model(name, seed, cfg, **params):
    if name not in REGISTRY:
        raise ValueError(f"Unknown point model: {name}")
    settings = dict(cfg["training"], timezone=cfg["timezone"])
    settings['selection_metric'] = cfg.get('point_selection_metric', 'power')
    settings.update(cfg.get("tuning", {}))
    settings.update(params)
    if name in ("saits", "brits"):
        settings["device"] = cfg["training"].get("model_devices", {}).get(name, "cuda")
        settings["cpu_threads"] = (
            cfg["training"]
            .get("model_cpu_threads", {})
            .get(name, settings["cpu_threads"])
        )
        settings["inference_batch_size"] = (
            cfg["training"].get("model_inference_batch", {}).get(name, 8)
        )
        from energy_gap.models.neural import SAITSImputer, BRITSImputer

        return (SAITSImputer if name == "saits" else BRITSImputer)(seed, **settings)
    if name in ("kalman", "softimpute"):
        from energy_gap.models.structured import KalmanImputer, SoftImputeImputer

        return (KalmanImputer if name == "kalman" else SoftImputeImputer)(
            name, seed, **settings
        )
    from energy_gap.models.classical import ClassicalImputer

    return ClassicalImputer(name, seed, **settings)
