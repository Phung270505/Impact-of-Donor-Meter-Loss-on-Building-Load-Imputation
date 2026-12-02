import numpy as np


def energy(power_w, delta_hours=0.25):
    values = np.asarray(power_w, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Energy requires finite scored values")
    return float(values.sum() * delta_hours / 1000)


def energy_scale(points, training_scale_w, delta_hours=0.25):
    return delta_hours * points * max(float(training_scale_w), 1.0) / 1000


def interval_metrics(truth, lower, upper, scale, alpha=0.1):
    truth, lower, upper, scale = map(
        lambda a: np.asarray(a, dtype=float), (truth, lower, upper, scale)
    )
    if (
        not 0 < alpha < 1
        or not all(np.isfinite(x).all() for x in (truth, lower, upper, scale))
        or (scale <= 0).any()
        or (lower > upper).any()
    ):
        raise ValueError("Invalid interval, reference, scale or alpha")
    width = upper - lower
    under = 2 / alpha * np.maximum(lower - truth, 0)
    over = 2 / alpha * np.maximum(truth - upper, 0)
    score = (
        width
        + 2 / alpha * (lower - truth) * (truth < lower)
        + 2 / alpha * (truth - upper) * (truth > upper)
    )
    return dict(
        interval_score=score / scale,
        coverage=((truth >= lower) & (truth <= upper)).astype(float),
        width_kwh=width,
        normalized_width=width / scale,
        under_penalty=under / scale,
        over_penalty=over / scale,
        nominal_coverage=np.full_like(truth, 1 - alpha),
    )


def weighted_interval_metrics(truth, median, bounds, scale):
    """Secondary WIS; outward nesting leaves raw primary intervals untouched."""
    truth, median, scale = map(
        lambda x: np.asarray(x, dtype=float), (truth, median, scale)
    )
    total = 0.5 * np.abs(truth - median)
    changed = np.zeros(len(truth), dtype=bool)
    previous_low, previous_high = median.copy(), median.copy()
    for alpha, (low, high) in sorted(bounds.items(), reverse=True):
        low, high = np.asarray(low), np.asarray(high)
        nested_low, nested_high = (
            np.minimum(low, previous_low),
            np.maximum(high, previous_high),
        )
        changed |= (nested_low != low) | (nested_high != high)
        metrics = interval_metrics(truth, nested_low, nested_high, scale, alpha)
        total += alpha / 2 * metrics["interval_score"] * scale
        previous_low, previous_high = nested_low, nested_high
    value = total / (len(bounds) + 0.5) / scale
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite WIS")
    return value, changed


def verify_energy_units():
    if energy([1000] * 4) != 1.0 or energy([-1000] * 4) != -1.0:
        raise ValueError("Power-to-energy unit invariant failed")
