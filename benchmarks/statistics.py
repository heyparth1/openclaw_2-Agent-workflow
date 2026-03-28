"""Bootstrap confidence intervals and percentile computation.

Addresses Phase 1 feedback: n=10 is insufficient for p95.
Minimum 50+ samples, 10,000 bootstrap resamples, report 95% CIs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PercentileResult:
    """A percentile estimate with bootstrap confidence interval."""

    percentile: int
    point_estimate: float
    ci_lower: float
    ci_upper: float
    n_samples: int
    n_resamples: int

    def __str__(self) -> str:
        return (
            f"p{self.percentile}: {self.point_estimate:.1f}ms "
            f"[{self.ci_lower:.1f}, {self.ci_upper:.1f}] "
            f"(n={self.n_samples}, {self.n_resamples} resamples)"
        )


def bootstrap_ci(
    data: np.ndarray,
    statistic_fn,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    rng_seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval for any statistic.

    Args:
        data: 1D array of observations
        statistic_fn: Callable(array) -> scalar (e.g., np.median)
        n_resamples: Number of bootstrap resamples
        confidence: Confidence level (0.95 = 95% CI)
        rng_seed: Random seed for reproducibility

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    rng = np.random.default_rng(rng_seed)
    point = float(statistic_fn(data))

    boot_stats = np.empty(n_resamples)
    n = len(data)
    for i in range(n_resamples):
        sample = rng.choice(data, size=n, replace=True)
        boot_stats[i] = statistic_fn(sample)

    alpha = 1 - confidence
    ci_lower = float(np.percentile(boot_stats, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))

    return point, ci_lower, ci_upper


def compute_percentile_with_ci(
    data: np.ndarray,
    percentile: int,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
) -> PercentileResult:
    """Compute a percentile with bootstrap CI."""
    stat_fn = lambda x: np.percentile(x, percentile)  # noqa: E731
    point, lower, upper = bootstrap_ci(data, stat_fn, n_resamples, confidence)
    return PercentileResult(
        percentile=percentile,
        point_estimate=point,
        ci_lower=lower,
        ci_upper=upper,
        n_samples=len(data),
        n_resamples=n_resamples,
    )


def wilson_score_ci(
    successes: int, total: int, confidence: float = 0.95
) -> tuple[float, float, float]:
    """Wilson score interval for a proportion (better than normal approx for small n).

    Returns (proportion, ci_lower, ci_upper).
    """
    from scipy.stats import norm

    if total == 0:
        return 0.0, 0.0, 0.0

    z = norm.ppf(1 - (1 - confidence) / 2)
    p_hat = successes / total
    denom = 1 + z**2 / total
    center = (p_hat + z**2 / (2 * total)) / denom
    margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * total)) / total) / denom

    return float(p_hat), float(max(0, center - margin)), float(min(1, center + margin))


def compute_summary_stats(data: np.ndarray, label: str = "") -> dict:
    """Compute a full summary: mean, p50, p95, p99 with CIs."""
    p50 = compute_percentile_with_ci(data, 50)
    p95 = compute_percentile_with_ci(data, 95)

    mean_val, mean_lo, mean_hi = bootstrap_ci(data, np.mean)

    return {
        "label": label,
        "n": len(data),
        "mean": {"value": mean_val, "ci_lower": mean_lo, "ci_upper": mean_hi},
        "p50": {
            "value": p50.point_estimate,
            "ci_lower": p50.ci_lower,
            "ci_upper": p50.ci_upper,
        },
        "p95": {
            "value": p95.point_estimate,
            "ci_lower": p95.ci_lower,
            "ci_upper": p95.ci_upper,
        },
    }
