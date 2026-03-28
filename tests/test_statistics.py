"""Tests for bootstrap CI and percentile computation."""

import numpy as np
import pytest

from benchmarks.statistics import bootstrap_ci, compute_percentile_with_ci, wilson_score_ci


class TestBootstrapCI:
    def test_median_of_uniform(self):
        """Median of uniform [0,1] should be ~0.5 with CI containing 0.5."""
        rng = np.random.default_rng(123)
        data = rng.uniform(0, 1, size=1000)
        point, lo, hi = bootstrap_ci(data, np.median)
        assert 0.45 < point < 0.55
        assert lo < 0.5 < hi

    def test_mean_of_normal(self):
        """Mean of N(100, 10) should be ~100."""
        rng = np.random.default_rng(456)
        data = rng.normal(100, 10, size=500)
        point, lo, hi = bootstrap_ci(data, np.mean)
        assert 98 < point < 102
        assert lo < point < hi

    def test_p95_of_known_distribution(self):
        """p95 of uniform [0,100] should be ~95."""
        rng = np.random.default_rng(789)
        data = rng.uniform(0, 100, size=500)
        stat_fn = lambda x: np.percentile(x, 95)
        point, lo, hi = bootstrap_ci(data, stat_fn)
        assert 90 < point < 100
        assert lo < point < hi

    def test_ci_width_decreases_with_n(self):
        """CI should be narrower with more data."""
        rng = np.random.default_rng(42)
        small = rng.normal(50, 10, size=30)
        large = rng.normal(50, 10, size=300)

        _, lo_s, hi_s = bootstrap_ci(small, np.median)
        _, lo_l, hi_l = bootstrap_ci(large, np.median)

        width_small = hi_s - lo_s
        width_large = hi_l - lo_l
        assert width_large < width_small


class TestPercentileWithCI:
    def test_returns_correct_structure(self):
        data = np.random.default_rng(42).normal(100, 10, size=100)
        result = compute_percentile_with_ci(data, 50)
        assert result.percentile == 50
        assert result.n_samples == 100
        assert result.ci_lower <= result.point_estimate <= result.ci_upper


class TestWilsonScore:
    def test_perfect_score(self):
        p, lo, hi = wilson_score_ci(100, 100)
        assert p == 1.0
        assert hi <= 1.0

    def test_zero_score(self):
        p, lo, hi = wilson_score_ci(0, 100)
        assert p == 0.0
        assert lo >= 0.0

    def test_fifty_fifty(self):
        p, lo, hi = wilson_score_ci(50, 100)
        assert 0.45 < p < 0.55
        assert lo < p < hi

    def test_empty(self):
        p, lo, hi = wilson_score_ci(0, 0)
        assert p == 0.0
