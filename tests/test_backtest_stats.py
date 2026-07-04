"""Tests pin the implementation to closed-form values and known
properties of the Bailey & Lopez de Prado statistics."""

import math

import numpy as np
import pytest

from backtest_stats import (
    annualized_sharpe,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_track_record_length,
    normal_cdf,
    normal_ppf,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)


# ---------------------------------------------------------------------------
# Normal distribution
# ---------------------------------------------------------------------------
def test_normal_ppf_known_quantiles():
    assert normal_ppf(0.5) == pytest.approx(0.0, abs=1e-12)
    assert normal_ppf(0.975) == pytest.approx(1.959963985, abs=1e-8)
    assert normal_ppf(0.995) == pytest.approx(2.575829304, abs=1e-8)
    assert normal_ppf(0.025) == pytest.approx(-1.959963985, abs=1e-8)


def test_ppf_inverts_cdf():
    for p in (0.001, 0.05, 0.3, 0.5, 0.77, 0.999):
        assert normal_cdf(normal_ppf(p)) == pytest.approx(p, abs=1e-12)


def test_ppf_rejects_out_of_range():
    for bad in (0.0, 1.0, -0.2, 1.7):
        with pytest.raises(ValueError):
            normal_ppf(bad)


# ---------------------------------------------------------------------------
# Sharpe ratio
# ---------------------------------------------------------------------------
def test_sharpe_matches_direct_computation():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0004, 0.01, size=1000)
    expected = r.mean() / r.std(ddof=1)
    assert sharpe_ratio(r) == pytest.approx(expected, rel=1e-12)
    assert annualized_sharpe(r) == pytest.approx(expected * math.sqrt(252), rel=1e-12)


# ---------------------------------------------------------------------------
# PSR
# ---------------------------------------------------------------------------
def test_psr_is_half_at_benchmark_equal_to_sr():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, size=750)
    sr = sharpe_ratio(r)
    assert probabilistic_sharpe_ratio(r, sr_benchmark=sr) == pytest.approx(0.5, abs=1e-12)


def test_psr_closed_form_for_gaussian_moments():
    """With skew=0, kurt=3 the PSR statistic reduces to
    (SR - SR*) sqrt(T-1) / sqrt(1 + SR^2/2)."""
    # Construct returns with exactly zero skew and kurtosis close to
    # normal by symmetrizing a sample.
    rng = np.random.default_rng(2)
    half = rng.normal(0.0, 0.01, size=2000)
    r = np.concatenate([half, -half]) + 0.0003
    sr = sharpe_ratio(r)
    z = (r - r.mean()) / r.std(ddof=1)
    kurt = np.mean(z**4)          # symmetrizing kills skew, not kurtosis
    T = r.size
    stat = sr * math.sqrt(T - 1) / math.sqrt(1.0 + (kurt - 1.0) / 4.0 * sr**2)
    assert probabilistic_sharpe_ratio(r) == pytest.approx(normal_cdf(stat), abs=1e-12)


def test_psr_increases_with_track_record_length():
    rng = np.random.default_rng(3)
    base = rng.standard_normal(4000) * 0.01 + 0.0004
    short, long = base[:250], base
    assert probabilistic_sharpe_ratio(long) > probabilistic_sharpe_ratio(short)


# ---------------------------------------------------------------------------
# Expected max SR + DSR
# ---------------------------------------------------------------------------
def test_expected_max_sharpe_hand_computed():
    g = 0.5772156649015329
    n, v = 100, 0.001
    expected = math.sqrt(v) * (
        (1 - g) * normal_ppf(1 - 1 / n) + g * normal_ppf(1 - 1 / (n * math.e))
    )
    assert expected_max_sharpe(n, v) == pytest.approx(expected, rel=1e-12)
    assert expected > 0


def test_expected_max_sharpe_monotone_in_trials():
    v = 0.002
    vals = [expected_max_sharpe(n, v) for n in (2, 10, 100, 1000)]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_dsr_below_psr_and_decreasing_in_trials():
    rng = np.random.default_rng(4)
    r = rng.normal(0.0006, 0.01, size=1500)
    psr = probabilistic_sharpe_ratio(r)
    dsr_few = deflated_sharpe_ratio(r, n_trials=5)
    dsr_many = deflated_sharpe_ratio(r, n_trials=500)
    assert dsr_few < psr
    assert dsr_many < dsr_few


def test_dsr_flags_pure_noise_when_many_trials():
    """Best-of-200 zero-skill strategies should NOT clear the DSR bar."""
    rng = np.random.default_rng(5)
    trials = rng.normal(0.0, 0.01, size=(200, 750))
    srs = trials.mean(axis=1) / trials.std(axis=1, ddof=1)
    best = trials[np.argmax(srs)]
    dsr = deflated_sharpe_ratio(best, n_trials=200, var_sharpe=float(srs.var(ddof=1)))
    assert dsr < 0.95


# ---------------------------------------------------------------------------
# MinTRL
# ---------------------------------------------------------------------------
def test_min_trl_consistency_with_psr():
    """PSR evaluated on a track record of length ~MinTRL should sit at the
    requested confidence (property holds exactly when the moments of the
    subsample match)."""
    rng = np.random.default_rng(6)
    r = rng.normal(0.0008, 0.01, size=5000)
    trl = min_track_record_length(r, confidence=0.95)
    sr = sharpe_ratio(r)
    z = (r - r.mean()) / r.std(ddof=1)
    skew, kurt = np.mean(z**3), np.mean(z**4)
    # Invert the PSR statistic at T = MinTRL using the same moments:
    stat = sr * math.sqrt(trl - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    assert normal_cdf(stat) == pytest.approx(0.95, abs=1e-9)


def test_min_trl_infinite_when_no_edge():
    rng = np.random.default_rng(7)
    r = rng.normal(-0.0005, 0.01, size=1000)
    assert min_track_record_length(r, sr_benchmark=0.0) == math.inf
