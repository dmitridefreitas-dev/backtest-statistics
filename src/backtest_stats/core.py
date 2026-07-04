"""Backtest statistics that police overfitting.

Implements the Sharpe-ratio inference stack of Bailey & Lopez de Prado —
Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR), the
expected maximum Sharpe under multiple testing, and the Minimum Track
Record Length (MinTRL) — from scratch on NumPy and the standard library
(no SciPy).

These are the same statistics enforced by the interactive tool at
https://dmitridefreitas.com/lab/backtest-stats.

References
----------
- Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier"
- Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio: Correcting
  for Selection Bias, Backtest Overfitting and Non-Normality"
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "normal_cdf",
    "normal_ppf",
    "sharpe_ratio",
    "annualized_sharpe",
    "probabilistic_sharpe_ratio",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "min_track_record_length",
]

_EULER_MASCHERONI = 0.5772156649015329


# ---------------------------------------------------------------------------
# Normal distribution (stdlib only)
# ---------------------------------------------------------------------------
def normal_cdf(x: float) -> float:
    """Standard normal CDF via the error function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_ppf(p: float) -> float:
    """Standard normal inverse CDF (Acklam's rational approximation,
    refined with one Halley step — accurate to ~1e-15)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")

    # Acklam coefficients
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)

    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)

    # One step of Halley's method against the true CDF
    e = normal_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2.0)
    x = x - u / (1.0 + x * u / 2.0)
    return x


# ---------------------------------------------------------------------------
# Moments
# ---------------------------------------------------------------------------
def _moments(returns: np.ndarray) -> tuple[float, float, float, float]:
    """Mean, std (ddof=1), skewness, and (non-excess) kurtosis."""
    r = np.asarray(returns, dtype=float).ravel()
    if r.size < 4:
        raise ValueError("need at least 4 return observations")
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    if sd == 0.0:
        raise ValueError("returns have zero variance")
    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    return mu, sd, skew, kurt


# ---------------------------------------------------------------------------
# Sharpe ratios
# ---------------------------------------------------------------------------
def sharpe_ratio(returns: np.ndarray, rf_per_period: float = 0.0) -> float:
    """Per-period (non-annualized) Sharpe ratio, ddof=1."""
    mu, sd, *_ = _moments(np.asarray(returns) - rf_per_period)
    return mu / sd


def annualized_sharpe(returns: np.ndarray, periods_per_year: int = 252,
                      rf_per_period: float = 0.0) -> float:
    """Annualized Sharpe: per-period SR scaled by sqrt(periods_per_year)."""
    return sharpe_ratio(returns, rf_per_period) * math.sqrt(periods_per_year)


def probabilistic_sharpe_ratio(returns: np.ndarray,
                               sr_benchmark: float = 0.0) -> float:
    """PSR: probability that the true (per-period) SR exceeds ``sr_benchmark``.

    Accounts for track-record length, skewness, and kurtosis of returns
    (Bailey & Lopez de Prado 2012):

        PSR = Phi( (SR - SR*) * sqrt(T - 1)
                   / sqrt(1 - skew*SR + (kurt - 1)/4 * SR^2) )
    """
    r = np.asarray(returns, dtype=float).ravel()
    _, _, skew, kurt = _moments(r)
    sr = sharpe_ratio(r)
    T = r.size
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0.0:
        raise ValueError("invalid higher-moment adjustment (denominator <= 0)")
    stat = (sr - sr_benchmark) * math.sqrt(T - 1) / math.sqrt(denom)
    return normal_cdf(stat)


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """Expected maximum per-period SR across ``n_trials`` independent
    zero-skill strategies whose estimated SRs have variance ``var_sharpe``.

    E[max SR] ~ sqrt(V) * ((1-gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))
    """
    if n_trials < 2:
        raise ValueError("n_trials must be >= 2")
    if var_sharpe <= 0.0:
        raise ValueError("var_sharpe must be positive")
    g = _EULER_MASCHERONI
    return math.sqrt(var_sharpe) * (
        (1.0 - g) * normal_ppf(1.0 - 1.0 / n_trials)
        + g * normal_ppf(1.0 - 1.0 / (n_trials * math.e))
    )


def deflated_sharpe_ratio(returns: np.ndarray, n_trials: int,
                          var_sharpe: float | None = None) -> float:
    """DSR: PSR evaluated against the expected max SR from ``n_trials``.

    ``var_sharpe`` is the cross-trial variance of estimated Sharpe ratios;
    when unknown, a common default is the estimator variance of the
    candidate itself, ``(1 - skew*SR + (kurt-1)/4*SR^2) / (T-1)``.
    """
    r = np.asarray(returns, dtype=float).ravel()
    if var_sharpe is None:
        _, _, skew, kurt = _moments(r)
        sr = sharpe_ratio(r)
        var_sharpe = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2) / (r.size - 1)
    sr0 = expected_max_sharpe(n_trials, var_sharpe)
    return probabilistic_sharpe_ratio(r, sr_benchmark=sr0)


def min_track_record_length(returns: np.ndarray, sr_benchmark: float = 0.0,
                            confidence: float = 0.95) -> float:
    """MinTRL: observations needed for PSR(sr_benchmark) >= confidence.

        MinTRL = 1 + (1 - skew*SR + (kurt-1)/4 * SR^2) * (Phi^-1(conf) / (SR - SR*))^2
    """
    r = np.asarray(returns, dtype=float).ravel()
    _, _, skew, kurt = _moments(r)
    sr = sharpe_ratio(r)
    if sr <= sr_benchmark:
        return math.inf
    z = normal_ppf(confidence)
    adj = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    return 1.0 + adj * (z / (sr - sr_benchmark)) ** 2
