"""Sharpe-ratio inference that polices backtest overfitting (PSR, DSR, MinTRL)."""

from .core import (
    annualized_sharpe,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_track_record_length,
    normal_cdf,
    normal_ppf,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)

__version__ = "1.0.0"
__all__ = [
    "annualized_sharpe",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "min_track_record_length",
    "normal_cdf",
    "normal_ppf",
    "probabilistic_sharpe_ratio",
    "sharpe_ratio",
]
