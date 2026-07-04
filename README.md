# backtest-statistics

[![CI](https://github.com/dmitridefreitas-dev/backtest-statistics/actions/workflows/ci.yml/badge.svg)](https://github.com/dmitridefreitas-dev/backtest-statistics/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Sharpe-ratio inference that **polices backtest overfitting**, implemented from scratch on NumPy + the Python standard library (no SciPy):

- **Probabilistic Sharpe Ratio (PSR)** — P(true SR > benchmark), adjusted for track-record length, skewness, and kurtosis
- **Expected maximum Sharpe** under *N* independent trials — the "how good would the best junk strategy look?" hurdle
- **Deflated Sharpe Ratio (DSR)** — PSR evaluated against that multiple-testing hurdle
- **Minimum Track Record Length (MinTRL)** — how much history you need before a Sharpe means anything
- Standard normal CDF/PPF built on `math.erf` + Acklam's inverse-CDF with a Halley refinement (~1e-15 accurate)

This is the reference implementation behind the interactive tool at **[dmitridefreitas.com/lab/backtest-stats](https://dmitridefreitas.com/lab/backtest-stats)**.

## Why

Run 200 random-noise strategies and the best one will look brilliant — a Sharpe near 2 with a conventional t-stat to match. PSR/DSR quantify exactly how skeptical you must be: the test suite includes that experiment, and the DSR correctly refuses to certify the best-of-200 noise strategy.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```python
import numpy as np
from backtest_stats import (
    annualized_sharpe, probabilistic_sharpe_ratio,
    deflated_sharpe_ratio, min_track_record_length,
)

r = np.diff(np.log(equity_curve))            # per-period strategy returns

annualized_sharpe(r)                          # headline number everyone quotes
probabilistic_sharpe_ratio(r)                 # P(true SR > 0), moment-adjusted
deflated_sharpe_ratio(r, n_trials=115)        # ...after trying 115 variants
min_track_record_length(r, confidence=0.95)   # observations needed to trust it
```

## The math

For per-period Sharpe estimate SR over T observations with skewness γ₃ and kurtosis γ₄:

```
PSR(SR*) = Φ( (SR − SR*)·√(T−1) / √(1 − γ₃·SR + (γ₄−1)/4·SR²) )

E[max SR | N trials] ≈ √V[SR] · ( (1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(Ne)) ),  γ = Euler–Mascheroni

DSR = PSR(E[max SR])          MinTRL = 1 + (1 − γ₃·SR + (γ₄−1)/4·SR²)·(Φ⁻¹(conf)/(SR−SR*))²
```

## Tests

`pytest` — 13 tests pin the code to closed-form values and known properties: PPF against textbook quantiles, PSR = 0.5 at its own benchmark, closed-form Gaussian reduction, monotonicity in T and N, the best-of-200-noise experiment, and MinTRL/PSR self-consistency.

## References

- Bailey & López de Prado (2012), *The Sharpe Ratio Efficient Frontier*
- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality*

## License

MIT © Dmitri De Freitas
