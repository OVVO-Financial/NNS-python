"""Infinite values follow OVVO-Financial/NNS#231 (R NNS after 14.2).

R 14.2 stops with internal errors on these inputs, and its NNS.MC/NNS.meboot
read past the end of an empty vector; the fix rejects them with
"`x` must be finite.". The pinned 14.2 oracle cannot produce that message, so
these checks are invariants; tests/parity/test_var_anova_infinite_r14.py covers
what R 14.2 already does.
"""

from __future__ import annotations

import numpy as np
import pytest

import nns

FINITE = "`x` must be finite"
X = np.append(np.linspace(-1.0, 1.0, 29), np.inf)
Y = np.linspace(-0.5, 1.5, 30)


@pytest.mark.parametrize("values", [X, -X])
def test_bootstrap_rejects_an_infinite_value(values: np.ndarray) -> None:
    with pytest.raises(ValueError, match=FINITE):
        nns.nns_meboot(values, reps=2, rho=0.0)
    with pytest.raises(ValueError, match=FINITE):
        nns.nns_mc(values, reps=3, by=0.5)


def test_superiority_bootstrap_rejects_an_infinite_group() -> None:
    for x, y in ((X, Y), (Y, X)):
        with pytest.raises(ValueError, match=FINITE):
            nns.nns_ss(x, y, confidence_interval=True, reps=3, random_seed=1)
    # Without an interval nothing is bootstrapped, and a constant group's
    # bootstrap is the constant itself, as in R.
    assert nns.nns_ss(X, Y)["p_star"] == nns.nns_ss(X, Y)["p_star"]
    nns.nns_ss(np.array([np.inf] * 3), Y, confidence_interval=True, reps=3, random_seed=1)


@pytest.mark.parametrize("degree", [1, 2, 3, 0.5])
def test_positive_degree_var_rejects_infinite_values(degree: float) -> None:
    for var in (nns.lpm_var, nns.upm_var):
        with pytest.raises(ValueError, match=FINITE):
            var(0.05, degree, X)
        # Missing values are dropped before the check.
        finite = X[np.isfinite(X)]
        assert var(0.05, degree, np.append(finite, np.nan)) == var(0.05, degree, finite)
