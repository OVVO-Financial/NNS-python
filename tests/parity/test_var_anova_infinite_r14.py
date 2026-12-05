"""Infinite values that R NNS 14.2 already handles: degree-0 VaR and ANOVA groups.

Degree-0 ``LPM.VaR``/``UPM.VaR`` is R's type-7 quantile with infinite values
included. Multi-group ``NNS.ANOVA`` calls ``LPM.ratio(1, mean.of.means, group)``
group by group, which rejects an infinite first group (``variable``) or the
infinite pooled mean (``target``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _r import nns_frame_call, r_column

import nns

pytestmark = pytest.mark.parity


def _num(values: np.ndarray) -> dict[str, Any]:
    return r_column([float(v) for v in values], "numeric")


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_degree_zero_var_includes_infinite_values_like_r(bad: float) -> None:
    finite = np.linspace(-1.0, 1.0, 29)
    x = np.append(finite, bad)
    p = np.array([0.0, 0.05, 0.5, 0.95, 1.0])
    # JSON carries no infinities, so R appends the infinite value itself.
    r_bad = "Inf" if bad > 0 else "-Inf"
    expected = nns_frame_call(
        "var142.degree0_infinite",
        f"x <- c(x, {r_bad}); list(lpm = unname(LPM.VaR(p, 0, x)), upm = unname(UPM.VaR(p, 0, x)))",
        {"x": _num(finite), "p": _num(p)},
        exact=True,
    )
    np.testing.assert_array_equal(nns.lpm_var(p, 0, x), np.asarray(expected["lpm"], dtype=float))
    np.testing.assert_array_equal(nns.upm_var(p, 0, x), np.asarray(expected["upm"], dtype=float))


@pytest.mark.parametrize("medians", [False, True])
@pytest.mark.parametrize("position", [0, 1])
def test_anova_groups_reject_infinite_values_with_r_messages(position: int, medians: bool) -> None:
    groups = [np.linspace(-1.0, 1.0, 30), np.linspace(-0.5, 1.5, 30), np.linspace(0.0, 2.0, 30)]
    flag = "TRUE" if medians else "FALSE"
    name = "abc"[position]
    expected = nns_frame_call(
        "anova142.groups_infinite",
        f"{name}[30] <- Inf; tryCatch({{ NNS.ANOVA(control = cbind(a, b, c), "
        f"medians = {flag}, plot = FALSE); 'no error' }}, "
        "error = function(e) conditionMessage(e))",
        {"a": _num(groups[0]), "b": _num(groups[1]), "c": _num(groups[2])},
    )
    groups[position] = np.append(groups[position][:-1], np.inf)
    message = str(np.asarray(expected).ravel()[0])
    assert message.endswith("must be finite.")
    with pytest.raises(ValueError) as caught:
        nns.nns_anova(np.column_stack(groups), medians=medians)
    assert str(caught.value) == message
