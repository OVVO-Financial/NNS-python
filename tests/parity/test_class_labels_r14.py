"""R 14.2 class labels by response type for NNS.reg, NNS.stack and NNS.boost.

Numeric responses come back on their own scale (0/1, -1/1, ...), factor and
character responses as one-based codes with ``class.levels`` as the label map,
and logical responses as logical values (NumPy booleans), as R returns them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _r import nns_frame_call, r_column

import nns

pytestmark = pytest.mark.parity

RESPONSES: dict[str, tuple[str, Callable[[np.ndarray], Any]]] = {
    "numeric01": ("as.numeric(s)", lambda s: s.astype(float)),
    "numeric_signed": ("ifelse(s, 1, -1)", lambda s: np.where(s, 1.0, -1.0)),
    "factor": (
        "factor(ifelse(s, 'up', 'down'), levels = c('up', 'down'))",
        lambda s: pd.Categorical(np.where(s, "up", "down"), categories=["up", "down"]),
    ),
    "character": ("ifelse(s, 'up', 'down')", lambda s: np.where(s, "up", "down").astype(object)),
    "logical": ("s", lambda s: s),
}

CALLS: dict[str, tuple[str, Callable[[np.ndarray, Any, np.ndarray], Any]]] = {
    "reg": (
        "NNS.reg(X, Y, type = 'CLASS', point.est = Xt, plot = FALSE)$Point.est",
        lambda x, y, xt: nns.nns_reg(x, y, type="CLASS", point_est=xt)["Point.est"],
    ),
    "stack": (
        "NNS.stack(X, Y, IVs.test = Xt, type = 'CLASS', folds = 1, seed = 3L, "
        "status = FALSE, ncores = 1)$stack",
        lambda x, y, xt: nns.nns_stack(x, y, xt, type="CLASS", folds=1, seed=3, ncores=1)["stack"],
    ),
    "boost": (
        "NNS.boost(X, Y, IVs.test = Xt, type = 'CLASS', learner.trials = 5, epochs = 3, "
        "seed = 3L, status = FALSE, feature.importance = FALSE)$results",
        lambda x, y, xt: nns.nns_boost(x, y, xt, type="CLASS", learner_trials=5, epochs=3, seed=3)[
            "results"
        ],
    ),
}


def _data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(80, 2))
    xt = rng.normal(size=(6, 2))
    s = x[:, 0] - x[:, 1] + rng.normal(size=80) * 0.3 > 0
    return x, xt, s


def _num(values: np.ndarray) -> dict[str, Any]:
    return r_column([float(v) for v in values.ravel(order="F")], "numeric")


@pytest.mark.parametrize("call", sorted(CALLS))
@pytest.mark.parametrize("response", sorted(RESPONSES))
def test_class_predictions_follow_r_labels(response: str, call: str) -> None:
    x, xt, s = _data()
    r_response, py_response = RESPONSES[response]
    r_call, py_call = CALLS[call]
    expected = nns_frame_call(
        f"labels142.{call}",
        f"Y <- {r_response}; X <- matrix(x, ncol = 2); Xt <- matrix(xt, ncol = 2); "
        f"p <- {r_call}; list(logical = is.logical(p), values = as.numeric(p))",
        {"x": _num(x), "xt": _num(xt), "s": r_column(s.tolist(), "logical")},
        exact=True,
    )
    actual = np.asarray(py_call(x, py_response(s), xt))
    r_logical = bool(np.asarray(expected["logical"]).ravel()[0])
    assert (actual.dtype.kind == "b") == r_logical
    np.testing.assert_array_equal(
        actual.astype(np.float64), np.asarray(expected["values"], dtype=np.float64)
    )
    if response.startswith("numeric"):
        # Numeric labels keep their own values; nothing is shifted to 1..K.
        assert set(actual.tolist()) <= set(py_response(s).tolist())
