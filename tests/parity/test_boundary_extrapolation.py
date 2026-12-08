"""R/Python parity of the univariate boundary trend (specification test G).

Beyond the regression points, the univariate fit continues from the fitted
endpoint along ``sum(dy) / sum(dx)`` over the two regression segments nearest
the boundary, skipping segments whose run is not numerically resolvable.

``tests/fixtures/boundary_extrapolation_parity.csv`` is a copy of R's
``tests/testthat/fixtures/boundary-extrapolation-parity.csv``, written by
``tools/boundary-extrapolation/generate_parity_fixture.R`` in the NNS repository
as exact hexadecimal doubles: regression points, evaluation points, R's
tolerance, its boundary slopes for one to five segments and its predictions.
The port must reproduce every value bit for bit. The full-call tests compare
NNS.reg and NNS.stack extrapolations with R.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from _r import nns_frame_call, r_column
from _tolerances import COMPOUND
from numpy.typing import NDArray

from nns import nns_reg, nns_stack
from nns._reg_engine import _boundary_slope, _boundary_tolerance, _predict_univariate

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "boundary_extrapolation_parity.csv"
_SEGMENTS = range(1, 6)


def _load_fixture() -> dict[str, dict[str, NDArray[np.float64]]]:
    rows: dict[str, dict[str, list[tuple[int, float]]]] = {}
    with _FIXTURE.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            roles = rows.setdefault(row["case"], {})
            roles.setdefault(row["role"], []).append(
                (int(row["index"]), float.fromhex(row["value"]))
            )
    return {
        case: {
            role: np.array([value for _, value in sorted(values)], dtype=np.float64)
            for role, values in roles.items()
        }
        for case, roles in rows.items()
    }


_CASES = _load_fixture()


def _bits(values: Any) -> NDArray[np.uint64]:
    return np.atleast_1d(np.asarray(values, dtype=np.float64)).view(np.uint64)


@pytest.mark.parity
def test_fixture_covers_the_specification_cases() -> None:
    assert len(_CASES) >= 150
    for prefix in ("A_", "B_", "C_upper", "C_lower", "C_clusters", "D_", "E_", "R"):
        assert any(case.startswith(prefix) for case in _CASES), prefix
    roles = {"x", "y", "xout", "tol", "pred"}
    roles |= {f"{side}_K{k}" for side in ("lower", "upper") for k in _SEGMENTS}
    for case, fields in _CASES.items():
        assert set(fields) == roles, case
        assert np.all(np.diff(fields["x"]) > 0), case


@pytest.mark.parity
@pytest.mark.parametrize("case", list(_CASES))
def test_boundary_trend_matches_r_fixture_bit_for_bit(case: str) -> None:
    fields = _CASES[case]
    x, y, xout = fields["x"], fields["y"], fields["xout"]
    sides: tuple[Literal["lower", "upper"], ...] = ("lower", "upper")

    np.testing.assert_array_equal(_bits(_boundary_tolerance(x)), _bits(fields["tol"]))
    for side in sides:
        for k in _SEGMENTS:
            np.testing.assert_array_equal(
                _bits(_boundary_slope(x, y, side, segments=k)),
                _bits(fields[f"{side}_K{k}"]),
                err_msg=f"{case}: {side} slope, {k} segments",
            )
    predicted = _predict_univariate(xout, {"x": x, "y": y}, False, False, None)
    np.testing.assert_array_equal(_bits(predicted), _bits(fields["pred"]))


# --------------------------------------------------------------------------
# Full NNS.reg and NNS.stack calls
# --------------------------------------------------------------------------


def _r_reg(
    label: str,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    point_est: NDArray[np.float64],
    options: str = "",
) -> dict[str, Any]:
    if x.ndim == 2:
        names = [f"x{j + 1}" for j in range(x.shape[1])]
        x_spec: dict[str, Any] = {
            "frame": [r_column(x[:, j].tolist(), "numeric", names[j]) for j in range(x.shape[1])]
        }
        p_spec: dict[str, Any] = {
            "frame": [
                r_column(point_est[:, j].tolist(), "numeric", names[j])
                for j in range(x.shape[1])
            ]
        }
    else:
        x_spec = r_column(x.tolist(), "numeric")
        p_spec = r_column(point_est.tolist(), "numeric")
    expected = nns_frame_call(
        label,
        "r <- NNS.reg(x, y, point.est = p, plot = FALSE, residual.plot = FALSE, "
        f"ncores = 1{options}); "
        "list(pe = r$Point.est, rx = r$regression.points$x, ry = r$regression.points$y)",
        {"x": x_spec, "y": r_column(y.tolist(), "numeric"), "p": p_spec},
        exact=True,
    )
    assert isinstance(expected, dict)
    return expected


def _assert_reg_matches_r(actual: dict[str, Any], expected: dict[str, Any], atol: float) -> None:
    np.testing.assert_allclose(actual["regression.points"]["x"], expected["rx"], rtol=0, atol=atol)
    np.testing.assert_allclose(actual["regression.points"]["y"], expected["ry"], rtol=0, atol=atol)
    np.testing.assert_allclose(actual["Point.est"], expected["pe"], rtol=0, atol=atol)


_SPEC_CASES: dict[str, tuple[list[float], list[float], list[float]]] = {
    "B": ([0.0, 1.0, 3.0, 4.0], [0.0, 1.0, 5.0, 8.0], [-1.0, 5.0]),
    "C_upper": (
        [0.2, 0.4, 0.7, 1.0, 1.0 + math.ulp(1.0)],
        [1.0, 2.0, 3.0, 4.0, 9.0],
        [-0.3, 0.5, 1.25],
    ),
    "C_lower": (
        [0.2 - math.ulp(0.2), 0.2, 0.4, 0.7, 1.0],
        [-7.0, 1.0, 2.0, 3.0, 4.0],
        [-0.05, 0.5, 1.5],
    ),
    "C_clusters": (
        [
            -2 * math.ulp(1.0),
            -math.ulp(1.0),
            0.0,
            1.0,
            2.0,
            3.0,
            3.0 + math.ulp(3.0),
            3.0 + 2 * math.ulp(3.0),
        ],
        [9.0, -9.0, 0.0, 1.0, 2.0, 3.0, 50.0, -50.0],
        [-1.0, 1.5, 4.0],
    ),
    "D_nonadjacent_repeat": (
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0.0, 1.0, 4.0, 5.0, 10.0],
        [-1.0, 5.0],
    ),
}


@pytest.mark.parity
@pytest.mark.parametrize("name", list(_SPEC_CASES))
def test_nns_reg_order_max_extrapolation_matches_r_exactly(name: str) -> None:
    x, y, point = (np.asarray(v, dtype=np.float64) for v in _SPEC_CASES[name])
    expected = _r_reg("boundary.reg.spec", x, y, point, ", order = 'max'")
    actual = nns_reg(x, y, order="max", point_est=point)
    _assert_reg_matches_r(actual, expected, atol=0.0)


def _dgp(name: str, n: int, seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    if name == "linear":
        y = 2.0 * x + 1.0 + rng.normal(0.0, 0.05, n)
    elif name == "quadratic":
        y = x**2 + rng.normal(0.0, 0.05, n)
    elif name == "sine":
        y = np.sin(3.0 * x) + rng.normal(0.0, 0.05, n)
    elif name == "noisy":
        y = x + rng.normal(0.0, 1.0, n)
    elif name == "heteroskedastic":
        y = x + rng.normal(0.0, 1.0, n) * (0.05 + 0.5 * np.abs(x))
    else:
        y = np.where(x > 0.3, 1.0, 0.0) + 0.5 * x + rng.normal(0.0, 0.05, n)
    return x, y


_DGPS = ("linear", "quadratic", "sine", "noisy", "heteroskedastic", "threshold")
_ORDERS: dict[str, tuple[int | str | None, str]] = {
    "default": (None, ""),
    "order3": (3, ", order = 3"),
    "max": ("max", ", order = 'max'"),
}
_POINTS = np.array([-4.0, -1.5, -1.0, -0.2, 0.6, 1.0, 1.5, 4.0])


@pytest.mark.parity
@pytest.mark.parametrize("order", list(_ORDERS))
@pytest.mark.parametrize("n", [30, 200])
@pytest.mark.parametrize("dgp", _DGPS)
def test_nns_reg_extrapolation_matches_r(dgp: str, n: int, order: str) -> None:
    x, y = _dgp(dgp, n, seed=1000 + n)
    order_value, order_option = _ORDERS[order]
    expected = _r_reg("boundary.reg.dgp", x, y, _POINTS, order_option)
    actual = nns_reg(x, y, order=order_value, point_est=_POINTS)  # type: ignore[arg-type]
    _assert_reg_matches_r(actual, expected, atol=COMPOUND)


def _quantized_boundary_tie() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Rows (0.7, 0.9, 1.0) and (1.0, 0.9, 0.7) give dimension-reduction index
    # values one ulp apart at its maximum; order = "max" keeps both.
    rng = np.random.default_rng(1)
    x = rng.integers(0, 9, size=(40, 3)) / 10.0
    x[:4] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    x = np.vstack([x, [0.7, 0.9, 1.0], [1.0, 0.9, 0.7]])
    y = x.sum(axis=1) + rng.normal(0.0, 0.3, size=x.shape[0])
    return x, y


_TIE_TEST = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])


@pytest.mark.parity
def test_dimension_reduction_boundary_tie_matches_r() -> None:
    x, y = _quantized_boundary_tie()
    expected = _r_reg(
        "boundary.reg.dimred",
        x,
        y,
        _TIE_TEST,
        ", order = 'max', dim.red.method = 'equal'",
    )
    actual = nns_reg(x, y, order="max", dim_red_method="equal", point_est=_TIE_TEST)
    _assert_reg_matches_r(actual, expected, atol=COMPOUND)
    rx = np.asarray(expected["rx"])
    assert rx[-1] - rx[-2] <= 2 * math.ulp(rx[-1])
    assert abs(actual["Point.est"][0] - 3.0) < 1.0


@pytest.mark.parity
def test_nns_stack_method2_boundary_tie_matches_r() -> None:
    x, y = _quantized_boundary_tie()
    names = ["x1", "x2", "x3"]
    expected = nns_frame_call(
        "boundary.stack.method2",
        "s <- NNS.stack(x, y, IVs.test = p, method = 2, order = 'max', "
        "dim.red.method = 'equal', seed = 1, ncores = 1, status = FALSE); "
        "list(dim_red = s$dim.red, stack = s$stack, obj = s$OBJfn.dim.red)",
        {
            "x": {"frame": [r_column(x[:, j].tolist(), "numeric", names[j]) for j in range(3)]},
            "y": r_column(y.tolist(), "numeric"),
            "p": {
                "frame": [
                    r_column(_TIE_TEST[:, j].tolist(), "numeric", names[j]) for j in range(3)
                ]
            },
        },
        exact=True,
    )
    assert isinstance(expected, dict)
    actual = nns_stack(
        x, y, _TIE_TEST, method=2, order="max", dim_red_method="equal", seed=1
    )
    np.testing.assert_allclose(actual["dim.red"], expected["dim_red"], rtol=0, atol=COMPOUND)
    np.testing.assert_allclose(actual["stack"], expected["stack"], rtol=0, atol=COMPOUND)
    np.testing.assert_allclose(actual["OBJfn.dim.red"], expected["obj"], rtol=0, atol=COMPOUND)
    assert np.all(np.isfinite(actual["stack"]))
    assert abs(actual["stack"][0] - 3.0) < 1.0
