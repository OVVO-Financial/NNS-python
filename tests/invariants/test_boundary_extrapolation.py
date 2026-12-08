"""Boundary trend of univariate regression extrapolation.

Beyond the regression points, the fit continues from the fitted endpoint along
``sum(dy) / sum(dx)`` over the two regression segments nearest the boundary,
skipping segments whose run is not numerically resolvable (R 14.2+:
``.nns_reg_boundary_slope``). These tests follow the R/Python reconciliation
specification (tests A-F), as R's ``tests/testthat/test-boundary-extrapolation.R``
does; the bit-for-bit R fixture and full-call parity (test G) are in
``tests/parity/test_boundary_extrapolation.py``.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nns import nns_reg
from nns._reg_engine import (
    _boundary_slope,
    _boundary_tolerance,
    _dependence,
    _predict_univariate,
)
from nns._rmean import r_approx
from nns._rsmspline import smooth_spline


def _arr(values: ArrayLike) -> NDArray[np.float64]:
    return np.atleast_1d(np.asarray(values, dtype=np.float64))


def _slope(
    x: ArrayLike, y: ArrayLike, side: Literal["lower", "upper"], **kwargs: Any
) -> float:
    return _boundary_slope(_arr(x), _arr(y), side, **kwargs)


def _predict(xout: ArrayLike, x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]:
    return _predict_univariate(_arr(xout), {"x": _arr(x), "y": _arr(y)}, False, False, None)


def _reg(x: ArrayLike, y: ArrayLike, point_est: ArrayLike, **kwargs: Any) -> dict[str, Any]:
    result: dict[str, Any] = nns_reg(
        np.asarray(x, dtype=np.float64),
        _arr(y),
        point_est=np.asarray(point_est, dtype=np.float64),
        **kwargs,
    )
    return result


def _quantized_boundary_tie() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Quantized predictors whose dimension-reduction index splits at its maximum.

    Rows (0.7, 0.9, 1.0) and (1.0, 0.9, 0.7) give X* values one ulp apart, and
    ``order="max"`` keeps both as regression points.
    """
    rng = np.random.default_rng(1)
    x = rng.integers(0, 9, size=(40, 3)) / 10.0
    x[:4] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    x = np.vstack([x, [0.7, 0.9, 1.0], [1.0, 0.9, 0.7]])
    y = x.sum(axis=1) + rng.normal(0.0, 0.3, size=x.shape[0])
    return x, y


def test_a_exact_linear_relationship_extrapolates_with_its_own_slope() -> None:
    x = np.arange(11, dtype=np.float64)
    y = 3.0 * x + 2.0
    assert _slope(x, y, "lower") == 3.0
    assert _slope(x, y, "upper") == 3.0

    xs = np.linspace(-2.0, 5.0, 9)
    ys = 3.0 * xs + 2.0
    np.testing.assert_allclose(_slope(xs, ys, "lower"), 3.0, rtol=1e-14)
    np.testing.assert_allclose(_slope(xs, ys, "upper"), 3.0, rtol=1e-14)

    xout = np.array([-25.0, -3.0, 13.0, 40.0])
    fit = _reg(x, y, xout, order="max")
    np.testing.assert_array_equal(fit["Point.est"], 3.0 * xout + 2.0)

    xr = np.random.default_rng(20261208).uniform(-1.0, 1.0, 200)
    fit = _reg(xr, 3.0 * xr + 2.0, [-3.0, 3.0])
    np.testing.assert_allclose(fit["Point.est"], [-7.0, 11.0], rtol=1e-12)


def test_b_segments_of_unequal_width_are_weighted_by_their_run() -> None:
    x = [0.0, 1.0, 3.0, 4.0]
    y = [0.0, 1.0, 5.0, 8.0]
    # Lower: (1 + 4) / (1 + 2); upper: (4 + 3) / (2 + 1). Not the unweighted
    # means of the segment slopes, 1.5 and 2.5.
    assert _slope(x, y, "lower") == 5.0 / 3.0
    assert _slope(x, y, "upper") == 7.0 / 3.0

    fit = _reg(x, y, [-1.0, 5.0], order="max")
    np.testing.assert_array_equal(fit["regression.points"]["x"], x)
    np.testing.assert_array_equal(fit["regression.points"]["y"], y)
    np.testing.assert_array_equal(fit["Point.est"], [-5.0 / 3.0, 8.0 + 7.0 / 3.0])


def test_c_near_coincident_points_at_either_boundary_are_passed_over() -> None:
    for base in (1.0, 0.3, 1e3, 1e9, 7.7e-5):
        x = base * np.array([0.2, 0.4, 0.7, 1.0])
        for k in (1, 4, 64):
            # A terminal point k ulps beyond the last with a jump of 5. Its
            # rise over a run of k ulps is a slope over 1e12 times the scale.
            xu = np.append(x, x[3] + k * math.ulp(x[3]))
            yu = np.array([1.0, 2.0, 3.0, 4.0, 9.0])
            assert _slope(xu, yu, "upper", segments=1, tol=0.0) * base > 1e12
            upper = _slope(xu, yu, "upper")
            np.testing.assert_allclose(upper, 2.0 / (0.6 * base), rtol=1e-12)

            xl = np.insert(x, 0, x[0] - k * math.ulp(x[0]))
            yl = np.array([-7.0, 1.0, 2.0, 3.0, 4.0])
            lower = _slope(xl, yl, "lower")
            np.testing.assert_allclose(lower, 2.0 / (0.5 * base), rtol=1e-12)

            out = np.array([x[0] - 0.5 * base, x[3] + 0.25 * base])
            fit = _reg(xu, yu, out, order="max")
            np.testing.assert_array_equal(fit["regression.points"]["x"], xu)
            assert fit["Point.est"][1] == 9.0 + (out[1] - xu[4]) * upper
            np.testing.assert_allclose(fit["Point.est"][1], 9.0 + 0.25 / 0.6 * 2.0, rtol=1e-9)

            out = np.array([x[0] - 0.25 * base, x[3] + 0.5 * base])
            fit = _reg(xl, yl, out, order="max")
            np.testing.assert_array_equal(fit["regression.points"]["x"], xl)
            assert fit["Point.est"][0] == -7.0 + (out[0] - xl[0]) * lower
            np.testing.assert_allclose(fit["Point.est"][0], -7.0 - 0.25 / 0.5 * 2.0, rtol=1e-9)

        # A resolvable short segment is used, but with the weight of its run.
        xu = np.append(x, x[3] + 128 * math.ulp(x[3]))
        assert xu[4] - xu[3] > _boundary_tolerance(xu)
        upper = _slope(xu, [1.0, 2.0, 3.0, 4.0, 9.0], "upper")
        assert 10.0 / base < upper < (5.0 + 1.0) / (0.3 * base) * (1.0 + 1e-9)

    # Clusters of near-coincident points at both ends.
    u = math.ulp(1.0)
    x_c = [-2 * u, -u, 0.0, 1.0, 2.0, 3.0, 3.0 + math.ulp(3.0), 3.0 + 2 * math.ulp(3.0)]
    y_c = [9.0, -9.0, 0.0, 1.0, 2.0, 3.0, 50.0, -50.0]
    assert _slope(x_c, y_c, "lower") == 1.0
    assert _slope(x_c, y_c, "upper") == 1.0
    fit = _reg(x_c, y_c, [-1.0, 4.0], order="max")
    np.testing.assert_array_equal(fit["regression.points"]["x"], x_c)
    np.testing.assert_allclose(fit["Point.est"], [8.0, -49.0], rtol=1e-12)


def test_c_one_ulp_split_in_a_dimension_reduction_index_stays_bounded() -> None:
    x, y = _quantized_boundary_tie()
    test = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    fit = _reg(x, y, test, dim_red_method="equal", order="max")
    rx = fit["regression.points"]["x"]
    ry = fit["regression.points"]["y"]
    assert rx[-1] - rx[-2] <= 2 * math.ulp(rx[-1])
    assert abs(ry[-1] - ry[-2]) > 0.1
    slope = _slope(rx, ry, "upper")
    np.testing.assert_allclose(slope, (ry[-2] - ry[-4]) / (rx[-2] - rx[-4]), rtol=1e-12)
    assert fit["Point.est"][0] == ry[-1] + (1.0 - rx[-1]) * slope
    # The fitted response near X* = 1 is about 3; the single terminal segment
    # extrapolated it to the order of 1e14.
    assert abs(fit["Point.est"][0] - 3.0) < 1.0


def test_d_equal_slopes_on_separate_segments_are_both_retained() -> None:
    # Segment slopes 7, 2, 2: the NNS <= 13.0 rule averaged the last two
    # distinct coefficients, (7 + 2) / 2; the two nearest segments are both 2.
    x = [0.0, 1.0, 2.0, 3.0]
    y = [0.0, 7.0, 9.0, 11.0]
    assert _slope(x, y, "upper") == 2.0
    assert _slope(x, y, "lower") == 4.5

    # Segment slopes 1, 3, 1, 5: the upper trend is (1 + 5) / 2.
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [0.0, 1.0, 4.0, 5.0, 10.0]
    assert _slope(x, y, "upper") == 3.0
    assert _slope(x, y, "lower") == 2.0

    x = [0.0, 1.0, 2.0, 4.0, 6.0]
    y = [0.0, 2.0, 4.0, 8.0, 12.0]
    assert _slope(x, y, "lower") == 2.0
    assert _slope(x, y, "upper") == 2.0


def test_e_degenerate_regression_points_have_defined_trends() -> None:
    assert _slope([1.5], [2.0], "lower") == 0.0
    assert _slope([1.5], [2.0], "upper") == 0.0
    np.testing.assert_array_equal(_predict([-1.0, 1.5, 3.0], [1.5], [2.0]), [2.0, 2.0, 2.0])

    assert _slope([1.0, 3.0], [2.0, 6.0], "lower") == 2.0
    np.testing.assert_array_equal(
        _predict([0.0, 2.0, 4.0], [1.0, 3.0], [2.0, 6.0]), [0.0, 4.0, 8.0]
    )

    # One resolvable segment within reach: its own slope.
    x = [0.0, 1.0, 1.0 + math.ulp(1.0), 1.0 + 2 * math.ulp(1.0)]
    assert _slope(x, [0.0, 2.0, 7.0, -3.0], "upper") == 2.0
    assert _slope(x, [0.0, 2.0, 7.0, -3.0], "lower") == 2.0

    # No resolvable segment: zero slope.
    x = [1.0, 1.0 + math.ulp(1.0), 1.0 + 2 * math.ulp(1.0)]
    assert _slope(x, [0.0, 5.0, -5.0], "lower") == 0.0
    assert _slope(x, [0.0, 5.0, -5.0], "upper") == 0.0

    # Overflowing rise and run: the non-finite aggregate gives a zero slope.
    x = [-1.6e308, 0.0, 1.6e308]
    y = [-1.7e308, 0.0, 1.7e308]
    assert math.isfinite(_boundary_tolerance(_arr(x)))
    assert _slope(x, y, "upper") == 0.0
    np.testing.assert_array_equal(_predict([-1.7e308, 1.7e308], x, y), [-1.7e308, 1.7e308])

    fit = _reg(np.arange(1.0, 11.0), np.full(10, 5.0), [-5.0, 20.0])
    np.testing.assert_array_equal(fit["Point.est"], [5.0, 5.0])

    fit = _reg(np.ones(10), np.arange(1.0, 11.0), [0.0, 2.0])
    assert fit["regression.points"]["x"].size == 1
    np.testing.assert_array_equal(fit["Point.est"], np.repeat(fit["regression.points"]["y"], 2))

    fit = _reg([1.0, 3.0], [2.0, 6.0], [0.0, 5.0])
    np.testing.assert_array_equal(fit["Point.est"], [0.0, 10.0])
    fit = _reg(
        [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        [0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 8.0],
        [-1.0, 4.0],
        order="max",
    )
    np.testing.assert_array_equal(fit["regression.points"]["x"], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(fit["Point.est"], [-1.0, 9.0])

    # Tiny and huge scales and large offsets: the trend is scale-equivariant.
    x0 = np.array([0.0, 1.0, 3.0, 4.0])
    y0 = np.array([0.0, 1.0, 5.0, 8.0])
    for scale in (1e-300, 1e-12, 1e-6, 1e6, 1e12, 1e300):
        for offset in (0.0, 1.0, -1e9):
            xs = offset + scale * x0
            if np.unique(xs).size < xs.size or not np.all(np.isfinite(xs)):
                continue
            lower = _slope(xs, y0, "lower")
            upper = _slope(xs, y0, "upper")
            assert math.isfinite(lower) and math.isfinite(upper)
            if abs(offset) <= scale:
                np.testing.assert_allclose(lower * scale, 5.0 / 3.0, rtol=1e-12)
                np.testing.assert_allclose(upper * scale, 7.0 / 3.0, rtol=1e-12)
    fit = _reg(1e9 + x0, y0, 1e9 + np.array([-1.0, 5.0]), order="max")
    np.testing.assert_allclose(fit["Point.est"], [-5.0 / 3.0, 8.0 + 7.0 / 3.0], rtol=1e-12)

    # Sparse, noisy boundaries: finite predictions along the boundary trend.
    rng = np.random.default_rng(42)
    x = np.concatenate([rng.uniform(0.0, 1.0, 60), [4.0, 4.5, -3.0]])
    y = np.sin(3.0 * x) + rng.normal(0.0, 0.5, x.size)
    fit = _reg(x, y, [-10.0, 10.0])
    rx = fit["regression.points"]["x"]
    ry = fit["regression.points"]["y"]
    assert np.all(np.isfinite(fit["Point.est"]))
    np.testing.assert_array_equal(
        fit["Point.est"],
        [
            ry[0] + (-10.0 - rx[0]) * _slope(rx, ry, "lower"),
            ry[-1] + (10.0 - rx[-1]) * _slope(rx, ry, "upper"),
        ],
    )


def test_f_in_range_fits_local_derivatives_and_smoothing_are_unchanged() -> None:
    rng = np.random.default_rng(1208)
    for i in range(1, 26):
        n = int(rng.integers(2, 16))
        x = np.unique(np.round(rng.normal(0.0, 10.0 ** rng.uniform(-3, 3), n), 3))
        if x.size < 2:
            continue
        if x.size >= 3 and i % 3 == 0:
            x[-1] = x[-2] + math.ulp(x[-2])
        y = rng.normal(size=x.size)
        xin = np.concatenate([x, rng.uniform(x[0], x[-1], 40)])
        # In range the fit is R's approx(rule = 2, ties = "ordered").
        np.testing.assert_array_equal(_predict(xin, x, y), r_approx(x, y, xin, y[0], y[-1]))

        # Continuity: the extension leaves each boundary from the fitted endpoint.
        lower = _slope(x, y, "lower")
        upper = _slope(x, y, "upper")
        np.testing.assert_array_equal(_predict([x[0], x[-1]], x, y), [y[0], y[-1]])
        step = 4.0 * np.array([math.ulp(x[0]), math.ulp(x[-1])])
        edge = _predict([x[0] - step[0], x[-1] + step[1]], x, y)
        assert abs(edge[0] - y[0]) <= abs(lower) * 2 * step[0] + 2 * math.ulp(y[0])
        assert abs(edge[1] - y[-1]) <= abs(upper) * 2 * step[1] + 2 * math.ulp(y[-1])

    # The derivative table keeps each segment's own slope, even a near-vertical
    # one that the boundary trend passes over, and in-sample fits interpolate.
    xu = np.array([0.2, 0.4, 0.7, 1.0, 1.0 + math.ulp(1.0)])
    yu = np.array([1.0, 2.0, 3.0, 4.0, 9.0])
    fit: dict[str, Any] = nns_reg(xu, yu, order="max")
    np.testing.assert_array_equal(fit["derivative"]["Coefficient"], np.diff(yu) / np.diff(xu))
    assert fit["derivative"]["Coefficient"][3] > 1e15
    np.testing.assert_array_equal(fit["Fitted.xy"]["y.hat"], yu)

    # Smoothed fits extrapolate with the spline, not the boundary trend.
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(-2.0, 2.0, 80))
    y = x**3 - x + rng.normal(0.0, 0.2, 80)
    out = np.array([-4.0, -2.5, 0.3, 2.5, 4.0])
    fit = _reg(x, y, out, smooth=True)
    rx = fit["regression.points"]["x"]
    ry = fit["regression.points"]["y"]
    spline = smooth_spline(rx, ry, (_dependence(x, y) + 0.5) / 2.0)
    np.testing.assert_array_equal(fit["Point.est"], spline.predict(out))
