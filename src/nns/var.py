"""NNS.VAR nonparametric vector autoregression, plus the LPM/UPM VaR helpers.

``nns_var`` ports R's ``NNS.VAR``. ``lpm_var`` / ``upm_var`` (R's ``LPM.VaR`` /
``UPM.VaR``, partial-moment Value-at-Risk) live in this module too for
historical import paths; they are unrelated to the vector autoregression.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Real
from typing import Any, NotRequired, TypedDict, cast, overload

import numpy as np
from numpy.typing import NDArray

from nns._helpers import _has_factor_column, _reject_factor, _warn_unsupported
from nns._native import honours_ncores
from nns._rmean import (
    r_cor_matrix,
    r_cumsum,
    r_mean,
    r_pow,
    r_quantile,
    r_rank_average,
    r_round_array,
    r_sum,
)
from nns.core import lpm_ratio, upm_ratio

ObjectiveFn = Callable[[NDArray[np.float64], NDArray[np.float64]], float]

_METHOD1_GUARD_MESSAGE = "No Method 1 candidate produced a finite complete-coverage OOF objective."


class VarResult(TypedDict):
    """``nns_var`` result. ``h=0`` returns only the interpolated matrix and names."""

    interpolated_and_extrapolated: NDArray[np.float64]
    names: list[str]
    relevant_variables: NotRequired[NDArray[Any]]
    univariate: NotRequired[NDArray[np.float64]]
    multivariate: NotRequired[NDArray[np.float64]]
    ensemble: NotRequired[NDArray[np.float64]]
    validation: NotRequired[dict[str, Any]]


class _LagSpec(TypedDict):
    lags: list[list[int]]
    modulo: list[int]
    max: int


@honours_ncores
def nns_var(
    variables: Any,
    h: int,
    tau: int | Sequence[int] | Sequence[int | Sequence[int]] = 1,
    *,
    dim_red_method: str = "cor",
    naive_weights: bool = True,
    obj_fn: ObjectiveFn | None = None,
    objective: str = "min",
    status: bool = True,
    ncores: int | None = None,
    nowcast: bool = False,
    validation: str = "pipeline",
) -> VarResult:
    """Nonparametric VAR forecast, matching R's ``NNS.VAR``.

    ``variables`` is a 2-D numeric array-like (one column per series; a pandas
    DataFrame's column names are kept) and may contain NaN for missing or
    mixed-frequency observations. ``tau`` is a positive integer (lags
    ``1..tau`` for every variable), a sequence with one lag per variable, or a
    sequence of lag sequences (one per variable). ``obj_fn`` is an optional
    ``obj_fn(predicted, actual) -> float`` used for both the univariate
    ``nns_arma_optim`` and the multivariate stages; ``None`` uses R's MSE /
    co-movement default.

    ``relevant_variables`` lists, per variable, the lagged regressors whose
    dimension reduction coefficient meets the cross-validated threshold. They
    are the only regressors in the ``multivariate`` estimate:
    ``nns_stack(method=1, stack=False)`` (``nns_reg``) on them, each as its own
    dimension.

    ``validation="pipeline"`` (R14 default) rebuilds preprocessing and future
    predictors at the validation origin, before observing the held-out targets.
    ``validation="observed"`` (R's compatibility option; ``"conditional"`` is
    accepted as an alias) retains the older conditional split for an explicitly
    requested comparison; it is not the default forecasting test. As in R, the
    result's ``validation`` entry records the ``mode``, the validation
    ``origin`` and ``horizon``, and, in pipeline mode, the count of finite
    held-out targets per variable (``observed.targets``; ``None`` otherwise).

    For ``h == 0`` the result is a dictionary with ``interpolated_and_extrapolated``
    and ``names`` instead of R's bare data frame. ``nowcast`` (row labelling only
    in R) is accepted for API compatibility. ``ncores`` caps the native threads
    (see :func:`nns.set_num_threads`); R uses it for parallel ARMA.optim workers.
    """
    _warn_unsupported(nowcast=bool(nowcast))
    del status  # R console progress flag; NNS Python emits no console output.

    h_value = _var_validate_h(h)
    method = _var_validate_dim_red_method(dim_red_method)
    objective_value = _var_validate_objective(objective)
    if obj_fn is not None and not callable(obj_fn):
        raise TypeError("obj_fn must be callable or None.")
    if not isinstance(naive_weights, (bool, np.bool_)):
        raise TypeError("naive_weights must be True or False.")

    variables_matrix, names = _var_as_matrix(variables)
    lag_spec = _var_lags(tau, variables_matrix.shape[1])
    if h_value > 0:
        _var_check_sample_size(variables_matrix.shape[0], h_value, lag_spec["max"])

    # R: validation = c("pipeline", "observed"); "conditional" is the port's
    # earlier name for "observed" and remains accepted.
    if validation == "conditional":
        validation = "observed"
    if validation not in {"pipeline", "observed"}:
        raise ValueError("validation must be 'pipeline' or 'observed'.")
    n_rows = variables_matrix.shape[0]
    validation_h = (
        max(2 * h_value, math.ceil(0.2 * (n_rows - lag_spec["max"]))) if h_value > 0 else 0
    )
    origin = n_rows - validation_h
    if h_value > 0 and validation_h >= n_rows - lag_spec["max"]:
        raise ValueError(
            "The series is too short for the requested forecast horizon and lagged "
            "validation window."
        )
    validation_data = None
    if h_value > 0 and validation == "pipeline":
        prefix = _var_interpolate_and_extrapolate(
            variables_matrix[:origin],
            validation_h,
            tau=tau,
            names=names,
            obj_fn=obj_fn,
            objective=objective_value,
        )
        extended = np.vstack((prefix["interpolated_and_extrapolated"], prefix["univariate"]))
        validation_lags, _, _ = _var_lag_matrix(extended, lag_spec["lags"], names)
        validation_data = (
            validation_lags[:-validation_h],
            validation_lags[-validation_h:],
            variables_matrix[origin:],
        )

    first_stage = _var_interpolate_and_extrapolate(
        variables_matrix,
        h_value,
        tau=tau,
        names=names,
        obj_fn=obj_fn,
        objective=objective_value,
    )
    if h_value == 0:
        return first_stage

    interpolated = first_stage["interpolated_and_extrapolated"]
    univariate = first_stage["univariate"]
    multivariate_stage = _var_multivariate_stack_stage(
        interpolated,
        univariate,
        h=h_value,
        tau=tau,
        names=names,
        dim_red_method=method,
        obj_fn=obj_fn,
        objective=objective_value,
        validation_data=validation_data,
    )
    multivariate = cast(NDArray[np.float64], multivariate_stage["multivariate"])
    relevant_variables = cast(NDArray[Any], multivariate_stage["relevant_variables"])
    uni_weights, multi_weights = _var_ensemble_weights(
        relevant_variables,
        names,
        naive_weights=bool(naive_weights),
        tau=tau,
    )
    ensemble = univariate * uni_weights[np.newaxis, :] + multivariate * multi_weights[np.newaxis, :]

    # R: validation = list(mode, origin, horizon, observed.targets), the last
    # being colSums(is.finite(held-out targets)) in pipeline mode, else NULL.
    observed_targets = (
        None
        if validation_data is None
        else {
            name: float(count)
            for name, count in zip(
                names, np.sum(np.isfinite(validation_data[2]), axis=0), strict=True
            )
        }
    )
    return {
        "interpolated_and_extrapolated": interpolated,
        "relevant_variables": relevant_variables,
        "univariate": univariate,
        "multivariate": multivariate,
        "ensemble": ensemble,
        "names": names,
        "validation": {
            "mode": validation,
            "origin": float(origin),
            "horizon": float(validation_h),
            "observed.targets": observed_targets,
        },
    }


# --------------------------------------------------------------------------
# Validation and input coercion
# --------------------------------------------------------------------------


def _var_validate_h(h: Any) -> int:
    if isinstance(h, (bool, np.bool_)) or not isinstance(h, Real):
        raise TypeError("h must be a single non-negative integer.")
    value = float(h)
    if not math.isfinite(value) or value < 0 or value != math.floor(value):
        raise ValueError("h must be a single non-negative integer.")
    return int(value)


def _var_validate_dim_red_method(dim_red_method: Any) -> str:
    if not isinstance(dim_red_method, str) or dim_red_method.lower() not in {
        "cor",
        "nns.dep",
        "nns.caus",
        "all",
    }:
        raise ValueError('dim_red_method must be one of "cor", "NNS.dep", "NNS.caus", or "all".')
    return dim_red_method.lower()


def _var_validate_objective(objective: Any) -> str:
    if not isinstance(objective, str) or objective.lower() not in {"min", "max"}:
        raise ValueError("objective must be 'min' or 'max'.")
    return objective.lower()


def _var_as_matrix(variables: Any) -> tuple[NDArray[np.float64], list[str]]:
    """Coerce ``variables`` to a float matrix with unique, non-empty names."""
    raw_names: list[str] | None = None
    columns = getattr(variables, "columns", None)
    if columns is not None:
        raw_names = ["" if name is None else str(name) for name in list(columns)]
    try:
        matrix = np.asarray(variables, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("variables must be numeric.") from error
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError("variables must be a 2-D numeric matrix.")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("variables must be non-empty.")
    if np.any(np.isinf(matrix)):
        raise ValueError("variables contains infinite values.")
    empty = np.flatnonzero(np.all(np.isnan(matrix), axis=0))
    if empty.size:
        raise ValueError(
            "Variable(s) " + ", ".join(str(j + 1) for j in empty) + " contain only missing values."
        )

    n_vars = matrix.shape[1]
    if raw_names is None or len(raw_names) != n_vars:
        raw_names = [""] * n_vars
    names = [
        (name if name else f"x{j + 1}").replace(" - ", "...") for j, name in enumerate(raw_names)
    ]
    return matrix, _make_unique(names)


def _make_unique(names: Sequence[str]) -> list[str]:
    """R ``make.unique``: later duplicates get ``.1``, ``.2``, ... suffixes."""
    seen = set(names)
    counts: dict[str, int] = {}
    out: list[str] = []
    used: set[str] = set()
    for name in names:
        if name not in used:
            out.append(name)
            used.add(name)
            continue
        k = counts.get(name, 0)
        while True:
            k += 1
            candidate = f"{name}.{k}"
            if candidate not in seen and candidate not in used:
                break
        counts[name] = k
        out.append(candidate)
        used.add(candidate)
    return out


def _var_lag_values(value: Any) -> list[int]:
    """Validate one lag specification (an integer or a sequence of them)."""
    items = [value] if _is_lag_scalar(value) else list(value) if _is_sequence(value) else None
    if not items or not all(_is_lag_scalar(item) for item in items):
        _invalid_tau()
    lags = [int(item) for item in cast(list[Any], items)]
    if any(lag < 1 for lag in lags):
        _invalid_tau()
    return sorted(set(lags))


def _is_lag_scalar(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return False
    number = float(value)
    return math.isfinite(number) and number == math.floor(number)


def _is_sequence(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim == 1
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _invalid_tau() -> None:
    raise ValueError(
        "tau must be a positive integer, a sequence of positive integers with one lag per "
        "variable, or a sequence of positive-integer lag sequences (one per variable, or one "
        "shared by every variable)."
    )


def _var_lags(
    tau: int | Sequence[int] | Sequence[int | Sequence[int]],
    n_vars: int,
) -> _LagSpec:
    """Expand ``tau`` to one lag list per variable, mirroring R ``NNS.VAR``.

    ``modulo`` is each variable's ``nns_seas`` modulo, R's ``min(tau_i)`` with
    ``tau_i = tau[[min(i, length(tau))]]``: the smallest lag of the variable's own
    lag vector for a list ``tau``, and the variable's own lag for a vector.
    """
    if _is_lag_scalar(tau):
        lag = _var_lag_values(tau)[0]
        return {
            "lags": [list(range(1, lag + 1)) for _ in range(n_vars)],
            "modulo": [lag] * n_vars,
            "max": lag,
        }
    if isinstance(tau, (str, bytes)) or not _is_sequence(tau):
        _invalid_tau()
    entries = list(cast(Sequence[Any], tau))
    if not entries:
        _invalid_tau()

    if all(_is_lag_scalar(entry) for entry in entries):
        # A flat vector (R c(...)): one lag per variable, or a scalar.
        values = [_var_lag_values(entry)[0] for entry in entries]
        if len(values) == 1:
            return _var_lags(values[0], n_vars)
        if len(values) != n_vars:
            _invalid_tau()
        return {
            "lags": [[value] for value in values],
            # R 14.2 reads tau[[i]] for variable i, a vector included.
            "modulo": list(values),
            "max": max(values),
        }

    # A list of lag vectors (R list(...)): one per variable, or one shared.
    if len(entries) == 1:
        entries = entries * n_vars
    if len(entries) != n_vars:
        _invalid_tau()
    lags = [_var_lag_values(entry) for entry in entries]
    return {
        "lags": lags,
        "modulo": [min(lag) for lag in lags],
        "max": max(max(lag) for lag in lags),
    }


def _var_check_sample_size(n_rows: int, h: int, max_tau: int) -> None:
    # The multivariate stage holds out max(2h, 20%) of the lagged training rows
    # for validation and needs at least three fitting rows ahead of that window.
    n_lagged = n_rows - max_tau
    needed = max(2 * h + 3, 4)
    if n_lagged < needed:
        raise ValueError(
            f"Not enough observations: with h = {h} and max(tau) = {max_tau} the lagged "
            f"training sample has {max(n_lagged, 0)} rows but needs at least {needed}."
        )


# --------------------------------------------------------------------------
# Stage 1: interpolation / extrapolation and univariate forecasts
# --------------------------------------------------------------------------


def _var_interpolate_and_extrapolate(
    variables: NDArray[np.float64],
    h: int,
    tau: int | Sequence[int] | Sequence[int | Sequence[int]] = 1,
    names: Sequence[str] | None = None,
    obj_fn: ObjectiveFn | None = None,
    objective: str = "min",
) -> VarResult:
    """Fill missing values and generate univariate ARMA forecasts per column.

    Trailing NaNs use R14's fixed index-cell gradient extrapolation; interior
    NaNs use exact-support univariate interpolation. Observed values are never
    smoothed, and neither branch reselects a Stack model on the full panel.
    """
    from nns.arma import nns_arma_optim
    from nns.seasonality import nns_seas

    vars_matrix = np.asarray(variables, dtype=np.float64)
    if vars_matrix.ndim != 2:
        raise ValueError("variables must be a 2-D matrix.")
    if h < 0:
        raise ValueError("h must be non-negative.")

    n_rows, n_vars = vars_matrix.shape
    if names is None:
        names = [f"x{i + 1}" for i in range(n_vars)]
    if len(names) != n_vars:
        raise ValueError("names length must match number of variables.")
    lag_spec = _var_lags(tau, n_vars)

    interpolated = np.empty_like(vars_matrix)
    univariate_columns: list[NDArray[np.float64]] = []

    for j in range(n_vars):
        x = vars_matrix[:, j]
        observed = np.flatnonzero(~np.isnan(x))
        if observed.size == 0:
            raise ValueError("Variable contains only missing values.")
        missing = np.flatnonzero(np.isnan(x))
        index = observed.astype(np.float64) + 1.0
        filled = x.copy()

        if missing.size and observed[-1] < n_rows - 1:
            # R14 preserves the historical index-cell extrapolator here.
            at = missing.astype(np.float64) + 1.0
            fill = _var_index_fit(index, x[observed], at)
            filled[missing] = np.asarray(fill, dtype=np.float64).reshape(-1)
        elif missing.size:
            filled[missing] = _var_linear_index_fit(
                index, x[observed], missing.astype(np.float64) + 1.0
            )
        interpolated[:, j] = filled

        if h > 0:
            periods: NDArray[np.int64] | None
            try:
                periods = nns_seas(filled, modulo=lag_spec["modulo"][j], mod_only=False)["periods"]
                if not isinstance(periods, np.ndarray) or periods.size == 0:
                    periods = None
            except Exception:
                periods = None
            result = nns_arma_optim(
                filled,
                h=h,
                seasonal_factor=periods,
                negative_values=float(np.min(filled)) < 0.0,
                obj_fn=obj_fn,
                objective=objective,
            )
            univariate_columns.append(np.asarray(result["results"], dtype=np.float64).reshape(-1))

    positive = np.nanmin(vars_matrix, axis=0) > 0.0
    interpolated[:, positive] = np.maximum(0.0, interpolated[:, positive])

    if h == 0:
        return {
            "interpolated_and_extrapolated": interpolated,
            "names": list(names),
        }

    return {
        "interpolated_and_extrapolated": interpolated,
        "univariate": np.column_stack(univariate_columns),
        "names": list(names),
    }


def _var_index_fit(
    index: NDArray[np.float64],
    values: NDArray[np.float64],
    at: NDArray[np.float64],
) -> NDArray[np.float64]:
    """R14 .nns_var_index_fit: nearest index cell plus boundary-gradient extension."""
    from nns.central_tendencies import nns_gravity, nns_rescale
    from nns.copula import nns_copula
    from nns.dependence import nns_dep
    from nns.regression import nns_reg

    if values.size < 2:
        return np.full(at.size, values[-1] if values.size else np.nan)
    dep = float(nns_dep(index, values, asym=True)["Dependence"])
    matrix = np.column_stack(
        (nns_rescale(index, 0, 1), nns_rescale(index, 0, 1), nns_rescale(values, 0, 1))
    )
    dep = r_mean(np.array([dep, float(nns_copula(matrix))]))  # R: mean(c(dep, copula))
    if not np.isfinite(dep):
        dep = 0.1
    depth = math.floor(dep * 10)
    if values.size < 100:
        depth //= 2
    order: Any = "max" if dep == 1 else max(1, depth)
    rp = np.unique(nns_reg(index, values, order=order, type="REG", multivariate_call=True)["x"])
    cells = np.searchsorted(rp, index, side="right")
    ids = np.asarray([f"{v}.{v}" for v in cells])
    groups = [np.flatnonzero(ids == key) for key in np.unique(ids)]
    rx = np.asarray([nns_gravity(index[g]) for g in groups])
    ry = np.asarray([nns_gravity(values[g]) for g in groups])

    def nearest(q: float) -> float:
        span = max(float(np.max(rx)), q) - min(float(np.min(rx)), q)
        if math.isfinite(span) and span > 0:
            d = (rx - q) * (1.0 / span)
            scores = 2 * (d * d + np.abs(d))
            scores[scores == 0] = 1e-10
        else:
            scores = np.full(rx.size, 1e-10)
        return float(ry[np.argmin(scores)])

    estimates = np.asarray([nearest(float(q)) for q in at])
    lo, hi = float(np.min(index)), float(np.max(index))
    outside = np.flatnonzero((at < lo) | (at > hi))
    if outside.size:
        center = float(nns_gravity(rx))
        for i in outside:
            boundary = float(np.clip(at[i], lo, hi))
            mid = (boundary + center) / 2
            near = (boundary + mid) / 2
            e = nearest(boundary)
            gradients = [
                (e - nearest(q)) / max(math.sqrt(2 * (boundary - q) ** 2), 1e-10)
                for q in (center, mid, near)
            ]
            gradient = (3 * gradients[0] + 2 * gradients[1] + gradients[2]) / 6
            estimates[i] = math.sqrt(2 * (float(at[i]) - boundary) ** 2) * gradient + e
    return estimates


def _var_linear_index_fit(
    index: NDArray[np.float64],
    values: NDArray[np.float64],
    at: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fit a series on its index (``order="max"``) and evaluate it at ``at``."""
    if index.size < 2:
        return np.full(at.size, float(values[0]))
    from nns.regression import nns_reg

    fitted = nns_reg(
        index,
        values,
        order="max",
        type="REG",
        point_est=at,
        plot=False,
        point_only=True,
        dist=None,
    )["Point.est"]
    return np.asarray(fitted, dtype=np.float64).reshape(-1)


# --------------------------------------------------------------------------
# Stage 2: multivariate estimates
# --------------------------------------------------------------------------


def _r_mean(values: NDArray[np.float64]) -> float:
    """R's two-pass ``mean()``: exact for constant vectors, so a constant
    prediction has exactly zero co-movement (as in R) rather than a ~1e-17
    residue that turns the ratio objective into a huge finite value."""
    mean = math.fsum(values.tolist()) / values.size
    if math.isfinite(mean):
        mean += math.fsum((values - mean).tolist()) / values.size
    return mean


def _var_default_objective(predicted: NDArray[np.float64], actual: NDArray[np.float64]) -> float:
    """R NNS.VAR default: MSE / (Co.LPM + Co.UPM), Inf when the denominator is 0."""
    from nns.co_moments import co_lpm, co_upm

    predicted_values = np.asarray(predicted, dtype=np.float64)
    actual_values = np.asarray(actual, dtype=np.float64)
    if not (predicted_values.size and actual_values.size):
        return float("inf")
    target_p = _r_mean(predicted_values)
    target_a = _r_mean(actual_values)
    divisor = float(
        co_lpm(1.0, predicted_values, actual_values, target_p, target_a)
        + co_upm(1.0, predicted_values, actual_values, target_p, target_a)
    )
    if divisor == 0.0:
        return float("inf")
    return float(np.mean((predicted_values - actual_values) ** 2) / divisor)


def _var_multivariate_stack_stage(
    interpolated: NDArray[np.float64],
    univariate: NDArray[np.float64],
    h: int,
    tau: int | Sequence[int] | Sequence[int | Sequence[int]] = 1,
    names: Sequence[str] | None = None,
    dim_red_method: str = "cor",
    obj_fn: ObjectiveFn | None = None,
    objective: str = "min",
    validation_data: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
    | None = None,
) -> dict[str, object]:
    """Multivariate ``nns_stack`` forecasts over the lagged VAR design.

    Per variable, the relevant variables are the regressors the cross-validated
    dimension reduction threshold keeps, and the estimate is ``nns_stack`` on
    exactly those regressors, trained on the observed lagged rows and evaluated
    on the ``h`` forecast-period rows (built from the univariate forecasts).
    """
    interpolated_matrix = np.asarray(interpolated, dtype=np.float64)
    univariate_matrix = np.asarray(univariate, dtype=np.float64)
    if interpolated_matrix.ndim != 2:
        raise ValueError("interpolated must be a 2-D matrix.")
    if univariate_matrix.ndim != 2:
        raise ValueError("univariate must be a 2-D matrix.")
    if h <= 0:
        raise ValueError("h must be positive for multivariate stage.")
    n_rows, n_vars = interpolated_matrix.shape
    if n_rows == 0 or n_vars == 0:
        raise ValueError("interpolated must be non-empty.")
    if univariate_matrix.shape != (h, n_vars):
        raise ValueError("univariate shape must be (h, n_variables).")
    objective_value = _var_validate_objective(objective)
    dim_red_value = _var_validate_dim_red_method(dim_red_method)

    if names is None:
        names = [f"x{i + 1}" for i in range(n_vars)]
    if len(names) != n_vars:
        raise ValueError("names length must match number of variables.")
    names_list = list(names)

    lag_spec = _var_lags(tau, n_vars)
    _var_check_sample_size(n_rows, h, lag_spec["max"])
    new_values = np.vstack((interpolated_matrix, univariate_matrix))
    lagged, lagged_names, _ = _var_lag_matrix(new_values, lag_spec["lags"], names_list)
    lagged_train = lagged[:-h, :]
    stack_obj_fn = _var_default_objective if obj_fn is None else obj_fn
    # Mirror R NNS.VAR: only the built-in co-movement ratio objective (no user
    # obj_fn, objective == "min") may fall back to plain MSE when every Method 1
    # candidate is non-finite. A user objective is never overridden.
    use_default_objective = obj_fn is None and objective_value == "min"

    multivariate_outputs: list[NDArray[np.float64]] = []
    relevant_variables: list[list[str]] = []
    for i in range(n_vars):
        # Column i is variable i's contemporaneous (tau_0) column.
        lagged_iv = np.delete(lagged_train, i, axis=1)
        lagged_dv = lagged_train[:, i]
        iv_names = lagged_names[:i] + lagged_names[i + 1 :]
        ts_test = max(2 * h, math.ceil(0.2 * lagged_dv.size))

        fold = None
        if validation_data is not None:
            validation_train, validation_test, validation_actual = validation_data
            observed = np.isfinite(validation_actual[:, i])
            if not np.any(observed):
                raise ValueError("A target has no observed values in the validation window.")
            fold = {
                "IVs.train": np.delete(validation_train, i, axis=1),
                "DV.train": validation_train[:, i],
                "IVs.test": np.delete(validation_test, i, axis=1)[observed],
                "DV.test": validation_actual[observed, i],
            }

        # Relevant variables (NNS 11.6): the regressors whose dimension
        # reduction coefficient meets the cross-validated threshold
        relevant = _var_relevant(
            lagged_iv,
            lagged_dv,
            ts_test=ts_test,
            obj_fn=stack_obj_fn,
            objective=objective_value,
            dim_red_method=dim_red_value,
            _validation=fold,
        )
        relevant_variables.append([iv_names[k] for k in relevant])

        # Multivariate estimate: nns_stack (Method 1, nns_reg) on exactly the
        # relevant variables, each its own dimension.
        # Forecast-period regressors: the last h rows of the lag matrix built on the
        # series extended with the univariate forecasts (rows n+1..n+h).
        # tail(IV, h) of the training rows was an in-sample refit of the last h
        # observed periods.
        forecast_iv = np.delete(lagged, i, axis=1)[-h:, :]
        result = _var_fit_stack(
            lagged_iv[:, relevant],
            lagged_dv,
            forecast_iv[:, relevant],
            ts_test=ts_test,
            obj_fn=stack_obj_fn,
            objective=objective_value,
            use_default_objective=use_default_objective,
            dim_red_method=dim_red_value,
            _validation=None
            if fold is None
            else {
                **fold,
                "IVs.train": fold["IVs.train"][:, relevant],
                "IVs.test": fold["IVs.test"][:, relevant],
            },
        )

        nns_dv = np.asarray(result["stack"], dtype=np.float64).reshape(-1)[:h].copy()
        missing = np.isnan(nns_dv)
        nns_dv[missing] = univariate_matrix[missing, i]
        multivariate_outputs.append(nns_dv)

    max_relevant = max((len(col) for col in relevant_variables), default=0)
    rv_matrix = np.full((max_relevant, n_vars), None, dtype=object)
    for col_idx, col in enumerate(relevant_variables):
        rv_matrix[: len(col), col_idx] = col

    return {
        "multivariate": np.column_stack(multivariate_outputs),
        "relevant_variables": rv_matrix,
        "names": names_list,
    }


def _var_fit_stack(
    ivs_train: NDArray[np.float64],
    dv_train: NDArray[np.float64],
    ivs_test: NDArray[np.float64],
    *,
    ts_test: int,
    obj_fn: ObjectiveFn,
    objective: str,
    use_default_objective: bool,
    dim_red_method: str,
    _validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """NNS.VAR's ``nns_stack`` call (``method=1``, ``stack=False``). The built-in
    co-movement ratio objective falls back to plain MSE when it is undefined for
    every Method 1 candidate; a user objective is never overridden."""
    from nns.stack import Objective, nns_stack

    stack_args: dict[str, Any] = {
        "ivs_test": ivs_test,
        "ts_test": ts_test,
        "folds": 1,
        "method": 1,
        "dim_red_method": dim_red_method,
        "order": None,
        "stack": False,
        "dist": None,
        "type": "REG",
        "_validation": _validation,
    }
    try:
        return nns_stack(
            ivs_train, dv_train, obj_fn=obj_fn, objective=cast(Objective, objective), **stack_args
        )
    except ValueError as error:
        if not (use_default_objective and str(error) == _METHOD1_GUARD_MESSAGE):
            raise
        return nns_stack(
            ivs_train, dv_train, obj_fn=_var_mse_objective, objective="min", **stack_args
        )


def _var_mse_objective(predicted: NDArray[np.float64], actual: NDArray[np.float64]) -> float:
    predicted_values = np.asarray(predicted, dtype=np.float64)
    actual_values = np.asarray(actual, dtype=np.float64)
    return float(np.mean((predicted_values - actual_values) ** 2))


def _var_relevant(
    ivs_train: NDArray[np.float64],
    dv_train: NDArray[np.float64],
    *,
    ts_test: int,
    obj_fn: ObjectiveFn,
    objective: str,
    dim_red_method: str,
    _validation: dict[str, Any] | None = None,
) -> list[int]:
    """R ``.nns_var_relevant``: relevant variables as NNS 11.6's NNS.VAR found them.

    Cross-validates the dimension reduction threshold over NNS 11.6's
    ``NNS.stack`` cutoff grid (validated on the last ``ts_test`` rows) and
    returns the column indices of every regressor whose coefficient meets it.
    """
    from nns.central_tendencies import nns_gravity
    from nns.regression import nns_reg

    x = np.asarray(ivs_train, dtype=np.float64)
    y = np.asarray(dv_train, dtype=np.float64)
    n_rows, n = x.shape
    if n == 1:
        return [0]
    reg_args: dict[str, Any] = {
        "plot": False,
        "residual_plot": False,
        "order": None,
        "ncores": 1,
        "type": "REG",
    }

    def coefficients(xs: NDArray[np.float64], ys: NDArray[np.float64]) -> NDArray[np.float64]:
        if dim_red_method == "cor":
            # R: cor(data.matrix(cbind(y, x)), method = "spearman")[-1, 1], whose
            # zero-spread columns are NA (kept and then zeroed with the cutoffs).
            columns = [r_rank_average(ys)]
            columns += [r_rank_average(xs[:, j]) for j in range(xs.shape[1])]
            ranks = np.column_stack(columns)
            return r_cor_matrix(ranks)[1:, 0]
        fit = nns_reg(xs, ys, dim_red_method=dim_red_method, point_only=True, **reg_args)
        return np.asarray(fit["equation"]["Coefficient"], dtype=np.float64)[:n]

    def rounded(values: NDArray[np.float64]) -> NDArray[np.float64]:
        # R abs(round(x, digits = 2)), with R's own rounding rule (nmath fround).
        return np.abs(r_round_array(np.asarray(values, dtype=np.float64), 2))

    split = n_rows - ts_test
    cv_x, cv_x_test = x[:split], x[split:]
    cv_y, actual = y[:split], y[split:]

    if _validation is not None:
        cv_x, cv_x_test = _validation["IVs.train"], _validation["IVs.test"]
        cv_y, actual = _validation["DV.train"], _validation["DV.test"]
    cutoffs_2 = rounded(coefficients(cv_x, cv_y))
    cutoffs_1 = rounded(coefficients(x, y)) if _validation is None else cutoffs_2
    var_cutoffs = np.minimum(cutoffs_1, (cutoffs_1 + cutoffs_2) / 2.0)
    in_range = (var_cutoffs < 1.0) & (var_cutoffs >= 0.0)
    var_cutoffs = var_cutoffs[np.isnan(var_cutoffs) | in_range]
    var_cutoffs[np.isnan(var_cutoffs)] = 0.0
    cutoffs = sorted(set(var_cutoffs.tolist()), reverse=True)[1:] or [0.0]
    if n == 2 and 0.0 not in cutoffs:
        cutoffs.append(0.0)

    scores: list[float] = []
    for cutoff in cutoffs:
        fit = nns_reg(
            cv_x,
            cv_y,
            point_est=cv_x_test,
            dim_red_method=dim_red_method,
            threshold=cutoff,
            point_only=True,
            **reg_args,
        )
        predicted = np.asarray(fit["Point.est"], dtype=np.float64).reshape(-1).copy()
        missing = np.isnan(predicted)
        if missing.any() and not missing.all():
            predicted[missing] = nns_gravity(predicted[~missing])
        scores.append(float(obj_fn(predicted, actual)))

    # R which.min / which.max: first optimum, NaN ignored
    values = np.asarray(scores, dtype=np.float64)
    candidates = np.flatnonzero(~np.isnan(values))
    best = 0
    if candidates.size:
        subset = values[candidates]
        best = int(candidates[np.argmin(subset) if objective == "min" else np.argmax(subset)])
    threshold = cutoffs[best]

    # Every regressor the threshold keeps (positive or negative coefficient)
    selection_x, selection_y = (x, y) if _validation is None else (cv_x, cv_y)
    fit = nns_reg(
        selection_x,
        selection_y,
        dim_red_method=dim_red_method,
        threshold=threshold,
        point_only=True,
        **reg_args,
    )
    coefficient = np.asarray(fit["equation"]["Coefficient"], dtype=np.float64)[:n]
    return np.flatnonzero(coefficient != 0.0).tolist() or list(range(n))


def _var_ensemble_weights(
    relevant_variables: NDArray[Any],
    names: Sequence[str],
    *,
    naive_weights: bool,
    tau: int | Sequence[int] | Sequence[int | Sequence[int]] = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Univariate share = fraction of the relevant regressors that are the
    variable's own lags; lagged names map to variables exactly (never parsed)."""
    names_list = list(names)
    n_vars = len(names_list)
    uni = np.full(n_vars, 0.5, dtype=np.float64)
    if naive_weights:
        return uni, 1.0 - uni

    rv = np.asarray(relevant_variables, dtype=object)
    if rv.ndim != 2 or rv.shape[1] != n_vars:
        raise ValueError("relevant_variables shape must match variable names.")

    lag_spec = _var_lags(tau, n_vars)
    source = dict(zip(*_var_lag_names(names_list, lag_spec["lags"]), strict=True))
    for i, given_var in enumerate(names_list):
        observed = [
            source[str(value)]
            for value in rv[:, i].tolist()
            if value is not None
            and not (isinstance(value, float) and np.isnan(value))
            and str(value) in source
        ]
        if observed:
            uni[i] = sum(value == given_var for value in observed) / len(observed)

    return uni, 1.0 - uni


# --------------------------------------------------------------------------
# Lag matrix
# --------------------------------------------------------------------------


def _var_lag_names(
    names: Sequence[str],
    lags: Sequence[Sequence[int]],
) -> tuple[list[str], list[str]]:
    """Lagged column names and the variable behind each column: every
    variable's ``_tau_0`` column first, then each variable's lags."""
    var_names = [name.replace('"', "") for name in names]
    col_names = [f"{name}_tau_0" for name in var_names]
    col_source = list(names)
    for j, name in enumerate(var_names):
        for lag in lags[j]:
            col_names.append(f"{name}_tau_{lag}")
            col_source.append(names[j])
    return _make_unique(col_names), col_source


def _var_lag_matrix(
    x: NDArray[np.float64],
    lags: Sequence[Sequence[int]],
    names: Sequence[str],
) -> tuple[NDArray[np.float64], list[str], list[str]]:
    arr = np.asarray(x, dtype=np.float64)
    n_rows, n_vars = arr.shape
    max_tau = max(max(lag) for lag in lags)
    if n_rows <= max_tau:
        raise ValueError("Not enough rows to build the lag matrix for the requested tau.")
    rows = np.arange(max_tau, n_rows)
    columns = [arr[rows, j] for j in range(n_vars)]
    for j in range(n_vars):
        columns.extend(arr[rows - lag, j] for lag in lags[j])
    col_names, col_source = _var_lag_names(names, lags)
    return np.column_stack(columns), col_names, col_source


def _lag_mtx(
    x: NDArray[np.float64],
    tau: int | Sequence[int] | Sequence[int | Sequence[int]],
    names: Sequence[str] | None = None,
) -> tuple[NDArray[np.float64], list[str]]:
    """Build an R-compatible lag matrix for VAR-style feature construction."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("x must be a 2-D array.")
    n_vars = arr.shape[1]
    var_names = list(names) if names is not None else [f"var{idx + 1}" for idx in range(n_vars)]
    matrix, col_names, _ = _var_lag_matrix(arr, _var_lags(tau, n_vars)["lags"], var_names)
    return matrix, col_names


# --------------------------------------------------------------------------
# LPM / UPM Value-at-Risk (R LPM.VaR / UPM.VaR)
# --------------------------------------------------------------------------


@overload
def lpm_var(percentile: float, degree: float, x: NDArray[np.float64]) -> float: ...


@overload
def lpm_var(
    percentile: Sequence[float] | NDArray[np.float64], degree: float, x: NDArray[np.float64]
) -> NDArray[np.float64]: ...


def lpm_var(
    percentile: float | Sequence[float] | NDArray[np.float64],
    degree: float,
    x: NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Lower partial-moment VaR matching R's ``LPM.VaR``.

    Returns the target ``t`` with ``LPM.ratio(degree, t, x) = percentile``.
    ``percentile`` may be a scalar (returns a float) or array-like (returns an
    ndarray of the same shape, like R's vectorised call); values are clamped to
    ``[0, 1]``. Missing ``x`` values are dropped. ``degree=0`` is the type-7
    (linear) sample quantile, infinite values included; a positive degree
    needs finite values.
    """
    return _partial_moment_var(percentile, degree, x, lower=True)


@overload
def upm_var(percentile: float, degree: float, x: NDArray[np.float64]) -> float: ...


@overload
def upm_var(
    percentile: Sequence[float] | NDArray[np.float64], degree: float, x: NDArray[np.float64]
) -> NDArray[np.float64]: ...


def upm_var(
    percentile: float | Sequence[float] | NDArray[np.float64],
    degree: float,
    x: NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Upper partial-moment VaR matching R's ``UPM.VaR``.

    Returns the target ``t`` with ``UPM.ratio(degree, t, x) = percentile``.
    ``percentile`` may be a scalar (returns a float) or array-like (returns an
    ndarray of the same shape); values are clamped to ``[0, 1]``. Missing ``x``
    values are dropped; as in :func:`lpm_var`, ``degree=0`` is a quantile that
    includes infinite values and a positive degree needs finite values.
    """
    return _partial_moment_var(percentile, degree, x, lower=False)


def _partial_moment_var(
    percentile: float | Sequence[float] | NDArray[np.float64],
    degree: float,
    x: NDArray[np.float64],
    *,
    lower: bool,
) -> float | NDArray[np.float64]:
    _reject_factor(x, "`x`")
    if _has_factor_column(x):
        raise ValueError("`x` must be numeric, not a factor.")
    values = _var_values(x)
    requested = np.asarray(percentile, dtype=np.float64)
    pcts = np.clip(requested.reshape(-1), 0.0, 1.0)
    # LPM.ratio(t) = p; UPM.ratio(t) = p is equivalent to LPM.ratio(t) = 1 - p
    # for the quantile and the integer-degree inversion.
    lpm_pcts = pcts if lower else 1.0 - pcts
    if degree == 0:
        # R: stats::quantile(x, percentile) (type 7), infinite values included.
        out = r_quantile(values, lpm_pcts, 7)
    elif not np.all(np.isfinite(values)):
        # A positive-degree partial moment of an infinite value is infinite, so
        # no target solves the inversion (R: .nns_finite(x, "x"), NNS#231).
        raise ValueError("`x` must be finite.")
    elif _is_supported_integer_degree(degree):
        solve = _lpm_var_integer_solver(int(degree), values)
        out = np.array([solve(float(p)) for p in lpm_pcts], dtype=np.float64)
    else:
        ratio = lpm_ratio if lower else upm_ratio
        out = np.array(
            [_var_uniroot(ratio, float(p), degree, values) for p in pcts], dtype=np.float64
        )
    if requested.ndim == 0:
        return float(out[0])
    return out.reshape(requested.shape)


def _var_uniroot(
    ratio: Callable[..., Any],
    pct: float,
    degree: float,
    values: NDArray[np.float64],
) -> float:
    """Fractional degree: solve ``ratio(degree, t, x) = p`` on [min, max], as R's uniroot().

    The ratio is monotone in the target, so a bracketing root finder at a tolerance
    relative to the range of ``x`` replaces R 13.3's optimize() on ``|ratio - p|``,
    which stopped at its default absolute tolerance (about 1.2e-4 in x units).
    A root at or beyond an end of the support returns that end.
    """
    xmin = float(np.min(values))
    xmax = float(np.max(values))
    if xmin == xmax:
        return xmin

    def gap(target: float) -> float:
        return float(ratio(degree, target, values)) - pct

    gap_lower = gap(xmin)
    gap_upper = gap(xmax)
    if gap_lower == 0.0:
        return xmin
    if gap_upper == 0.0:
        return xmax
    if np.sign(gap_lower) == np.sign(gap_upper):
        return xmin if abs(gap_lower) <= abs(gap_upper) else xmax

    from nns.diff import _zeroin2

    tol = _UNIROOT_TOL * (xmax - xmin)
    return _zeroin2(gap, xmin, xmax, gap_lower, gap_upper, tol, 1000)


_UNIROOT_TOL = float(np.finfo(float).eps ** 0.5)


def _is_supported_integer_degree(degree: float) -> bool:
    return math.isfinite(float(degree)) and float(degree) == int(degree) and 1 <= int(degree) <= 4


def _lpm_var_integer(pct: float, degree: int, values: NDArray[np.float64]) -> float:
    """Exact integer-degree LPM VaR inversion matching R NNS 13.0 (one percentile)."""
    return _lpm_var_integer_solver(degree, values)(pct)


def _lpm_var_integer_solver(degree: int, values: NDArray[np.float64]) -> Callable[[float], float]:
    """Build the integer-degree LPM VaR inversion once and return a per-percentile solver.

    Mirrors R's ``.NNS_LPM_VaR_integer``: within an interval between sorted
    unique observations, LPM_d(t) and UPM_d(t) are degree-d polynomials in t,
    so VaR solves ``(1 - p) * LPM_d(t) - p * UPM_d(t) = 0`` exactly on the
    located order-statistic interval. The sort and prefix powers depend only on
    ``x``, so a vector of percentiles shares them (as R's vectorised call does).
    """
    n = values.size
    x_sorted = np.sort(values)
    # Center at the sorted median: (t - x) is translation-invariant, so results
    # are mathematically identical, but prefix powers are built at deviation
    # scale, eliminating catastrophic cancellation for level-shifted data.
    shift = float(x_sorted[(n + 1) // 2 - 1])
    x_sorted = x_sorted - shift
    x_min = float(x_sorted[0])
    x_max = float(x_sorted[-1])
    if n == 1 or x_min == x_max:
        constant = x_min + shift
        return lambda pct: constant

    unique_x, counts = np.unique(x_sorted, return_counts=True)
    k_break = np.cumsum(counts)

    prefix_power = np.zeros((degree + 1, unique_x.size), dtype=np.float64)
    total_power = np.zeros(degree + 1, dtype=np.float64)
    prefix_power[0] = k_break
    total_power[0] = float(n)
    for j in range(1, degree + 1):
        # R: x_power <- x_sorted^j; cumsum(x_power)[k_break]; sum(x_power) (long double).
        x_power = r_pow(x_sorted, float(j))
        prefix_power[j] = r_cumsum(x_power)[k_break - 1]
        total_power[j] = r_sum(x_power)

    lpm = np.zeros(unique_x.size, dtype=np.float64)
    upm = np.zeros(unique_x.size, dtype=np.float64)
    for j in range(degree + 1):
        coef = float(math.comb(degree, j))
        t_power = r_pow(unique_x, float(degree - j))
        lpm = lpm + coef * float(r_pow(-1.0, float(j))) * t_power * prefix_power[j]
        suffix_power = total_power[j] - prefix_power[j]
        upm = upm + coef * float(r_pow(-1.0, float(degree - j))) * t_power * suffix_power

    with np.errstate(invalid="ignore", divide="ignore"):
        ratio_break = lpm / (lpm + upm)
    ratio_break[np.isnan(ratio_break)] = 0.0
    ratio_break = np.clip(ratio_break, 0.0, 1.0)
    # Protect interval location from tiny floating-point non-monotonicity.
    ratio_break = np.maximum.accumulate(ratio_break)
    ratio_break[0] = 0.0
    ratio_break[-1] = 1.0

    def solve(pct: float) -> float:
        return _lpm_var_integer_interval(
            pct, degree, shift, x_min, x_max, unique_x, ratio_break, prefix_power, total_power
        )

    return solve


def _lpm_var_integer_interval(
    pct: float,
    degree: int,
    shift: float,
    x_min: float,
    x_max: float,
    unique_x: NDArray[np.float64],
    ratio_break: NDArray[np.float64],
    prefix_power: NDArray[np.float64],
    total_power: NDArray[np.float64],
) -> float:
    if pct <= 0.0:
        return x_min + shift
    if pct >= 1.0:
        return x_max + shift

    interval = int(np.searchsorted(ratio_break, pct, side="right"))
    interval = max(interval, 1)
    interval = min(interval, unique_x.size - 1)

    lower = float(unique_x[interval - 1])
    upper = float(unique_x[interval])
    if lower == upper:
        return lower + shift

    interval_prefix = prefix_power[:, interval - 1]

    def raw_moments(t: float) -> tuple[float, float]:
        lpm_raw = 0.0
        upm_raw = 0.0
        for j in range(degree + 1):
            coef = float(math.comb(degree, j))
            t_power = float(r_pow(t, float(degree - j)))
            lpm_raw += coef * float(r_pow(-1.0, float(j))) * t_power * float(interval_prefix[j])
            suffix = float(total_power[j]) - float(interval_prefix[j])
            upm_raw += coef * float(r_pow(-1.0, float(degree - j))) * t_power * suffix
        return lpm_raw, upm_raw

    def root_value(t: float) -> float:
        lpm_raw, upm_raw = raw_moments(t)
        return (1.0 - pct) * lpm_raw - pct * upm_raw

    # The ratio residual is dimensionless, unlike root_value, whose size scales with x**degree.
    def ratio_gap(t: float) -> float:
        lpm_raw, upm_raw = raw_moments(t)
        total = lpm_raw + upm_raw
        return lpm_raw / total - pct if total != 0.0 else math.nan

    f_lower = root_value(lower)
    f_upper = root_value(upper)
    g_lower = ratio_gap(lower)
    g_upper = ratio_gap(upper)
    tol = _VAR_RATIO_TOL

    if math.isfinite(g_lower) and abs(g_lower) <= tol:
        return lower + shift
    if math.isfinite(g_upper) and abs(g_upper) <= tol:
        return upper + shift

    if math.isfinite(f_lower) and math.isfinite(f_upper) and f_lower * f_upper <= 0.0:
        from nns.diff import _zeroin2

        # A tolerance on t does not bound the residual where the ratio is steep.
        root_tol = float(np.finfo(float).eps) ** 2 * (upper - lower)
        root = _zeroin2(root_value, lower, upper, f_lower, f_upper, root_tol, 1000)
        return min(max(root, lower), upper) + shift

    # No sign change, from rounding at a break: take the closer endpoint.
    return (lower if abs(g_lower) <= abs(g_upper) else upper) + shift


_VAR_RATIO_TOL = float(np.finfo(float).eps ** 0.75)


def _var_values(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """R ``.nns_var_sample``: missing values dropped; infinite values kept."""
    values = np.asarray(x, dtype=np.float64).reshape(-1)
    values = values[~np.isnan(values)]
    if values.size == 0:
        raise ValueError("x must contain at least one non-NA numeric value.")
    return values
