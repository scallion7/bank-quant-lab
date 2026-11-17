"""Bounded model hedging under common notional and transaction-cost constraints.

Hedge weights are signed multiples of USD 1,000,000 face.  Financing cash is an
instantaneous accounting offset, not an assumption of free long-term borrowing.
"""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.optimize import minimize

from .core import BP, Bond, ZeroCurve, key_rate_dv01, parallel_dv01, portfolio_value, price

UNIT_NOTIONAL = 1_000_000.0
CONSTRAINT_TOLERANCE = 1e-6  # million-dollar face units, i.e. one USD of face


def _settings(settings: dict) -> dict[str, float]:
    required = {"gross_limit", "per_instrument_limit", "cost_bps", "ridge"}
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError(f"hedging settings must contain exactly {sorted(required)}")
    parsed = {}
    for key, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{key} must be a finite nonnegative number")
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
        parsed[key] = float(value)
    return parsed


def _covariance_factor(risk_covariance: np.ndarray, dimension: int) -> np.ndarray:
    """Return R with R.T @ R = C, apart from tolerance-level PSD clipping."""
    covariance = np.asarray(risk_covariance)
    if np.iscomplexobj(covariance):
        raise ValueError("risk_covariance must be real")
    try:
        covariance = np.asarray(covariance, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("risk_covariance must contain real numbers") from exc
    if covariance.shape != (dimension, dimension):
        raise ValueError(f"risk_covariance must have shape ({dimension}, {dimension})")
    if not np.all(np.isfinite(covariance)):
        raise ValueError("risk_covariance must be finite")
    symmetry_tolerance = 1e-10 * max(float(np.max(np.abs(covariance))), 1.0)
    with np.errstate(over="ignore"):
        symmetric = np.all(np.abs(covariance - covariance.T) <= symmetry_tolerance)
    if not symmetric:
        raise ValueError("risk_covariance must be symmetric")
    # Average by halves so two large finite symmetric entries cannot overflow.
    covariance = covariance * 0.5 + covariance.T * 0.5
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("risk_covariance eigendecomposition failed") from exc
    if not np.all(np.isfinite(eigenvalues)) or not np.all(np.isfinite(eigenvectors)):
        raise ValueError("risk_covariance eigendecomposition must remain finite")
    negative_tolerance = 1e-10 * max(float(np.max(np.abs(eigenvalues))), 1.0)
    if float(eigenvalues.min()) < -negative_tolerance:
        raise ValueError("risk_covariance must be positive semidefinite")
    eigenvalues = np.maximum(eigenvalues, 0.0)
    return np.sqrt(eigenvalues)[:, None] * eigenvectors.T


def optimize_hedges(
    bonds: list[Bond], hedge_bonds: list[Bond], curve: ZeroCurve, settings: dict,
    risk_covariance: np.ndarray | None = None,
) -> dict:
    """Compare three default hedges, with an optional covariance-weighted hedge.

    Default objectives scale their risk vector by max(norm(vector), 1 USD/bp).
    Node exposures have equal weight. If supplied, risk_covariance is an n-by-n
    covariance matrix of zero-rate changes in bp squared, ordered exactly like
    curve.tenors. For this extra method, R.T @ R = C, the exposure and hedge
    matrix are premultiplied by R, and scale=max(norm(R @ exposure), 1 USD).
    Its squared residual norm is normalized first-order P&L variance, not a
    subsequent empirical RMS model-selection score. This function neither
    estimates nor shrinks C, and cannot check how its estimation dates were
    chosen. Symmetry tolerance is 1e-10 times max(max(abs(C)), 1); eigenvalues
    down to -1e-10 * max(max(abs(eigenvalues)), 1) are clipped to zero.

    All methods use the same L2 weight regularization, one-off assumed cost
    divided by original PV, solver and limits. A successful solver status alone
    does not pass acceptance: bounds and absolute-notional limits are checked.
    """
    parameters = _settings(settings)
    positions = tuple(bonds)
    instruments = tuple(hedge_bonds)
    if not positions or not instruments:
        raise ValueError("assets and hedge instruments must both be nonempty")
    if not all(isinstance(bond, Bond) for bond in positions + instruments):
        raise TypeError("assets and hedge instruments must contain Bond objects")
    if any(bond.notional != UNIT_NOTIONAL for bond in instruments):
        raise ValueError("hedge unit instruments must have USD 1,000,000 face")
    if len({bond.name for bond in instruments}) != len(instruments):
        raise ValueError("hedge instrument names must be unique")
    original_value = portfolio_value(positions, curve)
    if original_value <= 0:
        raise ValueError("original asset portfolio value must be positive")

    exposures = key_rate_dv01(positions, curve)
    matrix = np.column_stack([key_rate_dv01([bond], curve) for bond in instruments])
    hedge_values = np.array([price(bond, curve) for bond in instruments])
    aggregate_risk = parallel_dv01(positions, curve)
    aggregate_hedge_risk = np.array([parallel_dv01([bond], curve) for bond in instruments])
    return solve_hedges(
        asset_value=original_value,
        asset_key_rate_dv01=exposures,
        hedge_key_rate_dv01=matrix,
        hedge_values=hedge_values,
        asset_parallel_dv01=aggregate_risk,
        hedge_parallel_dv01=aggregate_hedge_risk,
        instrument_names=[bond.name for bond in instruments],
        settings=parameters,
        risk_covariance=risk_covariance,
    )


def _risk_scalar(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real number") from exc
    if not np.isfinite(result):
        raise ValueError(f"{label} must be a finite real number")
    return result


def _risk_array(value, label: str, dimensions: int) -> np.ndarray:
    try:
        original = np.asarray(value)
        if np.iscomplexobj(original):
            raise ValueError(f"{label} must be real")
        result = np.asarray(original, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain finite real numbers") from exc
    if result.ndim != dimensions:
        raise ValueError(f"{label} must have {dimensions} dimensions")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must contain finite real numbers")
    return result


def solve_hedges(
    *,
    asset_value: float,
    asset_key_rate_dv01: np.ndarray,
    hedge_key_rate_dv01: np.ndarray,
    hedge_values: np.ndarray,
    asset_parallel_dv01: float,
    hedge_parallel_dv01: np.ndarray,
    instrument_names: list[str] | tuple[str, ...],
    settings: dict,
    risk_covariance: np.ndarray | None = None,
) -> dict:
    """Solve from values and aligned risk arrays, without product/date assumptions.

    Values are USD at a common valuation time and risks are USD/bp. Inputs are
    k[n], H[n,m], instrument values[m] and independent parallel sensitivities.
    Column order must match instrument_names. Product adapters must ensure that
    each hedge column represents exactly USD 1,000,000 face and that prices,
    risks and cashflow entitlement use the same curve and valuation convention.
    Negative node sensitivities are valid, including settlement-denominator risk.

    The parallel objective uses sums of node sensitivities, preserving the
    original objective. Reported residual_dv01 uses the independently supplied
    parallel sensitivities; the finite-difference measures are not equated.
    Financing cash equals minus hedge purchase value minus the one-off cost,
    and is fixed under an instantaneous scenario at that same valuation time.

    Optional covariance follows optimize_hedges: n-by-n bp-squared changes,
    normalized variance objective with a USD scale. No covariance is estimated
    here. Default output contains only none, parallel and key_rate.
    """
    parameters = _settings(settings)
    original_value = _risk_scalar(asset_value, "asset_value")
    if original_value <= 0:
        raise ValueError("asset_value must be positive")
    aggregate_risk = _risk_scalar(asset_parallel_dv01, "asset_parallel_dv01")
    if not isinstance(instrument_names, (list, tuple)) or not instrument_names:
        raise ValueError("instrument_names must be a nonempty list or tuple")
    names = tuple(instrument_names)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("instrument_names must contain nonempty strings")
    if len(set(names)) != len(names):
        raise ValueError("instrument_names must be unique")
    count = len(names)
    exposures = _risk_array(asset_key_rate_dv01, "asset_key_rate_dv01", 1)
    if not len(exposures):
        raise ValueError("asset_key_rate_dv01 must contain at least one node")
    matrix = _risk_array(hedge_key_rate_dv01, "hedge_key_rate_dv01", 2)
    if matrix.shape != (len(exposures), count):
        raise ValueError("hedge_key_rate_dv01 shape must be (asset node count, instrument count)")
    hedge_values = _risk_array(hedge_values, "hedge_values", 1)
    aggregate_hedge_risk = _risk_array(hedge_parallel_dv01, "hedge_parallel_dv01", 1)
    if hedge_values.shape != (count,) or aggregate_hedge_risk.shape != (count,):
        raise ValueError("hedge_values and hedge_parallel_dv01 must match instrument count")
    covariance_factor = (
        _covariance_factor(risk_covariance, len(exposures))
        if risk_covariance is not None else None
    )
    rank = int(np.linalg.matrix_rank(matrix))
    condition = float(np.linalg.cond(matrix)) if rank == matrix.shape[1] else None
    if condition is not None and not np.isfinite(condition):
        condition = None
    cap = parameters["per_instrument_limit"]
    gross_limit = parameters["gross_limit"]
    cost_per_unit = parameters["cost_bps"] * BP * UNIT_NOTIONAL
    normalized_cost = cost_per_unit / original_value
    ridge = parameters["ridge"]

    def objective_data(method: str) -> tuple[np.ndarray, np.ndarray, float]:
        if method == "parallel":
            base = np.array([exposures.sum()])
            design = matrix.sum(axis=0, keepdims=True)
        elif method == "covariance":
            with np.errstate(over="ignore", invalid="ignore"):
                base, design = covariance_factor @ exposures, covariance_factor @ matrix
            if not np.all(np.isfinite(base)) or not np.all(np.isfinite(design)):
                raise ValueError("covariance-weighted risk must remain finite")
        else:
            base, design = exposures, matrix
        with np.errstate(over="ignore", invalid="ignore"):
            scale = max(float(np.linalg.norm(base)), 1.0)
        if not np.isfinite(scale):
            raise ValueError("risk normalization scale must remain finite")
        return base / scale, design / scale, scale

    def summarize(weights: np.ndarray, method: str, solver: dict) -> dict:
        base, design, scale = objective_data(method)
        residual = exposures + matrix @ weights
        gross_units = float(np.abs(weights).sum())
        cost = cost_per_unit * gross_units
        cash_position = float(-hedge_values @ weights - cost)
        objective = float(
            np.dot(base + design @ weights, base + design @ weights)
            + ridge * np.dot(weights, weights)
            + normalized_cost * gross_units
        )
        numbers = np.concatenate((
            weights, residual,
            [objective, cost, cash_position, gross_units * UNIT_NOTIONAL,
             float(aggregate_risk + aggregate_hedge_risk @ weights)],
        ))
        if not np.all(np.isfinite(numbers)):
            raise RuntimeError(f"{method} produced non-finite hedge results")
        return {
            "weights": weights.tolist(),
            "gross_notional": gross_units * UNIT_NOTIONAL,
            "cost": cost,
            "cash_position": cash_position,
            "residual_key_rate_dv01": residual.tolist(),
            "residual_dv01": float(aggregate_risk + aggregate_hedge_risk @ weights),
            "solver": solver,
            "objective": objective,
            "objective_risk_metric": method if method in {"parallel", "covariance"} else "key_rate",
            "risk_scale": scale,
            "risk_scale_unit": "USD" if method == "covariance" else "USD/bp",
        }

    def zero_solution(message: str, method: str) -> dict:
        return summarize(np.zeros(count), method, {
            "success": True, "message": message, "iterations": 0,
            "max_constraint_violation": 0.0,
        })

    # Decision vector x=[h,u], where u is an upper envelope for abs(h).
    identity = np.eye(count)
    constraint_jacobian = np.vstack((
        np.column_stack((-identity, identity)),
        np.column_stack((identity, identity)),
        np.concatenate((np.zeros(count), -np.ones(count)))[None, :],
    ))

    def constraints(vector: np.ndarray) -> np.ndarray:
        weights, envelope = vector[:count], vector[count:]
        return np.concatenate((envelope - weights, envelope + weights,
                               [gross_limit - envelope.sum()]))

    methods = {"none": zero_solution("Unhedged baseline; no optimization", "none")}
    optimized_methods = ("parallel", "key_rate")
    if covariance_factor is not None:
        optimized_methods += ("covariance",)
    for method in optimized_methods:
        if gross_limit == 0 or cap == 0:
            methods[method] = zero_solution(
                "Zero notional limit; analytic feasible zero hedge (solver not invoked)", method
            )
            continue
        base, design, _ = objective_data(method)

        def objective(vector: np.ndarray) -> float:
            weights, envelope = vector[:count], vector[count:]
            residual = base + design @ weights
            return float(residual @ residual + ridge * (weights @ weights)
                         + normalized_cost * envelope.sum())

        def jacobian(vector: np.ndarray) -> np.ndarray:
            weights = vector[:count]
            gradient = 2 * design.T @ (base + design @ weights) + 2 * ridge * weights
            return np.concatenate((gradient, np.full(count, normalized_cost)))

        result = minimize(
            objective,
            np.zeros(2 * count),
            jac=jacobian,
            method="SLSQP",
            bounds=[(-cap, cap)] * count + [(0, cap)] * count,
            constraints=[{
                "type": "ineq", "fun": constraints,
                "jac": lambda vector: constraint_jacobian,
            }],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        vector = np.asarray(result.x, dtype=float)
        if not result.success:
            raise RuntimeError(f"{method} hedge solver failed: {result.message}")
        if vector.shape != (2 * count,) or not np.all(np.isfinite(vector)):
            raise RuntimeError(f"{method} hedge solver returned invalid weights")
        if not np.isfinite(result.fun):
            raise RuntimeError(f"{method} hedge solver returned non-finite objective")
        weights, envelope = vector[:count], vector[count:]
        violation = float(max(
            0.0,
            float(np.max(np.abs(weights) - cap)),
            float(np.abs(weights).sum() - gross_limit),
            float(np.max(-envelope)),
            float(np.max(envelope - cap)),
            float(-np.min(constraints(vector))),
        ))
        if violation > CONSTRAINT_TOLERANCE:
            raise RuntimeError(f"{method} hedge constraints violated by {violation} million face")
        methods[method] = summarize(weights, method, {
            "success": True,
            "message": str(result.message),
            "iterations": int(result.nit),
            "max_constraint_violation": violation,
        })

    return {
        "instruments": list(names),
        "unit_notional": UNIT_NOTIONAL,
        "risk_matrix_rank": rank,
        "condition_number": condition,
        "methods": methods,
    }
