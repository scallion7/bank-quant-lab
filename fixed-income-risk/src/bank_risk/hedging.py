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
    covariance_factor = (
        _covariance_factor(risk_covariance, len(exposures))
        if risk_covariance is not None else None
    )
    hedge_values = np.array([price(bond, curve) for bond in instruments])
    aggregate_risk = parallel_dv01(positions, curve)
    aggregate_hedge_risk = np.array([parallel_dv01([bond], curve) for bond in instruments])
    rank = int(np.linalg.matrix_rank(matrix))
    condition = float(np.linalg.cond(matrix)) if rank == matrix.shape[1] else None
    if condition is not None and not np.isfinite(condition):
        condition = None
    count = len(instruments)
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
        "instruments": [bond.name for bond in instruments],
        "unit_notional": UNIT_NOTIONAL,
        "risk_matrix_rank": rank,
        "condition_number": condition,
        "methods": methods,
    }
