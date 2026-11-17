"""Settlement-value sensitivities to par quotes through complete curve calibration.

The 11 quote axes differ from the 12 continuous-zero axes. Date, contract,
settlement entitlement and an explicit unobserved short-anchor spread stay fixed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date
from numbers import Real

import numpy as np

from .core import BP
from .dated import DateCurve, DatedBond, value_dated_bond
from .dated_risk import dirty_values
from .treasury import PAR_NODES, build_par_curve


def _step(bump_bps: float) -> float:
    if isinstance(bump_bps, bool) or not isinstance(bump_bps, Real):
        raise ValueError("bump_bps must be a finite strictly positive real number")
    try:
        bump = float(bump_bps)
    except (ValueError, OverflowError) as exc:
        raise ValueError("bump_bps must be a finite strictly positive real number") from exc
    if not math.isfinite(bump) or bump <= 0 or bump * BP == 0:
        raise ValueError("bump_bps must be a finite strictly positive real number")
    return bump


def _weights(tenors: tuple[float, ...], time: float) -> np.ndarray:
    """Derivative of a covered interpolated zero with respect to its node rates."""
    weights = np.zeros(len(tenors), dtype=float)
    if time == 0:
        return weights  # Reference-date discount is exactly one, without rate risk.
    right = int(np.searchsorted(tenors, time))
    if right < len(tenors) and tenors[right] == time:
        weights[right] = 1.0
    elif right == 0 or right == len(tenors):
        raise ValueError("analytic zero risk time is outside curve coverage")
    else:
        fraction = (time - tenors[right - 1]) / (tenors[right] - tenors[right - 1])
        weights[right - 1], weights[right] = 1.0 - fraction, fraction
    return weights


def _analytic_zero_risk(values: list[dict], curve: DateCurve, settlement: date) -> np.ndarray:
    """Differentiate each included discounted cashflow ratio, without rate bumps."""
    tenors = curve.zero_curve.tenors
    settlement_time = (settlement - curve.reference_date).days / 365.0
    denominator_risk = settlement_time * _weights(tenors, settlement_time)
    rows = []
    for value in values:
        contributions = []
        for flow in value["cashflows"]:
            if not flow["included"]:
                continue
            time = (flow["payment_date"] - curve.reference_date).days / 365.0
            contributions.append(
                flow["settlement_pv"] * (time * _weights(tenors, time) - denominator_risk) * BP
            )
        rows.append([math.fsum(column) for column in zip(*contributions, strict=True)])
    result = np.asarray(rows, dtype=float)
    if result.shape != (len(values), len(tenors)) or not np.all(np.isfinite(result)):
        raise ValueError("analytic zero risk must remain finite and aligned with curve nodes")
    return result


def reprice_quotes(
    bonds: list[DatedBond], reference_date: date, settlement: date,
    par_rates: Mapping[str, float], *, anchor_spread_bps: float = 0.0,
) -> np.ndarray:
    """Calibrate all quotes and return settlement dirty USD values, without fallback."""
    zero, _ = build_par_curve(par_rates, anchor_spread_bps=anchor_spread_bps)
    return dirty_values(bonds, DateCurve(reference_date, zero), settlement)


def quote_risk(
    bonds: list[DatedBond], reference_date: date, settlement: date,
    par_rates: Mapping[str, float], *, bump_bps: float = 1.0,
    anchor_spread_bps: float = 0.0,
) -> dict:
    """Calculate quote DV01 and zero/quote transmission at one finite-difference step.

    Each quote with q >= h uses a central stencil; otherwise it uses a second-order
    forward stencil (no negative quote is clipped). Here h=bump_bps*1e-4. The
    independent all-quote parallel stencil is forward if any quote is below h.
    The choice is made anew for every requested step, and reported explicitly.

    quote_dv01 is (bonds, 11) USD/bp, zero_jacobian is (12, 11) in
    decimal-zero / decimal-par units. analytic_zero_dv01 @ zero_jacobian is
    a first-order cross-check, not an identity between two finite differences.
    """
    bump = _step(bump_bps)
    delta = bump * BP
    positions = tuple(bonds)
    if not positions or not all(isinstance(bond, DatedBond) for bond in positions):
        raise ValueError("quote risk requires a nonempty collection of DatedBond objects")
    maximum_quote_error = maximum_price_error = 0.0
    calibration_count = 0

    def calibrate(quotes):
        nonlocal maximum_quote_error, maximum_price_error, calibration_count
        zero, diagnostics = build_par_curve(quotes, anchor_spread_bps=anchor_spread_bps)
        maximum_quote_error = max(maximum_quote_error, diagnostics["max_quote_error_bps"])
        maximum_price_error = max(maximum_price_error, diagnostics["max_model_price_error"])
        calibration_count += 1
        return zero, diagnostics

    base_curve, base_calibration = calibrate(par_rates)
    columns = [column for column, _ in PAR_NODES]
    quotes = {column: float(par_rates[column]) for column in columns}
    dated_curve = DateCurve(reference_date, base_curve)
    values = [value_dated_bond(bond, dated_curve, settlement) for bond in positions]
    base_values = np.array([value["dirty_value"] for value in values])
    base_zeros = np.asarray(base_curve.rates)

    def repriced(shocks):
        shifted = {column: quotes[column] + float(shock)
                   for column, shock in zip(columns, shocks, strict=True)}
        # Extremely small caller-supplied steps must not silently become zero bumps.
        if any(shock != 0 and shifted[column] == quotes[column]
               for column, shock in zip(columns, shocks, strict=True)):
            raise ValueError("bump_bps is too small to change the supplied par quote")
        zero, _ = calibrate(shifted)
        amounts = dirty_values(positions, DateCurve(reference_date, zero), settlement)
        return amounts, np.asarray(zero.rates)

    def difference(shocks, template):
        up_values, up_zeros = repriced(shocks)
        if template == "central":
            down_values, down_zeros = repriced(-shocks)
            risk = (down_values / 2 - up_values / 2) / bump
            jacobian = (up_zeros / 2 - down_zeros / 2) / delta
        else:
            twice_values, twice_zeros = repriced(2 * shocks)
            # Difference-first forms avoid cancellation of large common base values.
            risk = (1.5 * (base_values - up_values)
                    + 0.5 * (twice_values - up_values)) / bump
            jacobian = (1.5 * (up_zeros - base_zeros)
                        - 0.5 * (twice_zeros - up_zeros)) / delta
        if not np.all(np.isfinite(risk)) or not np.all(np.isfinite(jacobian)):
            raise ValueError("quote risk and curve transmission must remain finite")
        return risk, jacobian

    risks = np.empty((len(positions), len(columns)), dtype=float)
    jacobian = np.empty((len(base_curve.tenors), len(columns)), dtype=float)
    templates = []
    for index, column in enumerate(columns):
        template = "central" if quotes[column] >= delta else "forward_second_order"
        templates.append(template)
        shocks = np.zeros(len(columns))
        shocks[index] = delta
        risks[:, index], jacobian[:, index] = difference(shocks, template)
    parallel_template = ("central" if min(quotes.values()) >= delta else "forward_second_order")
    parallel, _ = difference(np.full(len(columns), delta), parallel_template)
    analytic = _analytic_zero_risk(values, dated_curve, settlement)
    chain = analytic @ jacobian
    if not np.all(np.isfinite(chain)):
        raise ValueError("chain-rule quote risk must remain finite")
    return {
        "dirty_values": base_values,
        "quote_dv01": risks,
        "quote_parallel_dv01": parallel,
        "zero_jacobian": jacobian,
        "analytic_zero_dv01": analytic,
        "chain_quote_dv01": chain,
        "templates": templates,
        "parallel_template": parallel_template,
        "bump_bps": bump,
        "quote_columns": columns,
        "quote_tenors": [tenor for _, tenor in PAR_NODES],
        "zero_tenors": list(base_curve.tenors),
        "calibration_max_quote_error_bps": maximum_quote_error,
        "calibration_max_price_error": maximum_price_error,
        "calibration_count": calibration_count,
        "base_curve": base_curve,
        "base_calibration": base_calibration,
    }
