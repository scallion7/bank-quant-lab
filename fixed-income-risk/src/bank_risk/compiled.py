"""Compile fixed dated cashflows for exact scenario and quote-risk repricing.

The compilation binds contracts, ownership, dates and the zero-node grid. Only
node rates may subsequently change. Quote perturbations still undergo the full
Treasury model bootstrap; no Jacobian approximation replaces repricing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from numbers import Integral, Real

import numpy as np

from .core import BP, ZeroCurve
from .dated import DatedBond, accrued_interest, dated_cashflows, settlement_date
from .treasury import PAR_NODES, build_par_curve


def _readonly(values, dtype=float) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    # An immutable bytes backing prevents callers from re-enabling writes.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _time_weights(times: np.ndarray, tenors: tuple[float, ...]) -> np.ndarray:
    weights = np.zeros((len(times), len(tenors)), dtype=float)
    for row, time in enumerate(times):
        if time == 0:
            continue  # D(reference_date)=1, with no zero-node dependence.
        right = int(np.searchsorted(tenors, time))
        if right < len(tenors) and tenors[right] == time:
            weights[row, right] = 1.0
        elif right == 0 or right == len(tenors):
            raise ValueError("compiled cashflow/settlement time is outside curve coverage")
        else:
            fraction = (time - tenors[right - 1]) / (tenors[right] - tenors[right - 1])
            weights[row, right - 1], weights[row, right] = 1 - fraction, fraction
    return weights


@dataclass(frozen=True)
class CompiledDatedPortfolio:
    """Read-only arrays for one fixed reference date, settlement and node grid."""

    bonds: tuple[DatedBond, ...]
    reference_date: date
    settlement_date: date
    tenors: tuple[float, ...]
    payment_dates: tuple[date, ...]
    times: np.ndarray
    time_rate_weights: np.ndarray
    settlement_time: float
    settlement_rate_weights: np.ndarray
    flow_time_indices: np.ndarray
    flow_amounts: np.ndarray
    bond_offsets: np.ndarray
    notionals: np.ndarray
    accrued_interest: np.ndarray

    @property
    def array_bytes(self) -> int:
        return sum(value.nbytes for value in (
            self.times, self.time_rate_weights, self.settlement_rate_weights,
            self.flow_time_indices, self.flow_amounts, self.bond_offsets,
            self.notionals, self.accrued_interest,
        ))


def compile_dated_portfolio(
    bonds: Sequence[DatedBond], reference_date: date, settlement: date,
    curve_tenors: Sequence[float],
) -> CompiledDatedPortfolio:
    """Compile included cashflows without assuming common coupon/payment dates.

    Dates retain the existing pricer's regular-period, Federal Reserve calendar,
    payment-after-settlement and unmatured-contract restrictions. No base rates
    or prices are cached; coverage is checked against the supplied node grid.
    """
    positions = tuple(bonds)
    if not positions or not all(isinstance(bond, DatedBond) for bond in positions):
        raise ValueError("compile requires nonempty DatedBond positions")
    settlement_date(reference_date, 0)
    settlement_date(settlement, 0)
    grid = tuple(curve_tenors)
    tenors = ZeroCurve(grid, (0.0,) * len(grid)).tenors
    payment_lists, amounts, offsets, accruals = [], [], [], []
    for bond in positions:
        if not bond.dated_date <= reference_date <= settlement < bond.maturity_date:
            raise ValueError("require dated_date <= reference_date <= settlement < maturity_date")
        offsets.append(len(amounts))
        included = [flow for flow in dated_cashflows(bond) if flow["payment_date"] > settlement]
        if not included:
            raise ValueError("each compiled bond requires a future entitled cashflow")
        payment_lists.extend(flow["payment_date"] for flow in included)
        amounts.extend(flow["total_amount"] for flow in included)
        accruals.append(accrued_interest(bond, settlement))
    dates = tuple(sorted(set(payment_lists)))
    indices = {day: index for index, day in enumerate(dates)}
    times = np.array([(day - reference_date).days / 365.0 for day in dates])
    settlement_time = (settlement - reference_date).days / 365.0
    time_weights = times[:, None] * _time_weights(times, tenors)
    settlement_weights = settlement_time * _time_weights(np.array([settlement_time]), tenors)[0]
    return CompiledDatedPortfolio(
        bonds=positions, reference_date=reference_date, settlement_date=settlement,
        tenors=tenors, payment_dates=dates, times=_readonly(times),
        time_rate_weights=_readonly(time_weights), settlement_time=settlement_time,
        settlement_rate_weights=_readonly(settlement_weights),
        flow_time_indices=_readonly([indices[day] for day in payment_lists], np.int64),
        flow_amounts=_readonly(amounts), bond_offsets=_readonly(offsets, np.int64),
        notionals=_readonly([bond.notional for bond in positions]),
        accrued_interest=_readonly(accruals),
    )


def _rate_rows(compiled: CompiledDatedPortfolio, zero_rate_rows) -> np.ndarray:
    if not isinstance(compiled, CompiledDatedPortfolio):
        raise TypeError("compiled must be a CompiledDatedPortfolio")
    rows = np.asarray(zero_rate_rows, dtype=float)
    if rows.ndim == 1:
        rows = rows[None, :]
    if rows.ndim != 2 or rows.shape[1] != len(compiled.tenors) or len(rows) == 0:
        raise ValueError("zero rates require one finite row per scenario on the compiled grid")
    if not np.all(np.isfinite(rows)):
        raise ValueError("zero-rate scenarios must be finite")
    return rows


def _discounts(compiled: CompiledDatedPortfolio, rows: np.ndarray):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        payment = np.exp(-(rows @ compiled.time_rate_weights.T))
        settlement = np.exp(-(rows @ compiled.settlement_rate_weights))
    if (not np.all(np.isfinite(payment)) or not np.all(np.isfinite(settlement))
            or np.any(payment <= 0) or np.any(settlement <= 0)):
        raise ValueError("compiled curve produces non-finite/non-positive discount factors")
    return payment, settlement


def reprice_compiled(
    compiled: CompiledDatedPortfolio, zero_rate_rows, *, chunk_size: int = 128,
) -> dict[str, np.ndarray]:
    """Exact per-bond prices for node-rate rows, with bounded scenario workspace.

    Monetary/quote outputs have shape (scenario, bond), even for one input row.
    Accrued interest is fixed (bond,); settlement_discount_factors is (scenario,).
    No scenario aging or ownership recomputation occurs on this compiled object.
    """
    rows = _rate_rows(compiled, zero_rate_rows)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    reference_pv = np.empty((len(rows), len(compiled.bonds)))
    dirty = np.empty_like(reference_pv)
    settlement_factors = np.empty(len(rows))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for start in range(0, len(rows), int(chunk_size)):
            stop = min(start + int(chunk_size), len(rows))
            discounts, settlement = _discounts(compiled, rows[start:stop])
            flow_pv = discounts[:, compiled.flow_time_indices] * compiled.flow_amounts
            reference_pv[start:stop] = np.add.reduceat(flow_pv, compiled.bond_offsets, axis=1)
            # Divide before summing, as in the scalar settlement-value pricer.
            dirty[start:stop] = np.add.reduceat(
                flow_pv / settlement[:, None], compiled.bond_offsets, axis=1
            )
            settlement_factors[start:stop] = settlement
        clean = dirty - compiled.accrued_interest
        dirty_prices = dirty / compiled.notionals * 100
        clean_prices = clean / compiled.notionals * 100
    result = {
        "dirty_values": dirty, "clean_values": clean, "valuation_pv": reference_pv,
        "dirty_prices": dirty_prices, "clean_prices": clean_prices,
        "accrued_interest": compiled.accrued_interest,
        "settlement_discount_factors": settlement_factors,
    }
    if any(not np.all(np.isfinite(values)) for values in result.values()):
        raise ValueError("compiled values must remain finite")
    return result


def _analytic_risk(compiled: CompiledDatedPortfolio, rates: np.ndarray) -> np.ndarray:
    discounts, settlement = _discounts(compiled, rates[None, :])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        flow_values = (compiled.flow_amounts * discounts[0, compiled.flow_time_indices]
                       / settlement[0])
        derivatives = (compiled.time_rate_weights[compiled.flow_time_indices]
                       - compiled.settlement_rate_weights)
        risk = np.add.reduceat(flow_values[:, None] * derivatives * BP,
                               compiled.bond_offsets, axis=0)
    if not np.all(np.isfinite(risk)):
        raise ValueError("compiled analytic zero risks must remain finite")
    return risk


def _risk_step(bump_bps: float) -> float:
    if isinstance(bump_bps, bool) or not isinstance(bump_bps, Real):
        raise ValueError("bump_bps must be a finite strictly positive number")
    bump = float(bump_bps)
    if not math.isfinite(bump) or bump <= 0 or bump * BP == 0:
        raise ValueError("bump_bps must be a finite strictly positive number")
    return bump


def _quote_curve_grid(
    par_rates: Mapping[str, float], *, bump_bps: float = 1.0,
    anchor_spread_bps: float = 0.0,
) -> dict:
    """Fully recalibrate the base and both stencils for 11 quotes plus parallel."""
    bump = _risk_step(bump_bps)
    delta = bump * BP
    curves, diagnostics = [], []

    def calibrate(quotes):
        curve, diagnostic = build_par_curve(quotes, anchor_spread_bps=anchor_spread_bps)
        curves.append(curve)
        diagnostics.append(diagnostic)

    calibrate(par_rates)
    columns = [column for column, _ in PAR_NODES]
    quotes = np.array([float(par_rates[column]) for column in columns])
    templates, pairs = [], []
    for axis in range(len(columns) + 1):
        shocks = np.zeros(len(columns))
        if axis < len(columns):
            shocks[axis] = delta
            central = quotes[axis] >= delta
        else:
            shocks[:] = delta
            central = bool(np.min(quotes) >= delta)
        templates.append("central" if central else "forward_second_order")
        pair = []
        for multiplier in (1.0, -1.0 if central else 2.0):
            shifted = quotes + multiplier * shocks
            if np.any((shocks != 0) & (shifted == quotes)):
                raise ValueError("bump_bps is too small to change supplied par quotes")
            pair.append(len(curves))
            calibrate(dict(zip(columns, shifted, strict=True)))
        pairs.append(tuple(pair))
    return {
        "curves": curves, "zero_rows": np.array([curve.rates for curve in curves]),
        "pairs": pairs, "templates": templates, "bump_bps": bump,
        "base_calibration": diagnostics[0],
        "max_quote_error_bps": max(item["max_quote_error_bps"] for item in diagnostics),
        "max_price_error": max(item["max_model_price_error"] for item in diagnostics),
    }


def quote_risk_compiled(
    compiled: CompiledDatedPortfolio, par_rates: Mapping[str, float], *,
    bump_bps: float = 1.0, anchor_spread_bps: float = 0.0,
) -> dict:
    """Return the same complete numeric quote-risk contract as quote_risk.

    There are 25 full bootstraps (base + two for each quote and parallel). The
    independently calculated Jacobian and analytic chain are diagnostics only.
    """
    if not isinstance(compiled, CompiledDatedPortfolio):
        raise TypeError("compiled must be a CompiledDatedPortfolio")
    grid = _quote_curve_grid(par_rates, bump_bps=bump_bps, anchor_spread_bps=anchor_spread_bps)
    base_curve = grid["curves"][0]
    if compiled.tenors != base_curve.tenors:
        raise ValueError("compiled node grid does not match the calibrated quote curve; recompile")
    zero_rows = grid["zero_rows"]
    values = reprice_compiled(compiled, zero_rows)["dirty_values"]
    bump, delta = grid["bump_bps"], grid["bump_bps"] * BP
    risks, jacobians = [], []
    for (up, other), template in zip(grid["pairs"], grid["templates"], strict=True):
        if template == "central":
            risks.append((values[other] / 2 - values[up] / 2) / bump)
            jacobians.append((zero_rows[up] / 2 - zero_rows[other] / 2) / delta)
        else:
            risks.append((1.5 * (values[0] - values[up])
                          + 0.5 * (values[other] - values[up])) / bump)
            jacobians.append((1.5 * (zero_rows[up] - zero_rows[0])
                              - 0.5 * (zero_rows[other] - zero_rows[up])) / delta)
    risks = np.asarray(risks).T
    jacobian = np.asarray(jacobians[:-1]).T
    analytic = _analytic_risk(compiled, zero_rows[0])
    chain = analytic @ jacobian
    if any(not np.all(np.isfinite(array)) for array in (risks, jacobian, analytic, chain)):
        raise ValueError("compiled quote-risk outputs must remain finite")
    return {
        "dirty_values": values[0], "quote_dv01": risks[:, :-1],
        "quote_parallel_dv01": risks[:, -1], "zero_jacobian": jacobian,
        "analytic_zero_dv01": analytic, "chain_quote_dv01": chain,
        "templates": grid["templates"][:-1], "parallel_template": grid["templates"][-1],
        "bump_bps": bump, "quote_columns": [column for column, _ in PAR_NODES],
        "quote_tenors": [tenor for _, tenor in PAR_NODES],
        "zero_tenors": list(base_curve.tenors),
        "calibration_max_quote_error_bps": grid["max_quote_error_bps"],
        "calibration_max_price_error": grid["max_price_error"],
        "calibration_count": len(grid["curves"]), "base_curve": base_curve,
        "base_calibration": grid["base_calibration"],
    }
