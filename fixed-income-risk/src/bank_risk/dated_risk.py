"""Settlement dirty-price risk for fixed dated contracts and cashflow ownership.

Shocks are to constructed continuous zero rates, not to input par quotes. Each
repricing changes both payment and settlement discount factors. Contract dates,
payment adjustments and settlement entitlement remain fixed throughout.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from .dated import DateCurve, DatedBond, value_dated_bond


def _positions(bonds: list[DatedBond], curve: DateCurve) -> tuple[DatedBond, ...]:
    positions = tuple(bonds)
    if not positions:
        raise ValueError("dated risk requires at least one bond")
    if not all(isinstance(bond, DatedBond) for bond in positions):
        raise TypeError("dated risk positions must be DatedBond objects")
    if not isinstance(curve, DateCurve):
        raise TypeError("dated risk curve must be a DateCurve")
    return positions


def dirty_values(bonds: list[DatedBond], curve: DateCurve, settlement: date) -> np.ndarray:
    """Return each bond's settlement dirty value in USD, in input order.

    The original dated pricer validates coverage, dates and cashflow ownership;
    no unsupported input is repaired or assigned a fallback value.
    """
    positions = _positions(bonds, curve)
    return np.asarray([
        value_dated_bond(bond, curve, settlement)["dirty_value"] for bond in positions
    ], dtype=float)


def dated_risk(bonds: list[DatedBond], curve: DateCurve, settlement: date) -> dict:
    """Return complete base valuations and per-bond central +/-1bp zero-rate risk.

    parallel_dv01 has shape (n_bonds,); key_rate_dv01 has shape
    (n_bonds, n_curve_nodes). Both are USD/bp with the down-minus-up convention.
    Negative short-node exposures caused by settlement discounting are retained.
    Parallel risk is repriced independently rather than replaced by the node sum.
    """
    positions = _positions(bonds, curve)
    values = [value_dated_bond(bond, curve, settlement) for bond in positions]

    def shifted_values(shocks):
        shifted = DateCurve(curve.reference_date, curve.zero_curve.shifted(shocks))
        return dirty_values(positions, shifted, settlement)

    def sensitivity(shocks):
        down, up = shifted_values(-shocks), shifted_values(shocks)
        # Dividing first also avoids an unnecessary large intermediate amount.
        result = down / 2 - up / 2
        if not np.all(np.isfinite(result)):
            raise ValueError("dated settlement DV01 must remain finite")
        return result

    parallel = sensitivity(1.0)
    nodes = len(curve.zero_curve.tenors)
    key_rates = np.empty((len(positions), nodes), dtype=float)
    for index in range(nodes):
        shocks = np.zeros(nodes, dtype=float)
        shocks[index] = 1.0
        key_rates[:, index] = sensitivity(shocks)
    return {"values": values, "parallel_dv01": parallel, "key_rate_dv01": key_rates}
