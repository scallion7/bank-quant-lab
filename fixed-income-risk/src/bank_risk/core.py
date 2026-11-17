"""Synthetic annual-coupon cashflows and continuously compounded zero-curve risk.

Times are model years, not settlement dates.  Cashflows start one year after a
coupon has been paid.  Curve shifts change zero rates at the current valuation
instant; these functions do not simulate holding-period returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from numbers import Integral
from typing import Iterable

import numpy as np

BP = 1e-4


def _finite_scalar(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class ZeroCurve:
    """Linear interpolation of decimal continuous zero rates; no extrapolation."""

    tenors: tuple[float, ...]
    rates: tuple[float, ...]

    def __post_init__(self) -> None:
        tenors = np.asarray(self.tenors, dtype=float)
        rates = np.asarray(self.rates, dtype=float)
        if tenors.ndim != 1 or rates.ndim != 1 or len(tenors) != len(rates):
            raise ValueError("tenors and rates must be equal-length one-dimensional arrays")
        if len(tenors) < 2:
            raise ValueError("a curve requires at least two nodes")
        if not np.all(np.isfinite(tenors)) or not np.all(np.isfinite(rates)):
            raise ValueError("curve nodes must be finite")
        if np.any(tenors <= 0) or np.any(np.diff(tenors) <= 0):
            raise ValueError("tenors must be strictly positive, unique and increasing")
        # Tuple conversion prevents subsequent mutation of input lists/arrays.
        object.__setattr__(self, "tenors", tuple(float(x) for x in tenors))
        object.__setattr__(self, "rates", tuple(float(x) for x in rates))

    def discount(self, times: np.ndarray | Iterable[float] | float) -> np.ndarray:
        times_array = np.asarray(times, dtype=float)
        if not np.all(np.isfinite(times_array)):
            raise ValueError("cashflow times must be finite")
        if np.any(times_array < self.tenors[0]) or np.any(times_array > self.tenors[-1]):
            raise ValueError("cashflow times lie outside the curve; extrapolation is disabled")
        zero_rates = np.interp(times_array, self.tenors, self.rates)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            discounts = np.asarray(np.exp(-zero_rates * times_array))
        if np.any(~np.isfinite(discounts)) or np.any(discounts <= 0):
            raise ValueError("curve produces non-finite or non-positive discount factors")
        return discounts

    def shifted(self, shocks_bps: float | Iterable[float]) -> ZeroCurve:
        shocks = np.asarray(shocks_bps, dtype=float)
        if shocks.ndim != 0 and shocks.shape != (len(self.tenors),):
            raise ValueError("shocks must be scalar or one value per curve node")
        if not np.all(np.isfinite(shocks)):
            raise ValueError("curve shocks must be finite")
        with np.errstate(over="ignore", invalid="ignore"):
            rates = np.asarray(self.rates) + shocks * BP
        return ZeroCurve(self.tenors, tuple(rates))


@dataclass(frozen=True)
class Bond:
    """Signed face amount in USD; annual coupons plus principal at integer maturity."""

    name: str
    maturity: int
    coupon_rate: float
    notional: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("bond name must be a non-empty string")
        if isinstance(self.maturity, bool) or not isinstance(self.maturity, Integral):
            raise ValueError("maturity must be an integer number of model years")
        if not 1 <= self.maturity <= 10:
            raise ValueError("maturity must be between 1 and 10 years")
        coupon = _finite_scalar(self.coupon_rate, "coupon_rate")
        notional = _finite_scalar(self.notional, "notional")
        if coupon < 0:
            raise ValueError("coupon_rate must be non-negative")
        object.__setattr__(self, "maturity", int(self.maturity))
        object.__setattr__(self, "coupon_rate", coupon)
        object.__setattr__(self, "notional", notional)

    def cashflows(self) -> tuple[np.ndarray, np.ndarray]:
        times = np.arange(1, self.maturity + 1, dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            amounts = np.full(self.maturity, self.notional * self.coupon_rate, dtype=float)
            amounts[-1] += self.notional
        if not np.all(np.isfinite(amounts)):
            raise ValueError("cashflow amounts must remain finite")
        return times, amounts


def _portfolio(bonds: Iterable[Bond]) -> tuple[Bond, ...]:
    result = tuple(bonds)
    if not result:
        raise ValueError("portfolio must contain at least one bond")
    if not all(isinstance(bond, Bond) for bond in result):
        raise TypeError("portfolio members must be Bond objects")
    return result


def price(bond: Bond, curve: ZeroCurve) -> float:
    times, amounts = bond.cashflows()
    with np.errstate(over="ignore", invalid="ignore"):
        value = float(np.dot(amounts, curve.discount(times)))
    return _finite_scalar(value, "present value")


def portfolio_value(bonds: Iterable[Bond], curve: ZeroCurve) -> float:
    return _finite_scalar(fsum(price(bond, curve) for bond in _portfolio(bonds)), "portfolio value")


def _bump(bump_bps: float) -> float:
    bump = _finite_scalar(bump_bps, "bump_bps")
    if bump <= 0:
        raise ValueError("bump_bps must be strictly positive")
    return bump


def parallel_dv01(bonds: Iterable[Bond], curve: ZeroCurve, bump_bps: float = 1.0) -> float:
    """Central price difference, normalized to USD per one basis point.

    Positive for a long position with positive future cashflows.  This is the
    negative derivative with respect to an upward rate shift, multiplied by 1bp.
    """
    positions = _portfolio(bonds)
    bump = _bump(bump_bps)
    down = portfolio_value(positions, curve.shifted(-bump))
    up = portfolio_value(positions, curve.shifted(bump))
    return _finite_scalar((down - up) / (2 * bump), "parallel DV01")


def key_rate_dv01(bonds: Iterable[Bond], curve: ZeroCurve, bump_bps: float = 1.0) -> np.ndarray:
    """One central USD/bp exposure per zero-curve node, using linear interpolation."""
    positions = _portfolio(bonds)
    bump = _bump(bump_bps)
    exposures = []
    for index in range(len(curve.tenors)):
        shock = np.zeros(len(curve.tenors))
        shock[index] = bump
        down = portfolio_value(positions, curve.shifted(-shock))
        up = portfolio_value(positions, curve.shifted(shock))
        exposures.append((down - up) / (2 * bump))
    result = np.asarray(exposures)
    if not np.all(np.isfinite(result)):
        raise ValueError("key-rate DV01 must remain finite")
    return result


def portfolio_risk(bonds: Iterable[Bond], curve: ZeroCurve) -> dict:
    """Value, dollar risk, and parallel continuous-zero-rate duration/convexity.

    Duration and convexity are signed-value-normalized cashflow moments.  For a
    zero-net-value portfolio they are undefined and represented by JSON null.
    """
    positions = _portfolio(bonds)
    value = portfolio_value(positions, curve)
    first_moments, second_moments = [], []
    for bond in positions:
        times, amounts = bond.cashflows()
        discounted = amounts * curve.discount(times)
        first_moments.append(float(np.dot(times, discounted)))
        second_moments.append(float(np.dot(times**2, discounted)))
    duration = _finite_scalar(fsum(first_moments) / value, "duration") if value else None
    convexity = _finite_scalar(fsum(second_moments) / value, "convexity") if value else None
    return {
        "value": value,
        "dv01": parallel_dv01(positions, curve),
        "duration": duration,
        "convexity": convexity,
        "key_rate_dv01": key_rate_dv01(positions, curve).tolist(),
        "tenors": list(curve.tenors),
    }


def scenarios(curve: ZeroCurve) -> dict[str, ZeroCurve]:
    """Deterministic instantaneous scenarios, with steepening linear in maturity."""
    tenors = np.asarray(curve.tenors)
    steepener = -50.0 + 100.0 * (tenors - tenors[0]) / (tenors[-1] - tenors[0])
    return {
        "parallel_up_100bp": curve.shifted(100.0),
        "parallel_down_100bp": curve.shifted(-100.0),
        "steepener": curve.shifted(steepener),
        "flattener": curve.shifted(-steepener),
    }


@dataclass(frozen=True)
class PreparedPortfolio:
    """Reusable cashflow aggregation and interpolation map for one base curve.

    Cashflow amounts are scaled before aggregation to retain finite intermediate
    values for signed portfolios.  All source payment times are retained even
    if their net amount is zero: invalid discount factors must not be hidden by
    cancellation.  Instances are produced by :func:`prepare_portfolio`.
    """

    curve: ZeroCurve
    times: tuple[float, ...]
    scaled_amounts: tuple[float, ...]
    scaled_absolute_amounts: tuple[float, ...]
    amount_scale: float
    lower_indices: tuple[int, ...]
    upper_indices: tuple[int, ...]
    upper_weights: tuple[float, ...]
    source_amounts: tuple[tuple[float, ...], ...]


def prepare_portfolio(bonds: Iterable[Bond], curve: ZeroCurve) -> PreparedPortfolio:
    """Validate every original bond before aggregating its annual cashflows."""
    positions = _portfolio(bonds)
    by_bond = []
    max_maturity = max(bond.maturity for bond in positions)
    for bond in positions:
        times, amounts = bond.cashflows()
        curve.discount(times)  # Check even zero or offsetting source cashflows.
        padded = np.zeros(max_maturity)
        padded[:bond.maturity] = amounts
        by_bond.append(padded)
    source = np.asarray(by_bond)
    amount_scale = max(float(np.max(np.abs(source))), 1.0)
    scaled = source / amount_scale
    signed_amounts = tuple(fsum(scaled[:, i]) for i in range(max_maturity))
    absolute_amounts = tuple(fsum(np.abs(scaled[:, i])) for i in range(max_maturity))
    times = np.arange(1, max_maturity + 1, dtype=float)
    tenors = np.asarray(curve.tenors)
    upper = np.searchsorted(tenors, times, side="right")
    upper = np.clip(upper, 1, len(tenors) - 1)
    lower = upper - 1
    weights = (times - tenors[lower]) / (tenors[upper] - tenors[lower])
    return PreparedPortfolio(
        curve=curve,
        times=tuple(times),
        scaled_amounts=signed_amounts,
        scaled_absolute_amounts=absolute_amounts,
        amount_scale=amount_scale,
        lower_indices=tuple(int(i) for i in lower),
        upper_indices=tuple(int(i) for i in upper),
        upper_weights=tuple(float(w) for w in weights),
        source_amounts=tuple(tuple(float(a) for a in row) for row in source),
    )


def price_prepared(prepared: PreparedPortfolio, shocks_bps: np.ndarray) -> np.ndarray:
    """Return N portfolio values for an N-by-node matrix of instantaneous shocks.

    This is the same linear-zero-rate model as :class:`ZeroCurve`.  Netting is
    possible because all instruments are fixed cashflows in the same currency
    valued on the same curve.  It cannot be reused for optional cashflows or
    instrument-specific credit curves without changing the model.
    """
    if not isinstance(prepared, PreparedPortfolio):
        raise TypeError("prepared must come from prepare_portfolio")
    shocks = np.asarray(shocks_bps, dtype=float)
    if shocks.ndim != 2 or shocks.shape[0] < 1:
        raise ValueError("shocks must be a nonempty two-dimensional scenario-by-node matrix")
    if shocks.shape[1] != len(prepared.curve.tenors):
        raise ValueError("shock width must match the number of curve nodes")
    if not np.all(np.isfinite(shocks)):
        raise ValueError("curve shocks must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        node_rates = np.asarray(prepared.curve.rates)[None, :] + shocks * BP
    if not np.all(np.isfinite(node_rates)):
        raise ValueError("shifted curve nodes must remain finite")
    fractions = np.asarray(prepared.upper_weights)[None, :]
    lower = node_rates[:, prepared.lower_indices]
    upper = node_rates[:, prepared.upper_indices]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rates = lower * (1 - fractions) + upper * fractions
        discounts = np.exp(-rates * np.asarray(prepared.times)[None, :])
    if np.any(~np.isfinite(discounts)) or np.any(discounts <= 0):
        raise ValueError("curve produces non-finite or non-positive discount factors")
    with np.errstate(over="ignore", invalid="ignore"):
        values = (discounts @ np.asarray(prepared.scaled_amounts)) * prepared.amount_scale
        gross_bounds = (
            discounts @ np.asarray(prepared.scaled_absolute_amounts)
        ) * prepared.amount_scale
    # Normally the absolute portfolio bound proves all individual prices finite.
    # If it overflows, reproduce per-bond validation rather than allowing netting
    # to hide an invalid individual valuation. This branch is not a fast path.
    for row_index in np.flatnonzero(~np.isfinite(gross_bounds)):
        with np.errstate(over="ignore", invalid="ignore"):
            individual = [float(np.dot(amounts, discounts[row_index]))
                          for amounts in prepared.source_amounts]
        for value in individual:
            _finite_scalar(value, "present value")
        try:
            values[row_index] = fsum(individual)
        except OverflowError as exc:
            raise ValueError("portfolio value must remain finite") from exc
    if not np.all(np.isfinite(values)):
        raise ValueError("portfolio value must remain finite")
    return np.asarray(values)


def batch_portfolio_values(
    bonds: Iterable[Bond], curve: ZeroCurve, shocks_bps: np.ndarray
) -> np.ndarray:
    """End-to-end cashflow preparation and batch repricing, excluding data IO."""
    return price_prepared(prepare_portfolio(bonds, curve), shocks_bps)
