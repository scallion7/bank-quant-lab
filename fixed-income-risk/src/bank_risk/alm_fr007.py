"""CFETS standard FR007 cashflows with independent QuantLib verification.

Contract rules and valuation assumptions are separate: weekly compounding and
past fixings are contractual; projected seven-day Ibor forwards, zero-curve
interpolation and calibration anchors are declared valuation assumptions.
No network or file access occurs in this module.
"""

from __future__ import annotations

import math
import uuid
from datetime import date, timedelta

import numpy as np
import QuantLib as ql
from scipy.optimize import least_squares

from .cashflows import exact_keys, finite_number
from .core import ZeroCurve
from .dated import DateCurve, parse_date

PRODUCT_SOURCE = "https://www.chinamoney.com.cn/dqs/cm-s-notice-query/fileDownLoad.do?contentId=3144228&mode=open&priority=0"
FIXING_SOURCE = "https://www.chinamoney.com.cn/chinese/bkfrr/"
REFERENCE_SOURCE = "https://github.com/lballabio/QuantLib/blob/v1.44/ql/cashflows/multipleresetscoupon.cpp"
TERMS = {"1M": 1, "3M": 3, "6M": 6, "9M": 9, "1Y": 12, "2Y": 24,
         "3Y": 36, "4Y": 48, "5Y": 60, "7Y": 84, "10Y": 120, "20Y": 240, "30Y": 360}


def _ql(day):
    return ql.Date(day.day, day.month, day.year)


def _date(day):
    return date(day.year(), day.month(), day.dayOfMonth())


def _calendar():
    return ql.China(ql.China.IB)


def standard_schedule(trade_date: date, tenor_months: int) -> tuple[date, ...]:
    """Adjusted coupon boundaries; weekly resets are generated inside each period."""
    cal = _calendar()
    if type(tenor_months) is not int or tenor_months not in TERMS.values():
        raise ValueError("FR007 tenor_months must be a supported standard tenor")
    if not cal.isBusinessDay(_ql(trade_date)):
        raise ValueError("FR007 trade_date must be a CN_IB business day")
    start = cal.advance(_ql(trade_date), 1, ql.Days)
    end = start + ql.Period(tenor_months, ql.Months)
    schedule = ql.Schedule(start, end, ql.Period(1 if tenor_months == 1 else 3, ql.Months),
                           cal, ql.ModifiedFollowing, ql.ModifiedFollowing,
                           ql.DateGeneration.Forward, False)
    return tuple(_date(day) for day in schedule)


def reset_schedule(start: date, end: date) -> tuple[date, ...]:
    if start >= end:
        raise ValueError("reset interval must have positive length")
    days = [start]
    while days[-1] + timedelta(days=7) < end:
        days.append(days[-1] + timedelta(days=7))
    return tuple([*days, end])


def _fixing_day(reset: date) -> date:
    return _date(_calendar().advance(_ql(reset), -1, ql.Days))


def _index_interval(fixing: date) -> tuple[date, date]:
    cal = _calendar()
    start = cal.advance(_ql(fixing), 1, ql.Days)
    # Period(7, Days) would advance business days; one WEEK means calendar days.
    end = cal.advance(start, ql.Period(1, ql.Weeks), ql.ModifiedFollowing, False)
    return _date(start), _date(end)


def _curve(spec: dict, as_of: date) -> DateCurve:
    exact_keys(spec, {"tenors", "rates"}, set(), "FR007 curve")
    if not isinstance(spec["tenors"], list) or not isinstance(spec["rates"], list):
        raise ValueError("FR007 curve tenors/rates must be lists")
    return DateCurve(as_of, ZeroCurve(tuple(finite_number(t, "curve tenor") for t in spec["tenors"]),
                                     tuple(finite_number(r, "curve rate") for r in spec["rates"])))


def _fixings(spec: dict, as_of: date) -> dict[date, float]:
    if not isinstance(spec, dict):
        raise ValueError("FR007 fixings must be an object")
    result = {}
    for key, value in spec.items():
        day = parse_date(key)
        if day > as_of or not _calendar().isBusinessDay(_ql(day)):
            raise ValueError("FR007 historical fixings must be business dates on/before as_of")
        result[day] = finite_number(value, "FR007 fixing")
    return result


def _contract(spec):
    exact_keys(spec, {"name", "trade_date", "tenor_months", "notional", "fixed_rate", "receive_fixed"},
               set(), "FR007 contract")
    if not isinstance(spec["name"], str) or not spec["name"].strip():
        raise ValueError("FR007 contract name must be nonempty")
    if not isinstance(spec["receive_fixed"], bool):
        raise ValueError("receive_fixed must be boolean")
    notional = finite_number(spec["notional"], "notional", minimum=0)
    if notional == 0:
        raise ValueError("FR007 notional must be positive")
    fixed_rate = finite_number(spec["fixed_rate"], "fixed_rate")
    schedule = standard_schedule(parse_date(spec["trade_date"]), spec["tenor_months"])
    return schedule, notional, fixed_rate, 1. if spec["receive_fixed"] else -1.


def _rate(reset: date, curve: DateCurve, fixings: dict) -> tuple[float, date, str]:
    fixing = _fixing_day(reset)
    if fixing <= curve.reference_date:
        if fixing not in fixings:
            raise ValueError(f"missing FR007 fixing for {fixing}")
        return fixings[fixing], fixing, "known"
    start, end = _index_interval(fixing)
    rate = (curve.discount_date(start) / curve.discount_date(end) - 1) * 365 / (end-start).days
    return finite_number(rate, "projected FR007"), fixing, "projected"


def _coupon(start, end, projection, fixings):
    periods, factor = [], 1.
    resets = reset_schedule(start, end)
    for left, right in zip(resets[:-1], resets[1:], strict=True):
        rate, fixing, source = _rate(left, projection, fixings)
        growth = 1 + rate * (right-left).days / 365
        if growth <= 0:
            raise ValueError("FR007 subperiod growth factor must be positive")
        factor *= growth
        periods.append({"start": left.isoformat(), "end": right.isoformat(),
                        "fixing_date": fixing.isoformat(), "rate": rate, "source": source,
                        "days": (right-left).days})
    return finite_number(factor - 1, "FR007 compound factor"), periods


def value_fr007(contract: dict, discount: DateCurve, projection: DateCurve, fixings: dict) -> dict:
    """Explicit contractual cashflows and earned-to-date compounding; no principal."""
    if discount.reference_date != projection.reference_date:
        raise ValueError("FR007 discount and projection dates must agree")
    as_of = discount.reference_date
    schedule, face, coupon, sign = _contract(contract)
    if parse_date(contract["trade_date"]) > as_of:
        raise ValueError("FR007 trade_date must be on/before valuation as_of")
    rows, fixed_pv, floating_pv, fixed_accrued, floating_accrued = [], 0., 0., 0., 0.
    for start, end in zip(schedule[:-1], schedule[1:], strict=True):
        if end <= as_of:
            continue
        compound, resets = _coupon(start, end, projection, fixings)
        fixed, floating = face * coupon * (end-start).days / 365, face * compound
        df = discount.discount_date(end)
        fixed_pv += fixed * df
        floating_pv += floating * df
        if start < as_of < end:
            fixed_accrued = face * coupon * (as_of-start).days / 365
            floating_accrued = face * _coupon(start, as_of, projection, fixings)[0]
        rows.append({"accrual_start": start.isoformat(), "accrual_end": end.isoformat(),
                     "payment_date": end.isoformat(), "fixed_amount": fixed, "floating_amount": floating,
                     "signed_net_amount": sign * (fixed-floating), "discount": df,
                     "signed_pv": sign * (fixed-floating) * df, "resets": resets})
    accrued = sign * (fixed_accrued-floating_accrued)
    npv = sign * (fixed_pv-floating_pv)
    return {"npv": finite_number(npv, "FR007 NPV"), "fixed_leg_pv": fixed_pv,
            "floating_leg_pv": floating_pv, "fixed_accrued": fixed_accrued,
            "floating_accrued": floating_accrued, "signed_accrued": accrued,
            "value_less_accrued": npv-accrued, "cashflows": rows,
            "effective_date": schedule[0].isoformat(), "maturity_date": schedule[-1].isoformat()}


def _ql_curve(curve: DateCurve):
    # Daily nodes exactly reproduce our piecewise-linear zero curve at every
    # contractual date, including non-integer-year breakpoints between dates.
    last = int(math.floor(curve.zero_curve.tenors[-1] * 365 + 1e-8))
    dates = [_ql(curve.reference_date + timedelta(days=i)) for i in range(last+1)]
    rates = np.interp(np.arange(last+1) / 365, curve.zero_curve.tenors, curve.zero_curve.rates)
    return ql.YieldTermStructureHandle(ql.ZeroCurve(dates, rates.tolist(), ql.Actual365Fixed(),
                                                  _calendar(), ql.Linear(), ql.Continuous))


def quantlib_reference(contract, discount, projection, fixings):
    """Different coupon/pricing implementation, sharing only declared input rules."""
    as_of = discount.reference_date
    schedule, face, rate, sign = _contract(contract)
    old_date = ql.Settings.instance().evaluationDate
    index = None
    try:
        ql.Settings.instance().evaluationDate = _ql(as_of)
        dc, pc = _ql_curve(discount), _ql_curve(projection)
        index = ql.IborIndex("FR007-reference-" + uuid.uuid4().hex, ql.Period(1, ql.Weeks), 1,
                             ql.CNYCurrency(), _calendar(), ql.ModifiedFollowing, False,
                             ql.Actual365Fixed(), pc)
        for day, value in fixings.items():
            index.addFixing(_ql(day), value)

        def floating(start, end):
            # Generate the independent schedule with QuantLib rather than
            # feeding it the production implementation's reset cashflows.
            resets = ql.Schedule(_ql(start), _ql(end), ql.Period(1, ql.Weeks), ql.NullCalendar(),
                                 ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Forward, False)
            cashflow = ql.MultipleResetsCoupon(_ql(end), face, resets, 1, index,
                                              1., 0., 0., _ql(start), _ql(end), ql.Actual365Fixed())
            cashflow.setPricer(ql.CompoundingMultipleResetsPricer())
            return cashflow

        fixed_leg, floating_leg, rows = [], [], []
        fixed_accrued, floating_accrued = 0., 0.
        for start, end in zip(schedule[:-1], schedule[1:], strict=True):
            if end <= as_of:
                continue
            fixed = ql.FixedRateCoupon(_ql(end), face, rate, ql.Actual365Fixed(), _ql(start), _ql(end))
            variable = floating(start, end)
            fixed_leg.append(fixed)
            floating_leg.append(variable)
            rows.append({"payment_date": end.isoformat(), "fixed_amount": fixed.amount(),
                         "floating_amount": variable.amount()})
            if start < as_of < end:
                fixed_accrued = ql.FixedRateCoupon(_ql(as_of), face, rate, ql.Actual365Fixed(),
                                                   _ql(start), _ql(as_of)).amount()
                floating_accrued = floating(start, as_of).amount()
        swap = ql.Swap([fixed_leg, floating_leg], [sign < 0, sign > 0])
        swap.setPricingEngine(ql.DiscountingSwapEngine(dc, False, _ql(as_of), _ql(as_of)))
        return {"npv": swap.NPV(), "fixed_accrued": fixed_accrued,
                "floating_accrued": floating_accrued, "cashflows": rows,
                "engine": "QuantLib MultipleResetsCoupon + CompoundingMultipleResetsPricer + DiscountingSwapEngine",
                "version": ql.__version__}
    finally:
        if index is not None:
            index.clearFixings()
        ql.Settings.instance().evaluationDate = old_date


def _calibration_inputs(as_of, par_rates, fixings, short_rate):
    if not isinstance(par_rates, dict) or not par_rates or any(t not in TERMS for t in par_rates):
        raise ValueError("par_rates must be a nonempty standard FR007 tenor mapping")
    if "1M" not in par_rates:
        raise ValueError("FR007 calibration requires a 1M quote")
    short_rate = finite_number(short_rate, "explicit short_rate")
    ordered = sorted(par_rates, key=TERMS.get)
    instruments, times = [], [1/365]
    for term in ordered:
        quote = finite_number(par_rates[term], "par quote")
        contract = {"name": term, "trade_date": as_of.isoformat(), "tenor_months": TERMS[term],
                    "notional": 1., "fixed_rate": quote, "receive_fixed": True}
        schedule, _, _, _ = _contract(contract)
        periods = []
        for start, end in zip(schedule[:-1], schedule[1:], strict=True):
            resets = reset_schedule(start, end)
            packed = []
            for left, right in zip(resets[:-1], resets[1:], strict=True):
                fixing = _fixing_day(left)
                if fixing <= as_of and fixing not in fixings:
                    raise ValueError(f"missing calibration FR007 fixing for {fixing}")
                index_start, index_end = _index_interval(fixing)
                packed.append(((right-left).days / 365, fixing,
                               (index_start-as_of).days / 365, (index_end-as_of).days / 365))
            periods.append(((start-as_of).days / 365, (end-as_of).days / 365, packed))
        times.append((schedule[-1]-as_of).days / 365)
        instruments.append((term, quote, periods))
    support = max(t[3] for _, _, periods in instruments for _, _, resets in periods for t in resets)
    support = max(support, times[-1])
    return instruments, np.array(times), short_rate, support


def calibrate_fr007(as_of: date, par_rates: dict, fixings: dict, short_rate: float):
    """Simultaneously fit coupon/weekly-reset prices, retaining all known fixings."""
    instruments, times, anchor, support = _calibration_inputs(as_of, par_rates, fixings, short_rate)

    # Every candidate zero curve discounts the same calendar dates. Interpolate
    # each distinct payment/index maturity once per solver evaluation.
    discount_times = set()
    for _, _, periods in instruments:
        for _, end, resets in periods:
            discount_times.add(end)
            for _, fixing, start, maturity in resets:
                if fixing > as_of:
                    discount_times.update((start, maturity))
    discount_times = sorted(discount_times)

    def implied(nodes):
        rates = np.interp(discount_times, times, np.concatenate(([anchor], nodes)))
        discounts = {t: math.exp(-float(rate) * t)
                     for t, rate in zip(discount_times, rates, strict=True)}
        quotes = []
        for _, _, periods in instruments:
            annuity, variable_pv = 0., 0.
            for start, end, resets in periods:
                factor = 1.
                for accrual, fixing, index_start, index_end in resets:
                    rate = (fixings[fixing] if fixing <= as_of else
                            (discounts[index_start] / discounts[index_end]-1) / (index_end-index_start))
                    factor *= 1 + rate * accrual
                df = discounts[end]
                annuity += (end-start) * df
                variable_pv += (factor-1) * df
            quotes.append(variable_pv / annuity)
        return np.array(quotes)

    quotes = np.array([item[1] for item in instruments])
    fit = least_squares(lambda values: (implied(values)-quotes) * 1e4, quotes,
                        bounds=(-2., 2.), ftol=1e-12, xtol=1e-12, gtol=1e-11, max_nfev=200)
    repriced = implied(fit.x)
    error = float(np.max(np.abs(repriced-quotes)) * 1e4)
    if not fit.success or error > 1e-6:
        raise ValueError(f"FR007 weekly-reset calibration failed: maximum error {error:g} bp")
    curve_times, rates = times.tolist(), [anchor, *fit.x.tolist()]
    if support > curve_times[-1]:
        curve_times.append(support)
        rates.append(rates[-1])
    curve = DateCurve(as_of, ZeroCurve(tuple(curve_times), tuple(rates)))
    diagnostics = {"method": "simultaneous weekly-reset coupon calibration", "short_rate": anchor,
                   "max_abs_quote_error_bps": error, "solver_success": bool(fit.success),
                   "solver_evaluations": fit.nfev, "support_end": (as_of+timedelta(days=round(support*365))).isoformat(),
                   "last_quote_payment": (as_of+timedelta(days=round(times[-1]*365))).isoformat(),
                   "tail": "last zero held constant only through required final seven-day index maturity",
                   "quote_repricing": [{"term": item[0], "quote_decimal": float(q),
                                        "model_quote_decimal": float(m), "error_bps": float((m-q)*1e4)}
                                       for item, q, m in zip(instruments, quotes, repriced, strict=True)]}
    return curve, diagnostics


def quote_risk(contract, as_of, par_rates, fixings, short_rate, bump_bps=1.):
    bump = finite_number(bump_bps, "quote bump", minimum=0)
    if bump == 0 or bump > 10:
        raise ValueError("quote bump must be in (0,10] bp")
    terms = sorted(par_rates, key=TERMS.get)

    def price(changes):
        quotes = {term: value + changes.get(term, 0.) for term, value in par_rates.items()}
        curve, _ = calibrate_fr007(as_of, quotes, fixings, short_rate)
        return value_fr007(contract, curve, curve, fixings)["npv"]

    def risk(step):
        sensitivity = []
        for term in terms:
            sensitivity.append((price({term: -step*1e-4})-price({term: step*1e-4})) / (2*step))
        parallel = (price(dict.fromkeys(terms, -step*1e-4))-
                    price(dict.fromkeys(terms, step*1e-4))) / (2*step)
        return sensitivity, parallel

    full, parallel = risk(bump)
    half, half_parallel = risk(bump/2)
    return {"coordinate": "FR007 par quotes with full weekly-reset recalibration; short anchor and known fixings fixed",
            "unit": "CNY/bp", "sign": "positive is NPV loss for an upward quote move", "bump_bps": bump,
            "terms": terms, "quote_dv01": full, "half_step_quote_dv01": half,
            "parallel_dv01": parallel, "half_step_parallel_dv01": half_parallel,
            "sum_residual": float(sum(full)-parallel),
            "max_step_difference": float(max(abs(a-b) for a, b in zip(full, half, strict=True)))}


def analyze_fr007(config: dict, market: dict | None = None) -> dict:
    exact_keys(config, {"as_of", "contract", "fixings", "input_label", "fixing_source"},
               {"curve", "projection_curve", "calibration", "market_data"}, "FR007 analysis")
    as_of = parse_date(config["as_of"])
    for name in ("input_label", "fixing_source"):
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError(f"{name} must be a nonempty source/assumption description")
    fixings = _fixings(config["fixings"], as_of)
    if ("curve" in config) == ("calibration" in config):
        raise ValueError("provide exactly one of curve or calibration")
    diagnostics, risk = None, None
    if "calibration" in config:
        settings = config["calibration"]
        exact_keys(settings, {"short_rate", "quote_risk"}, {"par_rates", "quote_bump_bps"}, "FR007 calibration")
        if not isinstance(settings["quote_risk"], bool):
            raise ValueError("quote_risk must be boolean")
        if "projection_curve" in config:
            raise ValueError("quote calibration is a declared single-curve analysis")
        if market is not None:
            if "market_data" not in config or "par_rates" in settings:
                raise ValueError("market requires market_data and no duplicate par_rates")
            observation = config["market_data"].get("observation_date")
            if observation != config["as_of"]:
                raise ValueError("FR007 market observation must match as_of")
            if observation not in market.get("fr007", {}):
                raise ValueError("FR007 market observation missing")
            quotes = market["fr007"][observation]
        else:
            if "market_data" in config:
                raise ValueError("FR007 market_data requires verified market input")
            quotes = settings.get("par_rates")
        dc, diagnostics = calibrate_fr007(as_of, quotes, fixings, settings["short_rate"])
        pc = dc
        if settings["quote_risk"]:
            risk = quote_risk(config["contract"], as_of, quotes, fixings, settings["short_rate"],
                              settings.get("quote_bump_bps", 1.))
    else:
        if market is not None or "market_data" in config:
            raise ValueError("market input is only accepted for FR007 quote calibration")
        dc = _curve(config["curve"], as_of)
        pc = _curve(config["projection_curve"], as_of) if "projection_curve" in config else dc
    base = value_fr007(config["contract"], dc, pc, fixings)
    reference = quantlib_reference(config["contract"], dc, pc, fixings)
    amount_error = max((abs(x[k]-y[k]) for x, y in zip(base["cashflows"], reference["cashflows"], strict=True)
                        for k in ("fixed_amount", "floating_amount")), default=0.)
    tolerance = 1e-7 + 1e-10 * config["contract"]["notional"]
    differences = {"npv_error": abs(base["npv"]-reference["npv"]), "max_cashflow_error": amount_error,
                   "fixed_accrued_error": abs(base["fixed_accrued"]-reference["fixed_accrued"]),
                   "floating_accrued_error": abs(base["floating_accrued"]-reference["floating_accrued"])}
    passed = all(value <= tolerance for value in differences.values())
    if not passed:
        raise ValueError(f"independent FR007 reference mismatch: {differences}")
    return {"schema_version": 1, "task": "alm_fr007", "currency": "CNY", "as_of": config["as_of"],
            "input_label": config["input_label"], "contract": dict(config["contract"]), "base": base,
            "reference": {**reference, **differences, "tolerance": tolerance, "passed": passed},
            "calibration": diagnostics, "quote_risk": risk,
            "curve": {"tenors": list(dc.zero_curve.tenors), "rates": list(dc.zero_curve.rates)},
            "provenance": {"product_rules": PRODUCT_SOURCE, "fixing_source": config["fixing_source"],
                           "reference_source": REFERENCE_SOURCE,
                           "market_sha256": market.get("sha256") if market else None},
            "conventions": {
                "contract": "CFETS standard FR007; CN_IB T+1; actual adjusted coupon boundaries; ModifiedFollowing; ACT/365F",
                "weekly": "seven calendar days within each adjusted coupon period; short final reset; previous business-day fixing",
                "cashflows": "interest only; receive_fixed sets sign; no fees, collateral, credit or capital adjustments",
                "projection": "seven-calendar-day Ibor forward from fixing+1 business day to ModifiedFollowing maturity",
                "fixings": "as_of close, all required fixing dates <= as_of explicit and frozen in quote risk",
                "accrued": "compound earned through as_of, valued as un-discounted accrued; value_less_accrued is a research display",
                "reference": "independent QuantLib coupon and swap valuation; calendar and market inputs are shared",
                "limitations": "standard contract convention verification, not a booked trade or executable quote guarantee"}}
