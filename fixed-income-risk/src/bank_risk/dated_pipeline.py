"""Date-aware valuations kept separate from the frozen integer-year study."""

from __future__ import annotations

import copy
import math
from datetime import date

import QuantLib as ql

from . import __version__
from .config import validate_dated_config
from .core import ZeroCurve
from .dated import DateCurve, DatedBond, parse_date, settlement_date, value_dated_bond


def analyze_treasury_dated(config: dict, observation_date: str, data_path) -> dict:
    """Use one exact official par observation and disclose the model zero construction."""
    from .treasury import load_treasury_curve

    zero, provenance = load_treasury_curve(data_path, observation_date)
    effective = copy.deepcopy(config)
    effective["trade_date"] = observation_date
    effective["curve"] = {
        "reference_date": observation_date, "source": "provided",
        "description": "由同日Treasury par报价按项目理论工具约定构建；非官方零息曲线",
        "tenors": list(zero.tenors), "rates": list(zero.rates),
    }
    result = analyze_dated(effective)
    result["provenance"] = {**provenance, "curve_reference_date": observation_date}
    result["limitations"].extend([
        "官方输入为par CMT，零息率由项目模型标定；短端转换/1月以内常数零息假设不是观测报价",
        "标定误差只证明理论工具重定价一致，不表示还原官方曲线或具备可交易无套利性质",
    ])
    return result


def _total(values) -> float:
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError("dated portfolio totals must remain finite") from exc
    if not math.isfinite(total):
        raise ValueError("dated portfolio totals must remain finite")
    return total


def _json_dates(value):
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _json_dates(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_dates(item) for item in value]
    return value


def analyze_dated(config: dict) -> dict:
    """Value settlement-entitled cashflows on an explicitly dated zero curve."""
    config = copy.deepcopy(validate_dated_config(config))
    trade = parse_date(config["trade_date"])
    settlement = settlement_date(trade, config["settlement_days"])
    curve_config = config["curve"]
    zero = ZeroCurve(curve_config["tenors"], curve_config["rates"])
    curve = DateCurve(parse_date(curve_config["reference_date"]), zero)
    bonds = [DatedBond(**{**item, "dated_date": parse_date(item["dated_date"]),
                         "maturity_date": parse_date(item["maturity_date"])})
             for item in config["bonds"]]
    values = [value_dated_bond(bond, curve, settlement) for bond in bonds]

    def shifted_values(bps):
        shifted = DateCurve(curve.reference_date, zero.shifted(bps))
        return [value_dated_bond(bond, shifted, settlement)["dirty_value"] for bond in bonds]

    down, up = shifted_values(-1), shifted_values(1)
    dv01s = [_total([a / 2, -b / 2]) for a, b in zip(down, up, strict=True)]
    totals = {key: _total(item[key] for item in values)
              for key in ("dirty_value", "clean_value", "accrued_interest", "valuation_pv")}
    totals["notional"] = _total(bond.notional for bond in bonds)
    totals["dv01"] = _total(dv01s)
    stress = []
    for bps, name in ((100, "parallel_up_100bp"), (-100, "parallel_down_100bp")):
        dirty = _total(shifted_values(bps))
        stress.append({"name": name, "shock_bps": bps, "dirty_value": dirty,
                       "settlement_pnl": _total([dirty, -totals["dirty_value"]])})
    return _json_dates({
        "status": "calculated", "engine_version": __version__,
        "portfolio_name": config["portfolio_name"], "currency": "USD", "simulated": True,
        "config": config, "trade_date": trade, "settlement_date": settlement,
        "provenance": {"source": curve_config["source"], "description": curve_config["description"],
                       "curve_reference_date": curve.reference_date},
        "calendar": {"provider": "QuantLib", "provider_version": ql.__version__,
                     "name": "UnitedStates(FederalReserve)", "payment_adjustment": "Following",
                     "settlement_days": config["settlement_days"]},
        "conventions": {
            "coupon_frequency": "semiannual, regular periods only",
            "accrual_day_count": "Actual/Actual ICMA for regular semiannual periods",
            "curve_day_count": "Actual/365 Fixed", "curve_compounding": "continuous",
            "curve_interpolation": "linear zero rate; no extrapolation",
            "settlement_day_cashflows": "excluded",
            "pricing": "settlement dirty = sum(entitled CF * D(payment)) / D(settlement)",
            "quoted_price_unit": "per 100 face", "value_unit": "USD",
            "dv01": "central +/-1bp continuous-zero parallel shift, settlement dirty USD/bp",
            "rounding": "full precision; display formatting only; no auction settlement rounding",
        },
        "settlement_discount_factor": values[0]["settlement_discount_factor"],
        "positions": [{**item, **value, "dv01": dv01}
                      for item, value, dv01 in zip(config["bonds"], values, dv01s, strict=True)],
        "totals": totals, "scenarios": stress,
        "limitations": [
            "真实日期驱动的模拟USD常规半年现金流，不是已识别实券或可成交报价",
            "起息日不等于发行日；合同计息日不调整，支付Following且不加息",
            "T+n为显式模型约定；FederalReserve营业日不代表所有证券市场开盘日",
            "结算当天现金流排除，未实施除息窗口、短/长首尾期及发行结算舍入",
            "曲线参考日必须等于交易日；缺失短端/长端直接报错，GSW不自动补短端",
            "结算PV风险只衡量固定日期下的瞬时曲线冲击，未接入原年度对冲/历史研究",
        ],
    })
