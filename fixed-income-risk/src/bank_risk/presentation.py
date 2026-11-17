"""Read-only views of canonical SQLite results; reruns never submit jobs."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .jobs import JobStore

DATABASE_PATH = Path(__file__).resolve().parents[2] / "reports/results.sqlite"


def _store():
    if not DATABASE_PATH.exists():
        st.info("尚未生成增强版结果。先在 fixed-income-risk 目录运行对应命令，再刷新页面。")
        return None
    return JobStore(DATABASE_PATH)


def _result(store, task):
    identifier = store.head(task)
    newest = store.latest(task)
    if newest and newest["id"] != identifier:
        st.warning(f"最近请求 #{newest['id']} 状态为 {newest['status']}。"
                   "下方若有结果，属于此前成功任务。")
    if identifier is None:
        st.info("该模块还没有成功结果。")
        return None
    st.caption(f"规范结果：任务 #{identifier} · 数据库 {DATABASE_PATH.name} · 页面刷新只读取结果")
    return store.read_result(identifier)


def render_extension(name: str) -> None:
    """Contain failures within one extension tab, preserving the other analyses."""
    try:
        if name == "auctions":
            st.subheader("真实国债合同与拍卖报价复核")
            st.caption("官方一级市场拍卖数据；验证收益率转换和应计规则，不代表二级市场定价精度。")
            st.code("uv run --locked bank-risk fetch-auctions\nuv run --locked bank-risk auctions", language="bash")
        elif name == "lifecycle":
            st.subheader("跨日现金账簿与损益归因")
            st.caption("合成行情、前日决定订单、T+0 模型成交；本金回款转换为现金，不直接计作收益。")
            st.code("uv run --locked bank-risk lifecycle", language="bash")
        elif name == "alm":
            st.subheader("银行资产负债：经济价值与净利息收入")
            st.caption("合成固定/浮息资产与存款；单曲线、到期不续作，不包含存款行为或提前偿还模型。")
            st.code("uv run --locked bank-risk alm", language="bash")
        else:
            st.subheader("可靠任务与日期模型性能")
            st.code("uv run --locked bank-risk jobs health\nuv run --locked bank-risk dated-benchmark", language="bash")
        store = _store()
        if store is None:
            return
        if name == "operations":
            _operations(store)
            return
        result = _result(store, name)
        if result is None:
            return
        {"auctions": _auctions, "lifecycle": _lifecycle, "alm": _alm}[name](result)
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        st.error(f"无法读取本模块结果：{exc}")


def _auctions(result):
    if result["passed"]:
        st.success("三次拍卖复核全部通过")
    else:
        st.error("拍卖数值复核未通过，请检查价格及应计误差")
    rows = []
    for record in result["records"]:
        quote = record["quote_validation"]
        rows.append({"CUSIP": record["cusip"], "拍卖日": record["auction_date"],
                     "通过": record["passed"], **quote})
    st.dataframe(pd.DataFrame(rows), hide_index=True, key="auction_validation")
    st.caption("净价每100面值保留6位，应计每1000面值保留5位；先舍入应计，再从全价扣减。")
    with st.expander("来源、合同与复核口径"):
        st.json(result)


def _lifecycle(result):
    summary = result["summary"]
    columns = st.columns(3)
    columns[0].metric("持有期模型损益（USD）", f"{summary['total_pnl']:,.2f}")
    columns[1].metric("最大现金恒等残差（USD）", f"{summary['max_cash_identity_residual']:.2e}")
    columns[2].metric("最大归因残差（USD）", f"{summary['max_pnl_identity_residual']:.2e}")
    frame = pd.DataFrame(result["ledger"])
    figure = go.Figure()
    for field, label in (("wealth", "总财富"), ("cash", "现金"), ("positions_value", "持仓价值")):
        figure.add_scatter(x=frame["date"], y=frame[field], name=label, mode="lines+markers")
    figure.update_layout(yaxis_title="USD", template="plotly_white", height=340)
    st.plotly_chart(figure, width="stretch", key="lifecycle_wealth")
    components = ["carry", "roll_and_pull_to_par", "curve_pnl", "cash_interest", "trade_cost"]
    st.dataframe(frame[["date", "cash", "wealth", "wealth_change", *components,
                        "coupon_paid", "principal_paid", "pnl_identity_residual"]],
                 hide_index=True, key="lifecycle_ledger")
    st.caption("carry 为合同利息应计；roll_and_pull_to_par 包含日期推进、折现摊回及到期归还效应；"
               "curve_pnl 为当日曲线变化贡献。各项加总扣费用与财富变化逐日核对。")
    st.dataframe(pd.DataFrame(result["trades"]), hide_index=True, key="lifecycle_trades")
    with st.expander("逐日持仓、资金和合同口径"):
        st.json({"conventions": result["conventions"], "ledger": result["ledger"],
                 "cashflow_catalog": result["cashflow_catalog"]})


def _alm(result):
    version = result.get("schema_version", 1)
    if version not in (1, 2):
        raise ValueError(f"unsupported ALM result version {version}")
    base = result["base"]
    currency = result["currency"]
    columns = st.columns(4)
    for column, (key, label) in zip(columns, (
        ("asset_pv", "资产 PV"), ("liability_pv", "负债 PV"),
        ("eve", "经济价值 EVE"), ("nii_12m", "12个月 NII")), strict=True):
        column.metric(f"{label}（{currency}）", f"{base[key]:,.2f}")
    st.caption(f"估值日 {result['as_of']}；NII计提截至 {result['nii_horizon_end']}。"
               "已开始浮息期使用已知fixing，未来期随压力曲线重新投影。")
    rows = pd.DataFrame(result["scenarios"])
    figure = go.Figure()
    figure.add_bar(x=rows["name"], y=rows["delta_eve"], name="EVE变化")
    figure.add_bar(x=rows["name"], y=rows["delta_nii"], name="12个月NII变化")
    figure.update_layout(yaxis_title=currency, template="plotly_white", barmode="group", height=340)
    st.plotly_chart(figure, width="stretch", key="alm_stresses")
    st.dataframe(rows[["name", "eve", "nii_12m", "delta_eve", "delta_nii"]],
                 hide_index=True, key="alm_scenarios")
    if "monthly" in result:
        selected = st.selectbox("分析情景", [r["name"] for r in result["scenarios"]], key="alm_scenario")
        stress = next(r for r in result["scenarios"] if r["name"] == selected)
        monthly = go.Figure()
        monthly.add_scatter(x=[r["end"] for r in result["monthly"]],
                            y=[r["nii"] for r in result["monthly"]], name="基准NII")
        monthly.add_scatter(x=[r["end"] for r in stress["monthly"]],
                            y=[r["nii"] for r in stress["monthly"]], name="情景NII")
        monthly.update_layout(yaxis_title=currency, template="plotly_white", height=300)
        st.plotly_chart(monthly, width="stretch", key="alm_monthly")
        st.caption("月窗以估值日为锚；按应计统计。合同贡献取资产正、负债负。")
        st.dataframe(pd.DataFrame(stress["contributions"]), hide_index=True, key="alm_contributions")
        st.dataframe(pd.DataFrame(result["contracts"])[[
            "name", "side", "notional", "accruing_principal", "pending_principal", "remaining_principal"
        ]], hide_index=True, key="alm_balances")
    st.write("下一次重定价缺口")
    st.dataframe(pd.DataFrame(result["repricing_gap"]), hide_index=True, key="alm_repricing")
    st.write("本金到期缺口")
    st.dataframe(pd.DataFrame(result["maturity_gap"]), hide_index=True, key="alm_maturity")
    with st.expander("合同现金流、利率来源和口径"):
        st.json({"contracts": result["contracts"], "conventions": result["conventions"]})


def _operations(store):
    health = store.health()
    st.caption(f"SQLite {health['sqlite_version']} · 完整性检查 {health['integrity_check']} · "
               f"待恢复过期任务 {health['expired_running']}")
    jobs = store.list_jobs()
    if jobs:
        st.dataframe(pd.DataFrame(jobs)[["id", "task", "status", "epoch", "created_at",
                                         "finished_at", "error"]], hide_index=True, key="job_monitor")
        identifier = st.selectbox("查看任务尝试记录", [row["id"] for row in jobs], key="job_detail")
        with st.expander("执行尝试和结果指纹"):
            st.json(store.get(identifier))
    result = _result(store, "dated_benchmark")
    if result is None:
        return
    if result["all_tolerances_passed"]:
        st.success("逐债价格与完整报价风险的等价性门槛通过")
    else:
        st.error("等价性验证未通过，不能据此报告加速效果")
    st.caption("端到端计入日期编译；每个报价扰动都完整重标定。峰值RSS来自独立进程。"
               "旧年度聚合模型的加速倍数与本表无关。")
    rows = [{"债券数量": case["portfolio_size"], "情景数量": case["scenario_count"],
             "不同支付日": case["unique_payment_dates"], "编译数组字节": case["compiled_array_bytes"],
             **case["speedups"]} for case in result["cases"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, key="dated_performance")
    with st.expander("计时、误差、内存与环境"):
        st.json(result)
