"""Local, in-memory presentation of the same analysis used by the CLI."""

from __future__ import annotations

import csv
import json
import shlex
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bank_risk import __version__
from bank_risk.config import load_config, load_dated_config
from bank_risk.data import gsw_dates, load_gsw
from bank_risk.dated import parse_date
from bank_risk.dated_pipeline import analyze_dated, analyze_treasury_dated
from bank_risk.pipeline import analyze
from bank_risk.presentation import render_extension
from bank_risk.treasury import treasury_dates

PROJECT_DIR = Path(__file__).resolve().parent
METHODS = {"none": "不对冲", "parallel": "总体 DV01 对冲", "key_rate": "关键期限风险对冲"}
COLORS = {"none": "#8C98A8", "parallel": "#315C9B", "key_rate": "#147D75"}
STUDY_METHODS = {**METHODS, "covariance": "训练协方差对冲"}
STUDY_COLORS = {**COLORS, "covariance": "#B76E26"}
SCENARIOS = {
    "parallel_up_100bp": "平行上移 100bp",
    "parallel_down_100bp": "平行下移 100bp",
    "steepener": "曲线变陡",
    "flattener": "曲线变平",
}
DATED_SCENARIOS = {**SCENARIOS, "steepener_100bp": "曲线变陡", "flattener_100bp": "曲线变平"}
QUOTE_METHODS = {"none": "不对冲", "parallel": "报价总体 DV01 对冲", "key_rate": "报价节点风险对冲"}
QUOTE_SCENARIOS = {
    "parallel_up_1bp": "报价平移 +1bp", "twist_2bp": "报价期限扭转 −1 至 +1bp",
    "parallel_up_25bp": "报价平移 +25bp", "parallel_down_25bp": "报价平移 −25bp",
    "steepener_50bp": "报价变陡 −25 至 +25bp", "flattener_50bp": "报价变平 +25 至 −25bp",
}


def chart_layout(figure: go.Figure, y_title: str, x_title: str = "") -> go.Figure:
    figure.update_layout(
        template="plotly_white", height=330,
        margin={"l": 15, "r": 15, "t": 20, "b": 15},
        xaxis_title=x_title, yaxis_title=y_title,
        legend={"orientation": "h", "y": 1.12, "x": 0},
        font={"family": "sans-serif", "color": "#243347"},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
    )
    figure.update_yaxes(zeroline=True, zerolinecolor="#AAB5C2", gridcolor="#E4EAF0")
    return figure


def historical_research() -> None:
    """Read the canonical frozen study, independently of live sidebar settings."""
    st.subheader("冻结协议下的保留历史研究")
    st.info("本页读取已保存的研究记录，与当前即时分析快照独立；"
            "侧栏的曲线来源、观察日、预算和成本不会改变本页结果。")
    report_path = PROJECT_DIR / "reports/analysis.json"
    command = f"uv --directory {shlex.quote(str(PROJECT_DIR))} run --locked bank-risk research"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("报告顶层必须是对象")
    except FileNotFoundError:
        st.info("尚无已保存的历史研究。请先在终端运行研究命令，再刷新页面。")
        st.code(command, language="bash")
        return
    except (OSError, ValueError) as exc:
        st.warning(f"无法读取已保存的研究记录：{exc}。即时分析仍可使用。")
        return
    study = report.get("historical_study")
    if study is None:
        st.info("当前报告尚未包含历史研究章节。请运行研究命令，再刷新页面。")
        st.code(command, language="bash")
        return

    # Prepare all study views before rendering, so incomplete reports do not
    # leave a mixture of apparently valid results and failed calculations.
    try:
        anchor = study["anchor"]
        selection = study["selection"]
        study_id = study["study_id"]
        anchor_date, anchor_value = anchor["date"], float(anchor["portfolio_value"])
        selected_alpha = float(selection["selected_alpha"])
        coverage = pd.DataFrame([{
            "样本分割": label,
            "候选相邻日期对": study["coverage"][split]["candidate_pairs"],
            "保留情景数": study["coverage"][split]["retained_pairs"],
        } for split, label in (("train", "训练"), ("validation", "验证"), ("test", "测试"))])
        summary = pd.DataFrame([{
            "方案": label,
            "测试情景数": study["main_results"][method]["gross"]["count"],
            "毛损益 RMS（USD）": study["main_results"][method]["gross"]["rms"],
            "毛损益标准差（USD）": study["main_results"][method]["gross"]["std"],
            "净损失95%分位数（USD）": study["main_results"][method]["net"]["loss_quantile_95"],
            "净最差5%平均损失（USD）": study["main_results"][method]["net"]["tail_mean_loss_95"],
            "相对总体DV01的RMS下降（%）": (
                study["main_results"][method]["rms_reduction_vs_parallel_pct"]
            ),
        } for method, label in STUDY_METHODS.items()])
        comparisons = pd.DataFrame([{
            "比较": f"{STUDY_METHODS[method]} − {METHODS['parallel']}",
            "角色": role,
            "RMS差（USD）": study["comparisons"][f"{method}_vs_parallel"]["delta_rms"],
            "95%区间下界（USD）": study["comparisons"][f"{method}_vs_parallel"]["ci95"][0],
            "95%区间上界（USD）": study["comparisons"][f"{method}_vs_parallel"]["ci95"][1],
        } for method, role in (("covariance", "预定主比较"), ("key_rate", "辅助比较"))])
        annual = study["annual_results"]
        years = sorted(annual)
        figure = go.Figure()
        for method, label in STUDY_METHODS.items():
            figure.add_trace(go.Scatter(
                x=years, y=[annual[year][method]["gross"]["rms"] for year in years],
                name=label, mode="lines+markers",
                line={"color": STUDY_COLORS[method], "width": 2},
            ))
        sensitivity = pd.DataFrame([{
            "研究总限额（百万 USD）": setting["gross_limit"],
            "研究成本假设（bp）": setting["cost_bps"],
            "方案": label,
            "毛损益 RMS（USD）": setting["methods"][method]["gross"]["rms"],
            "净最差5%平均损失（USD）": setting["methods"][method]["net"]["tail_mean_loss_95"],
            "研究单次成本（USD）": setting["methods"][method]["cost"],
        } for setting in study["sensitivity"] for method, label in STUDY_METHODS.items()])
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        st.warning(f"历史研究章节不完整或格式不兼容：{exc}。请检查规范报告。")
        return

    st.write(f"研究标识：{study_id}；固定估值日：{anchor_date}；"
             f"固定组合模型价值：{anchor_value:,.2f} USD；验证集选定 α：{selected_alpha:g}。")
    st.caption("当前修订版 GSW 曲线上的保留历史情景重估；现金流不随情景日期老化，"
               "不是可交易策略回测。净损益按每个互斥情景扣除一次建仓成本。")
    st.dataframe(coverage, hide_index=True, key="study_coverage")
    st.subheader("固定测试集：风险与成本")
    st.dataframe(summary, hide_index=True, key="study_main_results", column_config={
        name: st.column_config.NumberColumn(format="%.2f")
        for name in summary.columns if name not in {"方案", "测试情景数"}
    })
    st.subheader("配对区块区间")
    st.dataframe(comparisons, hide_index=True, key="study_comparisons", column_config={
        name: st.column_config.NumberColumn(format="%.2f")
        for name in comparisons.columns if name not in {"比较", "角色"}
    })
    st.caption("差值为候选方案减总体 DV01 方案，负值表示候选 RMS 更低。"
               "区间条件于已固定的训练结果、α 与头寸，不包含训练和参数选择的不确定性；"
               "辅助比较不能替换预定主比较。")
    st.subheader("按年度查看失效范围")
    st.plotly_chart(chart_layout(figure, "毛损益 RMS（USD）", "保留情景年份"),
                    key="study_annual_rms", config={"displayModeBar": False})
    st.subheader("预定预算与成本敏感性")
    st.dataframe(sensitivity, hide_index=True, key="study_sensitivity", column_config={
        name: st.column_config.NumberColumn(format="%.2f")
        for name in sensitivity.columns if name != "方案"
    })
    st.caption("各预定设置重新求解头寸，保持已选 α 不变；年度及敏感性结果为描述性分析。"
               "这些研究设置不随侧栏控件变化。")
    for limitation in study.get("limitations", []):
        st.markdown(f"- {limitation}")
    with st.expander("研究来源与验证集选择"):
        st.json({"provenance": study.get("provenance"), "selection": selection})
    if report.get("benchmark") is not None:
        with st.expander("组合总值批量重估性能记录"):
            st.caption("性能记录对应冻结输入及硬件；组合总值聚合加速不等于逐债明细估值加速。")
            try:
                timings = pd.DataFrame([{
                    "债券数": case["portfolio_size"], "情景数": case["scenario_count"],
                    "标量中位耗时（ms）": case["timings"]["scalar_end_to_end"]["median_seconds"] * 1000,
                    "批量中位耗时（ms）": case["timings"]["batch_end_to_end"]["median_seconds"] * 1000,
                    "含准备时间加速比": case["speedup_scalar_over_batch_end_to_end"],
                    "最大数值误差（USD）": case["max_absolute_error_usd"],
                    "容限通过": case["tolerance_passed"],
                } for case in report["benchmark"]["cases"]])
                st.dataframe(timings, hide_index=True, key="study_benchmark")
            except (KeyError, TypeError, ValueError):
                st.caption("此性能记录没有完整汇总字段，可查看下方原始记录。")
            st.json(report["benchmark"])


def dated_market_curve(result: dict) -> None:
    """Show observed par inputs separately from the constructed model zero curve."""
    provenance = result["provenance"]
    calibration = provenance["calibration"]
    curve = result["config"]["curve"]
    st.subheader("Treasury par 报价与模型 zero 曲线")
    st.caption("官方输入为 par CMT 报价；连续复利 zero（零息）曲线由本项目标定，"
               "不是官方零息曲线，也不是实券成交报价。")
    figure = go.Figure()
    quotes = provenance["raw_quotes"]
    figure.add_trace(go.Scatter(
        x=[item["tenor"] for item in quotes], y=[item["par_rate_percent"] for item in quotes],
        name="官方 par 报价", mode="lines+markers", line={"color": "#315C9B", "dash": "dot"},
    ))
    figure.add_trace(go.Scatter(
        x=curve["tenors"], y=[rate * 100 for rate in curve["rates"]],
        name="项目模型 zero", mode="lines+markers", line={"color": "#147D75"},
    ))
    anchor = calibration["short_end_anchor"]
    figure.add_trace(go.Scatter(
        x=[anchor["tenor"]], y=[anchor["zero_rate_decimal"] * 100],
        name="1日推导节点（非报价）", mode="markers",
        marker={"color": "#B76E26", "symbol": "diamond", "size": 12},
        hovertemplate="1日节点：%{y:.6f}%<br>沿用1月zero，非观测报价<extra></extra>",
    ))
    st.plotly_chart(chart_layout(figure, "利率（%）", "ACT/365F 年数"),
                    key="dated_market_curve", config={"displayModeBar": False})
    st.caption("1日节点沿用1月模型 zero；0–1月常数零息率是推导假设，非观测隔夜报价。"
               "半年以内按分数期半年度复利映射；1年及以上标定理想半年付息 par 工具。")
    nodes = pd.DataFrame([{
        "日期曲线期限（年）": item["tenor"],
        "日期原始 par 报价（%）": item["par_rate_percent"],
        "日期模型 zero 利率（%）": item["zero_rate_decimal"] * 100,
        "日期模型折现因子": item["discount_factor"],
        "日期反算报价（%）": item["model_implied_quote_percent"],
        "日期报价误差（bp）": item["quote_error_bps"],
        "日期长端单位面值误差": item["model_price_error"],
    } for item in calibration["nodes"]])
    st.dataframe(nodes, hide_index=True, key="dated_calibration_nodes", column_config={
        name: st.column_config.NumberColumn(format="%.8g") for name in nodes.columns
    })
    forwards = calibration["forward_rates"]
    st.dataframe(pd.DataFrame([{
        "日期最大报价误差（bp）": calibration["max_quote_error_bps"],
        "日期最大单位面值误差": calibration["max_model_price_error"],
        "日期最小区间平均远期（%）": forwards["min"] * 100,
        "日期最大区间平均远期（%）": forwards["max"] * 100,
        "日期负远期区间数": forwards["negative_count"],
    }]), hide_index=True, key="dated_calibration_summary", column_config={
        "日期最大报价误差（bp）": st.column_config.NumberColumn(format="%.3e"),
        "日期最大单位面值误差": st.column_config.NumberColumn(format="%.3e"),
    })
    st.caption("报价误差门槛 1e−6bp、长端单位面值误差门槛 1e−10；"
               "一致性只针对上述理论工具。负远期仅作诊断，不截平、不据此宣称无套利。")


def dated_hedging(result: dict) -> None:
    """Present settlement-value hedge outputs without recomputing financial logic."""
    hedging = result.get("hedging")
    if hedging is None:
        st.dataframe(pd.DataFrame([{
            "日期情景": DATED_SCENARIOS[item["name"]],
            "日期未对冲结算损益（USD）": item["settlement_pnl"],
        } for item in result["scenarios"]]), hide_index=True, key="dated_unhedged_scenarios")
        return
    methods = hedging["methods"]
    tenors = result["config"]["curve"]["tenors"]
    st.subheader("日期组合风险与对冲")
    st.caption("所有方案使用同一结算日全价、工具池和预算。节点风险同时计入支付折现与结算分母；"
               "负 KRD 保留。这是零息节点风险，不是 par 报价重标定风险。")
    figure = go.Figure()
    risk_rows = {"日期风险期限（年）": tenors}
    for method, label in METHODS.items():
        risk = methods[method]["residual_key_rate_dv01"]
        figure.add_trace(go.Scatter(x=tenors, y=risk, name=label, mode="lines+markers",
                                   line={"color": COLORS[method]}))
        risk_rows[f"日期{label} KRD（USD/bp）"] = risk
    st.plotly_chart(chart_layout(figure, "结算全价 KRD（USD/bp）", "期限（ACT/365F 年）"),
                    key="dated_key_rate_risk", config={"displayModeBar": False})
    with st.expander("日期关键期限风险数值"):
        st.dataframe(pd.DataFrame(risk_rows), hide_index=True, key="dated_key_rate_table")

    st.dataframe(pd.DataFrame([{"日期对冲工具": instrument, **{
        label: methods[method]["weights"][index] for method, label in METHODS.items()
    }} for index, instrument in enumerate(hedging["instruments"])]),
                 hide_index=True, key="dated_hedge_positions", column_config={
                     label: st.column_config.NumberColumn(format="%.6f") for label in METHODS.values()
                 })
    st.caption("头寸为有符号百万 USD 面值；每单位工具为100万美元模拟半年付息债。")
    diagnostics = pd.DataFrame([{
        "日期方案": label,
        "日期总对冲面值（百万 USD）": methods[method]["gross_notional"] / 1_000_000,
        "日期单次成本（USD）": methods[method]["cost"],
        "日期融资现金（USD）": methods[method]["cash_position"],
        "日期剩余 DV01（USD/bp）": methods[method]["residual_dv01"],
        "日期约束违约（USD 面值）": (
            methods[method]["solver"]["max_constraint_violation"] * 1_000_000
        ),
        "日期求解迭代次数": methods[method]["solver"]["iterations"],
    } for method, label in METHODS.items()])
    st.dataframe(diagnostics, hide_index=True, key="dated_hedge_diagnostics", column_config={
        name: st.column_config.NumberColumn(format="%.2f")
        for name in diagnostics.columns if name not in {"日期方案", "日期求解迭代次数"}
    })
    condition = hedging["condition_number"]
    st.caption(f"日期风险矩阵秩 {hedging['risk_matrix_rank']} / {len(hedging['instruments'])}；"
               f"条件数 {'未定义' if condition is None else f'{condition:.3f}'}。"
               "融资现金 = −工具结算全价×头寸−一次成本，固定结算情景中现金不重估。")

    st.subheader("日期组合的四种压力情景")
    scenario_frame = pd.DataFrame([{
        "日期情景": DATED_SCENARIOS[scenario["name"]], "日期方案": label,
        "日期毛损益（USD）": scenario["hedge_results"][method]["gross_pnl"],
        "日期净损益（USD）": scenario["hedge_results"][method]["net_pnl"],
    } for scenario in result["scenarios"] for method, label in METHODS.items()])
    view = st.radio("日期图表损益口径", ["日期净损益（USD）", "日期毛损益（USD）"],
                    horizontal=True, key="dated_pnl_view")
    figure = go.Figure()
    for method, label in METHODS.items():
        selected = scenario_frame[scenario_frame["日期方案"] == label]
        figure.add_trace(go.Bar(x=selected["日期情景"], y=selected[view], name=label,
                               marker_color=COLORS[method]))
    figure.update_layout(barmode="group")
    st.plotly_chart(chart_layout(figure, view), key="dated_scenario_pnl",
                    config={"displayModeBar": False})
    st.dataframe(scenario_frame, hide_index=True, key="dated_hedge_scenarios", column_config={
        name: st.column_config.NumberColumn(format="%.2f")
        for name in ["日期毛损益（USD）", "日期净损益（USD）"]
    })
    st.caption(f"平移为 ±100bp；变陡沿实际期限轴从 {tenors[0]:.6g} 年的 −50bp "
               f"至 {tenors[-1]:g} 年的 +50bp，变平取反。固定结算日期与权属，"
               "全量重估毛损益；净损益只扣一次假设成本，不计 carry 或实盘交易收益。")


def dated_quote_analysis(result: dict) -> None:
    """Render quote-space results and portfolio sums; all finance comes from the library."""
    quote = result["quote_analysis"]
    hedging = quote.get("hedging")
    methods = hedging["methods"] if hedging else {}
    tenors = quote["quote_tenors"]
    st.subheader("报价风险与短端模型研究")
    st.caption("报价 DV01：逐一扰动11个原始 par 报价，再完整标定并重估结算全价，单位 USD/bp。"
               "上方零息 KRD 扰动12个模型 zero 节点；二者风险轴不同，不能按列直接相减。"
               "正 DV01 表示报价上升时的一阶价值损失。")
    if not quote["diagnostics_passed"]:
        st.warning("报价风险数值诊断未通过：下表保留实际误差与结果，请先检查链式一致性和步长稳定性。"
                   "诊断不通过不等于曲线标定失败，也不支持据此判断策略有效。")
    else:
        st.caption("本次链式一致性与步长诊断通过；这只说明数值一致性，不证明模型或策略有效。")

    risk_rows = {"报价期限（年）": tenors, "报价资产组合 DV01（USD/bp）": quote["totals"]["quote_dv01"]}
    for role, positions in (("资产", quote["positions"]), ("单位工具", quote["unit_hedge_positions"])):
        for item in positions:
            risk_rows[f"报价{role} {item['name']}（USD/bp）"] = item["quote_dv01"]
    residuals = []
    figure = go.Figure()
    if methods:
        for method, values in methods.items():
            residual = values["residual_key_rate_dv01"]
            figure.add_trace(go.Scatter(x=tenors, y=residual, name=QUOTE_METHODS[method],
                                       mode="lines+markers", line={"color": COLORS[method]}))
            residuals.extend({"报价残余期限（年）": tenor, "报价头寸来源": "报价风险优化",
                              "报价残余方案": QUOTE_METHODS[method],
                              "报价剩余节点 DV01（USD/bp）": value}
                             for tenor, value in zip(tenors, residual, strict=True))
        # Display the existing zero-hedge positions on quote axes; do not solve again here.
        hedge_risks = np.array([item["quote_dv01"] for item in quote["unit_hedge_positions"]]).T
        for method in ("parallel", "key_rate"):
            weights = result["hedging"]["methods"][method]["weights"]
            residual = np.array(quote["totals"]["quote_dv01"]) + hedge_risks @ weights
            figure.add_trace(go.Scatter(
                x=tenors, y=residual.tolist(), name=f"零息头寸：{METHODS[method]}", mode="lines",
                line={"color": COLORS[method], "dash": "dot"},
            ))
            residuals.extend({"报价残余期限（年）": tenor, "报价头寸来源": "既有零息风险优化",
                              "报价残余方案": METHODS[method],
                              "报价剩余节点 DV01（USD/bp）": float(value)}
                             for tenor, value in zip(tenors, residual, strict=True))
    else:
        figure.add_trace(go.Scatter(x=tenors, y=quote["totals"]["quote_dv01"], name="报价资产组合"))
    st.plotly_chart(chart_layout(figure, "报价 DV01（USD/bp）", "原始 par 报价期限（年）"),
                    key="dated_quote_risk_chart", config={"displayModeBar": False})
    with st.expander("11个报价节点的资产、工具及剩余风险"):
        st.dataframe(pd.DataFrame(risk_rows), hide_index=True, key="dated_quote_risks")
        if residuals:
            st.dataframe(pd.DataFrame(residuals), hide_index=True, key="dated_quote_residuals")
        st.caption("工具风险按每100万美元面值计；虚线用既有零息对冲头寸与报价工具风险相加，"
                   "仅统一展示风险坐标。没有重做历史研究，也不据单日残余风险选择策略。")

    with st.expander("曲线传导 Jacobian 与数值诊断", expanded=False):
        zero_labels = ["1日（推导）" if index == 0 else f"{tenor:g}年"
                       for index, tenor in enumerate(quote["zero_tenors"])]
        quote_labels = [f"{tenor:g}年" for tenor in tenors]
        heatmap = go.Figure(go.Heatmap(
            z=quote["zero_jacobian"], x=quote_labels, y=zero_labels,
            colorscale="RdBu", zmid=0, colorbar={"title": "zero bp / par bp"},
            hovertemplate="par %{x} → zero %{y}<br>传导系数 %{z:.6f}<extra></extra>",
        ))
        heatmap.update_layout(height=450, xaxis_title="列：原始 par 报价期限",
                              yaxis_title="行：模型 zero 节点", margin={"t": 15, "b": 15})
        st.plotly_chart(heatmap, key="dated_quote_jacobian", config={"displayModeBar": False})
        st.caption("12×11 矩阵 J：行是 zero 节点，列是 par 报价；J = ∂zero小数 / ∂par小数，"
                   "无量纲，也可读作 zero bp / par bp。报价变化先经 J 传导至零息率；"
                   "解析零息 DV01 × J 与直接重标定报价 DV01 交叉核对。1日行是推导节点。")
        diagnostics = []
        templates = []
        for step in quote["step_diagnostics"]:
            for check, label in (("chain_check", "逐节点链式一致性"),
                                 ("parallel_chain_check", "全报价平移链式一致性"),
                                 ("difference_from_1bp", "相对1bp步长稳定性")):
                values = step[check]
                diagnostics.append({
                    "报价诊断步长（bp）": step["bump_bps"], "报价诊断项目": label,
                    "报价最大绝对误差（USD/bp）": values["max_absolute_error"],
                    "报价最大误差/容限": values["max_tolerance_ratio"], "报价诊断通过": values["passed"],
                })
            template_labels = {"central": "中心差分", "forward_second_order": "二阶前向差分"}
            templates.append({
                "报价校准步长（bp）": step["bump_bps"],
                "报价最大重定价误差（bp）": step["max_calibration_quote_error_bps"],
                "报价最大单位面值误差": step["max_calibration_price_error"],
                "报价平移差分": template_labels[step["parallel_template"]],
                **{f"报价{tenor:g}年差分": template_labels[template]
                   for tenor, template in zip(tenors, step["templates"], strict=True)},
            })
        st.dataframe(pd.DataFrame(diagnostics), hide_index=True, key="dated_quote_diagnostics",
                     column_config={name: st.column_config.NumberColumn(format="%.3e")
                                    for name in ["报价最大绝对误差（USD/bp）", "报价最大误差/容限"]})
        st.dataframe(pd.DataFrame(templates), hide_index=True, key="dated_quote_templates",
                     column_config={name: st.column_config.NumberColumn(format="%.3e")
                                    for name in ["报价最大重定价误差（bp）", "报价最大单位面值误差"]})
        st.caption("逐元素容限为 1e−4 USD/bp + 1e−5×参考值绝对值；总判定检查全部链式比较及"
                   "0.1bp 对1bp稳定性，不要求误差随步长单调。报价低于当前步长时采用二阶前向差分，"
                   "不截断负报价、不将缺失风险填零。")

    if hedging:
        st.subheader("报价口径的头寸与成本")
        st.dataframe(pd.DataFrame([{"报价对冲工具": name, **{
            QUOTE_METHODS[method]: values["weights"][index] for method, values in methods.items()
        }} for index, name in enumerate(hedging["instruments"])]),
                     hide_index=True, key="dated_quote_positions")
        st.dataframe(pd.DataFrame([{
            "报价对冲方案": QUOTE_METHODS[method],
            "报价总面值（百万 USD）": values["gross_notional"] / 1e6,
            "报价单次成本（USD）": values["cost"], "报价融资现金（USD）": values["cash_position"],
            "报价剩余独立平移 DV01（USD/bp）": values["residual_dv01"],
        } for method, values in methods.items()]), hide_index=True, key="dated_quote_costs")
        st.caption("有符号头寸单位为百万 USD 面值；沿用本页工具、预算及成本。总体报价对冲目标为"
                   "节点风险之和；上表平移 DV01 由所有报价同时扰动独立计算，二者可能有数值差异。")

    st.subheader("报价重标定压力与一阶误差")
    scenario_rows = []
    for kind, scenarios in (("压力", quote["scenarios"]), ("小扰动验证", quote["small_shock_validation"])):
        for scenario in scenarios:
            label = QUOTE_SCENARIOS[scenario["name"]]
            if scenario["status"] == "unavailable":
                st.warning(f"{label}：不可计算。{scenario['reason']}")
                continue
            for method, values in scenario["methods"].items():
                scenario_rows.append({
                    "报价情景类别": kind, "报价情景": label, "报价情景方案": QUOTE_METHODS[method],
                    "报价毛损益（USD）": values["gross_pnl"], "报价净损益（USD）": values["net_pnl"],
                    "报价一阶毛损益（USD）": values["first_order_gross_pnl"],
                    "报价全量减一阶（USD）": values["first_order_error"],
                })
    st.dataframe(pd.DataFrame(scenario_rows), hide_index=True, key="dated_quote_scenarios")
    st.caption("压力与小扰动均固定基准报价对冲头寸，不重新优化；净损益扣一次成本，融资现金不变。"
               "扭转按实际报价期限线性变化。一阶误差 = 全量重估毛损益 − 一阶毛损益；"
               "不可计算情景只列原因，不提供损益数字。")

    st.subheader("1日锚点假设：模型价值差与重新优化")
    model = quote["model_sensitivity"]
    st.caption(f"基线锚点利差 {model['baseline_anchor_spread_bps']:g}bp，资产结算全价 "
               f"{quote['totals']['dirty_value']:,.2f} USD，头寸见上方报价方案。仅将未观测1日 zero "
               "分别移动 −25 / +25bp，1月及以后节点及全部原始 par 报价不变；允许负 zero。"
               "下表是同一时点的无成本模型价值差，不是时间损益或调仓收益。")
    st.dataframe(pd.DataFrame([{
        "模型锚点利差（bp）": case["anchor_spread_bps"],
        "模型资产价值差（USD）": case["asset_value_difference"],
        **{f"模型固定{QUOTE_METHODS[method]}价值差（USD）": value
           for method, value in case["fixed_base_hedge_value_difference"].items()},
        "模型最大报价误差（bp）": case["calibration"]["max_quote_error_bps"],
        "模型最大单位面值误差": case["calibration"]["max_model_price_error"],
    } for case in model["cases"]]), hide_index=True, key="dated_quote_model_values", column_config={
        name: st.column_config.NumberColumn(format="%.3e")
        for name in ["模型最大报价误差（bp）", "模型最大单位面值误差"]
    })
    if hedging:
        with st.expander("短端假设下重新优化的头寸、成本与剩余报价风险"):
            positions, costs, risks = [], [], []
            for case in model["cases"]:
                new = case["reoptimized_hedging"]
                anchor = {"模型重优化锚点（bp）": case["anchor_spread_bps"]}
                for index, instrument in enumerate(new["instruments"]):
                    positions.append({**anchor, "模型重优化工具": instrument, **{
                        QUOTE_METHODS[method]: values["weights"][index]
                        for method, values in new["methods"].items()
                    }})
                for method, values in new["methods"].items():
                    costs.append({**anchor, "模型重优化方案": QUOTE_METHODS[method],
                                  "模型重优化总面值（百万 USD）": values["gross_notional"] / 1e6,
                                  "模型重优化成本（USD）": values["cost"],
                                  "模型重优化平移 DV01（USD/bp）": values["residual_dv01"]})
                for index, tenor in enumerate(tenors):
                    risks.append({**anchor, "模型重优化报价期限（年）": tenor, **{
                        f"模型{QUOTE_METHODS[method]}残余（USD/bp）": values["residual_key_rate_dv01"][index]
                        for method, values in new["methods"].items()
                    }})
            st.dataframe(pd.DataFrame(positions), hide_index=True, key="dated_quote_model_positions")
            st.dataframe(pd.DataFrame(costs), hide_index=True, key="dated_quote_model_costs")
            st.dataframe(pd.DataFrame(risks), hide_index=True, key="dated_quote_model_risks")
            st.caption("重新优化头寸仍以百万 USD 面值计；这是各假设下的独立建仓方案及一次成本，"
                       "未把它们当作从基线调仓后的净收益。")


def dated_valuation() -> None:
    """Reprice independent dated cashflows in memory with explicit calendar assumptions."""
    st.subheader("日期化半年付息债估值")
    st.info("本页使用独立的日期化持仓与含短端曲线；左侧年度模型的曲线、预算和成本不影响本页。"
            "历史研究的对冲结论不用于本页。")
    try:
        config = load_dated_config(PROJECT_DIR / "configs/dated_bonds.json")
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        st.error(f"日期化配置无法使用：{exc}")
        return
    source = st.selectbox("日期曲线来源", ["config", "treasury"], key="dated_source",
                          format_func=lambda value: {"config": "使用日期配置中的曲线",
                                                     "treasury": "Treasury 本地 par 报价"}[value])
    synthetic = source == "config" and config["curve"]["source"] == "synthetic"
    if source == "config":
        st.caption(f"曲线来源：{config['curve']['source']} · {config['curve']['description']}")
        if synthetic:
            st.caption("调整交易日会将合成曲线参考日同步到该日，保持节点利率不变。"
                       "这是合成日历情景，不会自动获取对应日期的行情。")
        else:
            st.caption("用户提供曲线的参考日固定，界面不重标日期；更新曲线及日期需修改原配置。")
    else:
        raw_path = st.text_input(
            "Treasury 本地 XML", value=str(PROJECT_DIR / "data/raw/treasury_par.xml"),
            key="dated_treasury_path", help="相对路径以项目目录为起点；只读取，不自动下载。",
        )
        treasury_path = Path(raw_path).expanduser()
        if not treasury_path.is_absolute():
            treasury_path = PROJECT_DIR / treasury_path
        command = (
            f"uv --directory {shlex.quote(str(PROJECT_DIR))} run --locked bank-risk "
            f"fetch-treasury --year {parse_date(config['trade_date']).year} "
            f"--data-path {shlex.quote(str(treasury_path))}"
        )
        try:
            dates = treasury_dates(treasury_path)
            if not dates:
                raise ValueError("没有11个选定 par 报价全部完整、有限且非负的观察日")
        except (OSError, ValueError, TypeError) as exc:
            st.error(f"日期 Treasury 本地文件无法使用：{exc}")
            st.caption("请检查本地文件；需要下载时可在终端执行以下指定年份命令。")
            st.code(command, language="bash")
            return
    trade_column, lag_column = st.columns(2)
    with trade_column:
        if source == "config":
            trade = st.date_input(
                "交易日 / 曲线参考日", value=parse_date(config["trade_date"]),
                min_value=date(1901, 1, 1), max_value=date(2199, 12, 31),
                disabled=not synthetic, key="dated_trade_date",
                help="交易日须为FederalReserve营业日；不会自动顺延无效交易日。",
            )
        else:
            preferred = config["trade_date"] if config["trade_date"] in dates else dates[-1]
            observation = st.selectbox(
                "Treasury 精确观察日 / 交易日", dates, index=dates.index(preferred),
                key="dated_treasury_date",
                help="首次优先配置交易日；若无，默认本地最新完整报价日。之后使用当前明确选择。",
            )
            st.caption(f"实际选择：{observation}；本地最新完整报价日：{dates[-1]}。"
                       "该观察日同时绑定交易日和曲线参考日，不能另行重标日期。")
            if config["trade_date"] not in dates:
                st.caption(f"配置交易日 {config['trade_date']} 不在完整报价列表；"
                           f"首次默认选择本地最新完整日 {dates[-1]}。")
    with lag_column:
        lag = st.number_input(
            "结算滞后（营业日）", min_value=0, max_value=5,
            value=config["settlement_days"], step=1, key="dated_settlement_days",
            help="T+n为本模型约定；结算当日现金流排除。",
        )
    if synthetic:
        config["trade_date"] = trade.isoformat()
        config["curve"]["reference_date"] = trade.isoformat()
    config["settlement_days"] = lag
    if "hedging" in config:
        budget, individual, cost = st.columns(3)
        settings = config["hedging"]
        settings["gross_limit"] = budget.number_input(
            "日期总对冲上限（百万 USD）", min_value=0.0,
            value=float(settings["gross_limit"]), step=0.25, key="dated_gross_limit",
        )
        settings["per_instrument_limit"] = individual.number_input(
            "日期单工具上限（百万 USD）", min_value=0.0,
            value=float(settings["per_instrument_limit"]), step=0.25, key="dated_per_instrument_limit",
        )
        settings["cost_bps"] = cost.number_input(
            "日期单次成本假设（bp）", min_value=0.0,
            value=float(settings["cost_bps"]), step=0.5, key="dated_cost_bps",
        )
        st.caption("本页预算与成本仅修改当前日期分析，不写回文件，不改变年度模型或冻结历史结果。")
    include_quote_risk = source == "treasury" and st.checkbox(
        "计算报价风险与短端模型压力", value=False, key="dated_quote_risk",
        help="基于当前精确报价日与本页预算，增加逐报价重标定、数值诊断和短端假设比较。",
    )
    try:
        result = (analyze_treasury_dated(config, observation, treasury_path,
                                       include_quote_risk=include_quote_risk)
                  if source == "treasury" else analyze_dated(config))
    except (OSError, ValueError, TypeError, RuntimeError, OverflowError) as exc:
        st.error(f"日期化估值未完成：{exc}")
        return

    st.write(f"交易日：{result['trade_date']}；结算日：{result['settlement_date']}；"
             f"结算约定：T+{lag}（FederalReserve营业日）。")
    if source == "treasury":
        st.caption(f"报价观察日：{result['provenance']['observation_date']}；"
                   f"曲线参考日：{result['config']['curve']['reference_date']}；"
                   "来源：Treasury 公开 par 报价，零息曲线按项目模型标定。")
    st.caption("合同计息日不调整；支付日Following，顺延不增加利息。"
               "结算当天及之前支付的现金流不归本次买方。")
    totals = result["totals"]
    amount_columns = st.columns(3)
    for column, label, key in zip(amount_columns, ["结算全价金额（USD）", "结算净价金额（USD）", "应计利息（USD）"],
                                  ["dirty_value", "clean_value", "accrued_interest"], strict=True):
        column.metric(label, f"{totals[key]:,.2f}")
    risk_columns = st.columns(2)
    risk_columns[0].metric("参考日现值（USD）", f"{totals['valuation_pv']:,.2f}")
    risk_columns[1].metric("结算全价 DV01（USD/bp）", f"{totals['dv01']:,.2f}")
    st.caption("结算全价 = 结算净价 + 应计利息；参考日现值是买方未来现金流在曲线参考日的现值，"
               "不等于结算日支付金额。DV01固定日期与现金流权属，仅扰动零息曲线。")
    if source == "treasury":
        dated_market_curve(result)
    dated_hedging(result)
    if include_quote_risk:
        dated_quote_analysis(result)
    st.subheader("单债报价与金额")
    positions = pd.DataFrame([{
        "日期债券": item["name"], "起息日": item["dated_date"], "合同到期日": item["maturity_date"],
        "面值（USD）": item["notional"], "全价（每100面值）": item["dirty_price"],
        "净价（每100面值）": item["clean_price"], "应计（每100面值）": item["accrued_per_100"],
        "结算全价金额（USD）": item["dirty_value"], "应计利息（USD）": item["accrued_interest"],
        "结算全价 DV01（USD/bp）": item["dv01"],
    } for item in result["positions"]])
    st.dataframe(positions, hide_index=True, key="dated_positions", column_config={
        name: st.column_config.NumberColumn(format="%.6f" if "100" in name else "%.2f")
        for name in positions.columns if name not in {"日期债券", "起息日", "合同到期日"}
    })
    selected = st.selectbox("查看合同现金流", [item["name"] for item in result["positions"]],
                            key="dated_bond")
    position = next(item for item in result["positions"] if item["name"] == selected)
    cashflows = pd.DataFrame([{
        "合同计息起日": flow["accrual_start"], "合同计息终日": flow["accrual_end"],
        "实际支付日": flow["payment_date"], "票息（USD）": flow["coupon_amount"],
        "本金（USD）": flow["principal_amount"], "支付金额（USD）": flow["total_amount"],
        "归本次买方": flow["included"],
        "权属说明": ("归本次买方" if flow["included"] else
                 "结算当日排除" if flow["payment_date"] == result["settlement_date"] else "结算前支付"),
        "买方结算现值（USD）": flow["settlement_pv"],
    } for flow in position["cashflows"]])
    st.dataframe(cashflows, hide_index=True, key="dated_cashflows", column_config={
        name: st.column_config.NumberColumn(format="%.2f")
        for name in cashflows.columns if "USD" in name
    })
    figure = go.Figure()
    for included, label, color in ((True, "归本次买方", "#147D75"),
                                    (False, "结算当日或之前排除", "#AAB5C2")):
        rows = cashflows[cashflows["归本次买方"] == included]
        figure.add_trace(go.Bar(x=rows["实际支付日"], y=rows["支付金额（USD）"],
                               name=label, marker_color=color))
    st.plotly_chart(chart_layout(figure, "合同支付金额（USD）", "实际支付日"),
                    key="dated_cashflow_chart", config={"displayModeBar": False})
    st.caption("图表和明细保留全部合同现金流；灰色部分不计入本次买方估值。"
               "金额使用内部全精度计算，展示格式不代表实际结算舍入规则。")
    with st.expander("日期模型的来源与边界"):
        for limitation in result["limitations"]:
            st.markdown(f"- {limitation}")
        st.json({"calendar": result["calendar"], "conventions": result["conventions"],
                 "provenance": result["provenance"], "config": result["config"]})


def annual_analysis(overview, stress, source_tab, snapshot_summary) -> None:
    """Render the existing annual model without stopping independent tabs on failure."""

    try:
        config = load_config(PROJECT_DIR / "configs/demo.json")
    except (OSError, ValueError, TypeError) as exc:
        overview.error(f"无法读取年度组合配置：{exc}")
        return

    curve, provenance = None, None
    with st.sidebar:
        st.header("年度模型分析设置")
        source = st.selectbox(
            "曲线来源", ["synthetic", "gsw"],
            format_func=lambda value: {"synthetic": "合成曲线 · 离线演示",
                                       "gsw": "GSW · 公开拟合零息曲线"}[value],
            key="source",
        )
        if source == "gsw":
            raw_path = st.text_input(
                "GSW 本地文件", value=str(PROJECT_DIR / "data/raw/gsw.csv"), key="gsw_path",
                help="相对路径以本项目目录为起点；界面只读取文件。",
            )
            path = Path(raw_path).expanduser()
            if not path.is_absolute():
                path = PROJECT_DIR / path
            try:
                dates = gsw_dates(path)
                if not dates:
                    raise ValueError("文件中没有 1–10 年零息率完整且有限的观察日")
            except FileNotFoundError:
                overview.error("未找到 GSW 本地文件。请先运行下载命令，再选择文件和观察日。")
                command = (
                    f"uv --directory {shlex.quote(str(PROJECT_DIR))} run --locked "
                    f"bank-risk fetch-gsw --data-path {shlex.quote(str(path))}"
                )
                overview.code(command, language="bash")
                return
            except (OSError, ValueError, csv.Error) as exc:
                overview.error(f"GSW 文件无法使用：{exc}")
                return
            observation = st.selectbox(
                "观察日", dates, index=len(dates) - 1, key="observation_date",
                help="首次选择默认最新有效日；计算使用此处显示的确切日期。",
            )
            st.caption(f"本次观察日：{observation}；文件最新有效日：{dates[-1]}")
            try:
                curve, provenance = load_gsw(path, observation)
            except (OSError, ValueError, csv.Error) as exc:
                overview.error(f"所选 GSW 观察日无法读取：{exc}")
                return

        st.divider()
        settings = config["hedging"]
        settings["gross_limit"] = st.number_input(
            "总对冲面值上限（百万 USD）", min_value=0.0,
            value=float(settings["gross_limit"]), step=0.25, key="gross_limit",
            help="按全部对冲头寸的面值绝对值求和。",
        )
        settings["per_instrument_limit"] = st.number_input(
            "单工具面值上限（百万 USD）", min_value=0.0,
            value=float(settings["per_instrument_limit"]), step=0.25, key="per_instrument_limit",
        )
        settings["cost_bps"] = st.number_input(
            "单次交易成本假设（bp）", min_value=0.0,
            value=float(settings["cost_bps"]), step=0.5, key="cost_bps",
            help="按新增对冲绝对面值计费，影响优化目标；净情景损益扣除一次。",
        )
        st.caption("修改后即时重算；设置只影响当前界面，不修改配置或报告文件。")

    try:
        result = analyze(config, curve, provenance)
    except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
        overview.error(f"年度模型计算未完成：{exc}")
        return

    risk = result["risk"]
    with snapshot_summary:
        if source == "synthetic":
            st.info("曲线来源：synthetic（人工构造） · 离线演示，无市场观察日")
        else:
            st.info(f"曲线来源：GSW 公开拟合数据 · 实际观察日：{provenance['observation_date']}")
        st.caption("顶部指标仅属于年度模型即时快照；历史研究与日期化估值各自使用独立输入。")
        values = st.columns(3)
        values[0].metric("原组合模型价值（USD）", f"{risk['value']:,.2f}")
        values[1].metric("原组合 DV01（USD/bp）", f"{risk['dv01']:,.2f}")
        values[2].metric("平移久期（年）", "未定义" if risk["duration"] is None
                         else f"{risk['duration']:.3f}")
    methods = result["hedges"]["methods"]
    tenors = result["curve"]["tenors"]
    with overview:
        curve_column, risk_column = st.columns(2)
        with curve_column:
            st.subheader("零息收益率曲线")
            figure = go.Figure(go.Scatter(
                x=tenors, y=[rate * 100 for rate in result["curve"]["zero_rates"]],
                mode="lines+markers", line={"color": "#147D75", "width": 3},
                hovertemplate="%{x} 年：%{y:.4f}%<extra></extra>",
            ))
            st.plotly_chart(chart_layout(figure, "连续复利零息率（%）", "期限（年）"),
                            key="zero_curve", config={"displayModeBar": False})
        with risk_column:
            st.subheader("关键期限风险")
            figure = go.Figure()
            for method, label in METHODS.items():
                figure.add_trace(go.Scatter(
                    x=tenors, y=methods[method]["residual_key_rate_dv01"], name=label,
                    mode="lines+markers", line={"color": COLORS[method], "width": 2},
                ))
            st.plotly_chart(chart_layout(figure, "DV01（USD/bp）", "期限（年）"),
                            key="key_rate_risk", config={"displayModeBar": False})
        st.subheader("模拟持仓")
        positions = pd.DataFrame([{
            "债券": item["name"], "期限（年）": item["maturity"],
            "票息（%）": item["coupon_rate"] * 100,
            "面值（USD）": item["notional"], "模型价值（USD）": item["value"],
        } for item in result["portfolio"]["positions"]])
        st.dataframe(positions, hide_index=True, key="positions", column_config={
            name: st.column_config.NumberColumn(format="%.2f")
            for name in ["票息（%）", "面值（USD）", "模型价值（USD）"]
        })
        st.caption("DV01 为利率上升 1bp 的一阶价值损失，长头寸通常为正；各期限分别扰动。")

    with stress:
        st.subheader("同一预算下的情景损益")
        scenario_rows = [{
            "情景": SCENARIOS[scenario["name"]], "方案": METHODS[method],
            "毛损益（USD）": scenario["methods"][method]["gross_pnl"],
            "净损益（USD）": scenario["methods"][method]["net_pnl"],
        } for scenario in result["scenarios"] for method in METHODS]
        scenario_frame = pd.DataFrame(scenario_rows)
        pnl_view = st.radio("图表损益口径", ["净损益（USD）", "毛损益（USD）"],
                            horizontal=True, key="pnl_view")
        figure = go.Figure()
        for method, label in METHODS.items():
            selected = scenario_frame[scenario_frame["方案"] == label]
            figure.add_trace(go.Bar(x=selected["情景"], y=selected[pnl_view],
                                   name=label, marker_color=COLORS[method]))
        figure.update_layout(barmode="group")
        st.plotly_chart(chart_layout(figure, pnl_view), key="scenario_pnl",
                        config={"displayModeBar": False})
        st.dataframe(scenario_frame, hide_index=True, key="scenario_table", column_config={
            name: st.column_config.NumberColumn(format="%.2f")
            for name in ["毛损益（USD）", "净损益（USD）"]
        })
        st.caption(f"变陡：{tenors[0]:g}Y −50bp 至 {tenors[-1]:g}Y +50bp；变平取反。"
                   "毛损益全量重估，净损益扣一次假设成本。")

        st.subheader("对冲头寸与资金占用")
        hedge_rows = [{"对冲工具": instrument, **{
            label: methods[method]["weights"][index] for method, label in METHODS.items()
        }} for index, instrument in enumerate(result["hedges"]["instruments"])]
        st.dataframe(pd.DataFrame(hedge_rows), hide_index=True, key="hedge_positions",
                     column_config={label: st.column_config.NumberColumn(format="%.6f")
                                    for label in METHODS.values()})
        st.caption("头寸单位：百万 USD 面值；正值为多头，负值为空头。工具均为模拟年付息债。")
        diagnostics = pd.DataFrame([{
            "方案": label,
            "总对冲面值（百万 USD）": methods[method]["gross_notional"] / 1_000_000,
            "单次成本（USD）": methods[method]["cost"],
            "融资现金（USD）": methods[method]["cash_position"],
            "剩余 DV01（USD/bp）": methods[method]["residual_dv01"],
            "约束最大违约（USD 面值）": (
                methods[method]["solver"]["max_constraint_violation"] * 1_000_000
            ),
            "求解迭代次数": methods[method]["solver"]["iterations"],
        } for method, label in METHODS.items()])
        st.dataframe(diagnostics, hide_index=True, key="diagnostics", column_config={
            name: st.column_config.NumberColumn(format="%.2f")
            for name in diagnostics.columns if name not in {"方案", "求解迭代次数"}
        })
        st.caption("融资现金抵消对冲购置价值及一次成本；正值为持有现金，负值为融资负债。瞬时冲击中现金价值不变。")
        condition = result["hedges"]["condition_number"]
        st.markdown(
            f"**风险矩阵秩：** {result['hedges']['risk_matrix_rank']} / "
            f"{len(result['hedges']['instruments'])}　　"
            f"**条件数：** {'未定义（秩不足或非有限）' if condition is None else f'{condition:.3f}'}"
        )
        st.caption("矩阵诊断用于解释风险可覆盖范围，不代表策略有效性认证。零面值上限使用解析零对冲，无需求解迭代。")

    with source_tab:
        st.subheader("本次数据来源")
        if source == "gsw":
            st.markdown("[美联储 GSW 拟合收益率曲线](https://www.federalreserve.gov/data/nominal-yield-curve.htm)")
            st.write(f"实际观察日：{provenance['observation_date']}；数据文件：{provenance['path']}")
            st.caption("非新券附息国债的拟合零息率；属于可修订、可能延迟的研究数据，不是可成交报价。")
            st.code(provenance["file_sha256"], language=None)
            st.caption("上方为本次读取文件的 SHA-256 校验值。")
        else:
            st.write("synthetic：配置中的人工构造零息曲线，无市场观察日。")
        st.dataframe(pd.DataFrame({"期限（年）": tenors,
                                  "连续复利零息率（%）": [
                                      rate * 100 for rate in result["curve"]["zero_rates"]
                                  ]}), hide_index=True, key="curve_nodes")
        st.subheader("计算口径")
        for limitation in result["limitations"]:
            st.markdown(f"- {limitation}")
        st.caption(f"线性零息率插值，当前曲线覆盖 {tenors[0]:g}–{tenors[-1]:g} 年；"
                   "模拟债券期限为整数1–10年，按付息后估值，允许负利率，不作外推。")
        with st.expander("查看完整输入与来源记录"):
            st.json({"provenance": result["provenance"], "config": result["config"]})



def main() -> None:
    st.set_page_config(page_title="银行量化研究 | Bank Quant Lab", page_icon="📊", layout="wide")
    st.caption(f"BANK QUANT LAB  ·  v{__version__} 研究展示版")
    st.title("银行量化研究：固收与资产负债管理")
    st.caption("债券现金流、USD/CNY银行账簿、收入与经济价值压力 · 明确模型约定与数据来源")
    st.caption("演示路径：先看年度风险与预算，再看日期现金流；有本地 Treasury 文件时，"
               "在日期页选择精确观察日并勾选报价风险，查看曲线传导与短端假设。")
    snapshot_summary = st.container()
    (overview, stress, source_tab, research_tab, dated_tab, auctions, lifecycle,
     alm, operations, credit) = st.tabs(
        ["组合概览", "压力与对冲", "来源与口径", "保留历史研究", "日期化估值",
         "实券复核", "跨日账簿", "资产负债管理", "任务与性能", "信用风险"]
    )
    annual_analysis(overview, stress, source_tab, snapshot_summary)
    with research_tab:
        historical_research()
    with dated_tab:
        dated_valuation()
    for container, name in ((auctions, "auctions"), (lifecycle, "lifecycle"),
                            (alm, "alm"), (operations, "operations")):
        with container:
            render_extension(name)
    with credit:
        from bank_risk.credit.views import render_credit

        render_credit()
    st.caption(f"Bank Quant Lab v{__version__} · 研究展示版 · 同日模型分析与历史研究各自独立")


if __name__ == "__main__":
    main()
