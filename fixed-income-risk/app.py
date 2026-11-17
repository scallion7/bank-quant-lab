"""Local, in-memory presentation of the same analysis used by the CLI."""

from __future__ import annotations

import csv
import shlex
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bank_risk.config import load_config
from bank_risk.data import gsw_dates, load_gsw
from bank_risk.pipeline import analyze

PROJECT_DIR = Path(__file__).resolve().parent
METHODS = {"none": "不对冲", "parallel": "总体 DV01 对冲", "key_rate": "关键期限风险对冲"}
COLORS = {"none": "#8C98A8", "parallel": "#315C9B", "key_rate": "#147D75"}
SCENARIOS = {
    "parallel_up_100bp": "平行上移 100bp",
    "parallel_down_100bp": "平行下移 100bp",
    "steepener": "曲线变陡",
    "flattener": "曲线变平",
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


def main() -> None:
    st.set_page_config(page_title="固收组合风险 | Bank Quant Lab", page_icon="📊", layout="wide")
    st.caption("BANK QUANT LAB  /  FIXED INCOME")
    st.title("固收组合风险与对冲")
    st.caption("模拟 USD 年付息持仓 · 连续复利零息曲线 · 瞬时模型情景，非交易回测")

    try:
        config = load_config(PROJECT_DIR / "configs/demo.json")
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"无法读取组合配置：{exc}")
        st.stop()

    curve, provenance = None, None
    with st.sidebar:
        st.header("分析设置")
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
                st.error("未找到 GSW 本地文件。请先运行下载命令，再选择文件和观察日。")
                command = (
                    f"uv --directory {shlex.quote(str(PROJECT_DIR))} run --locked "
                    f"bank-risk fetch-gsw --data-path {shlex.quote(str(path))}"
                )
                st.code(command, language="bash")
                st.stop()
            except (OSError, ValueError, csv.Error) as exc:
                st.error(f"GSW 文件无法使用：{exc}")
                st.stop()
            observation = st.selectbox(
                "观察日", dates, index=len(dates) - 1, key="observation_date",
                help="首次选择默认最新有效日；计算使用此处显示的确切日期。",
            )
            st.caption(f"本次观察日：{observation}；文件最新有效日：{dates[-1]}")
            try:
                curve, provenance = load_gsw(path, observation)
            except (OSError, ValueError, csv.Error) as exc:
                st.error(f"所选 GSW 观察日无法读取：{exc}")
                st.stop()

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
        st.error(f"计算未完成：{exc}")
        st.stop()

    if source == "synthetic":
        st.info("曲线来源：synthetic（人工构造） · 离线演示，无市场观察日")
    else:
        st.info(f"曲线来源：GSW 公开拟合数据 · 实际观察日：{provenance['observation_date']}")

    risk = result["risk"]
    values = st.columns(3)
    values[0].metric("原组合模型价值（USD）", f"{risk['value']:,.2f}")
    values[1].metric("原组合 DV01（USD/bp）", f"{risk['dv01']:,.2f}")
    values[2].metric("平移久期（年）", "未定义" if risk["duration"] is None
                     else f"{risk['duration']:.3f}")

    overview, stress, source_tab = st.tabs(["组合概览", "压力与对冲", "来源与口径"])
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


if __name__ == "__main__":
    main()
