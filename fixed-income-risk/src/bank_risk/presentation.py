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
    if task == "alm":
        available = _alm_saved_ids(store)
        identifier = available[0] if available else None
        newest = max((job for name in ("alm", "alm_import") if (job := store.latest(name))),
                     key=lambda job: job["id"], default=None)
    else:
        identifier = store.head(task)
        newest = store.latest(task)
    if newest and newest["id"] != identifier:
        st.warning(f"最近请求 #{newest['id']} 状态为 {newest['status']}。"
                   "下方若有结果，属于此前成功任务。")
    if identifier is None:
        st.info("该模块还没有成功结果。")
        return None
    if task == "alm":
        if len(available) > 1:
            identifier = st.selectbox("选择已保存的资产负债账簿", available,
                                      format_func=lambda item: f"任务 #{item}", key="alm_result_job")
    if task in ("alm_income_limit", "alm_rollforward", "alm_attribution", "alm_deposit_controls"):
        with store.connect() as conn:
            ids = [row[0] for row in conn.execute(
                "SELECT id FROM jobs WHERE task=? AND status='succeeded' ORDER BY id DESC", (task,))]
        if len(ids) > 1:
            identifier = st.selectbox("查看已保存任务", ids, key=f"{task}_saved_job")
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
            st.caption("USD/CNY 合同、经济价值与收入压力；行为和续作按结果中声明的假设计算。")
            st.code("uv run --locked bank-risk alm\n"
                    "uv run --locked bank-risk fetch-alm-market\n"
                    "uv run --locked bank-risk alm --config ../asset-liability/configs/cny_book.json", language="bash")
        else:
            st.subheader("可靠任务与日期模型性能")
            st.code("uv run --locked bank-risk jobs health\nuv run --locked bank-risk dated-benchmark", language="bash")
        store = _store()
        if store is None:
            if name == "alm":
                _alm_research(None)
            return
        if name == "operations":
            _operations(store)
            return
        result = _result(store, name)
        if name == "alm":
            if result is not None:
                _alm(result)
            _alm_comparison(store)
            _alm_research(store)
            return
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
               "已知fixing锁定；未来利率按投影曲线或显式指数路径计算。")
    st.caption(f"账簿：{result['book_name']} · 数据来源：{result.get('provenance', {}).get('source', '未声明')}。"
               "顶部NII为既有账簿runoff；经营续作单独展示。")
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
    if "operating" in result:
        operating = result["operating"]
        st.write("经营续作与收入")
        a, b = st.columns(2)
        a.metric(f"恒定计息余额 NII（{currency}）", f"{operating['nii_12m']:,.2f}",
                 delta=f"{operating['incremental_nii']:,.2f}")
        b.metric(f"最大余额守恒残差（{currency}）", f"{operating['max_balance_residual']:.2e}")
        st.caption("按未调整退出日补充本金；支付顺延的借款/出借桥接利息计入经营NII，新增业务不进入EVE。")
        st.dataframe(pd.DataFrame(operating["monthly"]), hide_index=True, key="alm_operating_monthly")
        with st.expander("续作与余额对账"):
            st.dataframe(pd.DataFrame(operating["balance_ledger"]), hide_index=True, key="alm_renewal_ledger")
    if result.get("behavior_sensitivity"):
        st.write("存款行为参数敏感性")
        st.dataframe(pd.DataFrame(result["behavior_sensitivity"]), hide_index=True, key="alm_behavior_grid")
    if "risk" in result:
        risk = result["risk"]
        st.write("期限风险与标准冲击公式")
        mode = st.selectbox("存款流失模型", list(risk["behavior_modes"]),
                            format_func=lambda name: "固定流失率" if name == "fixed" else "随利差变化的流失率",
                            key="alm_risk_mode")
        measures = risk["behavior_modes"][mode]
        st.caption(f"NII口径：{risk.get('nii_basis', 'runoff')}；单位 {risk['risk_unit']}。"
                   "显式未来LPR路径在曲线冲击下固定，其敏感度另列；标准公式研究结果不代表监管报送。")
        chart = go.Figure()
        for field, label in (("discount", "贴现"), ("projection", "投影"), ("joint", "联合")):
            chart.add_bar(x=risk["key_tenors"], y=measures[field]["eve_dv01"], name=label)
        chart.update_layout(xaxis_title="期限（年）", yaxis_title=risk["risk_unit"], template="plotly_white")
        st.plotly_chart(chart, width="stretch", key="alm_key_rates")
        st.dataframe(pd.DataFrame(measures["scenarios"])[["name", "delta_eve", "delta_nii", "nii_prescribed"]],
                     hide_index=True, key="alm_standard_scenarios")
        st.dataframe(pd.DataFrame(measures["index_path"]), hide_index=True, key="alm_index_risk")
    if "hedging" in result:
        hedge = result["hedging"]
        st.write("对冲与EVE–NII权衡")
        methods = [{"method": name, **value} for name, value in hedge["methods"].items()]
        columns = ["method", "gross_notional", "cost", "base_nii_12m", "eve_risk_l2", "nii_risk_l2",
                   "validation_eve_rms", "validation_nii_rms"]
        st.dataframe(pd.DataFrame(methods)[columns], hide_index=True, key="alm_hedge_methods")
        grid = pd.DataFrame(hedge["joint_grid"])
        chart = go.Figure(go.Scatter(x=grid["eve_risk_l2"], y=grid["nii_risk_l2"],
                                    mode="markers+text", text=grid["eve_weight"].astype(str),
                                    textposition="top center", name="EVE目标权重"))
        chart.update_layout(xaxis_title=f"EVE敏感度范数（{currency}/bp）",
                            yaxis_title=f"NII敏感度范数（{currency}/bp）", template="plotly_white")
        st.plotly_chart(chart, width="stretch", key="alm_tradeoff")
        st.caption("权重网格优化利率敏感度；图中权重不是收益预测。债券含浮息融资腿，互换为模型工具，费用单列。")
        chosen = st.selectbox("查看对冲方案", list(hedge["methods"]), key="alm_hedge_method")
        st.dataframe(pd.DataFrame(hedge["methods"][chosen]["validation"]), hide_index=True, key="alm_hedge_validation")
        with st.expander("模型工具与约束"):
            st.json({"instruments": hedge["instruments"], "conventions": hedge["conventions"],
                     "joint_grid": hedge["joint_grid"]})
    with st.expander("合同现金流、利率来源和口径"):
        st.json({"contracts": result["contracts"], "conventions": result["conventions"],
                 "provenance": result.get("provenance", {}), "import_audit": result.get("import_audit")})


def _alm_saved_ids(store):
    with store.connect() as conn:
        return [row[0] for row in conn.execute(
            "SELECT id FROM jobs WHERE task IN ('alm','alm_import') AND status='succeeded' ORDER BY id DESC")]


def _alm_comparison(store):
    available = _alm_saved_ids(store)
    if len(available) < 2:
        return
    with st.expander("已保存账簿并排比较"):
        selected = st.multiselect("选择至少两个已保存任务", available, default=[],
                                  format_func=lambda item: f"任务 #{item}", key="alm_compare_jobs")
        if len(selected) < 2:
            st.info("选择任务后读取已有结果；此处不重新计算账簿。")
            return
        from .alm_inputs import compare_alm_results

        compared = compare_alm_results([(identifier, store.read_result(identifier)) for identifier in selected])
        st.caption("跨日期值只作并列展示，不解释为期间损益；不同币种不合计，不作汇率换算。")
        if compared["same_date_currency_behavior"]:
            st.caption("日期、币种和行为模式一致：差额相对第一个所选任务，仅用于账簿横向比较。")
        st.dataframe(pd.DataFrame(compared["rows"]), hide_index=True, key="alm_saved_comparison")


def _alm_research(store):
    tasks = {
        "alm_study": ("EVE–NII 专题研究", "alm-study"),
        "alm_quote_risk": ("人民币整本 FR007 报价风险", "alm-quote-risk"),
        "alm_attribution": ("逐月经营收入归因", "alm-attribution"),
        "alm_deposit_controls": ("存款行为单因素对照", "alm-deposit-controls"),
        "alm_income_limit": ("收入限额与对冲", "alm-income-limit"),
        "alm_rollforward": ("跨月账簿与预测复盘", "alm-rollforward"),
        "alm_behavior_validation": ("行为参数与时间验证", "alm-behavior-validation"),
        "alm_fr007": ("FR007 合同独立核验", "alm-fr007"),
        "alm_benchmark": ("ALM 规模与资源测量", "alm-benchmark"),
    }
    with st.expander("专题研究与验证结果"):
        task = st.selectbox("选择已保存研究类型", list(tasks),
                            format_func=lambda item: tasks[item][0], key="alm_research_task")
        result = _result(store, task) if store is not None else None
        if result is None:
            st.info("先显式运行该任务，再刷新查看结果。")
            st.code(f"uv run --locked bank-risk {tasks[task][1]}", language="bash")
            return
        _alm_research_result(task, result)
        with st.expander("完整已存结果与审计口径"):
            st.json(result)


def _alm_research_result(task, result):
    """Render persisted summaries without importing or invoking model runners."""
    if result.get("schema_version") != 1:
        raise ValueError("unsupported ALM research result version")
    if task == "alm_study":
        a, b, c = st.columns(3)
        a.metric("账簿研究案例数", result["case_count"])
        b.metric("开发期选定 EVE 权重", result["selected_joint_eve_weight"])
        c.metric("评价期风险权衡案例数", len(result["evaluation_tradeoff_cases"]))
        st.caption("权重仅由开发期选择；标准、基差、历史压力分别评价。固定账簿压力不代表交易收益。")
        st.caption(f"开发日期：{', '.join(result['development_dates'])}；评价日期：{', '.join(result['evaluation_dates'])}")
        st.dataframe(pd.DataFrame(result["aggregate"]), hide_index=True, key="alm_study_aggregate")
        if result["evaluation_tradeoff_cases"]:
            st.dataframe(pd.DataFrame(result["evaluation_tradeoff_cases"]), hide_index=True,
                         key="alm_study_tradeoffs")
        else:
            st.info("本协议评价样本中未记录达到阈值的 EVE 改善且 NII 恶化案例。")
    elif task == "alm_behavior_validation":
        label = "合成观测验收，不代表真实客户校准" if result["synthetic"] else "外部观测；来源与适用范围由输入声明"
        st.caption(f"{label}。训练截止 {result['train_end']}；评价可得截止 {result['as_of']}。")
        rows = []
        for product in result["products"]:
            rows.append({"product": product["product"], **product["fit"],
                         "train_months": product["train_months"], "validation_months": product["validation_months"],
                         **{f"{method}_rmse_bps": metrics["rmse_bps"]
                            for method, metrics in product["rate_metrics"].items()},
                         "runoff_mae": product["runoff_metrics"]["fitted"]["mae_amount"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, key="alm_behavior_fits")
        name = st.selectbox("查看产品验证记录", [p["product"] for p in result["products"]], key="alm_behavior_product")
        selected = next(p for p in result["products"] if p["product"] == name)
        st.dataframe(pd.DataFrame(selected["predictions"]), hide_index=True, key="alm_behavior_predictions")
        st.caption("参数在训练期冻结；敏感性结果用于解释，不回选模型。单池流失估计不识别核心/非核心结构。")
    elif task == "alm_rollforward":
        kind = "合成事件" if result["evidence"] == "synthetic" else "操作方提供的观测"
        st.caption(f"{kind} · {result['description']}。月初冻结预测，月末核对本金与应计收入。")
        st.dataframe(pd.DataFrame([{k: v for k, v in m.items() if k != "products"} for m in result["months"]]),
                     hide_index=True, key="alm_rolling_summary")
        month = st.selectbox("复盘月份", [m["start"] for m in result["months"]], key="alm_rolling_month")
        record = next(m for m in result["months"] if m["start"] == month)
        st.dataframe(pd.DataFrame(record["products"]), hide_index=True, key="alm_rolling_products")
        events = [e for e in result["actual_events"] if month <= e["date"] < record["end_exclusive"]]
        if events:
            st.dataframe(pd.DataFrame(events), hide_index=True, key="alm_rolling_events")
    elif task == "alm_income_limit":
        st.caption("头寸是原账簿和已持有互换之外的新增交易，单位为百万人民币。费用单列。")
        st.write(f"经营 NII 损失限额 {result['inputs']['max_nii_loss']:,.2f} 元；"
                 f"预算内最小可达损失 {result['minimum_nii_loss']:,.2f} 元。")
        if not result["feasible"]:
            st.warning(f"限额不可行，至少相差 {result['limit_shortfall']:,.2f} 元。")
        st.dataframe(pd.DataFrame([{k: v for k, v in row.items() if k not in ("scenarios", "positions_million_cny")}
                                   for row in result["strategies"]]), hide_index=True, key="alm_limit_summary")
        name = st.selectbox("查看对冲方案", [r["strategy"] for r in result["strategies"]], key="alm_limit_strategy")
        row = next(r for r in result["strategies"] if r["strategy"] == name)
        st.dataframe(pd.DataFrame({"工具": result["instruments"], "新增面值（百万元）": row["positions_million_cny"]}),
                     hide_index=True, key="alm_limit_positions")
        st.dataframe(pd.DataFrame(row["scenarios"]), hide_index=True, key="alm_limit_stress")
    elif task == "alm_deposit_controls":
        st.caption(f"目标存款池 {result['target_deposit']}。余额与流失对应原池，整本经营收入包含续作及互换。")
        observations = [{**{k: v for k, v in case.items() if k != "observations"},
                         **{k: v for k, v in obs.items() if k != "months"}}
                        for case in result["cases"] for obs in case["observations"]]
        st.dataframe(pd.DataFrame(observations), hide_index=True, key="alm_control_summary")
        case = st.selectbox("行为对照", [c["case"] for c in result["cases"]], key="alm_control_case")
        selected = next(c for c in result["cases"] if c["case"] == case)["observations"]
        labels = [f"{o['quote_tenor']} {o['shift_bps']:+}bp" for o in selected]
        shock = st.selectbox("查看月度对照", labels, key="alm_control_shock")
        st.dataframe(pd.DataFrame(selected[labels.index(shock)]["months"]), hide_index=True, key="alm_control_months")
    elif task == "alm_attribution":
        selected = st.selectbox("报价期限与方向", [f"{s['quote_tenor']} {s['shift_bps']:+}bp"
                                                for s in result["scenarios"]], key="alm_income_shock")
        scenario = next(s for s in result["scenarios"] if f"{s['quote_tenor']} {s['shift_bps']:+}bp" == selected)
        source = st.selectbox("收入来源", ["合计", "原合同", "续作", "桥接", "互换"], key="alm_income_source")
        fields = {"原合同": "original", "续作": "replacement", "桥接": "bridge", "互换": "swap"}
        frame = pd.DataFrame(scenario["months"])
        frame["贡献"] = frame[list(fields.values())].sum(axis=1) if source == "合计" else frame[fields[source]]
        matrix = frame.pivot(index="month_start", columns="product", values="贡献")
        st.caption("各月为估值日锚定的应计区间。表内金额为冲击减基准的人民币元。")
        st.dataframe(matrix, key="alm_income_months")
        all_sources = frame[list(fields.values())].sum(axis=1)
        before = all_sources - frame["swap"]
        comparison = pd.DataFrame({"月初": frame["month_start"], "经营簿": before, "原有互换": frame["swap"],
                                   "合计": all_sources}).groupby("月初", sort=True).sum()
        st.dataframe(comparison, key="alm_income_with_swap")
        st.dataframe(pd.DataFrame(scenario["annual"]), hide_index=True, key="alm_income_year")
    elif task == "alm_quote_risk":
        st.caption(f"{result['as_of']} 收盘 · 合成账簿叠加一笔固定持仓互换。"
                   "按报价重标定贴现与投影曲线，已知 fixing 和未来 LPR 路径固定。")
        measures = {"EVE": "eve", "12 个月经营 NII": "operating_nii"}
        shocks = {"上移 1bp 变化（元）": "up", "下移 1bp 变化（元）": "down",
                  "中心差分（元/bp）": "slope", "半步中心差分（元/bp）": "half_slope",
                  "局部中心差分（元/bp）": "local_slope"}
        measure = st.selectbox("风险指标", measures.keys(), key="alm_quote_measure")
        shock = st.selectbox("报价变动", shocks.keys(), key="alm_quote_shock")
        frame = pd.DataFrame(result["risk"])
        terms = frame["quote_tenor"].drop_duplicates()
        identities = frame.drop_duplicates(["scope", "product"]).set_index(["scope", "product"])
        labels = [f"{row['group']} · {product}" for (_, product), row in identities.iterrows()]
        if len(set(labels)) < len(labels):
            # Qualify all display labels only for books whose authored names collide.
            labels = [f"{i}. {name}" for i, name in enumerate(labels, 1)]
        matrix = frame.pivot(index="quote_tenor", columns=["scope", "product"],
                             values=f"{shocks[shock]}_{measures[measure]}")
        matrix = matrix.reindex(index=terms, columns=identities.index)
        matrix.columns = labels
        st.dataframe(matrix.rename_axis("报价期限").reset_index(), hide_index=True, key="alm_quote_matrix")
        checks = result["checks"]
        st.caption(f"正数为指标增加。逐产品贡献可加总到含互换整本；未叠加互换列是账簿小计。"
                   f"共重估 {checks['curves_valued']} 条曲线，最大对账差 {checks['max_attribution_error_cny']:.2e} 元，"
                   f"互换与 QuantLib 最大净现值差 {checks['max_swap_ql_npv_error_cny']:.2e} 元。")
        if checks["unstable_cells"]:
            st.warning(f"1bp 与 0.5bp 比较有 {checks['unstable_cells']} 格超限。"
                       f"继续减半后仍未收敛 {checks['unresolved_local_cells']} 格。")
            flagged = ~(frame.stable_eve & frame.stable_operating_nii &
                        frame.local_converged_eve & frame.local_converged_operating_nii)
            st.dataframe(frame.loc[flagged, ["quote_tenor", "scope", "product", "local_step_bps", "slope_eve",
                                             "half_slope_eve", "local_slope_eve", "slope_operating_nii",
                                             "half_slope_operating_nii", "local_slope_operating_nii"]],
                         hide_index=True, key="alm_quote_refinements")
        else:
            st.caption("全部产品和账簿小计的两项敏感度通过半步检查。")
    elif task == "alm_fr007":
        base, reference = result["base"], result["reference"]
        st.caption(result["input_label"])
        a, b, c = st.columns(3)
        a.metric("FR007 合同 NPV（CNY）", f"{base['npv']:,.4f}")
        b.metric("有符号应计（CNY）", f"{base['signed_accrued']:,.4f}")
        c.metric("独立参照 NPV 误差（CNY）", f"{reference['npv_error']:.2e}")
        if reference["passed"]:
            st.success("合同现金流、估值与应计的独立参照核验通过。")
        else:
            st.error("合同独立参照核验未通过。")
        st.dataframe(pd.DataFrame(base["cashflows"]).drop(columns=["resets"], errors="ignore"),
                     hide_index=True, key="alm_fr007_cashflows")
        risk = result.get("quote_risk")
        if risk:
            st.dataframe(pd.DataFrame({"quote_tenor": risk["terms"], "quote_dv01": risk["quote_dv01"],
                                       "half_step_quote_dv01": risk["half_step_quote_dv01"]}),
                         hide_index=True, key="alm_fr007_quote_risk")
        st.caption("已知 fixing 在压力下固定；报价风险逐次重标定。该核验不保证实际成交价格。")
    elif task == "alm_benchmark":
        rows = [{"term_contracts": case["term_contracts"], "nmd_cohorts": case["nmd_cohorts"],
                 "base_cashflow_count": case["base_cashflow_count"], "renewal_event_count": case["renewal_event_count"],
                 "analysis_median_seconds": case["analysis"]["median_seconds"],
                 "serialization_median_seconds": case["serialization"]["median_seconds"],
                 "peak_rss_mib": case["memory"]["peak_rss_bytes"] / 1024**2,
                 "output_bytes": case["output_bytes"], "repeat_outputs_identical": case["repeat_outputs_identical"]}
                for case in result["cases"]]
        st.caption("完整 ALM 计算、序列化和隔离进程峰值内存分别记录；本机容量结果不等同固收加速基准。")
        st.dataframe(pd.DataFrame(rows), hide_index=True, key="alm_benchmark_cases")
    else:
        raise ValueError("unknown ALM research task")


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
