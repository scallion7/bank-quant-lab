"""Read-only credit views of the existing canonical task database."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import presentation
from ..jobs import JobStore, _Connection
from .registry import list_models

MODEL_LABELS = {
    "constant": "训练集事件率参照",
    "logistic": "逻辑回归",
    "hist_gradient": "梯度提升树",
}


class _ReadOnlyStore(JobStore):
    """Reuse result readers without initializing or migrating any database tables."""

    def __init__(self, path):
        self.path = Path(path).resolve()

    def connect(self):
        conn = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=10,
                               factory=_Connection)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        return conn


def _store():
    if not presentation.DATABASE_PATH.exists():
        st.info("尚未生成增强版结果。先在 fixed-income-risk 目录运行对应命令，再刷新页面。")
        return None
    return _ReadOnlyStore(presentation.DATABASE_PATH)


def _identity(result: dict) -> None:
    if result.get("schema_version") != 1:
        raise ValueError("unsupported credit result schema")
    if result.get("study_id"):
        st.caption(f"研究协议：{result['study_id']}")
    if result.get("evidence_kind"):
        kind = result["evidence_kind"]
        label = {"real_static": "真实静态样本", "synthetic_fixture": "合成边界样例",
                 "synthetic_stress": "人工模拟压力", "observed_batch": "观测评分批次",
                 "batch_scoring": "评分输入批次",
                 "synthetic_mechanism": "合成机制检查",
                 "delayed_labels": "延迟回流标签评价",
                 "synthetic_delayed_labels": "合成延迟标签机制评价",
                 "development_stability": "开发部分稳定性研究",
                 "local_runtime_measurement": "本机运行测量"}.get(kind, kind)
        st.caption(f"数据性质：{label}")
    provenance = {key: result[key] for key in
                  ("source", "protocol_hash", "config_sha256", "model_identity",
                   "model_job_id", "artifact", "model_selection", "score_job_id",
                   "score_result_hash", "label_kind") if key in result}
    if provenance:
        with st.expander("数据与模型来源"):
            st.json(provenance)


def _audit(result: dict) -> None:
    """Audit field names follow the credit data contract."""
    quality = result["quality"]
    columns = st.columns(4)
    columns[0].metric("审查记录", f"{result['rows']:,}")
    columns[1].metric("标签事件", f"{result['event_count']:,}")
    columns[2].metric("样本事件率", f"{result['event_rate']:.2%}")
    columns[3].metric("特征相同且标签冲突的组", str(quality["conflicting_target_feature_groups"]))
    st.caption(f"金额单位：{result['currency']}。特殊编码与负账单保留并报告；"
               "特征相同不等于已确认是重复客户，冲突标签不投票改写。")
    split_rows = [{"split": name, **value} for name, value in result["splits"].items()]
    frame = pd.DataFrame(split_rows)
    st.dataframe(frame.drop(columns=["id_sha256"], errors="ignore"), hide_index=True,
                 key="credit_audit_splits")
    with st.expander("字段含义、质量检查与划分身份"):
        st.json({"field_mapping": result["field_mapping"], "quality": quality,
                 "split_identity": {name: value.get("id_sha256")
                                    for name, value in result["splits"].items()},
                 "limitations": result["limits"]})


def _training_identity(audit: dict, trained: dict) -> None:
    """A reused study name alone does not bind a dataset or a split protocol."""
    audit_source, trained_source = audit.get("source"), trained.get("source")
    fields = (
        ("研究名称", audit.get("study_id"), trained.get("study_id")),
        ("协议配置", audit.get("config_sha256"), trained.get("config_sha256")),
        ("原始数据", audit_source.get("sha256") if isinstance(audit_source, dict) else None,
         trained_source.get("sha256") if isinstance(trained_source, dict) else None),
    )
    missing = [name for name, left, right in fields if not left or not right]
    different = [name for name, left, right in fields if left and right and left != right]
    if missing:
        st.warning(f"审查或训练结果缺少{'、'.join(missing)}身份，不能确认两者属于同一次研究。")
    if different:
        st.warning(f"训练结果的{'、'.join(different)}与上方数据审查不同，请按各自来源独立阅读。")


def _train(result: dict) -> None:
    selection = result["selection"]
    family = selection["family"]
    st.caption(f"本次训练候选：{MODEL_LABELS.get(family, family)}；"
               "由调参集 Brier 选择，使用独立校准集拟合 sigmoid。测试集只用于冻结评价。")
    st.caption("最新成功训练不会自动替换启用模型；实际启用状态以模型管理记录为准。")
    rows, bins, groups, costs = [], [], [], []
    figure = go.Figure()
    figure.add_scatter(x=[0, 1], y=[0, 1], name="理想校准", mode="lines",
                       line={"dash": "dash", "color": "#888"})
    metrics = ("count", "event_count", "event_rate", "roc_auc", "average_precision",
               "ks", "brier", "log_loss")
    for name, model in result["models"].items():
        label = MODEL_LABELS.get(name, name)
        variants = (("原始", "test_raw"),) if name == "constant" else (
            ("原始", "test_raw"), ("独立校准", "test_calibrated"))
        for variant, field in variants:
            evaluation = model[field]
            display_name = f"{label} / {variant}"
            rows.append({"模型": label, "概率": variant,
                         **{key: evaluation[key] for key in metrics}})
            current_bins = evaluation["calibration_bins"]
            bins.extend({"模型": display_name, **row} for row in current_bins)
            populated = [row for row in current_bins if row["count"] > 0]
            figure.add_scatter(x=[row["mean_probability"] for row in populated],
                               y=[row["event_rate"] for row in populated],
                               name=display_name, mode="lines+markers",
                               customdata=[row["count"] for row in populated],
                               hovertemplate="预测=%{x:.3f}<br>事件率=%{y:.3f}"
                                             "<br>样本数=%{customdata}<extra>%{fullData.name}</extra>")
            costs.extend({"模型": display_name, **row}
                         for row in evaluation["cost_scenarios"])
            if evaluation.get("undefined_reasons"):
                st.info(f"{display_name} 不可计算指标：{evaluation['undefined_reasons']}")
        groups.extend({"模型": label, **row} for row in model.get("subgroups", []))
    st.dataframe(pd.DataFrame(rows), hide_index=True, key="credit_model_metrics")
    st.caption("AP 为 Average Precision；Brier 与 log loss 同时反映概率质量与区分能力。"
               "可靠性图应结合各箱样本量阅读，不能单凭 Brier 下降断言校准改善。")
    figure.update_layout(xaxis_title="平均预测概率", yaxis_title="实际事件比例",
                         template="plotly_white", height=410,
                         xaxis={"range": [0, 1]}, yaxis={"range": [0, 1]})
    st.plotly_chart(figure, width="stretch", key="credit_calibration")
    with st.expander("校准箱样本量与成本情景"):
        st.dataframe(pd.DataFrame(bins), hide_index=True, key="credit_calibration_bins")
        st.caption("漏判/误判成本比是预先设定的情景假设，不是实际银行损失成本。")
        st.dataframe(pd.DataFrame(costs), hide_index=True, key="credit_costs")
    if groups:
        with st.expander("保留样本分组评价"):
            st.dataframe(pd.DataFrame(groups), hide_index=True, key="credit_subgroups")
    with st.expander("划分、模型选择、不确定性与解释"):
        st.json({key: result[key] for key in
                 ("split_summary", "selection", "comparison", "interpretation") if key in result})
        st.caption("配对区间条件于已训练流程与当前保留样本；特征解释描述模型关联，不能当作因果作用。")


def _score(result: dict) -> None:
    summary = result["summary"]
    columns = st.columns(3)
    columns[0].metric("评分记录", f"{result['row_count']:,}")
    columns[1].metric("平均预测概率", f"{summary['mean_probability']:.2%}")
    columns[2].metric("最高预测概率", f"{summary['max_probability']:.2%}")
    st.caption("预测目标为数据集定义的下一月违约标签。分数不是一年期监管 PD，也不等于实际损失。")
    context = result.get("prediction_context")
    if context:
        st.caption(f"显式观察日期：{context['as_of']}；预测期限：{context['horizon_months']} 个日历月。"
                   "日期由操作者指定，不能单凭日期标记认定为真实跨期评价。")
    st.dataframe(pd.DataFrame(result["predictions"]), hide_index=True, key="credit_predictions")


def _monitor(result: dict) -> None:
    summary = result["summary"]
    if result["evidence_kind"] == "synthetic_stress":
        st.warning(f"模拟压力：{result['scenario']}。该批次经过人工扰动，仅验证监控机制。")
    else:
        st.caption("当前批次与训练参照分布比较，不是连续线上监控或跨年份性能评价。")
    columns = st.columns(4)
    for column, (key, label) in zip(columns, (
        ("feature_alert_count", "告警字段"), ("missing_cell_count", "缺失单元格"),
        ("unknown_category_count", "未知类别"), ("out_of_range_count", "超出训练范围")),
        strict=True):
        column.metric(label, str(summary[key]))
    st.caption(f"参照 {result['reference_rows']:,} 条；当前批次 {result['batch_rows']:,} 条。"
               "分布变化只提示需要检查，不直接证明模型性能下降。")
    st.dataframe(pd.DataFrame(result["diagnostics"]), hide_index=True,
                 key="credit_monitor_diagnostics")
    with st.expander("预测分布、阈值与适用边界"):
        st.json({"prediction": result["prediction"], "thresholds": result["thresholds"],
                 "limitations": result["limitations"]})


def _temporal(result: dict) -> None:
    st.caption("确定性合成贷款轨迹；检查标签窗口、观察不足、结清竞争事件及信息可得时间。"
               "通过只证明这些机制案例的处理正确，不代表真实跨期泛化。")
    if result["passed"]:
        st.success("合成时间机制检查通过")
    else:
        st.error("合成时间机制检查存在失败")
    # Expected/actual may be nested objects; render them consistently as text in the table.
    checks = [{"name": row["name"], "passed": row["passed"],
               "expected": str(row["expected"]), "actual": str(row["actual"])}
              for row in result["checks"]]
    st.dataframe(pd.DataFrame(checks), hide_index=True, key="credit_temporal_checks")
    with st.expander("合成轨迹约定"):
        st.json({"conventions": result["conventions"], "limitations": result["limitations"]})


def _registry(store) -> None:
    result = list_models(store.path)
    st.caption("按研究和用途显式启用；训练成功仅产生候选。页面只查看记录，不执行启用或回滚。")
    if result["active"]:
        active = pd.DataFrame(result["active"])
        active["activated_at"] = pd.to_datetime(active["activated_at"], unit="s", utc=True)
        st.dataframe(active.drop(columns=["result_hash"]), hide_index=True,
                     key="credit_active_models")
    else:
        st.info("尚未启用信用模型；默认评分会明确失败，可先显式启用，或使用 --model-job 进行实验评分。")
    if result["candidates"]:
        st.dataframe(pd.DataFrame(result["candidates"]).drop(columns=["result_hash"]),
                     hide_index=True, key="credit_candidates")
        st.caption("status：candidate 为候选，active 为当前某用途启用，retired 为曾启用且当前已替换。")
    if result["history"]:
        with st.expander("模型启用与回滚历史"):
            history = pd.DataFrame(result["history"])
            history["changed_at"] = pd.to_datetime(history["changed_at"], unit="s", utc=True)
            st.dataframe(history.drop(columns=["result_hash"]), hide_index=True,
                         key="credit_model_history")


def _evaluate(result: dict) -> None:
    context, coverage = result["prediction_context"], result["coverage"]
    if result["evidence_kind"] == "synthetic_delayed_labels" or result.get("label_kind") == "synthetic":
        st.warning("合成延迟标签：本面板验证回流、成熟和评价机制，不能作为真实信贷效果证据。")
    st.caption(f"观察日期 {context['as_of']}；窗口终点 {context['horizon_end']}；"
               f"评价截至 {result['evaluation_as_of']}。仅使用截至该日已成熟且已回流的匹配标签。")
    columns = st.columns(4)
    columns[0].metric("评价批次记录", f"{coverage['scored_rows']:,}")
    columns[1].metric("成熟且已回流", f"{coverage['eligible_rows']:,}")
    columns[2].metric("可评价标签覆盖率", f"{coverage['eligible_fraction']:.2%}")
    columns[3].metric("尚未到达标签", f"{coverage['not_yet_available_rows']:,}")
    if not coverage["complete"]:
        st.warning("标签尚未完整回流或成熟；当前指标只描述可评价子集，可能存在选择偏差。未回流标签没有按未违约处理。")
    metrics = result["metrics"]
    if metrics is None:
        st.info("截至评价日没有可评价的成熟标签，暂不计算效果指标。")
    else:
        fields = ("count", "event_count", "event_rate", "roc_auc", "average_precision",
                  "ks", "brier", "log_loss")
        st.dataframe(pd.DataFrame([{key: metrics[key] for key in fields}]),
                     hide_index=True, key="credit_outcome_metrics")
        if metrics["undefined_reasons"]:
            st.info(f"本批次不可计算指标：{metrics['undefined_reasons']}")
        with st.expander("回流样本校准箱与固定阈值成本情景"):
            st.dataframe(pd.DataFrame(metrics["calibration_bins"]), hide_index=True,
                         key="credit_outcome_bins")
            st.dataframe(pd.DataFrame(metrics["cost_scenarios"]), hide_index=True,
                         key="credit_outcome_costs")
    group_rows = []
    for group in result["subgroups"]:
        group_rows.append({key: group[key] for key in
                           ("group", "value", "scored_count", "eligible_count", "label_coverage")}
                          | {key: group["metrics"].get(key) if group["metrics"] else None
                             for key in ("roc_auc", "average_precision", "brier", "event_rate")}
                          | {"undefined_reasons": str(group["undefined_reasons"])})
    if group_rows:
        with st.expander("分群回流覆盖率与效果"):
            st.dataframe(pd.DataFrame(group_rows), hide_index=True, key="credit_outcome_groups")
    policy = result["review_policy"]
    st.caption(f"模拟复核容量为批次的10%，向上取整后选取 {policy['selected_rows']} 条"
               f"（实际 {policy['realized_fraction']:.2%}）；按概率降序、ID升序，先固定队列再关联标签。"
               f"入选队列可评价覆盖率 {policy['selected_label_coverage']:.2%}。")
    st.caption("捕获率与命中率仅针对已知成熟标签；成本为模拟假设，不代表实际干预收益。"
               "评分批次可能包含训练记录，回流评价不是新增保留测试成绩。")
    with st.expander("复核队列、覆盖诊断与评价边界"):
        st.json({"review_policy": policy, "coverage": coverage,
                 "undefined_reasons": result["undefined_reasons"],
                 "limitations": result["limitations"]})


def _stability(result: dict) -> None:
    holdout, protocol = result["outer_holdout"], result["protocol"]
    if holdout["evaluated"] is not False:
        raise ValueError("stability result must explicitly exclude the original test evaluation")
    st.caption(f"原保留测试 {holdout['rows']:,} 条、{holdout['groups']:,} 个组未参与拟合或本次评价；"
               f"仅在 {result['development_rows']:,} 条开发记录上使用种子 {protocol['seeds']} 重复划分。")
    st.caption("均值、样本标准差与范围是重叠开发划分的描述统计，不是独立实验置信区间。"
               "特征剔除比较不证明公平性或因果关系；本研究不自动更改启用模型或校准策略。")
    rows = []
    for model in result["summary"]:
        for metric, description in model["metrics"].items():
            rows.append({"feature_set": model["feature_set"],
                         "model": MODEL_LABELS.get(model["family"], model["family"]),
                         "probability": model["probability"], "metric": metric,
                         "runs": model["runs"], **description})
    st.dataframe(pd.DataFrame(rows), hide_index=True, key="credit_stability_summary")
    with st.expander("配对校准差、特征敏感性与开发划分"):
        st.json({"calibration_deltas": result["calibration_deltas"],
                 "feature_deltas": result["feature_deltas"],
                 "delta_conventions": result["delta_conventions"],
                 "partitions": [{"seed": run["seed"], "partitions": run["partitions"]}
                                for run in result["runs"]],
                 "protocol": protocol, "limitations": result["limitations"]})


def _benchmark(result: dict) -> None:
    columns = st.columns(3)
    columns[0].metric("测量批次记录", f"{result['row_count']:,}")
    columns[1].metric("评分耗时中位数（秒）", f"{result['median_seconds']:.4f}")
    columns[2].metric("进程峰值RSS（MiB）", f"{result['process_peak_rss_bytes'] / 1024**2:.1f}")
    st.caption(f"本机同一输入规模重复 {result['repeats']} 次；"
               f"重复预测一致：{'是' if result['predictions_identical'] else '否'}。"
               "耗时范围为评分与预测结果构造，不含CSV读取、模型加载和数据库写入。"
               "RSS包含进程导入与输入加载；单规模测量不构成容量或吞吐保证。")
    with st.expander("运行测量环境与原始计时"):
        st.json({key: result[key] for key in
                 ("seconds", "rows_per_second", "environment", "platform", "limitations")})


def render_credit(store=None) -> None:
    """Read independent successful heads and activation history without mutations."""
    st.subheader("信用风险：行为评分、校准与监控")
    st.caption("UCI 同一观察批次的静态评价；历史月份是特征，不构成真实跨年份 OOT。"
               "每个面板展示其自身成功任务及来源，刷新页面只读取结果。")
    with st.expander("运行信用分析"):
        st.code("uv run --locked bank-risk fetch-credit\n"
                "uv run --locked bank-risk credit-audit\n"
                "uv run --locked bank-risk credit-train\n"
                "# 将123替换为成功训练任务ID；显式启用后可按默认研究/用途评分\n"
                "uv run --locked bank-risk credit-models activate --model-job 123 --reason '研究验证完成'\n"
                "uv run --locked bank-risk credit-score --as-of 2005-09-30\n"
                "# 实验评分也可显式指定 --model-job 123\n"
                "uv run --locked bank-risk credit-monitor\n"
                "uv run --locked bank-risk credit-temporal\n"
                "uv run --locked bank-risk credit-stability\n"
                "uv run --locked bank-risk credit-benchmark", language="bash")
    try:
        store = _store() if store is None else _ReadOnlyStore(store.path)
    except (OSError, ValueError, sqlite3.Error) as exc:
        st.error(f"无法读取信用结果库：{exc}")
        return
    if store is None:
        return
    st.markdown("#### 模型启用与切换历史")
    try:
        _registry(store)
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        st.error(f"无法读取信用模型管理记录：{exc}")
    audit_result, trained_result = None, None
    for task, title, renderer in (
        ("credit_audit", "数据契约与样本划分", _audit),
        ("credit_train", "训练候选与冻结评价", _train),
        ("credit_score", "批量评分", _score),
        ("credit_monitor", "数据与预测分布监控", _monitor),
        ("credit_temporal", "合成时间机制", _temporal),
        ("credit_evaluate", "延迟标签与批次效果", _evaluate),
        ("credit_stability", "开发部分稳定性研究", _stability),
        ("credit_benchmark", "本机评分运行测量", _benchmark),
    ):
        st.markdown(f"#### {title}")
        try:
            result = presentation._result(store, task)
            if result is not None:
                _identity(result)
                if task == "credit_audit":
                    audit_result = result
                if task == "credit_train":
                    trained_result = result
                    if audit_result is not None:
                        _training_identity(audit_result, result)
                elif task in {"credit_score", "credit_monitor"} and trained_result is not None:
                    trained_artifact = trained_result.get("artifact", {}).get("sha256")
                    batch_artifact = result.get("artifact", {}).get("sha256")
                    if not trained_artifact or not batch_artifact:
                        st.warning("训练或批次结果缺少模型身份，不能确认使用同一个评分模型。")
                    elif batch_artifact != trained_artifact:
                        st.warning("本面板模型与上方训练结果不同，不能将这些结果视为同一次模型评价。")
                renderer(result)
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
            st.error(f"无法读取{title}结果：{exc}")
