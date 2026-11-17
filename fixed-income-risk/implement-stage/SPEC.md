# 固收风险与对冲：首个开发阶段

Target: 用户选择优先开发固收方向，并将信用风险与资产负债管理各建为后续子项目。

Inputs: `configs/demo.json` 的模拟 USD 年付息持仓、对冲工具与约束；内置明确标注的合成曲线，或 `data/raw/gsw.csv` 的美联储零息曲线。

Outputs: `reports/analysis.json` 为唯一数值结果（schema_version、provenance、portfolio、risk、scenarios、hedges、limitations）；Streamlit 从同一计算接口展示，不另存报告副本。

Success: `uv run --locked pytest`；`uv run --locked bank-risk analyze`；`uv run --locked bank-risk fetch-gsw` 后以实际观察日运行 `analyze --source gsw --date YYYY-MM-DD`；`uv run --locked streamlit run app.py --server.address 127.0.0.1`。

Base commit: none (existing Git repository has an unborn HEAD; initial files are README.md, .gitignore, docs/TOPIC_RESEARCH.md).

Scope: 单币种、年付息模拟现金流、1–10 年有效区间、零息连续复利、瞬时压力与三种对冲方式。真实交易回测、跨期模型结论、半年付息、监管资本、生产上线后续开展。信用风险与 ALM 本轮仅建立入口。

## 第二阶段扩展

用户授权按建议推进历史研究。以 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) 为冻结实验协议，新增协方差加权对冲、保留历史情景评估、约束/成本敏感性和批量重估基准；不扩展真实交易/监管模型。规范结果仍为 reports/analysis.json，其中 historical_study 与 benchmark 独立于原有快照。新增 `bank-risk research` 入口与本地历史研究展示；`analyze` 保留已有研究章节。
