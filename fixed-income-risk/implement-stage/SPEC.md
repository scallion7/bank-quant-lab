# 固收风险与对冲：首个开发阶段

Target: 用户选择优先开发固收方向，并将信用风险与资产负债管理各建为后续子项目。

Inputs: `configs/demo.json` 的模拟 USD 年付息持仓、对冲工具与约束；内置明确标注的合成曲线，或 `data/raw/gsw.csv` 的美联储零息曲线。

Outputs: `reports/analysis.json` 为唯一数值结果（schema_version、provenance、portfolio、risk、scenarios、hedges、limitations）；Streamlit 从同一计算接口展示，不另存报告副本。

Success: `uv run --locked pytest`；`uv run --locked bank-risk analyze`；`uv run --locked bank-risk fetch-gsw` 后以实际观察日运行 `analyze --source gsw --date YYYY-MM-DD`；`uv run --locked streamlit run app.py --server.address 127.0.0.1`。

Base commit: none (existing Git repository has an unborn HEAD; initial files are README.md, .gitignore, docs/TOPIC_RESEARCH.md).

Scope: 单币种、年付息模拟现金流、1–10 年有效区间、零息连续复利、瞬时压力与三种对冲方式。真实交易回测、跨期模型结论、半年付息、监管资本、生产上线后续开展。信用风险与 ALM 本轮仅建立入口。
