# 固收风险与对冲：首个开发阶段

Target: 用户选择优先开发固收方向，并将信用风险与资产负债管理各建为后续子项目。

Inputs: `configs/demo.json` 的模拟 USD 年付息持仓、对冲工具与约束；内置明确标注的合成曲线，或 `data/raw/gsw.csv` 的美联储零息曲线。

Outputs: `reports/analysis.json` 为唯一数值结果（schema_version、provenance、portfolio、risk、scenarios、hedges、limitations）；Streamlit 从同一计算接口展示，不另存报告副本。

Success: `uv run --locked pytest`；`uv run --locked bank-risk analyze`；`uv run --locked bank-risk fetch-gsw` 后以实际观察日运行 `analyze --source gsw --date YYYY-MM-DD`；`uv run --locked streamlit run app.py --server.address 127.0.0.1`。

Base commit: none (existing Git repository has an unborn HEAD; initial files are README.md, .gitignore, docs/TOPIC_RESEARCH.md).

Scope: 单币种、年付息模拟现金流、1–10 年有效区间、零息连续复利、瞬时压力与三种对冲方式。真实交易回测、跨期模型结论、半年付息、监管资本、生产上线后续开展。信用风险与 ALM 本轮仅建立入口。

## 第二阶段扩展

用户授权按建议推进历史研究。以 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) 为冻结实验协议，新增协方差加权对冲、保留历史情景评估、约束/成本敏感性和批量重估基准；不扩展真实交易/监管模型。规范结果仍为 reports/analysis.json，其中 historical_study 与 benchmark 独立于原有快照。新增 `bank-risk research` 入口与本地历史研究展示；`analyze` 保留已有研究章节。

## 第三阶段：日期、结算与应计利息

Target: 用户授权开发上轮建议的日期化固定息债估值。

Base commit: `4c0c93c36cf51c31d6df91e19c17a5a8d6a422df`。

Inputs: configs/dated_bonds.json，常规半年付息USD模型债、显式EOM、起息日/到期日、交易日、结算天数、含短端的合成或用户提供曲线。

Outputs: 同一 reports/analysis.json 新增 dated_bonds，包含来源/配置、日历、结算日、合同及支付日、现金流权属、应计、净/全价、估值日PV和曲线DV01；保留此前独立章节。

Success: `uv run --locked bank-risk dated`；`uv run --locked pytest`；`uv run --locked ruff check src tests app.py`；本地第五页日期化估值。

Scope: 自研常规半年日程、ICMA常规期应计及贴现，QuantLib仅提供版本化FederalReserve营业日日历，并作独立定价参照。短/长首尾期、除息期、实券行情、YTM、已到期交易、信用/期权、日内结算和真实交易执行不在本阶段。保留原年付息研究接口及冻结结果。

## 第四阶段：公开报价曲线与日期化对冲

Target: 用户授权继续开发市场曲线接入及日期化工具对冲。

Base commit: `b8b3272`。

Inputs: 官方Treasury年度par XML、精确观察日；现有日期债配置扩展模拟对冲工具/限额/成本。

Outputs: 仍只更新analysis.json/dated_bonds；记录原始par、研究零息曲线、转换约定、重定价误差、日期KRD、同约束头寸与压力净损益。原始XML仅data/raw/treasury_par.xml；不改原GSW与保留历史结果。

Success: `bank-risk fetch-treasury --year 2026`，`bank-risk dated --source treasury --date 2026-11-13`，完整pytest/Ruff，第五页市场数据切换和对冲对照。

Scope: 官方报价驱动的模型曲线，不还原官方monotone-convex零息曲线；短端采用明确转换/延伸约定。共享数值优化器，年度/日期估值各自生成风险矩阵。暂无实券执行、融资动态、CMT报价冲击后重标定风险或新的历史策略有效性结论。
