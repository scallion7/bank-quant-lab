# Bank Quant Lab · 银行金融量化研究平台

覆盖固定收益估值、利率风险、组合对冲与资产负债管理的金融量化研究平台。当前版本为 1.1.0：固收模块包含日期化现金流、零息与报价敏感度、受约束对冲及跨日损益归因；资产负债模块支持固定/浮息合同的经济价值、净利息收入和期限错配分析，信用风险模块处于研究规划阶段。

核心计算采用 Python、NumPy 和 SciPy，QuantLib 提供营业日日历及独立测试参照，Plotly/Streamlit 提供交互分析。数据与模型验证包括官方国债拍卖报价复核、曲线重标定与 Jacobian 风险核验、逐日现金与损益恒等式，以及异质日期现金流的批量性能比较。SQLite 事务、租约和进程隔离支持持久任务、幂等提交与故障恢复。

技术方案比较、数据核查、开发边界与验收计划统一维护在 [选题研究](docs/TOPIC_RESEARCH.md)。

系统学习与技术讲解见 [完整技术指南](docs/PROJECT_GUIDE.md)：从债券现金流和日期规则出发，推导曲线、风险、对冲、跨日账簿与ALM，并连接源码、实验结果、任务恢复、性能验证和可运行练习。

| 子项目 | 核心内容 | 状态 |
|---|---|---|
| [fixed-income-risk](fixed-income-risk/README.md) | 固收估值、期限风险、受约束对冲与情景验证 | 已实现实券拍卖验证、跨日现金/持仓/损益账簿、日期批量估值与持久任务；既有历史研究和年度性能证据保留 |
| [asset-liability](asset-liability/README.md) | 合同现金流、期限错配、经济价值与净利息收入 | 已可运行：四个固定/浮动合成存贷款池，EVE、12个月 runoff NII、重定价/本金期限桶和压力情景 |
| [credit-risk](credit-risk/README.md) | 贷款时间数据、风险建模、跨期验证与监控 | 尚未实现；时间数据接入与建模另行开展 |

三个子项目共用本地 Git 仓库。固收与 ALM 复用 `fixed-income-risk` 中的同一 `bank_risk` Python 包、依赖锁和 CLI；ALM 只维护自己的业务配置与说明，不复制计量引擎。进入 `fixed-income-risk` 后，可分别用 `uv run --locked bank-risk lifecycle`、`uv run --locked bank-risk alm` 运行新的合成场景；安装、界面和完整命令见各子项目 README。

新任务结果只保存在 `fixed-income-risk/reports/results.sqlite`，旧 `analysis.json` 保留既有估值与研究记录；任务入口可读取结果，不另建同内容报告。实券验证使用官方一级拍卖数据，跨日组合和 ALM 账簿使用明确的合成输入；这些能力不表示已接入真实银行持仓、取得真实策略收益或完成监管计量认证。

选题研究保持在上述唯一文档，子项目只记录自己的实现契约、运行方式和验证证据。每类报告、汇总结果和图表只维护一个规范路径，不创建日期快照、备份或 latest/final/v2 副本。
