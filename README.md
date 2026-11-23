# Bank Quant Lab · 银行金融量化研究平台

覆盖固定收益估值、利率风险、组合对冲、资产负债管理与信用行为风险的金融量化研究平台。固收模块包含日期化现金流、零息与报价敏感度、受约束对冲及跨日损益归因；资产负债模块支持人民币与美元合同、存款行为及续作、多曲线 EVE/NII 风险与对冲；信用风险模块已接入 UCI 官方数据，支持静态样本建模、独立校准、模型启用与回滚、批量评分、延迟标签评价及开发集稳定性研究。

核心计算采用 Python、NumPy 和 SciPy，QuantLib 提供营业日日历及独立测试参照，Plotly/Streamlit 提供交互分析。数据与模型验证包括官方国债拍卖报价复核、曲线重标定与 Jacobian 风险核验、逐日现金与损益恒等式，以及异质日期现金流的批量性能比较。SQLite 事务、租约和进程隔离支持持久任务、幂等提交与故障恢复。

技术方案比较、数据核查、开发边界与验收计划统一维护在 [选题研究](docs/TOPIC_RESEARCH.md)。

系统学习与技术讲解见 [完整技术指南](docs/PROJECT_GUIDE.md)：从债券现金流和日期规则出发，推导曲线、风险、对冲、跨日账簿与ALM，并连接源码、实验结果、任务恢复、性能验证和可运行练习。

| 子项目 | 核心内容 | 状态 |
|---|---|---|
| [fixed-income-risk](fixed-income-risk/README.md) | 固收估值、期限风险、受约束对冲与情景验证 | 已实现实券拍卖验证、跨日现金/持仓/损益账簿、日期批量估值与持久任务；既有历史研究和年度性能证据保留 |
| [asset-liability](asset-liability/README.md) | 合同现金流、期限错配、经济价值与净利息收入 | 已实现账簿计量、行为/续作、EVE–NII专题、标准 FR007 独立核验、整本人民币报价风险表、逐月归因与行为对照、收入限额对冲、跨月复盘、人民币 ALM 月度滚动验证、行为时间验证、输入留存/复算、跨任务比较与规模测试 |
| [credit-risk](credit-risk/README.md) | 行为风险建模、概率校准、评分与监控 | 已实现：官方 CSV 审查、分组划分、逻辑回归/梯度提升、独立校准、批量评分、分布监控、启用/回滚、延迟标签评价、稳定性研究与合成时间检查 |

三个子项目共用本地 Git 仓库，以及 `fixed-income-risk` 中的同一 `bank_risk` Python 包、依赖锁和 CLI；各业务目录维护自己的配置与输入。进入 `fixed-income-risk` 后，可用 `uv run --locked bank-risk lifecycle`、`uv run --locked bank-risk alm` 运行合成场景；信用入口为 `fetch-credit`、`credit-audit`、`credit-train`、`credit-score`、`credit-monitor` 、`credit-temporal`，以及 `credit-models`、`credit-evaluate`、`credit-stability`、`credit-benchmark`。安装、界面和完整命令见各子项目 README。

新任务结果只保存在 `fixed-income-risk/reports/results.sqlite`，旧 `analysis.json` 保留既有估值与研究记录；任务入口可读取结果，不另建同内容报告。信用模型工件每内容保存一次，由成功任务引用。实券验证使用官方一级拍卖数据，跨日组合及 ALM 合同/行为仍为明确的合成输入；人民币 ALM 可显式读取官方利率并标定模型曲线。UCI 支持静态保留样本评价，合成时间测试只验证机制。这些能力不表示真实银行上线、跨期信贷效果或监管计量认证。

选题研究保持在上述唯一文档，子项目只记录自己的实现契约、运行方式和验证证据。每类报告、汇总结果和图表只维护一个规范路径，不创建日期快照、备份或 latest/final/v2 副本。
