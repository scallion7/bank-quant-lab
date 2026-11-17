# 银行金融量化项目

面向银行求职与个人作品集的项目集合。当前推进 1.1.0 展示增强版：固收方向已实现估值、风险、对冲、跨日账簿与可靠任务执行；资产负债管理已具备可运行的合成业务场景，信用风险保留为后续独立项目。

完整选题、岗位依据、数据核查、开发边界与验收计划统一维护在 [选题研究](docs/TOPIC_RESEARCH.md)。

| 子项目 | 目标 | 状态 |
|---|---|---|
| [fixed-income-risk](fixed-income-risk/README.md) | 固收估值、期限风险、受约束对冲与情景验证 | 展示增强功能已实现：实券拍卖验证、跨日现金/持仓/损益账簿、日期批量估值与持久任务；既有历史研究和年度性能证据保留 |
| [asset-liability](asset-liability/README.md) | 合同现金流、期限错配、经济价值与净利息收入 | 已可运行：四个固定/浮动合成存贷款池，EVE、12个月 runoff NII、重定价/本金期限桶和压力情景 |
| [credit-risk](credit-risk/README.md) | 贷款时间数据、风险建模、跨期验证与监控 | 尚未实现；时间数据接入与建模另行开展 |

三个子项目共用本地 Git 仓库。固收与 ALM 复用 `fixed-income-risk` 中的同一 `bank_risk` Python 包、依赖锁和 CLI；ALM 只维护自己的业务配置与说明，不复制计量引擎。进入 `fixed-income-risk` 后，可分别用 `uv run --locked bank-risk lifecycle`、`uv run --locked bank-risk alm` 运行新的合成场景；安装、界面和完整命令见各子项目 README。

新任务结果只保存在 `fixed-income-risk/reports/results.sqlite`，旧 `analysis.json` 保留既有展示与研究记录；任务入口可读取结果，不另建同内容报告。实券验证使用官方一级拍卖数据，跨日组合和 ALM 账簿使用明确的合成输入；这些能力不表示已接入真实银行持仓、取得真实策略收益或完成监管计量认证。

选题研究保持在上述唯一文档，子项目只记录自己的实现契约、运行方式和验证证据。每类报告、汇总结果和图表只维护一个规范路径，不创建日期快照、备份或 latest/final/v2 副本。
