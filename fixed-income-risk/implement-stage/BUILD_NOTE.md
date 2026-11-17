# 开发记录

阶段目标及输出契约见 [SPEC.md](SPEC.md)，金融语义见 [ASSUMPTIONS.md](ASSUMPTIONS.md)。只在这里记录执行和待办，不复制研究报告或数值结果。

| 阶段 | 功能 | 验收命令 | 类型 | 状态 |
|---|---|---|---|---|
| F0 | CLI到规范产物的可运行入口 | `uv run bank-risk analyze` | MUST | 通过 |
| F1 | 曲线、现金流、估值、敏感度与情景 | `uv run pytest tests/test_core.py` | MUST | 通过 |
| F2 | GSW下载/读取与真实数据分析 | `uv run pytest tests/test_data.py tests/test_pipeline.py` | MUST | 通过 |
| F3 | 同约束下的三种对冲对照 | `uv run pytest tests/test_hedging.py` | MUST | 通过 |
| F4 | 本地交互演示与整体复现 | `uv run --locked pytest` | MUST | 通过 |

## 执行记录

- 运行前：已有仓库无提交，Base commit为unborn HEAD；未改动其他既有项目。采用 balanced/never，最多5个阶段，阶段失败最多5次修复，独立假设复核最多2轮。

- F0：`uv sync`、`uv run --locked bank-risk analyze` 均exit 0；入口写入 `reports/analysis.json`，明确为spine_only且没有估值数字。安装与环境仅作用于当前子项目。

- Git 未设置用户身份，首次提交未成功；后续仅在本次提交命令使用明确的 Codex agent 身份，不修改用户全局或仓库身份配置。

- F1：`uv run --locked pytest tests/test_core.py` 34项通过；CLI真实计算完成且F0占位已移除。包括解析定价、负利率、敏感度汇总与QuantLib现金流参照；未据此宣称市场准确度。

- F2：全量70项测试通过；合成和GSW(2026-11-06)均已端到端计算，静态检查通过。真实下载首次403，添加明确客户端User-Agent后成功；有效1–10Y日期13,778条。规范原始文件为data/raw/gsw.csv，数值报告继续覆盖同一路径，无临时残留。

- F3：对冲模块20项专门测试通过；完整91项测试通过，合成与GSW两种CLI路径及静态检查通过。已实现同约束三种对照、净情景损益、成本/融资口径、求解失败与秩诊断；没有对冲优越性或保留历史样本结论。

- F4：Streamlit五项真实交互测试通过，加入两项审计回归后共98项测试通过，Ruff通过；实际本地服务在127.0.0.1:37329启动，初次健康请求经环境代理返回502，改为本机直连后首页及health均HTTP200（18501已被其他服务占用，未干预）。GSW CLI重新生成规范结果。
- 独立复核第1轮：发现输入引用影响结果追溯、损坏CSV未统一报错两项问题，已修复并增加回归。
- 第2轮对完成后的代码与界面复核，未报告剩余缺陷或未声明语义（semantic_undeclared=0）。审计为same-family/provisional，不代表整体正确性或生产可用性认证。完整原始回复只保存在 [SILENT_ASSUMPTION_SWEEP.json](SILENT_ASSUMPTION_SWEEP.json)。
- 五个MUST阶段的命令均已通过；当前源码无占位实现。本轮只启动本地服务进行验证，验证结束后已停止，不后台常驻。

## 后续阶段

## 第二阶段执行

- R0：在计算验证/测试损益前冻结 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) 及 configs/research.json；锚点2017-12-29存在，数据/组合SHA已核验。独立设计审阅修正两端周末过滤、条件bootstrap口径、协方差与RMS区别及性能准备成本。未据此声称任何效果。
- R1–R4：实现、执行、复核待完成。

## 后续待研究

- 预先冻结开发/保留历史情景划分、时间相关不确定性分析与对冲结论。
- 短端数据、实际付息日历、真实可交易工具与融资条件。
- 估值批处理性能基准及更完整服务接口。
- 信用风险与资产负债管理按各自入口逐步研究。

## 阻碍

暂无。
