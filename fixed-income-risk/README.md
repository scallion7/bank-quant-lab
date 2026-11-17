# 固收组合风险与对冲研究平台

围绕“同一预算下如何识别并减少组合期限风险”开发。首阶段涵盖公开曲线读取、模拟现金流估值、风险敏感度、情景重估和受约束的对冲对照。实际验收状态见 [开发记录](implement-stage/BUILD_NOTE.md)；长期目标见 [主项目研究](../docs/TOPIC_RESEARCH.md)。

当前首个可运行阶段已完成：98项测试与静态检查通过，真实GSW数据路径和本地交互服务已实测。独立复核发现的两项问题已修复；研究结论与生产适用性仍需后续验证。

在本目录使用独立 Python 3.11+ 环境：

```bash
uv sync --locked
uv run --locked bank-risk analyze
uv run --locked pytest
```

默认使用明确标注的合成曲线，便于离线运行。规范数值结果只写入 [reports/analysis.json](reports/analysis.json)，后续命令直接更新该文件。配置为 [configs/demo.json](configs/demo.json)，面值以 USD 表示；对冲总规模和单工具上限以百万 USD 面值单位表示。

## 公开数据

```bash
uv run --locked bank-risk fetch-gsw
uv run --locked bank-risk analyze --source gsw --date 2026-11-06
```

下载命令返回可用日期数量及最新观察日；第二条是本轮已核实日期的例子。原始数据只保留 `data/raw/gsw.csv`，不进入 Git。新下载验证成功后替换该文件，失败保留原文件。指定日期或必要期限缺失时直接报错，不前填、不转用合成数据。

来源是 [美联储 GSW 拟合收益率曲线](https://www.federalreserve.gov/data/nominal-yield-curve.htm)，使用 `SVENY01` 至 `SVENY10` 连续复利零息率。源数据单位是百分数，计算内部用小数。它是可修订的研究型拟合曲线，不是可成交报价或严格的历史时点数据。每次结果记录原始文件校验值、观察日、实际使用节点和完整配置。

## 金融口径

- 模拟 USD、无违约、不可赎回年付息债；估值时当期票息已支付，未来现金流从 1 年开始，最长 10 年。无实际交易日历、结算或应计利息模型。
- 对零息率作线性插值，按连续复利贴现；允许负利率，禁止外推。
- DV01 表示利率上升 1bp 的一阶价值损失，长头寸正值，单位 USD/bp。关键期限风险分别扰动曲线节点。久期与凸性针对零息曲线平移。
- 四种确定性情景作全量重估；平行情景附一阶与二阶近似，非平行情景附关键期限一阶近似。
- 三种对照使用同一工具池和预算：不对冲、总体 DV01 对冲、关键期限风险对冲。头寸允许正负；模型内以现金融资抵消对冲购置价值。报告同时列明成本与扣除一次成本后的情景损益。

优化目标、零净值处理、失败语义和全部假设见 [实现约定](implement-stage/ASSUMPTIONS.md)。计算库自研现金流和风险逻辑，使用 SciPy 通用求解器；QuantLib 只作测试参照，不将上游算法称为本项目原创。

## 查看界面

```bash
uv run --locked streamlit run app.py --server.address 127.0.0.1
```

本地入口为 `http://127.0.0.1:8501`。界面调用与命令行相同的计算函数，调整成本或规模后重新计算；界面只在内存展示，不另存报告或数据副本。

## 代码与验证

| 文件 | 职责 |
|---|---|
| `src/bank_risk/core.py` | 曲线、现金流、估值、敏感度与情景 |
| `src/bank_risk/data.py` | 官方数据下载、严格日期读取与来源记录 |
| `src/bank_risk/hedging.py` | 风险矩阵、优化约束、三种对冲对照 |
| `src/bank_risk/pipeline.py` | 统一分析与规范数值输出 |
| `src/bank_risk/cli.py`、`app.py` | 命令行与交互入口 |
| `tests/` | 解析公式、QuantLib参照、数据失败、约束和入口测试 |

```bash
uv run --locked ruff check src tests app.py
```

当前验证针对计算与软件行为。保留历史情景、跨时期稳定性、真实成交成本、复杂付息日历和性能基准是下一阶段工作。确定性情景损益不能写成投资收益回测或证明对冲方法持续有效；信用风险与资产负债管理尚未启动实现。
