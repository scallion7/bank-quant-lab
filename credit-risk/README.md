# 信用卡行为风险建模、校准与监控

已实现 CR0–CR7：UCI 官方数据审查、固定分组划分、逻辑回归与梯度提升树、独立概率校准、批量评分、分布监控和合成时间机制检查，并扩展模型启用/回滚、延迟标签评价、开发集稳定性研究及本机运行测量。计算代码位于共用的 `bank_risk.credit` 子包，复用固收项目的依赖锁、CLI、SQLite 任务系统和 Streamlit 页面。

研究问题、数据探查与开发取舍统一见 [研究第 5 节](../docs/TOPIC_RESEARCH.md#credit-next-stage)，集成说明见 [技术指南](../docs/PROJECT_GUIDE.md#credit-integration)，实际运行及验收证据见 [开发记录](../fixed-income-risk/implement-stage/BUILD_NOTE.md)。本页记录使用方法与实现边界，不另复制实验结果。

## 运行

从 `fixed-income-risk` 目录运行：

```bash
cd /home/mxc/projects/bank-quant-lab/fixed-income-risk
uv sync --locked
uv run --locked bank-risk fetch-credit
uv run --locked bank-risk credit-audit
uv run --locked bank-risk credit-train
# 将123换成上一步输出的成功训练任务ID；训练本身不会替换启用模型。
uv run --locked bank-risk credit-models activate --model-job 123 --reason "固定协议研究基线"
uv run --locked bank-risk credit-score --as-of 2005-09-30
uv run --locked bank-risk credit-monitor
uv run --locked bank-risk credit-temporal
uv run --locked streamlit run app.py --server.address 127.0.0.1
```

`fetch-credit` 是唯一显式联网步骤，下载并校验官方 CSV；已有相同内容时复用。其他命令离线运行，缺数据会报错。`credit-temporal` 仅运行内置的确定性合成轨迹，不依赖 UCI 或训练模型。页面的“信用风险”页签只读取任务结果，刷新不会训练或提交任务。

每条计算命令输出任务 `id`、状态与结果 hash。评分、监控和基准测量默认使用 `--study-id uci_credit_behavior_v1 --purpose behavior_pd` 的启用模型；未启用时明确失败。显式 `--model-job` 保留实验入口，若同时指定研究名称则必须匹配。提交时冻结模型引用，之后切换启用模型不会改变已提交任务：

```bash
# 将 123 替换成 credit-train 输出的实际成功训练任务 ID。
uv run --locked bank-risk credit-score --model-job 123 --data-path ../credit-risk/data/raw/uci_credit.csv
uv run --locked bank-risk credit-monitor --model-job 123 --scenario missing
uv run --locked bank-risk credit-monitor --model-job 123 --scenario category
uv run --locked bank-risk credit-monitor --model-job 123 --scenario shift
uv run --locked bank-risk jobs status
# 将 124 替换成要读取的实际任务 ID；结果只打印，不另存报告。
uv run --locked bank-risk jobs status --job-id 124 --result
```

评分与监控均支持 `--data-path` 和 `--scenario base|missing|category|shift`。`base` 使用原批次；其他选项在内存生成缺失、未知类别或数值偏移压力，并标记为合成压力，不修改原始 CSV。评分使用训练工件中的冻结协议，不接受新的 `--config`。审查与训练可用 `--config` 指定明确的研究配置。

同步命令同样经过持久任务系统。需要排队时可用 `bank-risk jobs submit --task credit_train`，随后执行 `bank-risk jobs worker --drain`；后者会处理该数据库的全部等待任务。相同输入、协议和代码身份复用原任务，独立重跑使用明确的 `--run-tag`。

## 模型启用与回滚

```bash
uv run --locked bank-risk credit-models list
# 首次启用用0；已有启用记录时改为list返回的当前代数。
uv run --locked bank-risk credit-models activate --model-job 123 --reason "已审查用途与冻结评价" --expected-generation 0
# 将122换成同一研究/用途中曾经启用的模型ID，代数按list输出填写。
uv run --locked bank-risk credit-models rollback --model-job 122 --reason "恢复先前启用版本" --expected-generation 2
```

启用范围是研究名称与用途的组合；自定义研究用 `--study-id`，自定义用途用 `--purpose`。空范围代数为0，每次实际切换增加1；`--expected-generation` 可阻止基于过期状态切换。同模型重复启用不会增加历史。切换与原因在同一SQLite事务提交，校验成功训练、模型研究/配置/家族及工件完整性。启用是显式操作决定，不代表系统自动认证模型有效性；候选/启用/退役状态相对查询范围。

## 延迟标签与批次效果

评分时可用 `--as-of YYYY-MM-DD` 明确观察日；预测期限固定一个日历月，保留日号并在短月份截断，例如2024-01-31至2024-02-29、2005-09-30至2005-10-30。日期是操作者提供的研究约定；不自动从当前日期构造历史时点。旧评分无日期时仍可查看，但不能用于延迟评价。

标签CSV严格使用 `ID,observation_date,horizon_months,Y,label_available_at` 五列。ID/观察日/期限组成唯一键，期限为1，标签为0或1；到达日期不能早于完整窗口终点。重复键拒绝，不补零、不按后到数据覆盖先前标签。

```bash
# 124替换为带观察日期的评分任务；标签路径使用自己的规范输入。
uv run --locked bank-risk credit-evaluate --score-job 124 --labels-path ../credit-risk/data/synthetic/delayed_labels.csv --as-of 2005-10-31 --label-kind synthetic
uv run --locked bank-risk credit-evaluate --score-job 124 --labels-path ../credit-risk/data/synthetic/delayed_labels.csv --as-of 2005-11-05 --label-kind synthetic
```

本次验收的 `data/synthetic/delayed_labels.csv` 是UCI静态标签的**合成到达时间回放**：观察日2005-09-30，ID不大于15000的标签设在2005-10-31到达，其余设在2005-11-05到达。它只用于验证部分回流到完整回流的处理，不是实际历史标签到达记录；UCI没有逐事件日期，本回放也不验证事件真实发生在该合成窗口内。该文件由唯一原始CSV投影ID/Y并补上述日期生成，不复制特征。真实用户标签输入默认 `--label-kind observed`；合成时间或标签必须显式标记synthetic。

首次执行上述评价命令前，可从`fixed-income-risk`目录生成或原位更新这个规范演示输入：

```bash
uv run --locked python - <<'PYCODE'
import csv
from pathlib import Path
source = Path("../credit-risk/data/raw/uci_credit.csv")
target = Path("../credit-risk/data/synthetic/delayed_labels.csv")
target.parent.mkdir(parents=True, exist_ok=True)
with source.open(newline="") as src, target.open("w", newline="") as dst:
    writer = csv.DictWriter(dst, fieldnames=["ID", "observation_date", "horizon_months", "Y", "label_available_at"])
    writer.writeheader()
    for row in csv.DictReader(src):
        writer.writerow({"ID": row["ID"], "observation_date": "2005-09-30", "horizon_months": 1,
                         "Y": row["Y"], "label_available_at": "2005-10-31" if int(row["ID"]) <= 15000 else "2005-11-05"})
PYCODE
```


评价只纳入截至评价日窗口已结束且标签已到达的匹配记录，报告未匹配、未回流、未成熟、未到达数量及覆盖率；部分覆盖可能有选择偏差。结果包含整体/分群指标、可靠性箱及原有成本情景。模拟复核队列在读标签前按概率降序、ID升序选前 `ceil(10%×批次人数)`，展示已知标签覆盖率与已知事件捕获率，不把未知结果算作正常，不把模拟成本解释为干预收益。对包含训练记录的批次评价不构成新增保留样本成绩。

## 开发集稳定性与运行测量

```bash
uv run --locked bank-risk credit-stability
uv run --locked bank-risk credit-benchmark
```

稳定性研究先排除原冻结协议test的所有特征组，再在开发部分按1731/1732/1733重复分组训练、调参、校准和开发验证。比较LR/HGB原始与sigmoid概率，并比较全部23特征和剔除性别/教育/婚姻字段；两个方案共享原23特征组划分，降维后相同向量可能增加。输出各次结果、均值、样本标准差和范围；重叠开发划分不是独立试验置信区间，特征剔除不是公平性证明。此任务不保存新模型、不选择最好种子、不改变启用模型或原测试结果。

运行测量对同一输入连续评分3次并检查逐条概率完全一致，记录耗时、吞吐及进程峰值RSS。计时覆盖评分与结果构造，不包含CSV/数据库I/O；峰值内存包含导入与输入加载。单机单规模测量不等于容量保证。所有测量写入同一SQLite，逐条预测不重复保存。

## 数据与模型契约

真实数据为 [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)，作者 I-Cheng Yeh，DOI `10.24432/C55S3H`，许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。唯一原始文件为 `data/raw/uci_credit.csv`，来自 [官方 CSV](https://archive.ics.uci.edu/static/public/350/data.csv)，含 30,000 条记录、23 个特征，金额单位为新台币。数据来源、固定 SHA-256、样本数量、随机种子、划分与候选参数统一保存在 [configs/uci.json](configs/uci.json)。源内容与已核查 SHA 不符时拒绝使用，需重新审查。

训练 CSV 必须包含 `ID`、`X1`–`X23`、`Y`；评分可以省略 `Y`。ID 必须为唯一正整数，只用于追溯。`Y` 是数据集定义的下一月违约标签，不进入特征。字段映射由解析器检查，特别是 `X6` 对应 9 月 `PAY_0`，`X7` 对应 8 月 `PAY_2`。审查保留负账单金额、未完整说明的合法类别及冲突标签，分别计数，不擅自补语义或按标签去重。

默认种子 1729，按非 ID 特征指纹成组并按组标签组成分层，训练/调参/校准/测试目标比例为 60%/15%/10%/15%；同一特征组不跨集合，报告实际比例。性别、教育、婚姻和六个还款编码使用类别独热编码，其他字段使用训练集拟合的中位数填充与标准化。训练拒绝缺失输入；评分允许数值缺失；类别缺失会明确拒绝。未知类别按全零类别向量处理，其诊断由独立的监控命令报告。可选Y若提供仍需完整合法二元值。

模型比较包括训练事件率常数参照、逻辑回归和 `HistGradientBoostingClassifier`。超参数及部署模型家族仅按调参集 Brier 选择，并列按固定网格顺序决定；独立校准集拟合 sigmoid，基础模型不重训。最终测试集评价排序、概率质量、固定成本情景和分群表现；组 bootstrap 的区间条件于已拟合模型。测试结果不参与部署家族、校准方法或阈值选择。

监控参照只由训练集建立，报告数值分布 PSI、类别总变差、缺失及未知类别比例、范围变化与预测分布。提示阈值是演示规则，分布变化本身不证明模型效果下降。基础批次也可能包含训练子集中未出现的稀有类别或极值，应阅读具体字段与计数。默认使用完整 UCI 文件评分只是批量评分演示，其中包含训练记录，不是第二份保留测试成绩。

## 产物与验证

所有信用任务结果继续保存在唯一的 `fixed-income-risk/reports/results.sqlite`；训练摘要引用数据和协议身份，评分结果在对应任务正文中保存逐条预测，监控仅保存诊断汇总。结果不额外导出为 JSON、CSV 或日期报告。

完整预处理、选定模型、校准器和训练参照保存到本目录的 `artifacts/`，每份内容按 hash 保存一次，成功任务引用工件路径和 SHA。工件先完整写入，再由有效租约发布数据库引用；加载校验同一份字节。该加载入口仅用于项目本机生成的 pickle 工件。原始数据、合成回放输入、模型工件和 SQLite 都是本地运行产物，不进入 Git。加载要求Python主次版本一致、scikit-learn和NumPy版本精确一致；不兼容时使用记录的锁定环境或重新训练，不强行加载。训练可用 `--artifact-dir` 明确工件目录，独立安装无需从site-packages推断数据路径。

| 阶段 | 主要模块 | 验证重点 |
|---|---|---|
| CR0 | `credit.config`、`credit.data`、`credit.commands` | 来源、schema、特殊编码、重复组、划分与输入身份 |
| CR1 | `credit.model` | 训练/调参/校准/测试隔离、指标定义、组 bootstrap |
| CR2 | `credit.artifacts`、`credit.views` | 工件一致性、批量输入、成功结果引用、只读页面 |
| CR3 | `credit.monitoring`、`credit.temporal` | 合成漂移、时间可得性、窗口边界、结清与删失 |
| CR4 | `credit.registry` | 显式启用、并发代数、原子切换与回滚 |
| CR5 | `credit.outcomes` | 标签延迟、覆盖率、时间边界与固定复核队列 |
| CR6 | `credit.stability` | 原测试隔离、配对特征方案与开发重采样 |
| CR7 | 工件/CLI/只读页面 | 环境兼容、离线命令闭环与单机测量 |

在共用环境执行离线测试与静态检查：

```bash
uv run --locked pytest tests/test_credit_*.py
uv run --locked ruff check src tests app.py
```

UCI 的六个月历史属于同一观察批次，真实结果仅支持静态保留样本评价。合成时间轨迹覆盖未来信息隔离、标签成熟、窗口边界、提前结清和观察不足，只验证处理机制。当前没有真实跨年份 OOT、线上信贷效果、一年期监管 PD 或 LGD/EAD/ECL 结论；注册型时间数据仍是后续研究范围。
