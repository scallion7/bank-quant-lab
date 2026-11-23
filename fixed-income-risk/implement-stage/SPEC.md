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

## 第五、六阶段：报价风险与首个正式展示版

Target: 用户要求完成后续开发，形成首个正式展示版本；按已商定边界交付固收，ALM/信用风险在首版后独立开展。

Base commit: `d988f3d76ead0f351b6245ee25e7bd02b96f9f9d`。

Inputs: 既有Treasury par和精确日期、日期资产/工具；离线演示使用明确人工par。原GSW、冻结历史研究与性能数据不变。

Outputs: 唯一analysis.json的dated_bonds新增quote_analysis，含报价DV01、曲线Jacobian交叉校验、步长稳定性、同约束报价对冲及短端假设压力。第五页同源展示；demo内存演示不写结果，CLI版本1.0.0，现有README含使用步骤与技术验证说明。

Success: `uv run --locked bank-risk dated --source treasury --date 2026-11-13 --quote-risk`、完整pytest/Ruff、离线demo、临时干净环境锁定安装和相同命令、本地界面验证。

Scope: 固定日期的模型报价风险、±25bp未观测1日锚点假设压力；不扩展产品/实券/动态收益回测，不重新解释旧研究。源码提供CI配置，本轮不声称远程CI执行或发布。

## 展示增强版：实券、跨日账簿、ALM、可靠执行与日期性能

Target: 用户授权完成成熟度评估中值得补齐的五项内容。信用风险机器学习仍是后续独立项目；ALM 本轮由占位目录变成实际可运行的业务场景。

Base commit: `ac7282c3c6331a7a2d9cfe1aad9401e401300814`。

Inputs: 另存一份 Fiscal Data 历史拍卖原始响应；确定性合成跨日组合、固定/浮息资产负债合同；异质日期债及人工 par 情景。原 GSW、Treasury XML、冻结研究和年度性能结果不改写。

Outputs: 新计算结果仅存 `reports/results.sqlite`，包含幂等任务、租约尝试、按内容去重的结果和当前任务指针。原 `reports/analysis.json` 保留既有冻结展示结果；不迁移/复制它到数据库，也不把新任务正文复制回 JSON。CLI、Streamlit 读取同一数据库结果。配置、README、假设与验收仍更新现有规范路径。

Success: 实券拍卖报价按官方舍入匹配；每日财富与损益归因闭合；ALM 输出 EVE、12个月 runoff NII 与期限错配；多进程争抢、过期租约、重试及结果提交可恢复；新旧日期逐债价格/完整报价风险等价后测时、测独立进程峰值内存；全套检查、离线演示、界面和全新环境验证通过。

Scope: 单机本地研究展示增强版 1.1.0。实券检验属于一级拍卖收益率转换，跨日成交按模型 T+0 全价，ALM 为无行为模型的合成银行账簿；不宣称交易系统、监管认证、真实策略收益或生产高可用。

Rungs（各门通过再提交）: C0 冻结边界与任务执行脊柱；C1 实券与共享日期现金流/批量估值；C2 跨日账簿与 ALM；C3 可靠任务、完整日期性能与界面整合；C4 新结果、独立审阅、文档与发布验证。采用 research-implement-feature 的 balanced/draft assurance，最多五个实现层级，每层最多五次失败修复，最多两轮语义审阅。

## ALM 四阶段扩展

Target: 用户授权完成研究文档第6节四阶段：解释、人民币/风险、行为/续作、数据/对冲。Base commit: `f69ee5f3023aed78ed32c970affe6f0289b230e5`；保留本轮开始前已有文档修改。ASK=never，balanced/draft。

Inputs: 既有 USD 账簿、独立 CNY 合同与行为配置、显式获取的官方人民币原始数据；未来指数、存续和交易成本均标为模型假设。

Outputs: 唯一 `reports/results.sqlite` 中的版本化 ALM 结果，含月度/合同贡献、风险、经营投影、对冲和来源；原始数据每类唯一路径，文档原位更新。

Success: `uv run --locked pytest`、Ruff、USD/CNY 实际 CLI、官方输入解析、旧结果与新结果页面验证；全量恒等式及独立参照通过。

Scope: 合成银行账簿与可核实公开市场输入；标准公式为研究实现，不声明中国报送合规、客户行为已校准、真实交易收益或生产系统。未验证的官方参数不伪造。五层：AL0 既有脊柱；AL1 解释；AL2 人民币/风险；AL3 行为/续作；AL4 数据/对冲及整体验收。

## 信用风险 CR0–CR3 实现契约

基线：`f69ee5f3023aed78ed32c970affe6f0289b230e5`；保留并行ALM开发。目标为免注册UCI数据审查、分组划分、LR/HGB及独立sigmoid校准、批量评分、只读展示、分布监控与确定性时间机制测试。输入为唯一`credit-risk/data/raw/uci_credit.csv`与`credit-risk/configs/uci.json`；结果在现有SQLite，完整评分工件每内容仅存一次。缺数据不回退合成源，页面不训练。入口为`bank-risk fetch-credit/credit-audit/credit-train/credit-score/credit-monitor/credit-temporal`。验收：信用单元与集成测试、现有回归、Ruff、真实数据端到端及页面不写任务检查。结果仅支持静态样本评价。假设见CR-A系列；审阅发现追加现有账本，不重选实验协议。

## 信用风险 CR4–CR7：模型管理、效果回流与研究交付

Base commit: `88bbc57ee2c61c464fe257ee2a059a1d1dbcc700`；保留已有未提交信用与ALM工作。
Target: 沿用LR/HGB，完成按研究/用途启用与回滚、延迟标签批次评价、仅开发集稳定性研究、模型环境与运行交付验收。
Inputs: UCI规范CSV/冻结协议、成功训练/评分任务、显式日期及标签CSV；无需注册。
Outputs: 唯一results.sqlite中的启用历史及任务结果，现有只读页面；既有README/指南/研究/开发记录原位更新。
Success: 信用专属与全仓pytest、Ruff；真实UCI批次与合成延迟标签闭环、独立安装运行检查。
Scope: 不改原测试模型选择与校准结论，不新增CatBoost，不生成真实OOT或LGD/EAD/ECL结论，不自动发布远程或提交混合工作区。

## ALM 研究交付完善

Target：完成用户授权的交付基线、专题研究、批量导入/历史复算、FR007产品核验、行为验证流程、跨结果比较及ALM规模测试。基线`88bbc57`，包含已验收但未提交的四阶段工作区；并行信用开发保留。ASK=never，balanced/draft。用户确认没有真实客户数据，行为部分使用明示合成观测验收与参数敏感性，真实经验结论不在可取得证据之内。

Inputs：显式获取的官方利率、规范合同CSV/余额控制、冻结研究配置、可选外部行为观测。Outputs：继续复用SQLite任务结果、唯一历史输入存储、原位文档和本地可检出的交付提交/标签；不创建重复报告或原始文件备份。Success：专项与全量测试、真实利率研究/产品核验/规模任务、旧输入复算、只读比较、同一交付树的干净环境验证。Scope：本地研究交付；无真实客户校准、监管报送或多人生产部署的隐含承诺。

## 人民币整本 FR007 报价风险

基线 `ccab288b7649722dc86ecc4a1a5f646878dc2da7`。共享 CLI 新增 `alm-quote-risk`，以现有人民币账簿、标准互换、冻结的官方 par/fixing 输入和产品分类投影整本 EVE 与未来十二月经营 NII。规范 SQLite 任务结果 schema 1 提供逐期限、逐产品、上下冲击、半步验证及独立参照，原 ALM 页面可读。验收命令为 `uv run --locked bank-risk alm-quote-risk`。性能剖析另在同一输入上执行，避免把计时混入可复算结果。

## ALM 收入归因到跨月复盘

基线 `4d9d2d895763bb8951256636b154250382469942`。完成四项可独立运行的任务：全期限逐月收入归因、存款单因素对照、收入损失限额下的对冲、带期末控制数的连续月度复盘。通过 bank-risk CLI 进入现有 SQLite，并在同一 ALM 页面读结果。各自使用 schema 1。数据含义、情景边界和可行性口径见 [MG1–MG7 管理研究假设](ASSUMPTIONS.md)。

## 人民币 ALM 月度滚动验证

基线 `dc85664b5e97e768e883b60f4349972935581cb8`。`uv run --locked bank-risk alm-rolling-validation` 用同一人民币事件簿跑连续自然月：月初冻结可得行情和合同状态，比较无新增对冲、总体 DV01、NII 限额对冲，月底以已提供控制数对账并重估。默认复用现有三月合成事件簿，采用明确标注的合成行情，另支持已捕获的官方 FR007 par、FR007 定盘与 LPR 按时点绑定。输入索引与结果继续使用现有两个 SQLite，CLI 和 `alm-replay` 输出任务身份，结果 schema 1。验收依靠离线 CLI、未来数据不改写历史、月末对账、费用限额与现金流数值检查。真实客户校准、足够长的官方保留期研究与实盘交易属于后续验证。
