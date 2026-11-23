# 资产负债管理与利率风险

共享 `bank_risk` 包提供合同与行为现金流、EVE/NII风险、经营续作和对冲，并接通专题研究、行为参数时间验证、标准FR007独立核验、输入留存/复算及规模测试。ALM账簿结果使用schema 2，页面保留旧结果读取能力；新增任务各自声明结果schema。开发范围和技术选择统一见[研究文档第6节](../docs/TOPIC_RESEARCH.md#6-后续深化c-资产负债与利率风险沙盒)，实际验收见[开发记录](../fixed-income-risk/implement-stage/BUILD_NOTE.md)。

前一轮本地交付标签为`bank-quant-v1.2.0`，共享包版本1.2.0。标签包含源码、配置、依赖锁及运行说明；市场输入和任务结果仍由本机规范SQLite保存，不随Git分发。

## 账簿与验证入口

| 配置 | 输入与用途 |
|---|---|
| [book.json](configs/book.json) | 原有四个合成 USD 固定/浮息存贷款池；离线运行，解释合同计量、月度 runoff NII 和期限缺口 |
| [cny_book.json](configs/cny_book.json) | 合成 CNY 贷款、定存、浮息融资与活期存款；显式接入官方 FR007 par 和已发布 LPR，叠加人工未来指数、行为、续作及对冲假设 |
| [study.json](configs/study.json) | 冻结日期、账簿结构、beta与对冲候选，比较EVE改善与NII恶化的条件；开发与评价日期分离 |
| [behavior_validation.json](configs/behavior_validation.json) | 合成月度观测的参数恢复与时间验证；同一接口可读取满足契约的本地CSV |
| [fr007_contract.json](configs/fr007_contract.json) | 标准FR007合同规则上的假设持仓；真实首fixing及par输入、逐周复利、QuantLib参照和报价风险 |
| [quote_risk.json](configs/quote_risk.json) | 引用已有账簿、标准互换和产品分类，测算整本 FR007 报价风险 |
| [benchmark.json](configs/benchmark.json) | 预先声明的完整ALM计算规模、重复次数和内存测量协议 |

这些配置分别定义账簿或独立验证任务，不是同一结果的版本副本。人民币合同和客户行为仍是合成输入；公开利率不等于真实银行持仓或客户数据。

## 运行与结果

复用[固收环境](../fixed-income-risk/README.md)，在 `fixed-income-risk` 目录运行：

```bash
cd /home/mxc/projects/bank-quant-lab/fixed-income-risk
uv run --locked bank-risk alm
uv run --locked bank-risk fetch-alm-market --start-date 2026-10-19 --end-date 2026-11-16
uv run --locked bank-risk fetch-alm-fixings
uv run --locked bank-risk alm --config ../asset-liability/configs/cny_book.json
uv run --locked bank-risk alm-fr007
uv run --locked bank-risk alm-behavior-validation
uv run --locked bank-risk alm-study
uv run --locked bank-risk alm-benchmark
uv run --locked streamlit run app.py
```

首次人民币运行先显式获取数据。上述窗口覆盖专题研究所需日期；单账簿短窗口默认值不足以运行完整研究。当前官方公开接口提示仅提供一个月历史查询，正式案例因此使用2026-10-19至11-16可取得的窗口；较长历史研究需另取得合法归档，不能从该短样本外推跨周期结论。`--lpr-start-date`可另设LPR起始日期。`fetch-alm-fixings`默认获取2026-11-16的FR007参考利率，区别于互换par和FDR007。原始响应保存在唯一输入库 `asset-liability/data/raw/inputs.sqlite`，按内容去重留存，更新当前引用时保留旧任务所需输入；不生成日期快照或报告副本。旧JSON经原字节校验迁入该库后不再同时保留。后续计量可离线；缺日期、fixing冲突或输入身份不符均明确失败，不自动下载或改用合成行情。

`alm` 经持久任务执行并返回 ID。将 `123` 替换为实际 ID：

```bash
uv run --locked bank-risk jobs status --job-id 123 --result
```

结果只进入 `fixed-income-risk/reports/results.sqlite`；同输入和代码身份复用任务，终端读取不生成第二份报告。页面“资产负债管理”可选择已保存任务、压力、存款流失模式和对冲方案，并读取研究、参数验证、FR007及规模结果；刷新只读结果。旧 `analysis.json` 保持既有固收研究用途。

输入清单、复算与对照也使用既有入口。以下`123`、`124`需替换为已存在的任务ID：

```bash
uv run --locked bank-risk alm-inputs
uv run --locked bank-risk alm-replay --job-id 123
uv run --locked bank-risk alm-compare --job-ids 123 124
```

复算复用原任务配置与绑定的输入身份，使用当前安装代码执行；代码改变时形成新任务，旧结果保持可读。它不自动切换历史源码或依赖。含市场输入的任务可用`--input-sha`选择已留存市场输入。固定研究的长期复现依赖这份已留存输入；公开查询窗口滚动后，重新下载不保证仍能取得相同日期。跨币种、跨日期或不同行为模式仅并列展示；同日期/币种/行为模式才给相对首任务的横截面差值，不解释为时间损益。

## 批量合同输入

`alm-import`用CSV替换指定账簿配置中的`contracts`，保留曲线、行为和续作设置；仍复用合同严格校验。每行一个唯一合同，必需列为`name,side,notional,start_date,maturity_date,payment_months,principal_profile,rate_type`。其余固定利率、利差、日历、重置频率及提前退出字段按合同类型提供；利率用小数、日期用ISO格式，`historical_fixings`为CSV正确转义的JSON单元，`end_of_month`为`true/false`。字段和逐行错误见 [alm_inputs.py](../fixed-income-risk/src/bank_risk/alm_inputs.py)。

导入必须提供资产和负债的原始合同本金控制数。控制数不包含NMD，不是当前计息余额或总账证明。下面的[合成CSV](configs/import_contracts.csv)提供两个独立示例合同，可直接执行；更换输入后相应修改控制数，固定续作产品名还须与配置中的`renewal_spreads`一致：

```bash
uv run --locked bank-risk alm-import --config ../asset-liability/configs/book.json --data-path ../asset-liability/configs/import_contracts.csv --asset-control 1000000 --liability-control 800000
```

解析后的合同和导入审计进入规范任务输入，后续复算不依赖外部CSV仍位于原位置。

## 合同、收入与余额

合同支持资产/负债、固定/浮息、到期还本/等额本金，付息和重定价频率分别配置为 1、3、6、12 个月。规则日程明确月底约定，尚不支持任意 stub。计息选 ACT/365F 或 ACT/360，付款按 US_FED 或 CN_IB 日历 Following 顺延；顺延本身不增加原合同利息。

贴现曲线与投影曲线可分别提供。已发生 reset 使用显式历史 fixing；未来使用投影曲线简单远期或 `index_paths` 中的 LPR 等分段常数预测。未来指数路径与零息曲线分开，曲线压力默认不移动这些路径，指数敏感度单独报告。

- **EVE**：估值日收盘后未付现金流的资产 PV 减负债 PV；当日支付已完成。
- **Runoff NII**：未来12个日历月的利息应计净额，不包含本金、续作或新业务。12个月窗从估值日各自加月数构造，不逐月递推，不按到账日统计收入。
- **经营 NII**：在 runoff 之上加入明确的本金补充与桥接利息。两种 NII 同时保留，不混入当前 EVE。
- **余额与贡献**：分别展示原始、当前计息、停止计息待付、未付本金；逐合同 ΔEVE/ΔNII 与月度路径可对账。

期限桶保持估值日后3个月、12个月、3年、5年，含右端点。到期缺口按本金支付日，重定价缺口按下一 reset；停止计息待付款不再重定价。NMD 的到期桶来自行为本金分布，须与合同到期解释区分。

## 行为与经营假设

`non_maturity_deposits` 明确 beta、lag、利率上下限、核心占比、两类年流失率和终端月份。首月客户利率已知；以后按滞后参考率传导，终端返还全部剩余本金。`fixed` 表示流失率固定但仍按 beta 定价；`dynamic` 可按市场与客户利差扩大增加流失。每种模式相对自己的基准计算压力变化，参数网格用于解释敏感性，不代表模型已校准。

资产 `annual_prepayment` 与负债 `annual_withdrawal` 先按实际剩余期间换算退出比例；先计划还本，再提前退出。定存可用 `withdrawal_interest_rate` 重算提前退出部分的当期利息。历史余额不由当前假设倒推。

`balance_sheet` 开启恒定计息余额投影：在未调整退出日立即等额新增，递归处理窗口内新合同的还本；原支付顺延期间，资产新增用显式借款率桥接，负债提前获得的资金按显式出借率计息。固定新业务按发行日贴现曲线求原完整期限的 par 票息，再加产品 `renewal_spreads`；浮息保留指数和加点。新吸收 NMD 按发行时即时目标利率定价，重置存续年龄和滞后参考锚。完整规则见[假设账本 A-094 起](../fixed-income-risk/implement-stage/ASSUMPTIONS.md)。

## 压力、风险与对冲

`model_v2` 使用固定1日/10年锚点定义扭转，避免曲线端点变化改变情景含义；未指定 `scenario_set` 的旧配置保留 `legacy_v1`。`scenarios` 可给定独立期限与 bp 向量，以及 `target: discount/projection/joint`（默认 joint）。关键期限和自定义线性冲击在覆盖内补入锚点，避免原生曲线网格改变风险归因；标准非线性冲击则明确在原生节点采样后插值。

`risk` 输出贴现、投影、联合关键期限敏感度、独立平移敏感度、指数路径敏感度和完整重估。标准冲击采用 [BIS SRP31 的2026版本](https://www.bis.org/committees/bcbs/basel-framework/standard/srp/31/inforce/2026-01-01/published/2024-07-16)公式：EVE六情景，只有平行上下两种标记为规定NII情景。默认不设置冲击后下限；可显式配置非正下限。该功能是标准冲击函数的研究应用，不是监管标准化现金流计量或中国 G33 报送。

`hedging` 比较不对冲、总体 DV01、关键期限对冲，并给出归一化 EVE/NII 敏感度权重网格。工具为本币100万面值的模型融资债券和收固定付浮动互换：债券融资腿计入 PV 与 NII，互换固定票息及首期 fixing 在压力下锁定；非平价互换不能作为无额外 upfront 融资的对冲候选。共同约束包含总面值、单工具上限、交易费用和正则项。用未参与求解的标准、基差及已获取历史变化压力完整重估，展示成本、约束和风险权衡，不预设复杂方案更优。

## 官方数据与验证边界

[中国货币网](https://www.chinamoney.com.cn/chinese/yhjscjzgz/)提供的FR007曲线输入是固定端par报价。ALM账簿的 `alm_market` 曲线沿用CN_IB T+1、Modified Following、ACT/365F、季度固定端及浮动端望远镜关系；1日短端继承首月zero加显式spread。它是明确的简化曲线，不能称为官方zero。标准FR007逐周现金流和报价风险由下面的独立入口处理，未悄然改变旧账簿研究口径。

原始输入记录请求、业务日期、获取时间和内容身份；历史变化只是固定当前账簿的压力，不是交易收益回测。LPR历史绑定reset当日或之前最近发布值，缺失fixing自动补入、显式冲突拒绝；采用同日发布可供同日reset使用的日期级假设，未建模日内可用时点。未来路径由配置明确给出。输入库保留实际获取过的内容，不补造获取前的历史发布版本；原始数据不随Git发布。

## 标准FR007独立核验

[alm_fr007.py](../fixed-income-risk/src/bank_risk/alm_fr007.py)按照[CFETS标准合约规则](https://www.chinamoney.com.cn/dqs/cm-s-notice-query/fileDownLoad.do?contentId=3144228&mode=open&priority=0)生成实际调整的应计边界：CN_IB T+1、Modified Following、双方ACT/365F，1月到期付、其他按季。每支付期从首日按7个日历日重置，尾段可短；fixing取重置日前营业日，已知fixing明确输入。浮息逐段复利，不交换本金。估值日收盘已支付现金流排除，应计按截至当日已发生的复利累计，不按整季预测票息简单摊分。

该入口使用QuantLib `MultipleResetsCoupon`、复利定价器和互换引擎独立核对现金流、应计与NPV。未来指数仍采用声明的7日Ibor式远期假设。全部报价节点联立标定，逐par报价上下扰动后重新标定并重估，报告报价DV01、独立平移及半步差。示例首fixing来自官方2026-11-16 FR007记录；`short_rate=0.0142`是显式1日zero锚假设，虽与7日fixing数值相同，不称为1日市场报价。合同持仓仍为示例，没有成交、担保品、信用或资本调整。

## 整本 FR007 报价风险

在 `fixed-income-risk` 目录运行。上文的市场与首 fixing 获取命令用于准备规范输入库。正式案例使用已留存的 2026-11-16 收盘数据。

```bash
uv run --locked bank-risk alm-quote-risk
```

命令返回任务 ID。可用上文的 `jobs status --job-id ID --result` 读取结果，或在 Streamlit 的“资产负债管理 → 专题研究与验证结果 → 人民币整本 FR007 报价风险”切换 EVE、经营 NII 和冲击方向。协议可通过 `--config` 指定，引用文件相对于协议所在目录解析。提交时保存两份配置的内容并绑定市场和 fixing 输入，后续可用 `alm-replay` 复算。

表内每一行只扰动一个 FR007 par 报价。上移和下移列均为压力值减基准值，单位为元，正值表示指标增加。中心差分为上移结果减下移结果再除以两倍步长，单位为元/bp。独立互换命令的 DV01 采用升息损失为正的符号，将两者对照时须转换符号。

每条受冲击曲线均按标准周重置合同重新标定，贴现和曲线投影共用该曲线。1 日 zero 锚、已有 fixing、未来 LPR 路径及互换持仓固定。示例账簿包含两类贷款、定期及活期存款和浮息融资，对冲列叠加一笔现有示例互换。产品 EVE 取有符号现值；经营 NII 将续作及桥接应计归回原产品，互换只计未来十二个月窗口内的有符号应计利息。“未叠加互换”是经营账簿小计，“含互换整本”是其与对冲列之和。优化器中的候选工具没有持仓。

系统核对基准及各次冲击的产品加总，并将每条曲线上的互换净现值与 QuantLib 比对。逐格比较 1bp 与 0.5bp 中心差分，超出 0.02 元/bp 加半步绝对值 0.5% 的项目会在页面标出。初次超限的期限继续对称减半，至连续两次通过或 1/128bp。页面另列局部中心差分和细化结果，原始上下 1bp 金额始终可查。完整结果只保存在规范任务库，性能剖析见[开发记录](../fixed-income-risk/implement-stage/BUILD_NOTE.md#整本-fr007-报价风险)。

## 收入归因、行为对照、限额对冲与跨月复盘

在 `fixed-income-risk` 目录使用以下入口。四类结果列在 Streamlit 的“资产负债管理 → 专题研究与验证结果”。前三项复用上文引用的人民币账簿、标准互换及留存的市场输入，跨月复盘读取独立事件簿。每条命令返回可复算的任务 ID。

```bash
uv run --locked bank-risk alm-attribution
uv run --locked bank-risk alm-deposit-controls
uv run --locked bank-risk alm-income-limit --max-nii-loss 50000 --gross-budget-cny 6000000 --fee-budget-cny 1200
uv run --locked bank-risk alm-rollforward
```

**逐月归因。** 选择报价期限及方向，再查看原合同、续作、桥接及原有互换四项收入贡献。上移和下移各 1bp，每次重新标定标准 FR007 曲线。月份从估值日向后分成 12 个应计区间，桥接按实际跨月天数分摊，互换按周复利累计的窗口差额分配。年表同时列出各产品、经营簿小计和含互换整本的 EVE 与经营 NII 变化；合计时只累加产品与互换行。

**存款行为对照。** [对照配置](configs/deposit_controls.json)指定目标存款池、候选 beta 和关注的报价期限。候选 beta 沿用存款模型的非负取值范围，可设置超过 1 的传导系数。每个候选值与基准及其他候选值互异。基准外每次只改一个因素，beta 对目标池生效，流失模式切换对全部活期池生效。先比较每种假设相对自身基准的 ΔEVE 和 ΔNII，再比较同一冲击下两个假设的风险差。月表中的客户利率、余额与流失对应原存款池，整本经营收入另含续作、桥接及互换。结果取决于合成客户行为假设。

**限额对冲。** [限额配置](configs/income_limit.json)给出经营 NII 最坏损失上限、总交易面值、一次费用预算和联合权重。命令中的三个金额均为元。原示例互换固定；新增头寸用已有融资债券和模型互换，正负数以百万面值计。六个联合零息压力和两个投影/贴现基差压力采用完整重估。首先求预算下最小可达到的最坏 NII 损失，接着在可行限额内最小化最坏 EVE 损失，损失以各自建仓后基准计。交易费用单列，零息压力的优化结果仅描述这八个设计情景。输出含无新增对冲、总体 DV01、固定联合权重、最小收入损失及可行的限额方案。限额不可行时可查最小损失头寸和缺口。多个预算任务可在页面切换。

**跨月复盘。** [事件簿配置](configs/rollforward.json)是可运行的三个月示例。使用 `alm-rollforward --config 路径` 可替换完整输入。期初 `opening` 每条包含唯一合同 ID、产品、方向、余额、小数年利率和到期日。每个产品控制项只对应资产或负债一侧。预测计划 `planned` 和实际流水 `actual` 均含生效日 `date`、可得日 `known_on` 及事件类型，支持重定价 `reset`、提前退出 `exit`、新增 `originate` 和到期续作 `renew`。到期日自动归还本金，同日先到期再按各自输入顺序处理事件，日初变更后按 ACT/365F 应计。续作需给出到期母合同与新合同。

月初从上月实际结余生成预测，只使用截至该月初已知的计划。月末用实际事件推进状态，并用 `controls` 按月份与产品核对期末本金、有符号应计利息（元，容许半分舍入）。预测偏差可拆成余额差和利率差。实际事件必须在当月结账时已可得，可得日可以早于生效日，例如提前通知的重定价。实际流水按生效日记账，只有进入计划表且在月初已知的事件才影响该月预测。默认数据为合成；使用实际台账时设 `source_kind=provided` 并填写来源说明与独立控制数。该事件簿使用自然月区间，与上文估值日锚定的风险投影各自有明确用途。

## 人民币 ALM 月度滚动验证

在 `fixed-income-risk` 下运行。第二、三条命令中的 `ID` 使用首条返回的任务编号。

```bash
uv run --locked bank-risk alm-rolling-validation
uv run --locked bank-risk jobs status --job-id ID --result
uv run --locked bank-risk alm-replay --job-id ID
```

默认[滚动验证协议](configs/rolling_validation.json)引用已有三个月合成事件簿，并附独立的合成行情路径。`markets` 记录月初和月末对应的观测及可得时点，`months` 列出三策略的头寸、双边费用、期初与期末 EVE、当月预测及实际应计、逐产品对账和八类期初压力的损失。三策略每月用同一账簿及预算独立决策。工具用月初曲线定价并锁定首期浮息，月底按模型价值平仓，开仓和平仓费用共同计入单月费用上限。限额不可行时给出最小最坏 NII 损失的可行见证及差额。

`hedging.settings` 的 `gross_limit` 和 `per_instrument_limit` 以百万元计，`cost_bps` 是单边费率，`max_nii_loss` 和 `fee_budget_cny` 以元计。结果列出的头寸、限额和费用均以元计。测试与实际执行记录见[开发记录](../fixed-income-risk/implement-stage/BUILD_NOTE.md#人民币-alm-月度滚动验证)。

自然月的预测和实际应计沿用事件簿。持仓 EVE 按存量合同的余额、当前利率和到期支付剩余本息估值，月末 ΔEVE 同时含市场及业务状态变化。压力 NII 使用存量合同当前利率和剩余期限做 12 个月 runoff 投影，月度对账则纳入当月实际重定价、到期、续作和新开。LPR 留作可得性和来源记录。结果描述模型头寸和合成账簿的计量过程。

`--config` 可指定自有协议。使用已留存的官方行情时，将 `market` 设为 `{"kind":"official","path":"../data/raw/inputs.sqlite","max_age_days":{"fr007_curve":7,"fr007_fixing":7,"lpr":45}}`，路径相对协议。先用 `fetch-alm-market` 和 `fetch-alm-fixings` 明确采集需要的观察窗口。市场原文沿用现有输入库，按时点提交时增量索引观察日、实际捕获时间和原文 SHA。每月边界只选北京时间零点前已观察、截至零点已捕获的最新记录。缺失或过期的系列会中止提交。官方 par 曲线在源观察日标定，期限零息率移到估值边界。任务把事件簿和已选观测冻结在同一结果库，更新后续输入后仍可按原任务重放。

## 行为参数的时间验证

[alm_calibration.py](../fixed-income-risk/src/bank_risk/alm_calibration.py)提供月度观测契约、训练期拟合、冻结参数后的逐月条件预测和敏感性网格。默认配置生成固定种子的60个月、两类合成产品，训练截至2024年末，2025年12个月用于后期验证；参数真值只用于生成与验收，不进入拟合。它验证流程和参数恢复，不代表真实客户校准。

真实观测可在原配置中将`source`改为`{"kind":"provided_csv","description":"数据来源及分组说明"}`，保留明确的训练截止、估值日和候选范围，再以`--data-path`指定CSV。列必须完整为：

```text
product,month,reference_rate,reference_available_at,customer_rate,opening_balance,new_money,runoff,closing_balance,available_at
```

月份必须连续，满足`opening_balance + new_money - runoff = closing_balance`及跨月余额衔接。参考率须月初可得，结果记录须月末及以后可得；迟报信息不能进入当时预测。beta限制在声明区间，lag只在训练期选择，验证期不重新选参数。流失仅拟合单池常数hazard；聚合数据不能识别核心/非核心占比或因果利差反应。输出与训练均值、当时最近可得客户利率等基线比较；这些校准结果不自动覆盖账簿行为配置。

## EVE–NII专题与规模测试

[alm_study.py](../fixed-income-risk/src/bank_risk/alm_study.py)回答：哪些账簿结构和存款beta下，降低EVE压力会同时放大NII压力？[研究配置](configs/study.json)固定三种资产结构、两种beta；开发日期为2026-10-23、10-28、11-02，评价日期为11-06、11-11、11-16，逐日仅使用截至当日的市场输入。每个日期重建同一结构的合成横截面，不是银行余额纵向回放。仅开发样本选一个全局联合权重；后期评价保留该选择，标准、基差、历史压力分组给出RMS、损失和权衡案例。全部候选采用相同预算、费用及行为假设，未来LPR平坦仍是假设；六个日期都来自短期窗口，不作跨利率周期、统计显著性或实际收益声明。

[alm_benchmark.py](../fixed-income-risk/src/bank_risk/alm_benchmark.py)测完整ALM输出，包含现金流/月度、NMD、递归续作、动态风险和对冲。协议预设10/30/100个定期合同及对应NMD批次，先验恒等式和独立固定债探针检查，再预热/重复计时；输入准备、模型计算、JSON序列化分别计时，并用独立进程记录峰值RSS和结果大小。重复输出须一致。该结果描述本机容量，不引用固收旧基准的加速比。

专题的方案风险、压力RMS和选择得分统一使用恒定余额经营NII，runoff基准另列。固定资产为季度bullet，LPR资产为年度reset/季度等额本金，因而结构变化同时改变指数、reset及还本方式；不能把结果解释成单一固定/浮动比例的因果效应。共同NMD上下限为0%/4%，工具池为2年2.5%票息融资债券及3年/5年平价互换。

各入口通过 [alm_commands.py](../fixed-income-risk/src/bank_risk/alm_commands.py)复用持久任务、共享现金流、日期曲线与约束求解器。技术原理见[指南第13节](../docs/PROJECT_GUIDE.md#chapter-13)，本轮数据与评价假设见[假设账本ALD系列](../fixed-income-risk/implement-stage/ASSUMPTIONS.md)。实际执行证据集中维护在[开发记录](../fixed-income-risk/implement-stage/BUILD_NOTE.md)，不在多个文档复制整份结果。

本项目没有真实客户行为校准、信用损失、跨币种汇率风险或真实成交回测；人民币监管参数仍需按适用法域和报送版本另行核实。计算验证与规范结果可以支持模型机制解释，不能据此判断某家银行承受能力。
