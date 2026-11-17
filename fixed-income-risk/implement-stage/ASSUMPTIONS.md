# 实现假设与接口约定

ASK: never；effort: balanced；assurance: draft。以下选择在依赖它们的代码之前记录。用户已授权三个子项目并优先开发固收；未指定的金融细节采用下列可审查默认值。

| ID | 未确定的问题 | 本轮选择 | Class | Source |
|---|---|---|---|---|
| A-001 | 当前阶段产品范围 | USD 模拟、无违约、不可赎回年付息债，估值在付息日且不含当天已支付现金流；未来现金流整数年1–10，无日历/结算/应计利息模型 | semantic | default |
| A-002 | 利率与插值 | 连续复利小数零息率；线性零息率插值；仅曲线有效区间，越界报错；允许负利率但要求有限数值及有效折现 | semantic | default |
| A-003 | 数据源 | 默认明确标注 synthetic，离线可复现；CLI的gsw必须显式选择本地已下载文件及确切日期，缺失日期/期限报错，不自动前填或降级为合成；界面日期默认见A-017 | semantic | default |
| A-004 | 风险定义 | 中心有限差分默认1bp；非默认步长h(bp)时为(V(r−h)−V(r+h))/(2h)，统一USD/bp，long正；每个曲线节点独立扰动得到关键期限DV01；duration/convexity针对零息曲线平移，净值恰为0则两个比率为null，空组合报错 | semantic | default |
| A-005 | 情景定义 | 同一估值日瞬时零息曲线平移±100bp，变陡为实际期限轴上从−50到+50bp线性变化，变平取反；全量重估；模拟损益不含持有期票息、roll-down或实际交易收益 | semantic | default |
| A-006 | 对冲工具 | 配置中的2/5/10Y模拟年付息工具，每单位面值USD 1,000,000；可正负头寸；全部使用同一曲线估值 | semantic | default |
| A-007 | 对冲对照与约束 | 不对冲、总体DV01最小化、关键期限DV01平方和最小化；两个优化方案相同工具池、总面值绝对值上限与单工具上限；初始现金融资抵消对冲购置价值，瞬时冲击中现金价值不变 | semantic | default |
| A-008 | 优化代价 | h为百万美元面值单位；min ||(k+Hh)/s||²+ridge·||h||²+c·Σabs(h)，s=max(||k||,1 USD/bp)，c=cost_bps·1e−4·1e6/原组合价值；parallel方案将k/H沿期限求和，key_rate方案保留各节点等权。成本按新增绝对面值收取，净情景损益只扣一次 | semantic | default |
| A-009 | 优化失败 | 求解状态及约束残差共同验证；失败或不可接受数值明确报错，不用零权重冒充优化成功；报告风险矩阵秩与条件数 | semantic | default |
| A-010 | 本轮结果解释 | 确定性机制与数值验证；没有保留历史情景实验或实盘收益证据，不宣称某个方法稳健优于基线 | semantic | default |
| A-011 | 配置与输出 | Python3.11+独立uv环境，CLI bank-risk；JSON配置；原始GSW只存data/raw/gsw.csv，输出覆盖reports/analysis.json，界面不另存结果 | interface | default |
| A-012 | 结果追溯 | 保存完整输入配置、曲线节点及来源/观察日/数据文件校验值；GSW读取保留NA，不将其置零；下载失败保留原文件，不留快照 | interface | default |
| A-013 | 数值验收 | 解析与QuantLib参照误差按美元绝对误差和相对误差检查；风险汇总允许有限差分高阶项误差；实际容限写入测试，不等于市场准确度 | semantic | default |
| A-014 | 服务边界 | 本地Streamlit调用相同分析函数；默认127.0.0.1，展示合成/真实曲线来源与模拟持仓标识；不自动部署公网 | interface | default |
| A-015 | 首版配置允许的头寸 | 计算库支持有符号面值；用户配置的原始资产为正面值，优化生成的对冲头寸可正负；配置采用固定字段集合，重复工具名与未知字段报错 | semantic | default |
| A-016 | 数据行与数值求解的处理 | GSW全文件重复观察日拒绝，日期列表仅显示1–10Y完整有限行；优化约束最大违约容限1e−6个面值单位(USD1)，失败不产出结果；风险矩阵列不满秩时condition_number为null并显示秩，非结论性合格标签 | semantic | default |
| A-017 | 界面选择GSW后的初始日期 | 仅当用户选GSW时，日期控件默认本地文件最新有效日期并清楚显示，用户可改选；缺文件报错、不自动下载或转合成。界面限额与成本修改仅作用于当前计算，不写回配置或规范报告 | interface | default |

## 第二阶段新增约定

A-010描述首版证据状态；本阶段允许得出严格限于既定历史情景的结论。A-007的三方法保留，新增可选协方差方法。

| ID | 未确定的问题 | 本轮选择 | Class | Source |
|---|---|---|---|---|
| A-018 | 历史实验与时间划分 | 当前修订版GSW，固定2017-12-29估值及现金流；train2010–17、validation2018–20、test2021–24，2025+保留；明确不是实际交易回测 | semantic | default |
| A-019 | 缺失与相邻定义 | 原始日期序列先配对再筛完整性，周末/非相邻工作日/跨split排除，不填数据；完整规则见EXPERIMENT_PLAN | semantic | default |
| A-020 | 新方法与主比较 | 训练中心化协方差向对角矩阵缩减，验证RMS选alpha；协方差法对parallel为唯一主比较；相同交易约束，方差目标不混称RMS目标 | semantic | default |
| A-021 | 统计与稳定性 | 固定头寸的条件配对移动区块区间；年度和9组限额/成本全部展示；不做事后主方法挑选或测试期调参 | semantic | default |
| A-022 | 净损益及性能输出 | 各独立情景只扣一次建仓成本；批量聚合仅承诺组合总值，容限及计时组成按实验计划 | semantic | default |
| A-023 | 结果结构 | 单份analysis.json新增historical_study/benchmark，各有独立来源；analyze只更新快照，research只更新研究章节，界面侧栏不改变冻结研究 | interface | default |
| A-024 | 协方差数值有效性 | 有限、维数匹配、对称PSD；尺度相关1e−10对称容差，特征值允许1e−10·max(最大绝对特征值,1)内微负值截为0，明显非PSD拒绝；RᵀR=C，变换后按USD归一化 | semantic | implementation review |

A-024是在独立审阅后将代码中已采用的容差补充到本表，未改变预定方法或实验参数；其他第二阶段约定随R0提交冻结。

## 第三阶段新增约定（代码之前记录）

旧A-001–A-024适用于原年度模型和历史研究；新增日期模块单独报告，不将两种估值语义混用。

| ID | 未确定的问题 | 本轮选择 | Class | Source |
|---|---|---|---|---|
| A-025 | 日期债产品 | USD正面值、无违约/期权、半年固定息模型债；dated_date为起息日而非发行日，须位于从到期日向后每6个月的完整合同网格；仅常规期，stub/除息期拒绝或不提供 | semantic | default |
| A-026 | 日程与月底 | 以到期日为锚每6月独立回退，合同日不作营业日调整；显式end_of_month=true要求起息/到期均为日历月底，并保留每期月底；false以到期日的日号为锚，短月截到月底，不逐次漂移 | semantic | default |
| A-027 | 营业日与支付 | QuantLib1.44 UnitedStates(FederalReserve)作结算/支付日历，周末/该日历假日Following，顺延不增加票息；采用库的版本化日历，不声称完整历史临时停业或市场开盘安排 | semantic | default |
| A-028 | 结算约定 | 配置settlement_days为0..5个营业日，默认1；交易日必须是所选结算日历营业日，不自动移交易日；交易日=曲线参考日；dated_date<=trade_date<=settlement_date<未调整到期日；这是模型T+n约定，非所有市场法定义务 | semantic | default |
| A-029 | 票息与应计 | 常规半年票息face*annual_coupon/2；AI=本期票息*实际已过日数/本期未调整合同日实际总日数，等同常规期Actual/Actual ICMA；本期起日含、终日不含，合同日当天进入新期；支付顺延不改变计息区间 | semantic | default |
| A-030 | 权属与价格时点 | 仅payment_date>settlement_date的现金流归本次买方，结算当日现金流排除；dirty_settlement=ΣCF*D(pay)/D(settlement)，clean=dirty−AI；每100面值净/全价与USD金额分开；valuation_PV为买方未来现金流在参考日的PV，不混成结算全价 | semantic | default |
| A-031 | 日期曲线与短端 | 时间ACT/365F、连续复利小数、线性零息插值复用ZeroCurve；参考日D=1，其他日期须在正期限节点范围内，所有结算/未来支付日都要覆盖；默认含1日短端的合成曲线，GSW1–10Y不静默补短端；用户曲线必须显式source=provided及说明 | semantic | default |
| A-032 | 日期风险口径 | 在固定交易/结算/现金流权属下对零息节点平移±1bp，用结算全价中心差分计算USD/bp DV01；±100bp全量重估结算损益，不含持有期收益；不复用原年度优化器或历史研究结论 | semantic | default |
| A-033 | 入口和产物 | CLI dated读取configs/dated_bonds.json、独立dated_bonds章节原子更新；analyze/research/dated互相保留其他章节。第五页在内存算，日期控件改变合成曲线参考日但保持节点率，明确属假设情景，不自动获取行情 | interface | default |
| A-034 | 依赖和验收 | QuantLib从dev提升runtime用于日历；日程/应计/定价自研，QL Schedule/ActualActual/FixedRateBond/CashFlows仅在测试作参照。解析例子+节假日/EOM/闰年/同日权属+净全价恒等式+参考日折现比对照 | semantic | default |
| A-035 | 有效日期与失败 | 采用Python date，输入严格ISO YYYY-MM-DD，日期范围1901–2199与QL一致，合同至多100年防无意义日程；不合法日期、非营业交易日、不规则期、到期/覆盖不足或非有限数值明确报错，不静默改值，旧规范报告保留 | semantic | default |
| A-036 | 金额精度 | 内部使用浮点全精度，展示时格式化；不实现Treasury发行时每1000面值应计保留5位等市场结算舍入，本模型结果不是发行结算账单 | semantic | default |
| A-037 | 日期债票息支持范围 | coupon_rate须为有限非负数，允许零票息、拒绝负票息；这是模拟产品边界，不表示与实际国债发行票息下限相同 | semantic | sweep |

具体配置可改变债券面值、票息、期限、风险预算和成本；改变以上语义需先更新本表。文件布局与变量命名不作为金融假设重复记录。
