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

## 第四阶段新增约定（实现前记录）

A-031/A-032的原合成曲线及无对冲状态是第三阶段边界；本阶段显式新增公开报价转换和日期对冲，不将其当作原历史实验的延长。

| ID | 未确定的问题 | 本轮选择 | Class | Source |
|---|---|---|---|---|
| A-038 | 市场数据与口径 | 官方Treasury daily_treasury_yield_curve XML；只用1/2/3/4/6月和1/2/3/5/7/10年11个par CMT字段，百分数转小数，全部同一精确观察日；额外1.5月及20/30年不参与。CMT不是zero，不混用bill或SOFR | semantic | default |
| A-039 | 短端转换模型 | T<=0.5年按项目的分数期半年度复利约定D(T)=(1+c/2)^(-2T)、z=2log(1+c/2)；这是从par报价到理论短工具的模型映射，不声称还原真实bill价格。1天节点沿用1月z，0..1月为常数z；1日率是推导假设、非观测报价 | semantic | default |
| A-040 | 长端标定与插值 | T>=1年用理想半年付息par工具，单位面值PV=Σ(c/2)D(k/2)+D(T)=1；节点间线性连续零息率（复用现有ZeroCurve），逐期限brentq解终点z，搜索[-2,2]、xtol1e−13；无根或非有限折现报错。此模型不同于Treasury官方曲线方法 | semantic | default |
| A-041 | 校验与覆盖 | par报价须有限非负（零允许），缺日期/任一选定期限/重复日/坏结构拒绝；下载先校验有效行再原子替换。输出短端等价率/长端par率反算，最大报价误差<=1e−6bp、长端单位面值误差<=1e−10；有效日期折现只到10 ACT365年，不外推实际10个日历年 | semantic | default |
| A-042 | 曲线诊断解释 | 输出节点零息率/折现因子、相邻区间平均远期(min/max)和负远期区间数；负远期只作诊断，不自动截平，不宣称无套利市场曲线。标定误差只能验证所声明理论工具的一致性 | semantic | default |
| A-043 | 数据与入口 | fetch-treasury按显式年份下载到唯一treasury_par.xml；dated新增--source config/treasury、--date、--treasury-path。Treasury必须显式日期，且以该日作为交易/参考日，实际有效配置与来源都入报告；缺文件不联网回退或转合成 | interface | default |
| A-044 | 日期对冲配置 | 日期配置增加hedge_bonds及hedging一对可选字段，须同时存在；旧无对冲配置仍可估值。新增正面值每单位100万USD的模拟常规半年工具，允许有符号权重；资产/工具名称全局唯一、同参考日/结算/曲线/权属且均未到期 | interface | default |
| A-045 | 日期风险矩阵 | 结算全价对每个连续零息节点作±1bp差分，分子D(payment)和分母D(settlement)一起变；KRD可为负，不截断。独立平移DV01另算，不能用节点和替代报告值；这不是对原始CMT报价冲击后重标定的DV01 | semantic | default |
| A-046 | 共享优化与原实验 | 提取仅接收价值/风险矩阵的数值求解器；年度接口保留原计算顺序、目标、容限和输出。日期方案none/parallel/key_rate沿用等约束岭项与成本，parallel目标仍用节点和；不直接使用原10节点历史协方差或重新选历史方法 | semantic | default |
| A-047 | 日期资金/成本 | 成本和融资均以结算全价USD计，成本=abs(weights)面值×bp，归一基数为原组合结算全价；cash=−单位工具全价@weights−cost，固定结算情景中cash不重估。gross=资产变动+工具变动@weights，net=gross−cost，仅扣一次 | semantic | default |
| A-048 | 日期压力与界面 | 四种零息情景：平移±100bp、沿实际期限轴−50到+50bp变陡及相反变平；固定日期/权属全量重估。第五页独立选择配置曲线或本地Treasury精确日期，显示转换边界、原par/推导zero和对冲；调限额/成本仅影响日期页内存 | semantic | default |
| A-049 | 未扩展的金融边界 | 所有工具仍为模拟合约，非CUSIP/期货；当前par曲线与报价可能修订，无历史时点保证；无实际融资/保证金/滑点/实盘收益。原保留历史研究和benchmark保持原记录，不能被本次界面重算改写 | semantic | default |
| A-050 | 日期结果与控件接口 | positions和totals增加key_rate_dv01数组，按有效config.curve.tenors排列；可选hedging保留共享求解结果并含单位工具unit_positions；每个压力情景含各方案hedge_results的gross_pnl/net_pnl。无对冲配置不输出hedging。界面默认配置来源；切换Treasury后优先选配置交易日，若无则显式显示本地最新完整报价日，不按最近日期静默替代CLI请求 | interface | default |

具体配置可改变债券面值、票息、期限、风险预算和成本；改变以上语义需先更新本表。文件布局与变量命名不作为金融假设重复记录。

## 首个正式展示版约定（实现前记录）

A-045的零息风险仍保留，新增报价风险使用独立字段；A-039的基线不改变，短端假设压力单列。

| ID | 未确定的问题 | 本轮选择 | Class | Source |
|---|---|---|---|---|
| A-051 | 首版交付范围 | 完成固收第五/六阶段，形成1.0.0研究展示版；ALM及信用风险为之后独立子项目。只本地提交/版本标签与CI源码，不远程发布或部署 | interface | default |
| A-052 | 报价风险对象 | 同日11个par CMT小数输入逐节点扰动后完整重标定，日期/权属/面值固定，资产与每百万面值工具均用结算全价。报价DV01为−dP/dq×1bp，单位USD/bp；不与12个zero节点风险混列，原zero分析保持 | semantic | default |
| A-053 | 差分边界和步长 | 主步长1bp，诊断步长0.5和0.1bp；每个节点若q>=h用中心差分，否则用二阶前向(3P0−4P(q+h)+P(q+2h))/(2h_bp)，逐节点记录模板。平移报价风险独立同法计算，任一报价不足h即全向量前向；不截负报价、不填0，不因失败切换模板 | semantic | default |
| A-054 | 曲线传导验证 | J[j,i]=dz_j/dq_i，12×11无量纲，同模板步长；以现金流解析zero节点一阶风险×J核对直接重标定报价DV01。记录绝对误差、误差/验收容限比值及小步长稳定性（该比值不是参考值相对误差），不强求浮点误差严格单调；价格重标定沿用A-041容限，失败报错保留旧报告 | semantic | sweep |
| A-055 | 报价对冲 | 共享solve_hedges，报价节点等权、原限额/岭项/成本；none/parallel/key_rate三个方案分别标识为报价口径。parallel目标仍为报价节点风险之和，报告独立全报价平移DV01；不据单日比较宣称历史有效性 | semantic | default |
| A-056 | 报价重估情景 | 小扰动验证用全节点+1bp及期限轴−1到+1bp；压力用全节点±25bp与期限轴−25到+25bp及其反向。保持基准头寸不再优化、cash不变，gross全量重估、net扣一次成本；若情景产生负par，标为unavailable并说明、无损益数字，不截断冲击 | semantic | default |
| A-057 | 短端假设压力 | 基线1日zero=1月zero，另设1日锚点spread=−25/+25bp，1月及以后节点/原始par不变，1日至1月线性zero，负zero允许；0日至首节点按原日期覆盖约定。仍核对原11报价重定价。此为未观测短端假设压力，不是新增报价或三套官方曲线 | semantic | default |
| A-058 | 模型压力比较口径 | 同一资产/工具/约束/成本，在每个锚点假设下重算价值、风险及报价口径对冲；同时报告基准头寸固定时的无成本模型价值差与重新优化的头寸/剩余风险。模型差不是时间损益，不把调仓或成本变动混成收益 | semantic | default |
| A-059 | 入口与schema | dated新增--quote-risk，仅source=treasury可用；analyze_treasury_dated新增include_quote_risk=False保留旧调用。结果嵌套dated_bonds.quote_analysis，基准报价/配置/来源引用同章节，不复制完整现金流/原始文件。UI第五页显式勾选后计算，预算仅作用本页；失败不得展示旧报价计算 | interface | default |
| A-060 | 离线演示与版本 | demo读取既有模拟组合、使用明确人工平坦4% par向量，内存运行年度/日期/报价流程，stdout摘要而不写报告或网络下载。--version、安装元数据及页面版本一致为1.0.0。保留旧报告章节原engine_version，不能改写为新版本成果 | interface | default |
| A-061 | 展示交付和依赖 | 继续同一计算库供CLI/Streamlit调用，不另建HTTP服务；新增GitHub Actions源码只做锁定安装、Ruff、离线tests与demo。临时环境复现后删除；README作为唯一使用与技术说明，引用既有证据，不新增报告格式 | interface | default |
| A-062 | 证据与研究边界 | 原13个顶层字段除dated_bonds外逐字段保留；不重跑历史研究/benchmark，不再选参数。已用测试区间不重新称未使用；新报价/短端结果只支持同日模型分析。版本升级不代表生产或跨模型认证 | semantic | default |
| A-063 | 风险诊断门槛 | 直接报价DV01与解析zero风险×J比较，逐元素容限1e−4 USD/bp+1e−5×abs(chain)；步长0.1与1bp比较同级容限。报告实际误差与pass标志，诊断不通过仍展示并告警，不伪装标定失败或隐藏数据；标定本身超过A-041容限则硬失败。小冲击一阶误差不设通用收益判定，只显示实际偏差 | semantic | default |

## 展示增强版约定（实现前记录）

本阶段只扩展新模块；A-036 的不舍入约定仍适用于模型曲线定价，新拍卖验证单独遵循官方发行规则。A-051 的 ALM 后续计划由本轮授权落实。

| ID | 未确定的问题 | 本轮选择 | Class | Source |
|---|---|---|---|---|
| A-064 | 实券证据 | Fiscal Data auctions_query 精确固定2025年1月三次拍卖：91282CMH1、91282CLW9、912810UE6；唯一原始JSON加SHA及官方PDF链接；属于一级拍卖，不是二级可执行行情 | semantic | default |
| A-065 | 拍卖收益率转换 | 31 CFR356 Appendix B 正常半年新券/续发券：下一票息前按剩余/整期日数比例单利折现，其后半年复利；先将AI/1000 ROUND_HALF_UP至5位，再扣减求clean/100并舍入6位。缺AI只在Normal新券且起息=结算时推导0；不将连续zero模型当作拍卖转换 | semantic | default |
| A-066 | 实券范围 | 排除stub、浮息、通胀、除息特殊券；30年券仅验证合同与收益率转换，不外推10年曲线。官方舍入结果精确匹配，并记录舍入前误差；现有日期引擎与合同日程交叉复核 | semantic | default |
| A-067 | 生命周期时点 | 连续FederalReserve营业日收盘账簿；首日为既有持仓/现金。每日先旧现金计息、旧持仓收付息本金，再按模型T+0全价执行预先决定的目标持仓订单；无未结算交易。决定日至迟前一营业日，变更未来输入不得影响此前输出 | semantic | default |
| A-068 | 合同与头寸 | 合同正本金、signed units允许空头。共享现金流层沿用原日期债日程；支付日>估值日才有剩余PV；名义到期后顺延应收仍计价，最终支付后归零；名义到期后不新增交易，不放宽旧pricer限制 | semantic | default |
| A-069 | 融资与费用 | 前一收盘已知存放/融资年利率按ACT365简单计息，负现金用融资率；周末计算实际天数。费用=abs交易units×合同面值×cost_bp，仅扣一次；本金支付不直接列收益 | semantic | default |
| A-070 | 跨日归因 | carry=合同期间按实际日数比例的票息应计；roll_and_pull_to_par=昨日节点率不变、日期推进后的PV−昨日PV+当期息本支付−carry；curve=当日PV−推进PV。财富变动=旧units加权三项+现金利息−交易费；容限1e−7+1e−12×规模 | semantic | default |
| A-071 | ALM合同 | 合成单币种固定/浮动贷款及定期存款，bullet/equal_principal、规则月数期间、ACT365合同利息；不把国债ICMA约定混入贷款。无违约、提前偿还、期权、无到期存款行为或监管资本推断 | semantic | default |
| A-072 | 浮息投影 | 期初重定价；已经开始期间必须提供当期已知fixing，所有压力下保持；未来用同一zero曲线的简单远期(D(s)/D(e)−1)/ACT365加spread。单曲线假设，不隐含多曲线或历史fixing倒推 | semantic | default |
| A-073 | EVE/NII | EVE=资产PV−负债PV；12个月NII按窗口与计息期重叠天数计提，不按到账日统计；runoff不新作/续作/本金再投资，不混入生命周期现金账户。±100bp及期限扭转是研究压力，不称监管六情景 | semantic | default |
| A-074 | ALM错配 | 同时输出下一重定价和本金到期桶；浮息已到本期起日的fixing已确定，下次重定价为下一期起点；已到期余额不滚动续作 | semantic | default |
| A-075 | 新结果规范源 | 新功能结果仅reports/results.sqlite；原analysis.json为既有冻结结果，既不导入DB也不复制新结果。DB每份结果正文按hash只存一次，任务/attempt/section_heads只存引用与元数据；新任务输入是有效配置快照 | interface | default |
| A-076 | 单机可靠任务 | SQLite WAL、FULL同步、busy_timeout、独立连接、短事务；固定白名单任务，不接受shell/动态函数。幂等身份包含任务、有效payload、软件/源码/锁文件指纹，显式相同key不同输入拒绝。相同指纹默认复用任务；重跑应显式改变研究输入或run标识 | interface | default |
| A-077 | 租约与重试 | 原子claim、递增epoch、心跳、有限尝试和退避；允许故障后重复计算，只有有效租约可一次提交。过期worker不得写结果；较旧提交任务不能替换较新成功任务指针。输入/数值错误不重试，暂时I/O错误和失联可重试 | semantic | default |
| A-078 | 原始输入一致性 | 任务记录外部数据路径和SHA；执行只读取一次bytes，校验后从相同bytes解析，改源文件则明确失败；不在DB重复存整份原始文件。合成任务不访问网络；网络获取为显式命令 | interface | default |
| A-079 | 并发写旧报告 | 原JSON写入先锁定同目录再读取/合并/原子替换，各入口保留未知独立章节；面向本机Linux/POSIX。替换前失败保留旧文件；替换成功后若目录同步失败，新内容已可见但崩溃持久性未确认，必须明确报此状态，不承诺旧文件仍在，不引入备份/回滚副本 | interface | sweep |
| A-080 | 日期批量编译 | 固定参考日/结算日/完整合同/节点网格，缓存真实支付时间、权属及插值权重；利率变化可复用，其他改变重编译；同情景下分子和结算分母均变化，逐债输出，不将组合聚合偷换为个券加速 | semantic | default |
| A-081 | 日期性能比较 | 异质日期合同；标量完整逐债定价与编译批量路径相同全价/净价、完整报价风险/Jacobian/链式诊断。每个报价扰动仍完整重标定；端到端计入编译；预热后交错重复，先误差门再速度；报告独立子进程RSS与数组大小，不沿用旧年度130倍结论 | semantic | default |
| A-082 | 展示与验收 | CLI同步入口经同一队列执行，支持独立submit/worker/status与只读UI；本地版本1.1.0，公开CI源码及本地验证，未执行远程CI不声称通过。既有13个JSON顶层字段保留；新报告不复制为时间戳/备份/额外格式 | interface | default |
| A-083 | ALM日程 | payment_months仅1/3/6/12，以未调整到期日为锚回退，显式EOM保留月底，拒绝stub；支付按FederalReserve日历Following，延迟不增加利息；这是贷款/存款模型约定，不代表所有银行合同 | semantic | sweep |
| A-084 | ALM负利率 | 固定利率、历史fixing、spread及未来投影允许有限负值；浮息无零利率floor。负合同利息可反向影响EVE和NII | semantic | sweep |
| A-085 | 缺口桶 | 右端含3个月、12个月、3年、5年日历边界，其后为>5年；本金到期按调整支付日。固定息本金及在下次reset前/当日已停止计息的浮息摊还按付款日入重定价桶；其余浮息本金按下次reset与付款日较早者入桶 | semantic | sweep |
| A-086 | 资金利率边界 | 存放/融资利率允许负数，融资率不得低于存放率；实际使用的ACT365简单资金增长因子须>0；不为不合法资金场景自动改值 | semantic | sweep |
| A-087 | 性能工作负载总体 | 按(seed,组合规模)独立生成；到期候选覆盖参考年后1至8年的各月1/5/10/15/20/25/月底，先保留闰年2月末、参考年+3年11月15及+4年8月末三例，再无放回抽取；起息为参考年−2同月规则日期。票息U(1%,6%)、面值U(10万,100万USD)。情景节点独立U(−shock,+shock)bp，前三行替换为基准/全平移上/下；不代表历史债券总体或真实曲线冲击分布 | semantic | sweep |

## ALM 四阶段实现假设（ASK=never）

以下增量扩展 A-071–074、083–085；未启用新增选项的合同继续使用旧约定。语义决策在依赖实现之前记录。

| ID | 未确定的问题 | 本轮选择 | Class | Source |
|---|---|---|---|---|
| A-088 | 开发范围 | 完成研究路线四阶段，包含人民币产品/输入、月度贡献、标准压力、行为/续作和对冲；复用现有包、CLI、SQLite与文档 | interface | user |
| A-089 | 月度窗口 | 从估值日分别加0..12月构造12个半开窗口；按实际应计重叠分配，不按到账日；收入/费用各保留方向，净额=收入−费用 | semantic | default |
| A-090 | 余额 | 原始本金、当前计息本金、到期待付本金与未付本金分列；应计期已结束未支付的本金不再计息；负债贡献取负号 | semantic | default |
| A-091 | 情景可比性 | 无scenario_set配置维持legacy_v1网格归一化；规范账簿显式采用model_v2：固定1日与10年锚点线性±50bp扭转，锚外保持端值；自定义情景独立固定期限锚点，单位bp | semantic | default |
| A-092 | 结果兼容 | 新ALM结果schema_version=2，保留旧base/scenarios/contracts/gaps；增加月度、合同贡献、规则身份，旧无版本结果按1读取；不复制旧任务正文 | interface | default |
| A-093 | 验证容限 | 金额守恒使用绝对1e-6加相对1e-10；风险有限差分另以步长稳定性/独立完整重估验证；不把测试通过外推为真实银行模型有效 | semantic | default |
| A-094 | 人民币合同 | CN_IB采用锁定QuantLib中国银行间日历；US_FED旧路径保留。合同ACT/365F或ACT/360，未调整规则期计息、Following付款；reset_months独立于payment_months，均限1/3/6/12且规则可整除。默认曲线指数；LPR1Y/LPR5Y使用显式历史fixing及未来分段常数路径，不自动从国债曲线推导 | semantic | default |
| A-095 | 曲线分离 | 贴现与投影分别传DateCurve，同输入退化旧单曲线；曲线时间仍ACT365F连续zero，合同计息分母单独选择。未来指数路径与zero分开冲击；已知fixing在所有情景锁定 | semantic | default |
| A-096 | 标准压力 | basel_srp31_2026采用2024-07-16文本：USD平/短/长200/300/225bp，CNY225/300/150bp；S=s exp(-t/4)、L=l(1-exp(-t/4))，陡=-.65S+.9L，平=.8S-.6L；仅±平移为规定NII情景。默认不裁剪下限；显式非正floor为研究设置，非中国监管认定 | semantic | default |
| A-097 | 风险与指数 | 共同key_tenors帽形基函数、端点常数延伸，1bp中心差分；贴现/投影/联合分别计算，另报独立平移及求和残差；LPR等显式未来路径默认固定，另做路径利率敏感度 | semantic | default |
| A-098 | 无到期存款 | 月度合成模型，首月客户利率锁定；后续initial_rate+beta*(lag后的参考率−initial_reference_rate)，可显式floor/cap。核心/非核心分别按年流失率的(1-p)^ACT365存续，有限terminal_months末返还全额余本；fixed表示固定流失率但仍传导利率，dynamic可按参考−客户利差扩大调升流失，不称行为已校准 | semantic | default |
| A-099 | 经营续作 | 以估值日当前计息本金为产品目标，未调整应计结束时按退出本金立即等额新增；支付顺延产生资产借款/负债余资出借桥接利息，分别显式利率。未来新业务独立投影、递归还本续作至12月窗口；初始已停止计息待付本金不纳入目标；续作/桥接只进经营NII，不改现有账簿EVE | semantic | default |
| A-100 | 提前退出 | 贷款CPR/存款提前支取率按实际期间转为退出比例，先计划还本、再对剩余本金退出；利息基于期初余额。提前支取部分可用约定withdrawal_rate重算当期利息；未来计划按剩余本金清尾差，模型参数非统计校准 | semantic | default |
| A-101 | 公开人民币数据 | 显式获取CFETS LPR历史和FR007收盘par响应，官方响应每类合并在一个规范原始输入；校验业务码、日期、字段、单位、分页。FR007 par经过明确模型bootstrap，不称官方zero；仅本地研究，不自动发布原始数据。历史变化用于固定账簿压力，不称收益回测 | semantic | default |
| A-102 | 工具与对冲 | 本币100万面值；债券配显式浮息融资腿，融资本金由基准PV固定；swap正头寸收固定付浮动、只交换利息，首期fixing及基准票息锁定。模型工具非实际FR007执行报价。复用约束求解器，以正资产PV归一化；成本单列非利息支出；比较none/parallel/key_rate及归一化EVE–NII权重网格，未参与求解压力完整重估 | semantic | default |
| A-103 | 输入及审阅 | 数据输入路径和SHA进入任务，执行从同一读取bytes校验与解析；配置独立，规范结果仍SQLite。审阅复用唯一SILENT_ASSUMPTION_SWEEP.json的ALM章节，same-family/provisional，不复制正文到其他记录 | interface | default |

## 信用风险 CR0–CR3 实现假设（ASK=never）

| ID | 未确定事项 | 采用的规则 | Class | Source |
|---|---|---|---|---|
| CR-A01 | 数据与目标 | 唯一真实源为UCI官方CSV及已探查SHA；下一月既有客户违约标签、NTD单位，静态评价；合成轨迹仅验证机制 | semantic | user |
| CR-A02 | 固定划分 | 种子1729；按23个非ID原始特征指纹分组、按组标签组成分层，目标60/15/10/15；保留冲突标签，不允许组跨集合；比例偏差显式报告 | semantic | default |
| CR-A03 | 训练与选择 | 23个字段纳入首版；类别为性别、教育、婚姻、6个还款编码，其他为数值；训练集拟合预处理；LR C=0.1/1、HGB叶数15/31，调参Brier最小及网格顺序决胜；不重采样或类别加权 | semantic | default |
| CR-A04 | 校准与评分模型 | 固定sigmoid校准，独立calibration拟合；部署家族只由未校准调参Brier选择并附其校准器，不根据test挑选；常数训练事件率参照不校准；最终测试仅评价冻结流程 | semantic | default |
| CR-A05 | 指标与不确定性 | AUC/AP/KS、Brier/logloss、10个固定等宽校准箱；200次固定种子配对组bootstrap报告Brier差；缺类指标为null+原因。成本比1/5/10，阈值1/(1+比值)，均为情景假设 | semantic | default |
| CR-A06 | 输入与监控 | 训练拒绝缺失/非法值；评分允许数值缺失由训练拟合填充器处理，未知类别显式监测；ID和Y不进模型。参照仅训练分布，分布变化为诊断不等价性能下降 | semantic | default |
| CR-A07 | 合成时间目标 | 预测(t,t+h]内、结清前事件；事件与结清分别终止，未知退出/缺月/观察不足为censored；available_at约束特征，label_available_at约束训练，贷款身份可显式隔离 | semantic | default |
| CR-A08 | 工件与任务 | 复用results.sqlite与固定注册；完整Pipeline+校准器按内容保存工件，先完整写入校验再有效租约提交引用；逐条评分仅在任务结果保存一次；pickle仅加载本机自建且hash校验的工件 | interface | default |
| CR-A09 | 并行开发与记录 | 保留ALM修改，不自动提交混合工作区；证据追加既有规范记录，独立审阅使用工作区diff及文件清单，same-family/provisional | interface | default |
