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

## 第二阶段执行

- R0：在计算验证/测试损益前冻结 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) 及 configs/research.json；锚点2017-12-29存在，数据/组合SHA已核验。独立设计审阅修正两端周末过滤、条件bootstrap口径、协方差与RMS区别及性能准备成本。未据此声称任何效果。
- R0的冻结提交为 `9d01c69`，计算前的实现提交为 `8ca5057`。全程仅使用本机CPU，无外部付费计算。
- R1：新增可选协方差目标、批量现金流、历史数据配对、时间选择与区块区间、研究CLI、章节隔离及第四个界面页。人工数据验证测试期/预留期变化不影响已选参数；154项完整测试与Ruff通过后执行正式数据。
- 运行前独立代码审阅未发现时间泄漏、单位、矩阵方向或成本重复扣除问题。指出限制文字硬编码与旧报告章节身份缺字段两项小问题：前者在正式运行前修复；后者在首轮后修复为统一ValueError/退出码2，原报告保持，提交 `55f2ece`。4项边界回归加入后共158项测试通过，Ruff通过。
- R2/R3：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked bank-risk research` 两次均exit0。第二次是报告边界修复后的同协议复现，不重新选方案；选择、头寸、主/年度/敏感性/区间/原始组件的排序JSON摘要两次完全一致（`98279ecc0fe138ffc86cad1dbc4083a65fa7c4a84a7b5d2ccd5c772420111bdf`）。仅保留第二次性能记录和规范研究章节，没有快照副本。
- 第二次执行墙钟32.41秒、CPU用户时间32.26秒、最大RSS178,820 KiB（约175MiB）；满足计划预算。实际结果统一见 [analysis.json](../reports/analysis.json)，摘要及解释见 [README](../README.md)：C1未获支持，C2在限定输出/硬件下获支持，不据负结果事后修改协议。2021–2024测试现在已使用。
- R4：另一独立代理直接解析原始GSW，用逐债标量接口重算全部957个测试情景的资产及三个单位工具；组件最大误差1.397e−9 USD，主表/四年度/九设置指标最大误差8.386e−10 USD，成本误差0，约束最大残差6.661e−16百万USD。独立重算配对区间最大误差1.455e−11 USD，数据/组合/协议/依赖SHA吻合。此复核确认本轮数值，不等于真实市场或生产验证。
- 实际GSW `analyze` 再次更新单日快照，程序检查historical_study与benchmark逐字段保持不变。真实规范报告经Streamlit AppTest加载：4个页面、10个表格、4个图，无应用异常；测试数据夹具不依赖正式报告。界面只读、不写文件、不后台常驻。
- R0–R4全部完成。生成脚本只更新规范路径；没有新增时间戳、latest、备份或多格式报告。

## 第三阶段开发

ASK=never，effort=balanced，assurance=draft；Base commit及语义先记录于SPEC/ASSUMPTIONS。复用既有模块和唯一报告；5个MUST阶段、每阶段最多5次修复、最多2轮独立假设审阅。

| 阶段 | 功能 | 验收命令 | 状态 |
|---|---|---|---|
| D0 | dated入口到独立规范章节，无计算结果占位 | `uv run --locked bank-risk dated` | 通过 |
| D1 | 常规半年日程、营业日与应计 | `uv run --locked pytest tests/test_dated.py` | 通过 |
| D2 | 日期贴现、净/全价与风险、参照校验 | `uv run --locked pytest tests/test_dated.py tests/test_dated_pipeline.py` | 通过 |
| D3 | 第五页交互及章节隔离 | `uv run --locked pytest` | 通过 |
| D4 | 独立审阅、实测与文档收尾 | `uv run --locked ruff check src tests app.py` | 通过 |

### 执行记录

- 复用调查：现有ZeroCurve、CLI、原子报告写入、Streamlit和已锁定QuantLib可复用；避免新框架。原GSW短端不足，日期模块默认单独明确合成输入。资料核查支持FederalReserve支付营业日及顺延不加息；T+n作为显式模型约定。
- D0：CLI真实写入原报告dated_bonds章节，status=spine_only、没有占位数值；其他章节保留。命令exit0，提交bf7baef。后续D2替换入口占位。
- D1：41项日期专门测试、累计199项测试及Ruff通过；3只配置债校验成功，2026-11-13交易/T+1得到2026-11-16结算。QuantLib提升至运行时日历依赖，锁定版本仍为1.44。日程、应计使用自研代码，已对常规例子与QL参照核对。
- D1追加超大整数转换为受控错误的回归，专测42项；D2累计日期专测61项。D2完整228项测试及Ruff通过，CLI dated exit0，已替换D0占位并写入真实日期化估值。独立QL定价参照覆盖平坦、非平坦、负利率、跨结算及同日延后支付；原年度分析和历史研究未改算法。
- D3：16项AppTest与累计234项测试通过，Ruff/diff检查通过。第五页独立日期/T+n输入与报价、权属现金流展示；年度GSW缺文件仅阻止年度页，日期页继续算且不发生合成回退。日期页非营业日/曲线错误也不会阻止其他页。日期/侧栏隔离、不回写与用户曲线禁止自动重标均已验证。对QL定价参照增加显式rel=1e−12，避免pytest默认相对容限掩盖价格误差。
- D4实测：真实规范报告由AppTest加载，5个页面/5个图，日期金额与CLI一致，前后报告字节保持。直接将除dated_bonds以外的全部字段与阶段Base commit的报告比对，完全一致；没有重新运行历史测试或覆盖旧研究来源。
- 本地Streamlit在127.0.0.1:45525启动，绕开环境代理后health与首页均HTTP200；检查结束已停止该子进程，没有后台常驻或外网部署。
- 独立假设审阅第1轮：未报告计算bug，发现“允许零票息、拒绝负票息”的产品边界未明确写入账本（semantic_undeclared=1）。已补A-037及README，算法/报告数值不变；原始审阅只追加到现有SILENT_ASSUMPTION_SWEEP.json的dated_bonds_review，进行第2轮复核。
- 第2轮已确认A-037与代码/测试一致，semantic_undeclared=0、stale_rows=0、未报告剩余bug；same-family/provisional，不作整体正确性或生产认证。完整原始回复只保存在 [SILENT_ASSUMPTION_SWEEP.json](SILENT_ASSUMPTION_SWEEP.json) 的dated_bonds_review。
- D0–D4的MUST验收全部通过，无存活占位；阶段功能、234项检查与实际来源边界见README。日期模块只增加独立章节，没有产生重复报告或新研究快照。最后两轮只修改说明，已通过的计算/界面代码未再变化。

## 第四阶段开发

ASK=never、effort=balanced、assurance=draft；Base b8b3272。沿用单份规范文件，五阶段、每阶段最多5次修复、假设审阅最多2轮。

| 阶段 | 功能 | 验收命令 | 状态 |
|---|---|---|---|
| M0 | 市场来源路由到既有日期章节 | `uv run --locked bank-risk dated --source treasury --date 2026-11-13` | 通过 |
| M1 | 官方par读取、模型零息构建及重定价 | `uv run --locked pytest tests/test_treasury.py` | 通过 |
| M2 | 共享求解器与日期对冲 | `uv run --locked pytest` | 通过 |
| M3 | 第五页来源切换/曲线/对冲展示 | `uv run --locked pytest tests/test_app.py` | 通过 |
| M4 | 原始数据实测、独立复核与说明 | `uv run --locked ruff check src tests app.py` | 通过 |

- 来源调查：官方par及bill年度XML均可HTTP200获取，2026-11-13存在。bill有CUSIP/到期，但缺真实报价结算日，最近拍卖券可能尚未发行；本轮选择单一par来源及显式理论工具转换，不进行含未确认结算语义的bill/GSW拼接。只读探测未写原始文件。
- 复用调查：ZeroCurve、DateCurve、原子下载/报告模式、现有SLSQP及第五页可复用；不引入新依赖/框架。金融约定A-038–049先于依赖实现记录。

- M0：来源路由占位已跑通并提交e6dacce；M1已替换为真实计算，无占位数字。
- M1：291项累计测试与Ruff通过；2026年度官方XML下载成功，有效219日、最新2026-11-16。精确选择2026-11-13跑通日期估值；来源和标定误差见唯一analysis.json的dated_bonds.provenance。原年度/历史/性能章节与b8b3272逐字段相同，没有重跑历史研究。

- M2：336项累计测试及Ruff通过。年度默认+协方差完整输出与提取前SHA一致（9ebd0ec8df91b7b7125b51d6b09f97591b112cd4681aa0fbe0e9a12390c6a47e）；未重跑真实历史实验。日期风险通过结算分母解析对照、负短端KRD、同合约精确对冲、约束及成本/现金恒等式检验；旧无对冲配置仍可用。官方精确日期CLI已更新同一dated_bonds章节。

- 独立只读复算：不用dated_pipeline或优化器，逐债重算3资产/3工具的dirty、平移DV01及12节点KRD，与报告最大差0；现金流解析平移/节点风险最大差分别1.07e−10/1.32e−10 USD/bp。成本差0、现金差1.16e−10 USD，四压力毛净损益差3.64e−12 USD，最终财富净损益独立恒等式差1.32e−10 USD。除dated_bonds外13个顶层字段与b8b3272完全相同，GSW原始SHA不变，Treasury原始SHA与报告一致。

- M3：24项界面交互测试通过，含8项新增离线XML/日期/曲线解释/预算成本隔离验证。真实本地Treasury数据由AppTest加载，5页/8图/18表，精确日期2026-11-13，结算全价与CLI相同；报告和配置前后字节不变。Streamlit在127.0.0.1:46133的health及首页HTTP200，验证后已停止自启子进程，没有后台常驻或部署。

- M4：344项完整测试、Ruff及差异检查通过。独立fresh GPT-6-Astra xhigh按阶段Base diff审阅，未报告未声明语义、过时账本或具体计算缺陷（semantic_undeclared=0、bugs=0），并执行147项相关离线检查。原始回复仅追加到现有SILENT_ASSUMPTION_SWEEP.json的market_curve_review；same-family/provisional，不作整体正确性或生产认证。
- M0–M4的MUST验收全部完成，没有存活占位。README引用现有结果与约定，规范输出仍为单一analysis.json及各来源唯一原始文件；本轮未重跑历史研究/benchmark、未新增备份或报告副本、未部署或上传。最终审阅后只更新说明与审阅记录，计算和界面实现未再变化。

## 后续待研究（第四阶段之后）

- 原始par报价重标定敏感度、短端假设敏感性；按数据源补不规则首尾期、实券标识、行情及融资条件。
- 工具池覆盖、滚动估计或协方差缩减改进须另设协议，不能在已使用的测试期调参后继续称其为未使用测试。
- 国内曲线接入及更完整服务接口按数据条件与业务需求扩展。
- 信用风险与资产负债管理按各自入口逐步研究。

## 阻碍

暂无。

## 首个正式展示版本开发

Base d988f3d；ASK=never、effort=balanced、assurance=draft；5个MUST阶段、每阶段最多5次修复、假设审阅最多2轮。复用现有par构建、日期定价、数值求解器、原子报告与第五页。语义A-051–062先于实现记录。

| 阶段 | 功能 | 验收命令 | 状态 |
|---|---|---|---|
| V0 | 报价风险入口到规范章节 | `uv run --locked bank-risk dated --source treasury --date 2026-11-13 --quote-risk` | 通过 |
| V1 | 报价差分、曲线传导与短端压力基础 | `uv run --locked pytest tests/test_quote_risk.py tests/test_treasury.py` | 通过 |
| V2 | 报价对冲、报告及界面整合 | `uv run --locked pytest` | 通过 |
| V3 | 离线demo、版本与交付检查 | `uv run --locked bank-risk demo` | 通过 |
| V4 | 干净环境、实际数据、独立审阅与首版 | `uv run --locked ruff check src tests app.py` | 通过 |

### 执行记录

- V0：报价入口占位跑通，提交2bc1522，无占位数字；随后V1已替换真实计算。
- V1：报价库、组合对冲、短端压力及CLI相关114项检查、累计381项测试通过，Ruff通过。2026-11-13真实输入内存及规范CLI均跑通；报价平移DV01约904.22 USD/bp，链式最大差1bp下6.42e−5、0.1bp下6.42e−7 USD/bp；±25bp锚点下资产价值差约−66.211/+66.212 USD。实际完整值保存在原dated_bonds.quote_analysis；13个其他顶层字段逐字段不变。

- V2：31项AppTest通过，覆盖真实报价计算、Jacobian、诊断告警、负报价情景、开关/来源清除、预算成本重算及失败不显示旧结果。采用同一计算接口，界面不另存数值或图片。
- 独立逐债复算：未调用quote_analysis/quote_risk/优化入口，6只资产及工具的价值、11报价节点DV01、独立平移DV01最大差0；四压力毛净损益差3.64e−12 USD，最终财富核算净损益差2.42e−10 USD。只改1日zero的模型压力资产差0、固定原头寸差7.11e−15 USD；基准及重优化方案限额违约0、成本差2.84e−14、现金差1.54e−10 USD，残余风险差0。13个旧顶层字段与d988f3d完全一致。

- V3：demo的10项专门测试及联合全量398项测试通过，Ruff通过；实际demo的12项会计/风险/标定检查通过，禁止网络/写入的测试覆盖只读行为。版本1.0.0由安装元数据统一提供，uv.lock仅项目版本行变化，无依赖升级。自动检查源码已加入，未远程执行或发布。
- 实际市场数据由AppTest加载，5页/10图/29表，报价节点风险与规范报告逐值相同；配置与报告前后字节保持。README新增8–10分钟使用步骤与技术验证说明，快启改为只读demo。

- V4独立环境：从20e1568的Git已跟踪文件临时检出，没有data/raw或原.venv；独立环境使用本机缓存离线锁定安装，确认import来自临时检出。版本、12项demo检查、Ruff及398项完整测试全部通过，原报告字节保持，临时环境/检出均已删除。本地服务127.0.0.1:35629的health及首页HTTP200，检查后已停止自启进程。
- 假设审阅第1轮：未报告未声明语义或计算bug，指出A-054将误差/验收容限比值误称“相对误差”。现已修正该行（Source=sweep），公式/实现/报告/UI标签本来一致，未改数值代码。原始回复只追加到现有SILENT_ASSUMPTION_SWEEP.json/showcase_review，待第二轮核对；same-family/provisional。

- 第2轮确认唯一描述问题已解决，semantic_undeclared=0、stale_rows=0、bugs=0；原始回复只追加到同一showcase_review。审阅仍为same-family/provisional，不能替代整体正确性或生产认证。后续仅更新验收记录，没有更改已验收的数值/界面代码。
- V0–V4所有MUST验收完成，无存活占位。固收首版1.0.0已形成，以本地fixed-income-v1.0.0标签固定；没有远程发布、常驻服务、重复报告或数据快照。原历史研究、性能结果及来源保留，ALM/信用风险不计入已完成功能。

### 首版后的独立开发

ALM、信用风险、国内实券接入按既有研究入口推进；不作为本轮固收首版的隐含完成内容。

## 展示增强版执行（基线 ac7282c）

本轮用户授权补齐五项差距；ALM现纳入实现，信用风险仍独立。balanced / draft；假设A-064–082在实现前声明，沿用唯一文档与产物。

| 阶段 | 功能 | 验收命令 | 状态 |
|---|---|---|---|
| C0 | 任务执行入口到唯一SQLite结果、旧报告并发保护 | `uv run --locked pytest tests/test_jobs.py::test_spine_runs_existing_dated_calculation_to_one_durable_result tests/test_pipeline.py` | 通过：14项 |
| C1 | 实券复核、共享现金流、日期批量定价 | `uv run --locked pytest tests/test_auctions.py tests/test_cashflows.py tests/test_compiled.py` | 通过 |
| C2 | 跨日现金账簿与资产负债模型 | `uv run --locked pytest tests/test_lifecycle.py tests/test_alm.py` | 通过 |
| C3 | 可靠任务、日期性能、CLI与界面 | `uv run --locked pytest` | 通过：654项；后加同步异常检查另通过 |
| C4 | 正式结果、独立审阅、干净环境与文档 | `uv run --locked ruff check src tests app.py` | 通过 |

C0已用实际日期估值跑通 submit→spawn进程→事务结果提交→只读结果；临时DB由测试清理。原JSON写入改为稳定目录inode锁，覆盖读取/合并/替换，保留独立未知章节，fsync文件与目录。当前Ruff通过；不将这一纵向检查等同于全部故障恢复验收。

C1/C2：与C0及旧pipeline累计213项测试通过。三次官方拍卖六位clean/五位AI精确匹配，raw SHA见唯一原始文件；新compiled逐债路径与原日期/报价风险等价。现金流层支持到期顺延应收，生命周期日账与ALM均已从配置贯通。性能协议configs/dated_benchmark.json先提交冻结，再正式测时；小规模测试属于实现校验，不是正式速度结论。

C3整合：同步CLI也经过同一任务库；新增9页展示中的实券/跨日/ALM/任务性能四页，页面刷新只读取结果。16项实际CLI/AppTest检查通过，15项真实多进程故障测试通过。故障注入发现并修复：非JSON结果未正确终止、宿主死亡后计算/后代残留、SQLite锁等待期间租约过期仍可提交、近期100任务截断隐藏某模块最新失败提示。基准模块46项检查通过；正式性能尚待最终执行。扩展demo增加5项会计检查，与既有12项全部通过。

完整回归首轮635通过、1项测试启动时序失败：1秒超时在整套并发进程负载下可能发生于计算子进程进入测试阶段前。将该故障测试的总启动/运行余量改为5秒（仍核对运行中忽略SIGTERM的进程被强停），后续43项相关回归通过。没有放宽数值/租约语义或正式任务默认超时。

C4审阅第一轮：原始JSON回复仅存既有SILENT_ASSUMPTION_SWEEP.json/enhancement_review。审阅指出5项原代码已采用但账本未列的语义，已补A083–087（Source=sweep），未改数值方法；另修正A079的过强失败承诺，并使替换完成后的目录同步异常明确报告“新内容可见、崩溃持久性未确认”。故障注入回归及旧pipeline14项通过。same-family/provisional，不能据此声称整体正确或生产认证。

C3完整重跑654项通过（144.45秒），Ruff通过；新增post-replace故障回归另与pipeline联合14项通过。C4第二轮审阅确认所有发现已解决，semantic_undeclared/stale_rows/bugs均为0，原始回复追加在同一审阅记录；性质仍为same-family/provisional。后续正式性能与干净环境结果待记。

### 增强版最终交付证据

- 正式规范库`reports/results.sqlite`：任务1实券、2跨日、3 ALM、4完整日期性能均首次尝试成功，4份独立结果正文；quick_check=ok，无过期运行任务。结果由C3源码生成，来源/配置/软件身份均存任务元数据；后续唯一产品修改是拍卖失败提示使用error样式，不改计算。
- 实券唯一raw SHA为`4e68ad2c46557a7ede6148a4a175ba509f5f47f2eea80bd7f1503309bdf88c16`，三次官方舍入全部匹配。跨日12个收盘、2笔交易，最大归因残差约2.00e−10 USD；ALM结果与合同、压力、缺口只存对应DB任务，不另存JSON/图表副本。
- 正式日期性能按已冻结配置一次完成全部规模，数值等价门全部通过，逐字段最大绝对差不超过2.33e−10。150债×32情景有539个不同支付日，包含编译的逐券情景重估约127.13×、包含编译及25次完整标定的报价风险约15.68×；这些只是本机本次协议结果。12个独立RSS进程已测，数组占用单列；本次新增高水位增长为0，不据此声称没有内存分配或内存改善。全部原始计时、RSS、误差和环境见任务4，未重跑年度benchmark。
- 对C3提交`5d57a9a`的跟踪源码做临时干净检出，没有原.venv/raw/SQLite；在独立环境从缓存`uv sync --locked --offline`，确认import位于临时检出。Ruff、655项完整测试（150.11秒）、17项扩展demo检查、实际lifecycle/alm任务与DB health全部通过，冻结JSON字节保持；临时环境和检出已删除。
- 最后将未通过拍卖复核的页面提示从成功样式改为error，补一项回归；当前17项UI/CLI整合测试及Ruff通过。实际本机规范库的AppTest验证9页/9图/24表、无异常，刷新没有新增任务或改写冻结报告；这些统计为默认未开启旧报价分析时的界面。
- 本机临时HTTP服务health和首页均200，验证后停止。第一次探测受环境HTTP代理影响超时，显式不对127.0.0.1使用代理后正常；没有修改系统代理或应用配置。
- 原`analysis.json`全部14个顶层字段及文件字节与基线ac7282c相同，SHA为`643cbef601c1e4c39ebe4df953a35e3bede1b117ad2de39d9af08f88d6136517`；旧GSW/Treasury raw SHA保持原值。五项补强均已有实现及验收，无存活占位。保留原1.0.0标签，本轮以本地`bank-quant-v1.1.0`标识；未发布远程仓库或运行远程Actions。

## ALM 四阶段开发

用户授权完成全部四阶段；沿用已有规范文件。实现基线 `f69ee5f`，ASK=never、balanced/draft。既有信用研究文档修改保留，不纳入 ALM 代码范围。

| 层级 | 功能 | 验收命令 | 状态 |
|---|---|---|---|
| AL0 | 既有CLI→SQLite脊柱 | `uv run --locked bank-risk alm` | 已通过，任务5成功；78项相关基线测试通过 |
| AL1 | 稳定情景、月度与合同贡献、余额和兼容页面 | `uv run --locked pytest tests/test_alm.py tests/test_alm_explain.py tests/test_extensions.py` | 通过：含现金流/demo累计82项 |
| AL2 | 人民币合同、投影/贴现、标准压力与风险 | `uv run --locked pytest tests/test_alm*.py` | 待实现 |
| AL3 | 存款行为、提前退出、经营续作 | `uv run --locked pytest tests/test_alm*.py` | 待实现 |
| AL4 | 官方数据、对冲、任务与页面整体验收 | `uv run --locked pytest` | 待实现 |

运行记录：AL0同步提交并读取现有唯一数据库；基线测试78项通过。规范旧JSON和原始固收数据未修改。后续各层记录实际检查、缺口与审阅结果于此，不另建副本。

AL1：固定锚点情景、旧规则缺省兼容、月度应计与合同贡献、三类本金余额和页面选择已实现；追加20年节点不改既有压力结果。首次回归发现页面测试按表格位置取值不再适用，改为按内容识别并核对新增合同贡献；累计82项通过，相关Ruff通过。此处是结果解释扩展，尚未标记后续模型完成。

## 信用风险 CR0–CR3 开发

用户授权完成全部四阶段；基线`f69ee5f`，ASK=never，balanced/draft。保留并行ALM改动，不自动提交混合工作区。

| 层级 | 内容 | 验收命令 | 状态 |
|---|---|---|---|
| CR-F0 | 复用CLI任务到SQLite纵向执行 | `uv run --locked pytest tests/test_jobs.py::test_spine_runs_existing_dated_calculation_to_one_durable_result` | 待检查 |
| CR0 | 官方获取、契约、审查、组划分 | `uv run --locked pytest tests/test_credit_data.py tests/test_credit_jobs.py` | 待实现 |
| CR1 | 训练、调参、独立校准、冻结评价 | `uv run --locked pytest tests/test_credit_model.py` | 待实现 |
| CR2 | 工件、评分、只读展示 | `uv run --locked pytest tests/test_credit_jobs.py tests/test_credit_ui.py` | 待实现 |
| CR3 | 监控、合成时间机制、回归 | `uv run --locked pytest` | 待实现 |

运行记录和审阅结论追加于此；数值引用规范SQLite，不复制正文。真实时间数据、LGD/EAD/ECL维持范围外。
