# PK 合规改造说明（PianoLLM @ 9bfcec3 → 合规化改造）

- 日期：2026-10-24（v2 合规改造）／2026-10-25 增补 P1 口径收口（schema v3）＋P2 harness 主体（harness/v0.2）／2026-10-26 增补 A.11 失败归因块（schema v4，harness/v0.6）
- 依据：《docs/PK_规范_v1.0.md》（R1–R24）、《docs/PK_运作手册_v1.0.md》、《docs/PK_评比评测报告模板_v1.0.md》、《docs/PK_chroma12_内容定义_v1.0.md》（CR3/CR4/CR7/CR9）、《docs/PK_chroma12_harness建设方案_v1.0.md》（P1/P2、H2–H7）、《docs/PK_chroma12_运作模式_v1.0.md》（OM1/OM2/OM6）
- 范围：本仓库（PianoLLM 队）侧的全部 P0 代码/数据改造；委员会流程项（W0.x/W1.x 中需要主席/对方的动作）与下一轮数据扩量（R4/R5）单列于文末「待办」。

## -3. schema v4 变更声明（报告第 0 节，2026-10-26，R7 golden 先行）

> chroma12 委员会强化任务 P0-2（公开侧失败模式归因块）落地，冻结
> **harness/v0.6**（schema echo_gap/v3 → **v4**）。指标口径变更第 0 节
> 声明如下（R7：golden 夹具先于实现更新并重生成）：

1. **A.11 失败归因块 `failure_attribution`**（pk_stats 唯一实现）：对
   漏检 GT on 事件三分类——`below_thr`（GT on ±tol 帧窗内该键
   max p_note ∈ (0, thr_note)，峰幅度不足被判决阈砍——解码侧可解）/
   `late`（同键预测 on 落在 (tol, 2·tol] 窗，放宽容差 2× 可配对——
   时序校准）/`no_peak`（预测侧该键整窗无 on，含过阈峰被 min_on/
   smooth 吞掉——结构侧）。判定顺序 late→below_thr→no_peak，互斥完备。
2. **概率场路径（实现注记①）**：`PianoInference.infer` 增加
   `with_prob=False` 开关——True 时返回 dict 附带内部调试字段
   `prob`（[T,N] float32 概率场，与 events 同帧域），events 内容与
   默认路径**零变化**（canary F1 段实测 10 事件逐位一致）。CR2 公开
   事件 schema 不变（`validate_events` 无需放行——prob 在返回 dict
   顶层而非 events 事件内，CR2 只约定 ok/events/latency_ms 必需键）。
   `below_thr` 分类需要概率场：第三方 runner（CR2 无概率约定）评测时
   漏检落 `no_prob` 显式桶（R9 不冒充三分类），dev_test 自评/委员会
   参考实现评测均带概率场，三分类完整。
3. **schema v4 输出**：`rows[*].failure_attribution`（段级计数）+
   顶层 `failure_attribution`（聚合，`prob_available` 标志）+
   `per_scenario` 逐族同块（dev_test 全族可复算）。
   `echo_replay_report.diagnose()` 归因判读对齐同口径（§4.1B 消费方）。
4. **golden（R7 先行）**：`tests/golden/` 新增段3 `golden_attr`——
   below_thr（概率平台 0.75<0.9）/no_peak（概率全 0）/late（同键连击
   66ms∈(50,100]）三分类载体各 1，`sum(桶)==漏检数` 互斥完备断言；
   段1/段2 row 增归因键（计数全 0 + prob_available=true），逐位一致。
5. **版本**：`SCHEMA_VERSION=echo_gap/v4`、`HARNESS_VERSION=harness/v0.6`
   （H7 指纹清单 + freeze_log 委员会侧登记，v3 及更早 json 视为无效
   存档重跑）。
6. **验收**：run_checks.ps1 全绿（红线 15 项 + canary + 线上链路）；
   `test_golden_parity` 逐位一致（含 A.11 载体与完备断言）；
   eval_echo_gap --limit 5 端到端冒烟出 v4 归因块。

## -2. P2 harness 主体变更声明（报告第 0 节，2026-10-25）

> harness 方案 §5 P2 完成，冻结 **harness/v0.2**（git tag harness-v0.2）：

1. **CR2 接口落地**：`pk_runner.py`——`load(ckpt_dir)->runner` /
   `runner.infer(pcm,sr)->{ok,events,latency_ms}` 参考适配（包
   `inference.PianoInference`）+ 按 `runner/runner_spec.json` 动态加载
   第三方 runner + 事件取值域校验。torch 只经 load 边界进入。
2. **H2 提交准入 `pk_intake.py`**：OM1 结构 / 逐 seed 契约（含 gain_sig
   对账、harness pin）/ CR6 decode 信封静态扫描（vault 路径=驳回）/
   canary 实跑（`tests/runner_canary/` F1/F2/F7 三段公开探针：格式、
   取值域、延迟粗筛、F1 段功能性 recall≥0.5）/ CR7 data_manifest。
   intake 记录版本化写委员会侧。红线 9。
3. **H4 盲测评测 `pk_blind_eval.py`**：CR2 喂段 → pk_stats v3 → 双 json：
   委员会完整版（vault）+ 参赛侧聚合-only（OM2 白名单 `FEEDBACK_KEYS`，
   无 rows/worst/strata/段名）；逐族 McNemar vs 参考；`exact_coinc`
   背题检测载体。红线 10。**夹具全用中性段名，b* 只存 vault。**
4. **H5 榜单 `pk_registry.py`**：族×指标矩阵 + CR5 门槛列（参考−容许带
   + F1 mono ≥0.93 不回退锚）+ Holm 校正（CR9）+ 版本化追加（同秒冲突
   递增后缀——修掉了同秒覆盖隐患）。红线 11。
5. **H6 污染审计 `pk_audit.py`**：申报∩盲测资产求交 / 工作区 b* 与
   指纹扫描 / 统计异常（落差 + 精确重合率；复核标记不等于裁定）。红线 12。
6. **make_submission 对齐 OM1**：`ckpt/<seed>/` + `runner/`（CR2 参考适配
   + env 声明）+ data_manifest（显式 null 纪律）+ harness pin。
7. **口径常量**：`DATASET_MIN` 由 v1.0 scale25b 规模下限换为 **chroma12
   覆盖下限**（CR3 §2.2：每族 train ≥2000 on 事件 / dev_test ≥150 事件
   ≥40 段 / 音域 36 组合 ≥150 / 力度 8 档 ≥5% / ≥2s 长音 ≥8%）——
   走 H7 版本发布（v0.1→v0.2），无存量消费方，风险为零。
8. **验收**：run_checks.ps1 全绿（红线 12 项）；harness/v0.2 指纹清单
   + freeze_log 委员会侧登记；vault 骨架建立（盲测资产待 chroma12 生成
   后按 OM3 新种子重造入驻）。

### P3 前置（批次 E，同日）：chroma12 生成器 + 分层切分

9. **`gen_chroma12_dataset.py`**（CR3；实现层，生成器不要求双库同源，
   审计读 pk_contract.DATASET_MIN 保同源）：F1–F8 八族规划器、段名
   `f<N>m<idx>`、meta.json 带 `scenario`、`--audit` 覆盖验收落
   coverage_report.json、`--dry-run`/`--scale` 自检档。5% 缩放冒烟：
   149 段真渲染零错；长音 9.3%/力度 8 档/F5 分层 100% 三项下限已过，
   事件量类下限按比例投影全量可达。
10. **`split_manifest --by-family`**（口径层增量，随 v0.2 冻结）：按族
    前缀分层切 + 每族 dev_test 保底 `--dev-test-min`（默认 40，CR3）；
    默认行为不变（存量 scale12b/scale7b manifest 不受影响）。
11. 全量造数命令（渲染 + 切分 + 审计 + pack）见 AGENTS §3.0 与生成器
    docstring；盲测 b* 段由委员会另按 OM3 新种子从同规格生成后入 vault。

### 质量审计返工（批次 G，2026-10-25）：chroma12 v0 数据集两处实现缺陷

> 首轮 chroma12（pack_sha256=6af37379…，split_md5=054383cb…）登记后
> 被数据质量审计发现两处**实现不当**（非规格歧义），内部阶段授权废弃
> 重造（单份 clean 产物原则，不保留 v0 副本；freeze_log 作废+重登记）：

12. **F3 扫奏口径实现错**：CR3「相邻/近邻键 30–80ms **串行**」+
    设计针对「高密度快速起音」= onset 步进口径（对照 F4 行明确用
    「间隙」措辞）；原 `plan_f3` 把间隔实现在音符 off 之后，实测
    train 4461 个相邻 onset 对 p50=0.288s、<100ms 占比 0%（训练信号
    里没有真扫奏，唯一真扫奏是 dev_test 探针）。修复：onset 步进
    0.03–0.08s 交叠式 glissando + 边界反弹防粘键；复测 p50=0.055s、
    <100ms 占比 99%。
13. **F8 诊断族进了 train**：内容定义 §2.2 明文「F8 诊断族 dev_test
    ≥25 段（**不进 train，不计分**）」；原 `--by-family` 把 f8 组按普通
    比例切（train 18 + val 1 + calib 1）。修复：f8 组整组归 dev_test
    （0/60 违例），norm_scope 随 pack 重建自然收窄。
14. **审计盲区加固**（本次最有价值的流程教训——审计只查了"量"没查
    "速度分布"与"族-split 约束"）：`--audit` 新增两检查并固化：
    F3 onset 步进口径（p50 ≤0.10s 且 <100ms 占比 ≥90%）、F8 不得出现
    在 train/val/calib。
15. 重造代价：仅重渲染 f3m* 240 段（其余 2512 段名确定性、内容逐位
    不变 skip）+ pack 重建；作废 runs/acoustic/chroma12_a1（ep36，旧
    pack 内容）。新契约：split_md5=3b7523dd…（登记见 freeze_log）。
16. **连带事故与加固（升 harness/v0.3）**：首次 pack 重建被 audio_grid
    的「成品存在且段数完整即跳过」短路（新旧段名集合恰好相同，pack
    仍是旧内容+旧 trailer），删旧 pack 后重建方才生效；同时暴露
    `--check` 只对账段名、不查 trailer split_md5 的盲区——已加指纹
    对账（`check_against_pack`，stale pack 直接报错），口径层改动走
    H7 升版 v0.2→v0.3 重冻结。

### ckpt 契约训练溯源栈（批次 I，2026-10-25，升 harness/v0.4）

17. **lineage 栈**（用户需求：「训练时间起/止 + ep 起/止 + warm 链堆栈
    溯源，TOP=当前，不断的那种，用 array」）：
    * `contract.lineage` = 帧数组，`[0]` 为当前 run（TOP），往下依次是
      warm 祖先（--init）与本 run 的 resume 前段；`contract.train_started_at`
      与帧内 started_at/ended_at 给时间起止，ep_start/ep_end 给轮次起止
      （resume 帧续前段编号，warm 帧从 1 重起——各自 run 上下文内解释）。
    * **帧是实例级标识**（tag+started_at+pack_sha256+gain_sig）——本日
      chroma12_a1 同名重训两次（冷启作废/暖启重训）证明只记 tag 不够。
    * 旧契约 ckpt 无 lineage：`ckpt_meta.load_lineage` 合成单个 legacy
      截断帧（tag 提示/epoch/指纹取自旧契约，缺项显式 null），链溯到
      哪算哪；train_acoustic（--init/--resume）与 train_bridge（--resume）
      开工时装父栈，逐 save 写入；`verify`/列表暴露栈深与栈顶摘要。
    * 红线：`test_lineage_chain.py`（scratch/legacy 截断/warm 链/resume
      续号栈序 resume→warm→legacy/同名重训可分）。当日已在跑的
      chroma12_b1 用旧代码起跑、契约无 lineage，属正常过渡（后续 run
      起 lineage 从其自身为 TOP 生效）。

### dogfood 首轮闭环（批次 J，2026-10-25，升 harness/v0.5）

18. **提交→准入全链走通，一轮抓到三个真 bug**（这就是 dogfood 的意义）：
    chroma12_b1 + v3 自评 → `make_submission`（OM1 结构）→ `pk_intake`
    三次 REJECT 后 PASS（intake 记录版本化留档委员会侧）：
    * **canary 未指定 seed 目录**：多 seed 提包里 runner shim 只拿到
      `ckpt/` 父级，best.pt 路径拼错——pk_intake 显式传第一个 seed 目录
      （与 pk_blind_eval 同规则）；
    * **提交包漏 dataset_stats.json**：stats_md5 契约的绑定文件，推理按
      「ckpt 旁优先」解析，缺了静默回退旧默认路径——make_submission
      补拷 + 缺失即拒组包；
    * **canary 音色域外**：合成纯音对任何钢琴模型都是 OOD（实测 recall
      0.20 被误驳）——F1/F2 探针段改**标准 VST 真渲染**（公开段、gain
      契约内，对所有参赛方公平；F7 静音段与音色无关保持合成噪声），
      同步升级桩 runner 基音判定（最低强峰）过域内 canary。重造后
      chroma12_b1 在 canary F1 段 recall=1.00。
19. **chroma12_b1 首轮 v3 自评证据**（dev_test 354 段）：
    on F1=0.435（P 0.384/R 0.579）、off F1=0.174、Δt=11.1ms、
    逐族 F1 mono 0.695 / chord 0.319 / sweep 0.495 / repress 0.674 /
    mix 0.471 / chaos 0.355 / **F7 幻觉 0.0 次/分钟**（零幻觉）；
    分层 low 0.354 / mid 0.555 / high 0.424；reattack 0.457。
    F1 mono 低于 0.93 不回退线——best 在 ep36 仍刷新，**欠训是首要
    嫌疑**（已续训至 ep80 验证假设），低音区与 off 侧为次级短板。
20. **欠训假设证实（ep40→80 对比，McNemar 显著）**：续训翻倍后
    on F1 0.435→0.498、逐族全线涨（F1 mono 0.695→**0.781**、sweep
    0.495→0.582、mix 0.471→0.555）、分层 low 0.354→0.425、
    reattack 0.457→0.398；GT 检出 McNemar b=216/c=356（p≈0）。
    **off 侧持平**（off F1 0.174→0.169、dur MAE 248→308ms）——on 侧
    欠训解释成立，off 侧是结构性短板（off recall 0.204、no_off 34%，
    下一轮的训练侧/解码侧迭代对象）。best 在 ep76 仍刷新，曲线未到
    头，续训至 ep140 观察平台。另注：0.93 锚线源自 scale12 轮窄域
    （C4–B4 单音）基线，chroma12 F1 族是全音域单音（含 low 0.425），
    该锚在本分布上的可达性本身是 dogfood 要回答的问题之一。
21. **训练曲线收官（早停 @ep128，best ep113；三轮 McNemar 链）**：
    ep113 vs ep80 的 GT 检出 McNemar b=254/c=244、**p=0.69（不显著）**
    ——末段增益在噪声内，欠训红利吃尽。终态（dev_test 354 段）：
    on F1 0.515、F1 mono **0.803**、sweep 0.629、chord 0.412、
    repress 0.713、mix 0.552、chaos 0.408、F7 幻觉 0.0；分层
    low 0.441/mid 0.640/high 0.570；off F1 0.181、no_off 28.5%。
    完整轨迹：best evF1 0.362(ep36)→0.427(ep76)→0.461(ep113)，
    lineage 栈 4 帧连续（legacy→10 / resume 11→40 / 41→80 / 81→113）。
    **结论**：距 0.93 锚的剩余差距与 off 侧短板均为结构性问题，
    下一轮候选按证据排序——off 侧监督/解码（off recall 0.219、
    dur MAE 226ms）、低音区（0.441 垫底）、多种子方差刻画。

### 迭代二轮（批次 K，2026-10-25）：B1 off 解码扫描 + 扫描基建

22. **B1 解码侧 off 网格扫描（calib，R14）——现行配置即最优，无口径
    改动**：前置实现层小改（git 1e1c4b3）：eval_echo_gap 增
    `--split`（默认仍 dev_test）/`--min-off`/`--off-from` 覆盖项；顺带
    修复隐性断点——decode_profile 的 `off_from` 此前从未接进
    `PianoInference`（靠 frames_to_events 函数默认 "edge" 巧合一致），
    现已显式接线；run_checks 全绿，默认行为逐位不变（不触发升版）。
    网格 off_rel {0,.3,.5,.7}×min_off {3,6,12}×off_from {edge,dur}
    （24 组合，chroma12_b1/best.pt，calib 102 段，产物
    `runs/bridge/chroma12_b1/calib_sweep/`）：
    * **最优 = 现行 or0/mo3/edge（off F1 0.2211）**：mo6 0.1997、
      mo12 0.2051 均劣；dur 派生全面劣于 edge（0.1494@mo3）——宽域
      复证 scale12 窄域结论（edge 0.89 vs dur 0.52）。
    * **off_rel 维度 24 组内逐位不变（死旋钮，设计使然）**：
      frames_to_events 的显式 off 回溯是 `elif` 备用口径，仅在
      on_rel≤0 时激活；现行 on_rel=0.6 时 off 走「时长守恒平移」，
      off_rel 不可达。要在 on_rel=0 下独立测 off_rel 会牺牲 on 侧
      （on_rel 存在的意义是抵消高阈值起音滞后），不在本网格。
    * **结论**：off F1 0.174/0.169/0.181 的持平不是解码配置问题，
      解码侧无红利，off 短板确认为结构性 → 杠杆移至 B2 训练侧
      （dur_over_w 消融）。decode_profile 无写回 = 无 harness 升版。

23. **任务 A 多种子方差刻画收官（3 seeds，R11 口径）——锚不可达定论
    + 方差是结论**：chroma12_b1/_s2345/_s3456（同数据/同 proxy/同
    超参，仅 seed 异），dev_test 354 段 v3 全量。训练动态差异大
    （best ep 113/61/123，早停@128/@76/跑满 130）。主结果：on F1
    0.515/0.482/0.528（mean 0.508）、**F1 mono 0.803/0.764/0.797
    （mean 0.788）vs 0.93 锚差 0.142**——最强单种子也差 0.133，
    远超段级 CI 半宽（±0.03），属均值问题非方差问题，锚在当前
    结构不可达。配对 McNemar（GT 检出）：1234>2345 p=0.0016、
    3456>2345 p=1e-06、1234≈3456 p=0.097 → 排序 3456≈1234>2345，
    on F1 种子极差 ~0.05。F2 族种子 spread 0.069 吞掉 F2/F6 均值差
    → **弱族间比较须同 seed 配对，禁裸均值**。off F1 0.181/0.181/
    0.193 与 strata.low 0.441/0.417/0.474 跨种子稳定复现 → off 与
    低音短板为结构性（与批次 22 B1 互证）。工程教训：长训练改
    WMI 分离进程跑（会话重启曾两次杀掉会话子进程训练；判活看
    last.pt mtime 而非 train.log），管线 `_chain_pipeline.py`
    串行 s3456→eval→三种子快照→B2。

24. **任务 B2 dur 加权消融（dur_over_w=3.0，同 seed 配对）——阴性
    结果，杠杆废弃**：`chroma12_b1-dow3` vs `chroma12_b1`（均 seed
    1234，单变量）。早停 @ep110/best ep95。dev_test：on F1 0.464
    vs 0.515（**回退 0.051**，A.5 守线 0.01 的 5 倍）、off F1
    0.183 vs 0.181（+0.002）、dur MAE 242 vs 226ms（更差）、
    strata.low 0.380 vs 0.441（更差）。McNemar GT 检出 b=379/c=258
    **p=2e-06**。验收全项不通过：dur 头单边罚 ×3 挤压 note 头、
    换不来 off 收益。任务 B 总结：B1（解码）+B2（dur 加权）两路
    均未撬动 off 短板——off 信号结构性稀疏（下降沿 0.02% 正样本
    率），需 off 专用监督口径/模型结构改动，立项二轮评审。

25. **任务 C1 低音采样加权消融（--low-w 2.0，同 seed 配对）——阴性
    结果，C2 不启动**：`chroma12_b1-loww2` vs `chroma12_b1`（均 seed
    1234，单变量）。早停 @ep89/best ep74（val evF1 0.428）。dev_test：
    strata.low 0.447 vs 0.441（**+0.005 噪声内，无显著提升**）、
    mid 0.586（0.640）/high 0.467（0.570）双回退——加权挤占中高音
    采样份额；总体 on F1 0.486 vs 0.515（**回退 0.029**，守线 3 倍）、
    off F1 0.168（0.181）、no_off 34.4%（28.5%）均更差。McNemar GT
    检出 b=309/c=281 **p=0.266**（检出总量无显著差）、FP 侧 p=0.493。
    验收全项不通过；§0.5 先验警示验证成立——训练段低音起音占比
    0.449 已达均值，低音短板非采样稀缺所致。C2 启动条件仅满足前者
    （low 差距并不单独阻塞门槛：批次 23 已证门槛阻塞是整体结构
    均值问题）。**任务 A/B/C 四路杠杆（多种子/解码扫描/dur 加权/
    采样加权）全部排除，剩余差距均为结构级**，立项二轮评审。
    迭代产物管线脚本按 §1.4 处置删除（证据路径已固化于本文件与
    迭代任务文档）。

## -1. P1 口径收口变更声明（报告第 0 节，2026-10-25）

> **指标代码改动 golden 先行声明（R7）**：schema v2 终结于 git tag
> `echo_gap-v2-final`（07ef727）；此后按 harness 方案 P1 完成口径收口：

1. **pk_stats 增补 A.6–A.10**（定义 = 内容定义 §3/CR4）：reattack_rate
   （配对长音 >300ms 发声窗内同键未配对预测 on）、chord_recall/
   chord_full_rate（30ms 组窗 GT 和弦）、halluc_onset_rate（仅 F7 段，
   次/分钟）、dt_p95_ms（匹配对事件池 95 分位）、strata 分层 F1（音域/
   复音度/力度 8 档/时值四类，事件微平均层内重算，评测器直接产出）+
   per_scenario 逐族 mean 块。
2. **schema 升 echo_gap/v3**：rows 增 `scenario`（段 meta.json 族标签，
   旧数据集显式 null）与 `dur_sec`；顶层增 `strata`/`per_scenario` 与新
   指标字段；数据载体 rows 增 `dt_pairs_ms`/`gt_buckets`/`pred_buckets`；
   doc 增 `harness` 版本键。v2 及更早 json 视为无效存档（McNemar CLI 与
   make_submission 拒收）。
3. **golden 同步**：夹具扩为双段（golden_seg + golden_f7），
   钉住 A.6 塌陷再触发、3 音滚奏和弦 + 5 音同刻簇（复音 1/2/3-4/5+ 全
   桶）、闭合长音 >1s 桶与悬尾音 dur=None、力度 8 档、F7 幻觉率与
   per_scenario；`test_golden_parity` 同步扩块比对（row/mean/micro/
   coverage/strata/per_scenario + 夹具钉住断言）。
4. **ckpt 契约增字段**：`harness_version`（H7 pin，评测 json 对账用）与
   `data_manifest`（CR7 外部数据申报指纹，标准数据集显式 null）；旧 ckpt
   缺字段属正常（过渡期，仅信息项）。
5. **验收**：`run_checks.ps1` 全绿（R19 红线 + 配置自检 + taglint）。
   harness 指纹冻结 `harness/v0.1`（口径/评测层文件清单 + freeze_log 条目，
   委员会侧 F:\ModelPK-chroma12v1 登记）。
6. **CR5 门槛口径提醒**：v3 的 off F1 与 v2 同口径（A.1–A.5 继承不变），
   历史基线数字仍可参照；新增指标（reattack/和弦/幻觉/分层）自 v3 起
   才有数，与 v2 存档不可比。

## 0. 指纹登记（报告第 0 节 / 中检对账用）

| 项 | 值 |
|---|---|
| 规范文档 md5（docs/PK_规范_v1.0.md） | `3ff7a7c2ac155b41532e4fded6762478` |
| 模板 md5（docs/PK_评比评测报告模板_v1.0.md） | `eab27141208164581ba98de2704a2fa4` |
| 运作手册 md5（docs/PK_运作手册_v1.0.md） | `d5c2ae29a917e9351ff78512b8eb11df` |
| pk_contract.py md5（harness/v0.2 冻结版；v0.1 `bf14a7b0adf5df850b38b125bb6dc887`、v2 旧值 `f406ce6cee16edd430904b2e0cb72d1e` 随 tag 归档） | `81d8cd92edb37eb41ddf68b79490c5bf` |
| decode_profile.json md5 | `89a5254db06511cc6f584391e7eeb98d` |
| golden_expected.json md5（schema v3 版） | `b75e325a2ed3819b76f14e06b4a04cfa` |
| golden_gt.json md5（schema v3 版） | `953426ab9f4adc42881e8d0df1299164` |
| golden_inputs.npz md5（schema v3 版） | `acd74245da054395a0d881e3025d4bdf` |
| scale12b pack sha256（norm 收窄重打后） | `9c36d17216d1a5d2182f74c72a34b40f5a4a6366746abc386e63f8b1eadbed2d` |
| scale7b pack sha256（norm 收窄重打后） | `9a60e688fd3a01c0a491c815435aaa5f935eb4350743bd8509433748ea7c937b` |
| scale12b split_manifest md5 | `d56625c26d36d754a525ef2ee530f689` |
| scale7b split_manifest md5 | `1ec9dacae42224a723d6183e1dcbc445` |

> 注意：pack 收窄重打（W2.3/R3）只重写 trailer，数据区不动，但 **pack_sha256
> 会变**——以上是重打后的最终值，委员会登记以此为准，重打前旧值作废。

## 1. 落地的 R 条款（P0）

| R# | 内容 | 实现 |
|---|---|---|
| R1 | 数据契约与哈希 | `pk_contract.file_sha256`；ckpt 契约新增 `pack_sha256`/`split_md5`（`ckpt_meta.make_contract`）；生成器命令/种子/指纹经 `<root>/gen_meta.json` 嵌入 pack trailer（`gen_scale_dataset` + `audio_grid --gen-meta`） |
| R2 | 切分单一权威 | `split_manifest.py`（生成/校验/对账）；`train_acoustic.GridDataset`、`train_bridge.BridgeDataset`、`eval_echo_gap` 全部改读 `<root>/split_manifest.json`，与 pack 段集强对账，缺失/不一致直接报错；旧「排序 90/5/5」「glob+tail」三套定义废除。已生成 scale12b/scale7b/scale7 三份 manifest（探针 p* 恒归 dev_test） |
| R3 | norm 防泄漏 | `audio_grid --build-cache --split-manifest`（构建时只累计 train+val + 嵌 norm_scope）；`pack_stats --stamp --split-manifest`（存量 pack 收窄重打）。**scale12b/scale7b.pack 已重打并通过 norm_scope 审计**（scope=540 段 = manifest train+val） |
| R6 | schema v2 | `eval_echo_gap` 输出附录 B v2（schema/created_at/git/ckpt/decode/match/data/env/rows/mean/micro/coverage/mcnemar/worst）；版本化输出目录 `runs/bridge/<tag>/eval/<UTC>_<decode标签>/echo_gap.json` + `latest.json` 指针，禁止覆盖历史；指标/匹配/汇总唯一实现在 `pk_stats.py` |
| R7 | golden 一致性 | `tests/golden/`（确定性合成输入 + 期望值）；`test_golden_parity` 逐位对齐；`_make_golden.py` 为再生成入口。对角自检（S6）按 R7 容差 0.005 执行 |
| R8 | 容差统一 50ms | `pk_contract.TOL_ON_MS/TOL_OFF_MS=50`；线上 `_gap`、离线 eval、CLI 三处同源；eval json `match` 字段可对账；硬编码 100ms 已清除（`train_bridge.event_f1` 默认容差同步 50ms） |
| R9 | 覆盖率显式 | `pk_stats.summarize`：coverage（n_eval/n_skip/n_events/no_off_total/null_cells+段名）；全错 fixture 测试 `test_eval_coverage` |
| R11 | 统计效力 | bootstrap 95% CI 内嵌 mean（段级重采样 1000 次，A.4）；McNemar（GT 检出配对 + 误报侧）在 `pk_stats.mcnemar` + CLI（`pk_stats.py a.json b.json`）；3 seeds 属运行规程（`SEEDS=(1234,2345,3456)` 已入契约） |
| R13 | 多种子产物 | 目录约定 `<tag>_s<seed>`；选模规则唯一并写入 manifest.json（`pk_contract.SELECTION_RULE`：val 事件级 F1 @ calib 阈值） |
| R14 | 选模/校准分离 | `train_bridge`：THR_SWEEP 只跑 **calib** loader；val 只算「事件级 F1 @ calib 阈值」用于 best/早停；dev_test 只读。校准曲线每 epoch 记进 history（`calib_ev_f1_by_thr`） |
| R15 | 确定性机制 | `set_seed` 统一开 cudnn deterministic/benchmark=False（`--deterministic 0` 可关并记 manifest）；`test_determinism_smoke` 同 seed 两跑 history 逐位一致 |
| R16 | 阈值旁路封堵 | `infer_stageB` CLI `--thr_note` 默认 None → 跟随 `ckpt["thr_note"]`（显式给数字才覆盖）；PianoInference/echo_bridge 原本已跟随 |
| R17 | 运行清单 | `pk_contract.write_manifest/finish_manifest`：训练/评测自动落盘 manifest.json（python/torch/cuda/cudnn/gpu/hostname/pip/git+dirty/args/pack_sha256/split_md5/起止时间）；requirements.txt 补齐真实版本；缺指纹的评测无效（manifest 随 eval 目录落盘） |
| R18 | run_checks + 修复腐化 | `run_checks.ps1`（红线测试全量 + pk_contract/profile 指纹 + split/norm_scope 审计 + thr_note 存在性）；`eval_acoustic_png.py` 的 `ds.pairs` 必崩引用已修（改按 pack 段名搜） |
| R19 | 红线测试化 | 8 项全部落地：denoise_proto（已有）、thr_calibration（新）、f16_feature_parity（新）、hop_mismatch_raises（新）、packio_roundtrip（新）、gain_sig_mismatch（新）、eval_coverage（新）、golden_parity（新） |
| R21 | 延迟协议 | eval 先跑 `--warmup 10`（丢弃）再全量计时；rows[*].ms 齐全；p50/p95/max 由 rows 复算入 mean |
| R22 | 解码单一来源 | `decode_profile.json` + `pk_contract.load_profile`：echo_bridge / eval_echo_gap / infer_stageB / PianoInference 四处默认值同源；profile_md5 嵌 eval json；decode_label 进输出目录名 |
| R24 | 提交包 | `make_submission.py` 按 R24 结构组装（ckpt×seeds+manifest、profile、v2 echo_gap、report 骨架、code_sha.txt） |

## 2. 口径变化（与旧数字对比须知）

1. **匹配算法微调**：附录 A.2 规定候选按 |Δt| 升序贪心配对、off 只在 on
   已配对的键上评估；旧 `_gap` 是「按预测顺序就近配、off 全集评估」。线上
   页面与离线 eval 同步切到新口径（同一实现 `pk_stats.gap_metrics`），旧
   报告数字与新数字**不可直接比**（偏差通常在 1e-3 量级）。
2. **dev_test 变了**：R2 生效后评测段集 = manifest 的 dev_test（scale12b：
   48 段 = 12 探针 + 36 旋律段），与旧「排序尾部 31 段」不同。**AGENTS.md
   §4.3 的验收线数字（on F1 0.956 等）是旧口径旧段集，作为历史参照保留；
   新基线须在新 dev_test 上用 v2 口径重新跑一次**（S5）。
3. **hop 常量 5.0→6.0**：`ckpt_meta.ECHO_HOP_MS`、`inference.HOP_MS` 统一
   引用 `pk_contract.HOP_MS=6.0`。5ms 旧数据集的 ckpt 在 verify 中会得到
   hop warning（此前是 6ms ckpt 被警告，方向反了）。
4. **THR_SWEEP 挪到 calib**：新训练的 `thr_note` 在 calib 上扫出；旧 ckpt
   的 thr_note 是旧 val 口径扫的（信息保留在各自 history 里，不追溯）。

## 3. 新基线（v2 口径，scale12b_b1 @ ep19，dev_test 全量 48 段）

2026-10-24 全量自评（`runs/bridge/scale12b_b1/eval/20261024T125316Z_…/echo_gap.json`）：

| 指标 | 值 |
|---|---|
| on F1 | **0.954**（P 0.944 / R 0.969），95%CI [0.935, 0.971] |
| Δt | 5.6ms（CI [5.0, 6.3]） |
| 力度 MAE | 3.0 |
| off F1 | 0.571（recall 0.583） |
| dur MAE | 44.5ms |
| no_off | 1/289 |
| 延迟 | p50 34ms / p95 52ms / max 54ms |

**off F1 与历史 0.825 的差距归因（A/B 实证，非匹配算法退化）**：同一段集、
同一推理输出，只改容差——
```
tol 50ms: off_f1=0.604  on_f1=0.967
tol100ms: off_f1=0.920  on_f1=0.974
```
历史验收线（on F1 0.956 / off 0.825）是在**离线 100ms 容差**（G3 的旧口径）
下测的；R8 统一到与线上一致的 50ms 后，off 边界真实误差（off_dt ~30-45ms）
就贴着容差线，off 指标自然回落。**推论**：在统一 50ms 口径下想达委员会
off F1 ≥0.80 的否决门槛，off 定时精度需再压 ~20ms——这是下一轮模型改进
的明确目标（off 回溯 off_rel / dur 头精调方向），不是本轮合规改造引入的
回归（on 侧 0.954 与历史 0.956 同水平）。

## 4. 待办（委员会流程项 / 下一轮数据）

- [ ] W0.1 回执：本文件 + 三份文档的 md5 回传委员会（W0.2 异议窗口 48h）。
- [ ] W1.1/W1.3：`pk_contract.py` 与 golden vectors 与 py-asio-sse 侧对齐
      （md5 互认；golden 由顾问参考实现复核后双库分发）。
- [ ] W2.1（R4/R5）：scale25b 造数（C3–B5 两八度、≥1000 段、8 档力度、
      2 音和弦/踏板/连击/跨八度/纯静音段，探针 ≥8 类×≥3 段）——生成器
      `gen_scale_dataset.py` 需扩 `--scale 25` 与新探针类，**主席在场见证**
      渲染后 pack_sha256 登记封存。
- [ ] W2.2：split_manifest 由委员会脚本执行封存（本仓库脚本已就绪）。
- [ ] S3 起训练按 `<tag>_s<seed>` 三种子跑（SEEDS 已入契约）。
- [ ] R23 盲测集：委员会封存，本仓库无动作。
- [ ] 存量 ckpt（music_c1/c2、scale7_b1/b2、scale7b_b1）无 thr_note：
      run_checks 有提示，正式提交只用新链路重训的 ckpt。
