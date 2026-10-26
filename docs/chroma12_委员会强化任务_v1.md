# chroma12 委员会强化任务（v1，2026-10-26 落盘）

> 自包含任务文档：不看会话历史即可执行。视角 = **委员会 / 基准实现
> 推动者**（§4.1A 口径层owner），目标 = 让其他参赛者能打造更强的模型。
> 上位依据：AGENTS.md §0 文档层级；本文件所有口径层改动走 H7 版本
> 发布 + 规范 §5.2 变更流。来源：chroma12 二轮迭代收官（参赛方四路
> 消融全阴性）后的 harness 复盘，经四份上位文档逐条核对（OM/CR/H/R）。
> 完成一项回写本文「结果」小节。（2026-10-26 起委员会进入**内部迭代
> 阶段**：双库权威源同步暂缓，本仓库 `docs/` 即权威工作副本；对外
> 发布流程另行建立后统一补同步——见「执行顺序与纪律」。）

## 0. 起点事实快照（2026-10-26）

**参赛方二轮迭代结论**（证据：`docs/PK_合规改造说明.md` §-2 批次
20–25、`docs/chroma12_迭代任务_v1.md`）：

- A 多种子（批次 23）：chroma12 dev_test F1 mono 3 种子均值 **0.788**
  （0.803/0.764/0.797），锚差 0.142 属均值问题；弱族间比较必须同
  seed 配对（F2 族种子 spread 0.069）。
- B1 解码扫描（22）：off 维度现行配置即最优，解码侧无 off 红利。
- B2 dur 加权（24）：阴性，on F1 回退 0.051、McNemar p=2e-06。
- C1 低音采样加权（25）：阴性，strata.low 仅 +0.005（低音起音占比
  0.449 已达均值，非采样稀缺）。
- 四路全阴性 → 参赛者可预见的提升全部集中在**模型/监督结构级改造**
  （off 专用监督头、和弦组召回、声学判别力），harness 的职责是给
  这类改造提供**可归因、可判定**的评测信号。

**真实使用分布**（`recordings/` 483 组 in 档统计，2026-10-26）：

- 45% 段含和弦（30ms 组窗 ≥2 音）、44% 起音落在和弦窗内、
  **中位最大复音 = 1**（多数是 2 音小和弦，非 F6 式极端乱按）
- 音域分布 low/mid/high = **22% / 73% / 5%**——合成器分布（全音域
  均匀）与真实使用显著不同

**和弦弱的事实**：dev_test F2 0.412 / F6 0.408（F1 mono 0.803 的
一半）；chord_full（整和弦全配）仅 0.27；扩分布实验 E1/E2 早已记录
块状和弦族 0.19–0.27 且 78% 误报是 reattack——**和弦/幻觉/reattack
是同一声学判别力问题的三个侧面**。

**CR5.3 锚错配重测（E9，本文件核心新证据，2026-10-26 实测）**：
E7 基线 = `runs/bridge/scale12b_b1_s*/eval/*`（scale12b **C4–B4 窄域**
分布上的 fresh 3 种子，0.966/0.952/0.969）。同批 ckpt 在
**chroma12 dev_test（全音域分布）**重测（`eval_echo_gap --ckpt
runs/bridge/scale12b_b1_s<seed>/best.pt --root dataset/chroma12`，
产物在各 ckpt eval 目录 `<UTC>_denoise_r1_pos_onrel0.6/`）：

| seed | E7（scale12b 域）on F1 | **chroma12 F1 族 on F1** | F1 族 n | low/mid/high |
|---|---|---|---|---|
| 1234 | 0.966 | **0.150** | 44 | 0.000/0.290/0.000 |
| 2345 | 0.952 | **0.155** | 44 | 0.000/0.274/0.000 |
| 3456 | 0.969 | **0.134** | 44 | 0.000/0.254/0.000 |

均值 0.962 → **0.146**（跌幅 0.82）。F1 族 meta 无两档标注
（`meta.json` 仅 `scenario: "F1"`，无 variant 字段）。F1 族段统一
`f1m*` 前缀。

## 任务 P0-1：CR5.3 不回退锚口径澄清（规则失效风险）

**为什么 P0**：CR5.3 要求「F1 mono 族盲测 on F1（3 种子均值）≥
scale12 轮 fresh 基线 − 2×CI 半宽 ≈0.93【E7】」。E9 证明：**E7 基线
模型本身在 chroma12 F1 族上只有 0.146**——条款按字面执行时，连
被锚定的历史冠军模型都无法通过。锚的推导分布（C4–B4 窄域）与判定
分布（chroma12 F1 族全音域）不一致，条款失去"防回退"语义，第二轮
门槛收紧（CR5.1 预告）前必须澄清，否则出现全员不过的规则事故。

**做什么**（委员会决议，二选一或组合）：
- 方案 A（推荐，v1 轮立即生效）：CR5.3 **挂起**（suspend），v1 轮
  不回退约束以 CR5.1 相对锚定（参考实现 − 容许带）为准；在 CR 文档
  §5.3 加暂停注记与 E9 引用。相对锚定的参考实现成绩当轮公示，
  门槛语义完整。
- 方案 B（v2 起恢复）：①`gen_chroma12_dataset` 的 F1 族 meta 增加
  `variant` 字段（`legacy`/`wide` 两档，段名可加后缀）；②用 chroma12
  分布重测 fresh 3 种子基线（从零训，不经 scale12h warm，3×~4h GPU），
  两档分别推导下限；③CR5.3 改写为分档条款。

**产出/验收**：CR 文档（权威源 `F:\ModelPK-chroma12v1\` + 本仓库
`docs/` 拷贝）§5.3 修订；决策记录入变更流（§5.2 书面确认）；
E9 入证据表（见 P1-4）。

**决策流（本任务是决议提案，不是单人可完成的执行项）**：执行者
负责准备材料（已完成：E9 三臂重测 + 本文件决议草案）→ 提交委员会
决策人**书面确认**方案 A/B/组合 → 确认后才能改 CR5.3 条款正文
（OM7：PianoLLM 侧委员自审需利益回避——确认记录公开可查）。
执行者无权单独修订条款。

**P0-1 结果**（2026-10-26 完成）：决策人书面确认按**方案 A 即刻生效**
（指派记录 2026-10-26 + 变更流登记
`F:\ModelPK-chroma12v1\freeze_log.md` 2026-10-26 条目——该条目即
"确认记录编号"的落点）。落地：①CR 文档 §5.3 注记由 pending 升级为
正式决议（v1 轮挂起、CR5.1 相对锚定为准；v2 分档恢复与 P2-5 联动）；
②附录 D E9–E13 证据行；③双库同步完成（权威源
`MODEL_PK_chroma12_评比内容定义_v1.0.md` 与本仓库拷贝
md5=7d6b5f38… 一致）。

## 任务 P0-2：公开侧失败模式归因块（评测器口径增补）

**为什么**：参赛者从聚合分无法区分三类和弦/起音失败根因——
(a) 峰幅度不足被 `thr_note` 砍（解码侧可解）；(b) 峰迟到超容差
（解码/训练均可）；(c) 无峰/谐波混淆（结构侧）。三种根因对应
完全不同的改进路线，盲猜烧 GPU（本轮 B1/B2/C1 即教训）。OM2 禁止
盲测回逐段诊断（泄漏通道）——**归因放公开侧**：dev_test 全公开
（OM2 §3），结构性根因经 OM3 同分布滚动盲测天然迁移。

**做什么**（口径层，R7 golden 先行）：
1. `pk_stats` 增补 `failure_attribution` 统计（附录 A.11 或 CR4
   增补）：对漏检 GT 事件按三分类计数——`below_thr`（该键该帧
   pred 概率 >0 但 <thr_note）/`late`（放宽容差 2× 后可配对）/
   `no_peak`（预测侧该键整窗无 on）。输出进 gap_metrics 与
   summarize 的公开块。
2. `eval_echo_gap` 输出该块（schema **v3→v4** 升版；对权威源/参赛方
   的分发待发布流程建立后统一执行，仓库内 golden/指纹登记照常）；
   `_make_golden.py` 先行（R7：golden 夹具先于实现），报告第 0 节
   声明。
3. `echo_replay_report.diagnose()` 的归因思想对齐同一分类口径
   （§4.1B 消费方）。

**验收**：golden 逐位一致 + run_checks 全绿 + harness 版本递增
（H7）+ freeze_log 登记；三分类覆盖率对 dev_test 全族可复算。

**实现注记（已知风险，接手先读）**：`below_thr` 分类需要每个预测
事件携带概率值，而现行 CR2 公开事件 schema（status/note/velocity/
t_sec）**不含概率**。两条候选路径（实现者二选一并记录）：
①`PianoInference.infer` 输出增加内部调试字段 `prob`（不影响 CR2
公开 schema 的取值域校验，`validate_events` 只认白名单字段需同步
放行）；②归因评测走独立旁路（`eval_echo_gap --dump-prob` 单独
评）。选①时须复跑 canary 确认零行为变化。

**P0-2 结果**（2026-10-26 完成，harness/v0.6 + schema v4）：
实现注记**选①**（主链路带概率场）——`PianoInference.infer` 加
`with_prob=False` 开关（True 时返回 dict 附 `prob` 概率场 [T,N]；
events 与默认路径零变化，canary F1 段实测 10 事件逐位一致；CR2 公开
事件 schema 不变，validate_events 无需放行——prob 在返回 dict 顶层
而非 events 事件内）。`pk_stats.gap_metrics` 增 `failure_attribution`
（below_thr / late / no_peak 三分类 + 概率场不可用时 `no_prob` 显式桶，
R9 不冒充；判定 late→below_thr→no_peak 互斥完备），summarize 顶层聚合
（prob_available 标志）+ per_scenario 逐族计数（全族可复算）；
`eval_echo_gap` 主链路 with_prob=True 出 v4 块；
`echo_replay_report.diagnose()` 判读对齐。golden 先行（R7）：段3
`golden_attr` 三分类载体各 1 + 完备性断言，报告第 0 节声明见
`docs/PK_合规改造说明.md` §-3。验收：run_checks 全绿（红线 15 项 +
canary）+ golden 逐位一致 + --limit 5 端到端冒烟。取舍：盲测反馈
json 白名单**不**加归因块——第三方 runner 无概率场约定，盲测侧三分类
本就不完整（no_prob 占满），加白名单只会传噪声；委员会完整 json 的
rows 已自然携带归因块（参考实现评测时三分类完整）。H7：harness/v0.6
指纹清单 + freeze_log 登记（见下「执行顺序与纪律」同步状态）。

## 任务 P1-3：难度阶梯公开探针集（扩展 canary 分册）

**为什么**：现 canary 仅 3 段（H2.4 intake 冒烟用），参赛者自测
分辨率太粗，无法量化"下一个改进目标"。H 方案 §4 明确允许专造
探针段；与 OM3 滚动盲测（新种子重造防背题）正交不冲突。

**做什么**：
1. `gen_probe_ladder.py`（§4.1B 造数脚本，委员会持有）：按已知
   难点分层专造——和弦规模 {2,3,4,5+} × 音区 {low,mid,high} ×
   长持续 {0.3s,2s,4s} × reattack 场景，每格 ≥3 段，合计 ~100 段。
2. 段名 `probe_ladder/*`，sha256 清单 `probe_ladder_manifest.json`
   （改动走 H7 变更流）；GT 与生成器公开（放 `tests/probe_ladder/`，
   非盲测可入 git）。
3. `eval_echo_gap --root` 可直接指向该目录（split_manifest 给
   dev_test-only 或专用 manifest）。

**验收**：全格段生成 + 清单登记 + 参考实现全格基线成绩公示
（参赛者对照的"已知最好"）。

**P1-3 结果**（2026-10-26 完成，freeze_log 2026-10-26 探针集条目）：
`tests/probe_ladder/gen_probe_ladder.py`（公开生成器，确定性
seed=20261026）——**32 格 × 3 段 = 96 段**：和弦规模 {2,3,4,5+}×音区
{low,mid,high}（36）/ 长持续 {0.3,2,4}s×音区（27）/ 同键 reattack×音区
（9）/ 和弦×根音长持续（18）/ 和弦内 reattack（6）。段集
`dataset/probe_ladder/`（wav 不入 git，可确定性重造），GT 公开副本
`tests/probe_ladder/gt/`，sha256 清单
`tests/probe_ladder/probe_ladder_manifest.json`（schema
probe_ladder/v1，改动走 H7）；`split_manifest --ratios 0 0 0 1` 全归
dev_test，`eval_echo_gap --root dataset/probe_ladder` 直接可评。格 ID
写入 meta.scenario → per_scenario 逐格出数。参考实现全格基线公示：
`tests/probe_ladder/baseline_chroma12b.json`（chroma12_b1，harness/v0.6）
——总体 on F1=0.605，阶梯分辨率符合设计：最弱格 cs_s3_low=0.177 /
cs_s4_low=0.164（和弦规模 × 低音区短板的量化刻度），长音格
0.89–1.0，reattack 格 0.70–0.81；归因块（v4）below_thr=140 /
late=26 / no_peak=62 指明改进优先级（峰幅度不足 > 结构无峰 > 迟到）。
健壮性补丁：主进程渲染后改用 `pool.terminate()` 强清场（不依赖可能卡死的
`join`）；首跑曾因 VST 实例释放偶发挂起使 `Pool.__exit__` 的 join 永不返回
→ 16 个 worker 孤儿进程驻留、其内 Pianoteq 引擎线程空转占满 CPU。worker
侧 `atexit` 保留正常退出路径的优雅停 VST。

## 任务 P1-4：E 表续编——参赛方消融结论入库

**做什么**：CR 文档附录 E 续编（本仓库拷贝先改，权威源同步——
首批已于 2026-10-26 同步；此后按「执行纪律」的内部迭代阶段规则
暂缓）：
- E9：CR5.3 锚错配（本文件 §0 重测表；产物
  `runs/bridge/scale12b_b1_s*/eval/<UTC>_*/echo_gap.json`）
- E10：B1 解码 off 维度无红利（`runs/bridge/chroma12_b1/calib_sweep/`，
  24 组合网格）
- E11：B2 dur 加权阴性（on 回退 0.051，McNemar p=2e-06）
- E12：C1 音区采样加权阴性（low +0.005 噪声内；低音占比先验 0.449）
- E13：真实使用分布（483 组：45% 和弦段/中位复音 1/mid 73%）
- 机制化：harness release 携带证据表；参赛方消融可申报入表
  （委员会复核后编 E 号）——阴性结果共享是委员会独有价值。

**P1-4 结果**（2026-10-26 完成）：E9–E13 已于二轮收官时编入 CR 附录
D 证据档案（上轮 `74fc576` 前后完成，本轮核对在位）。本轮新增机制化
两件（随 harness/v0.6 发布）：①harness release 携带证据表——
`harness_v0.6.json` 增 `evidence_table` 字段（CR 文档附录 D 指纹
md5=43c823021fb462476841f0a9000d7e81）；②参赛方消融申报入表条款写入
CR 附录 D（书面申报 + 委员会复核编 E 号，阴性结果同等收录，申报禁含
盲测资产、产物须可复算）。双库同步：CR 文档（含附录 D 全量 + §5.3
决议注记）权威源与本仓库拷贝 md5 一致——**已同步**（非同步包状态，
执行者有权威源写权限，直接落盘）。

## 任务 P2-5：chroma12v2 分布校准（与第二轮门槛收紧同步）

**为什么**：E13 显示合成分布与真实使用显著偏离；CR5.1 已预告
"第二轮起收紧"多音族门槛（provisional 0.35）——收紧应基于校准后
分布，否则参赛者针对合成分布优化、上线即落差。

**做什么**：v2 生成参数按 E13 校准（和弦规模以 2–4 音为主、复音
中位对齐、音区占比贴近真实，同时保留 F6 极端族）；`meta.json` 补
variant 标注（P0-1 方案 B 前置）；走 CR3 分布审计 + pack 登记 +
OM3 滚动刷新流程。**触发条件**：P0-1 决议完成 + 第二轮赛程确定。

**P2-5 结果**：（待填）

## 任务 P2-6：回归集纪律入参赛手册（低优先级）

**做什么**：把「固定回归集 + 同集对比」写成 OM 建议实践
（参考实现：`echo_replay_report.py --freeze/--frozen`，真实输入
回归集 `runs/echo_replay/freeze/`）；官方回归集即公开 dev_test
（OM2 已全公开），落差监控已有 OM6.2。增量小，随下一版运作手册
附带即可。

**P2-6 结果**：（待填）

## 执行顺序与纪律

- 顺序 **P0-1（决议）→ P0-2（口径增补）→ P1-3/P1-4（可并行）→
  P2-5/P2-6**。P0-1 是第二轮门槛收紧的前置阻塞项。
- 全部口径层改动（P0-2 schema v4、P1-3 探针登记、P0-1/P1-4 文档
  修订）走 **H7 版本发布**：golden/红线全绿（R7/R18/R19）+ 指纹
  重登记 + freeze_log + 规范 §5.2 变更流双方书面确认。
- 双库同步（**2026-10-26 起暂缓**）：委员会处于内部迭代阶段，本仓库
  `docs/` 即权威工作副本，修订只落本仓库即视为完成；对外发布（权威源
  `F:\ModelPK-chroma12v1\` 分发、harness 版本对参赛方发布）待专门
  发布流程建立后统一补执行。历史参照：P0-1/P1-4 首批修订已于
  2026-10-26 完成一次手动同步（md5 对账见 P0-1 结果），此后至发布
  流程建立前的仓库内修订不再要求即时同步。仓库内纪律不变：
  golden/红线测试、指纹登记、freeze_log 照常（R7/R18/R19/H7 的
  版本化要求仍适用，暂缓的只是跨库分发动作）。
- P0-1 的 E9 重测已完成（§0 表格），P0-2 的 golden 先行是下一步
  唯一代码工作。
