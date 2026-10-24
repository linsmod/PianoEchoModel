# MODEL PK 委员会 · chroma12 harness 建设方案（v1.0）

- 发布：MODEL PK 委员会，2026-10-25
- 定位：**工程方案**——把《评比内容定义》（CR）与《运作模式建议》（OM）
  落成可执行的 harness（委员会权威评测实现），并处理本委员会的特殊
  现实：**PianoLLM 侧同时是委员会与参赛方之一**。
- 三个目标：
  1. **公平测量**：所有参赛方（含委员会成员的参赛身份）被同一份代码、
     同一台参考机、同一条通道评测；
  2. **流程兼容**：harness 组件与 v1.0 SOP 的 S0–S9 步一一对应，未来
     流程文件只是引用这些命令，不需要新发明环节；
  3. **标准输出**：经过我们检验的流程（v1.0 全部 P0 已落地、run_checks
     常绿、扩分布实验已走通完整链）通过 harness 版本化发布成为可被
     其他参赛方直接采纳的实施标准。
- 条款编号 **H#**。总原则（继承 CR10）：**"怎么做到"不限制；"如何被
  公平测量"全部进 harness。**

---

## 0. TL;DR

| # | 组件 | 一句话 |
|---|---|---|
| H1 | 三层架构 | 口径层（契约常量/指标）— 评测层（harness）— 实现层（参赛方，自由） |
| H2 | 提交准入 `pk_intake.py` | 结构/契约/接口一致性校验 + canary 探针段试跑 + intake 记录 |
| H3 | 盲测金库 vault | 盲测资产物理隔离（独立目录 + ACL + freeze_log），永不进参赛仓库 |
| H4 | 盲测评测 `pk_blind_eval.py` | 经 CR2 接口跑 runner，聚合-only 反馈（OM2），参考机延迟实测 |
| H5 | 榜单登记 `pk_registry.py` | 版本化榜单 json（族×指标矩阵 + vs 参考 McNemar），禁止覆盖 |
| H6 | 污染审计 `pk_audit.py` | 申报交叉核对 + 统计异常检测 + 参赛仓库盲测痕迹扫描 |
| H7 | 版本发布 | harness release = 指纹清单 + freeze_log；替代"双库 md5 同步拷贝"，参赛方 pin 版本 |

---

## 1. 三层架构与现有模块归位（H1）

**口径层（委员会权威，参赛方只读引用）**

| 模块 | 职责 | 现状 |
|---|---|---|
| `pk_contract.py` | 常量/指纹/check_hop_ms/decode_profile 读取/manifest | 已 stdlib-only（server 无 torch 可 import 的先例保持） |
| `pk_stats.py` | 指标唯一实现（附录 A v1.1，A.1–A.10）+ McNemar | 仅依赖 numpy |
| `tests/golden/` + 8 项红线测试 | 口径的逐位一致性与红线断言 | 已全绿；schema v3 指标增补时同步（R7 纪律） |
| `ckpt_meta.py` | ckpt 契约格式（preset/model_cfg/contract/gain_sig/thr_note） | 已落地 |
| `decode_profile.json`（委员会标准档） | 副榜标准解码（CR6） | 已落地 |

**评测层（harness 本体，委员会维护，新增见 §2）**

| 模块 | 职责 | 现状 |
|---|---|---|
| `split_manifest.py` | 切分单一权威 + R3 审计 | 已落地 |
| `packio.py` / `pack_stats.py` | pack 读写标准 + 分布审计（CR3 下限断言的取数源） | 已落地 |
| `eval_echo_gap.py` | dev_test 自评编排（schema v3） | 已落地（v3 增补待 CR4 实装） |
| `run_checks.ps1` | 一键检查（红线 + 指纹 + 审计） | 已全绿 |
| `pk_intake.py` 等 | 新增，见 §2 | 待建 |

**实现层（参赛方，完全自由）**：`model.py`、`train_*.py`、`dataset_torch.py`、
`stageA_loss.py`、`gen_*.py`（造数实现）、`inference.py` 内部实现、解码
内部实现（信封内）、外部数据选择（申报制）。harness 对这些只有接口要求。

**依赖纪律**：口径层与评测层保持 stdlib + numpy（加载参赛 runner 的
`pk_blind_eval.py` 除外——torch 只经 runner 进程边界进入）。

## 2. 新增 harness 组件（H2–H6）

### H2 提交准入 `pk_intake.py`（OM1/OM7，P0）

- 输入：submission 目录。校验：
  1. 结构完整（OM2 提交物清单）；
  2. 契约一致：ckpt×3 seeds 契约齐全、gain_sig == 当期冻结标定、hop 6ms、
     thr_note 存在且来自 calib（契约内声明选择规则，R14/R16）；
  3. decode 信封：申报 profile 因果性声明、前瞻 ≤ 上限、无 GT/段名访问
     声明（代码静态扫描关键字 + 运行时探针，见 4）；
  4. **canary 试跑**：对 3 个公开探针段（`tests/runner_canary/`）经 CR2
     接口实跑，校验 events 格式/取值域/延迟粗筛；
  5. data_manifest 可解析。
- 输出：intake 记录 json（委员会动作日志，版本化，不可覆盖）+ 通过/
  驳回清单。委员会成员的参赛提交走同一入口（OM7.3 dogfood）。

### H3 盲测金库 vault（OM2/OM7，P0）

- 位置：`F:\ModelPK-chroma12v1\_vault\`（独立于一切参赛仓库；访问控制；
  **永不进入任何 git**）。
- 内容：盲测 pack（b* 段）、GT、生成种子与参数、当期 names_md5、
  freeze_log.md（逐期 sha256 登记）。
- 盲测重造脚本只存在 vault 侧（OM3 按期新种子重造）；参赛侧任何仓库
  不得出现 b* 段名/盲测 pack 指纹——由 H6 扫描强制。
- 时序防火墙（OM7.2）：盲测窗口期 vault 只读；所有读写动作入 freeze_log。

### H4 盲测评测 `pk_blind_eval.py`（OM2/OM5，P0）

- 流程：intake 通过的 runner → 参考机离线环境 → 经 CR2 接口逐段喂数
  （评测器控制切分，不透出段边界之外信息）→ `pk_stats` 计算 schema v3
  → 延迟 p50/p95/max 实测入 json。
- **反馈裁剪**：输出两份——委员会侧完整 json（vault 归档）；参赛侧
  **聚合-only** json（逐族 mean ± CI + coverage + vs 参考差值；无逐段
  rows、无 worst、无 strata 细节，OM2）。
- 与 `eval_echo_gap.py` 的关系：共用 `pk_stats` 与 schema 组装代码，
  盲测版是"接口喂参 + 反馈裁剪"的包装，不复制指标实现（单一实现原则）。

### H5 榜单登记 `pk_registry.py`（OM4，P0）

- 输入：各提交的盲测聚合 json。输出：当期榜单 json（族 × 指标矩阵、
  vs 参考实现 McNemar（Holm）、门槛状态列、延迟列、达标族计数）。
- 版本化追加写（`leaderboard/<赛季>/`，禁止覆盖历史——继承 R6 纪律）；
  赛季快照冻结（OM3）。

### H6 污染审计 `pk_audit.py`（OM6/OM7，P0）

- 自动三查：
  1. **申报交叉核对**：data_manifest 段名 md5 / 音频 sha256 / pack
     sha256 与 vault 当期资产求交，必须为空；
  2. **参赛仓库扫描**：对参赛仓库工作区扫 b* 段名与盲测 pack 指纹
     （names_md5 对账）；
  3. **统计异常**：blind − dev_test 均值差 > 当期阈值、事件时刻精确
     重合率异常 → 复核标记（裁定走流程文件）。
- 抽查重训（OM6.3）的手工流程模板随 harness 附带。

### H7 版本发布机制（P0，"双库同源"的升级）

- **harness release** = 一次冻结：口径层+评测层全部文件的 md5/sha256
  清单 + 版本号（`harness/v0.x`）+ freeze_log 条目。
- 参赛方** pin 版本**：提交 manifest 声明 harness 版本指纹；委员会用
  当期冻结版评测。v1.0 的"双库 md5 同步拷贝"（维护两份相同文件）升级
  为"委员会单一发布源、参赛方引用"——消灭拷贝漂移，同时 py-asio-sse
  的采纳成本从"逐文件同步"降为"固定版本接线"。
- 赛季中变更走 v1.0 §5.2 变更流；版本号递增并全量重登记。

---

## 3. 双角色治理的工程强制（委员会 = 参赛方之一）

治理原则在《运作模式建议》OM7；此处是可验证的强制手段：

| 风险 | 工程强制 |
|---|---|
| 盲测泄漏给参赛身份 | vault 物理隔离（H3）+ 仓库扫描（H6）+ freeze_log 全动作留痕 |
| harness 被参赛利益改歪 | 口径层改动 = 版本发布（H7）+ 变更流（双方书面确认）；golden/红线测试是可执行的"标准护栏"，任何口径改动必须先过/先更新它们 |
| 自评口径漂移 | R7 golden 强制 + intake canary 试跑（H2.4）；dev_test 自评 json 仅作交叉核对，榜单一律以委员会侧输出为准 |
| 提交走后门 | 委员会成员参赛提交过同一 `pk_intake` 通道，intake 记录公开可查（OM7.3） |
| 参考实现偏袒 | 参考实现成绩公示 + 更换须 freeze_log（OM7.5）；门槛公式化（CR5 锚定机制），不随人 |
| 环境口径 | 盲测一律参考机 + env manifest（R17/R21），委员会与参赛同一台机器反而消除环境争议 |

**角色纪律（人的层面，入流程文件）**：委员会身份的动作（发布、vault
读写、评测执行）与参赛身份的动作（训练、提交）在 git/目录层面分开——
委员会动作落 `F:\ModelPK-chroma12v1\`，参赛动作落参赛仓库；同一天可以
既是委员会又是参赛者，但每一步落盘记录标明身份。

## 4. runner 接口与 canary（CR2 的实装配套，P0）

- 接口契约（内容定义 §4.1）落成 `runner_spec.md` + 参考适配器
  `runner_ref.py`（把 PianoLLM 的 `PianoInference` 包成 CR2 接口）——
  参考适配器同时是参赛方的对接样例与接口一致性测试的基准实现。
- canary 探针段：3 个公开段（单音/和弦/静音各一，来自 dev_test 或专造）
  + 期望事件**格式**校验（不校验数值——数值留给指标）+ 延迟粗筛。
- 声明式信封检查：申报 profile + 静态扫描（GT/段名/评测元数据关键词）；
  运行时探针（喂改过的假段名/假 GT，输出不应随之变化）。

## 5. PianoLLM 参赛侧改造清单（分阶段）

| 阶段 | 内容 | 产出 |
|---|---|---|
| **P0（现状已备）** | v1.0 全部 P0 落地、run_checks 常绿、扩分布实验走通完整链（造数→pack→切分→训练→校准→评测→McNemar） | 证据：git `faff98a`/`b28a623`、docs/乱按泛化升级计划_v1.md |
| **P1：口径收口** | pk_stats 增补 A.6–A.10 指标 + schema v3 + golden 同步；ckpt 契约增 harness 版本与 data_manifest 字段 | harness 指纹冻结 `harness/v0.1` |
| **P2：harness 主体** | `pk_intake` / `pk_blind_eval` / `pk_registry` / `pk_audit` / vault / runner_spec+canary | `harness/v0.2`，双角色治理生效 |
| **P3：试运行** | chroma12 数据集按 CR3 生成 + **dogfood 首轮**：乱按泛化升级计划的执行即 harness pilot（我们的提交走 intake 全链） | 首期榜单 json + freeze_log，流程验证证据 |

P2/P3 的具体工程在 PianoLLM 仓库以 pk_* 前缀脚本实现并登记 AGENTS.md
4.1（遵守落盘规则）。

## 6. 与 v1.0 SOP 的工程映射（流程兼容性）

| SOP 步 | harness 命令/资产 | 状态 |
|---|---|---|
| S0 冻结 | `harness release`（H7）+ 数据集登记 | P2 |
| S1 造数 | 委员会生成器（实现自由）+ `pack_stats` 分布审计 | 数据侧待 chroma12 生成；审计已有 |
| S2 切分 | `split_manifest`（已有）+ vault 盲测重造 | 前者已有，后者 P2 |
| S3/S4 训练/校准 | 参赛方自由；契约由 `ckpt_meta` 携带 | 已有 |
| S5 自评 | `eval_echo_gap`（dev_test 公开） | 已有（v3 增补 P1） |
| S6 交叉评估 | 保留 + golden 对角自检 | 已有 |
| S7 盲测 | `pk_intake` → `pk_blind_eval` → `pk_registry` | P2 |
| S8/S9 报告/归档 | 榜单 json + intake 记录 + freeze_log 版本化 | P2 |

未来流程文件 = SOP 时间表 + 签署仪式 + 争议仲裁，全部引用上表命令，
不新发明环节——这是"与流程直接兼容"的兑现方式。

## 7. 标准化输出战略（让检验过的流程成为实施标准）

1. **单一发布源**：标准不是文档叙述，而是 harness release（可执行 +
   指纹 + 红线测试）。文档（内容定义/运作模式）描述标准，harness 就是
   标准。
2. **dogfood 即验收**：我们每个赛季的参赛提交都走 intake/盲测全链，
   流程的每个痛点我们自己最先踩到、最先修——这是"经过检验"的持续
   证明，也是说服其他参赛方采纳的最强论据。
3. **证据回流**：每期 freeze_log + intake 记录 + 榜单 json 构成标准
   有效性的审计链（对内复盘、对外公示）。
4. **低采纳成本**：py-asio-sse 从"逐文件 md5 同步"迁到"pin harness
   版本"；接口（CR2 runner）与申报格式（decode/data_manifest）都是
   薄适配层。
5. **升级计划即 pilot**：`docs/乱按泛化升级计划_v1.md` 的执行（场景化
   造数 → 新训练 → 逐族评测）天然是 chroma12 harness 的首轮全链试运行，
   两者共用同一批脚本与口径——升级做完，标准也立起来了。

## 8. 风险与兜底

| 风险 | 兜底 |
|---|---|
| harness 自身 bug 影响全局 | golden + 红线测试是护栏；口径改动必须先过测试或先更新 golden（R7 纪律） |
| 单一维护方（委员会=我们）偏差 | 版本发布 + 变更流双方确认 + 互复核保留；关键改动邀请 py-asio-sse 复评 |
| 参赛池小、harness 投入产出失衡 | 组件全部薄壳（intake/audit 均为小时级脚本），复用 pk_stats/eval 现有实现，无新指标实现 |
| vault 管理失误（种子丢失/误删） | freeze_log 全 sha256 登记；盲测可按登记参数确定性重造（生成器确定性是既有纪律） |
| 双角色利益冲突争议 | §3 工程强制 + OM7 治理条款 + intake 记录公开；争议仲裁入流程文件 |
