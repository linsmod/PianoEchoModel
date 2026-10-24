# MODEL PK 委员会 · 下一版测试体系与规范（v1.0）

- 发布：MODEL PK 委员会技术顾问，2026-10-24
- 适用：**PianoLLM 与 py-asio-sse 双方**（同基线分叉，对称约束）
- 事实依据：本规范全部结论基于**中立目录克隆快照**（不基于双方工作区现场，不采信任何一方的转述）：
  - PianoLLM @ commit `66e3ca6`（Rename文案 [阶段B] 为 [ECHO模型]）
  - py-asio-sse @ commit `3b53f42`（对照实验报告）
  - 上轮对抗事实：`docs/scale12b_对照实验报告.md`（双方仓库各存一份）
- 效力约定：
  - **P0** = 下一轮 PK 前必须完成并验收，任一缺失当轮成绩**无效**；
  - **P1** = 应完成；未完成项须在报告中逐条列明原因；
  - **P2** = 加分项。
  - 验收方式：委员会抽查 + 对方交叉复评（签署于《评比评测报告模板》）。
- 编号约定：**G#**＝现状差距（第 1 章，附克隆快照内 file:line 证据）；**R#**＝对应要求（第 2 章）。
- 入库要求：双方各自将本文档拷贝为 `docs/PK_规范_v1.0.md`，并把文件 md5 记入当轮报告第 0 节，保证双方约束同源。

---

## 0. TL;DR —— 十条 P0

| # | 一句话 |
|---|---|
| 1 | 数据与代码分离：数据集 pack 以 **sha256 哈希契约**共享，生成器双库同源（R1） |
| 2 | 切分单一权威：train/val/calib/test 段名清单落盘，训练与评测都读它，废除三套定义（R2） |
| 3 | 归一化统计只许用 train+val 段计算，test/盲测段不得参与（已发现泄漏，R3） |
| 4 | 指标字典 + 统一 echo_gap JSON schema v2（双方字段已分叉，R6） |
| 5 | 金标准一致性测试：同一输入下双方评测器输出逐位一致，PK 前置门槛（R7） |
| 6 | 匹配容差等参数显式入 json 并线上/离线统一（现在是 100ms vs 50ms 两套，R8） |
| 7 | 汇总禁止静默丢段：None 计数与覆盖率必须显式（R9） |
| 8 | 运行清单 manifest（python/torch/CUDA/GPU/git SHA/args）随训练与评测落盘（R17） |
| 9 | 统计效力：test ≥100 段/≥800 事件、≥3 seeds、bootstrap 95% CI + McNemar；禁止单 seed 单值宣称超越（R11） |
| 10 | 交叉评估矩阵（权重×解码 2×2）强制 + 盲测集（哈希封存）定胜负（R10/R23） |

---

## 1. 现状核查摘要

### 1.1 值得肯定并固化的共有基建（下一版**保留并继续依赖**，不要重造）

| 设施 | 证据（PianoLLM 快照） | 说明 |
|---|---|---|
| ckpt 契约 | `ckpt_meta.py:121-153`（arch_sig/stats_md5/code md5/gain_sig/train_hparams） | 双方同构；这是很好的溯源底座，R1/R17 在其上扩展 |
| 训练日志 | `trainlog.py:59-67` tee 进 `runs/<stage>/<tag>/train.log` + 单实例锁 | 强制、带时间前缀 |
| pack 单写入口 | `packio.py:201-345` PackWriter（续传对账/双 flush/结构自检） | 掉电安全，历史上三套并存的教训已吸收 |
| norm 随 pack 走 | `packio.py:165-198` stamp_norm；`audio_grid.py:542-552` | 单一事实源，方向正确（但见 G1） |
| 渲染标定指纹 | `gain_config.py:102-117` sig()；train_bridge 加载代理硬校验 | 换 VST/改参数必须重标，已有机制 |
| 离线评测 | `eval_echo_gap.py` + `echo_bridge.py:394-493` `_gap`：逐段+汇总 json | 评测骨架可用，问题在口径与 schema（G3/G4/G5） |

### 1.2 差距清单（G1–G16）

| # | 问题 | 证据（file:line，两仓同源除非注明） | 影响 |
|---|---|---|---|
| G1 | **归一化统计含 test 段**：pack 构建对全部段（含落 test 的 p* 探针）累计 mean/std 嵌入 trailer | `audio_grid.py:481,499-500`（全段累计）→`:519-534`（整包统计）→`:545`（stamp）；切分发生在训练侧 `train_acoustic.py:79-85` | 泄漏（量级温和，但盲测制度下是硬伤：盲测段统计绝不能进训练口径） |
| G2 | **"test" 有三套定义**：① build_dataset 随机 80/10/10（`build_dataset.py:138-155`）；② pack 链按段名排序 90/5/5（`train_acoustic.py:79-85`）；③ eval 重新 glob wav 目录取排序尾部 N（`eval_echo_gap.py:72-78`） | eval 的 test 与训练切分的 test 不保证是同一批段；wav 目录与 pack 段集一旦不一致（补渲染/删段）即静默错位 |
| G3 | **离线评测容差 100ms、线上 50ms**，而对照报告与提交说明按"±50ms"叙述 | `eval_echo_gap.py:32`（`cfg={"tol_ms":100.0}`，两仓同）vs `echo_bridge.py:49`（`tol_ms=50.0`） | off F1=0.000、Δt 等叙事口径与代码不符；线上/离线数字不可互比 |
| G4 | **两侧 echo_gap JSON schema 已分叉**：PianoLLM mean 含 `off_dt_ms`、顶层含 rounds/commit/init；py 侧 mean 缺 `off_dt_ms`、json 无解码参数 | PianoLLM `eval_echo_gap.py:122-126` vs py `eval_echo_gap.py:125-130` | "指标理解漂移"已在野发生（上轮 off 指标不可见即同类） |
| G5 | **汇总对 None 静默跳过**：某段零匹配时 dt/vel/dur 从均值中消失，退化模型汇总数字反而好看 | `eval_echo_gap.py:108-110`（`m()` 跳 None，两仓同） | 汇总偏差不可见 |
| G6 | **无环境清单、无数据哈希**：python/torch/CUDA/GPU 不落盘；pack 无 sha256；py 侧 requirements.txt 仅 numpy | 全仓 grep `torch.__version__` 零命中；`requirements.txt`（py） | 可复现性靠 `pytorch.bat` 注释；pack 重生成后指纹校验照样通过 |
| G7 | **无确定性机制保证**：set_seed 只覆盖 random/numpy/torch/cuda，无 cudnn deterministic/benchmark | `train_acoustic.py:47-55`（两仓同）；grep cudnn 零命中 | "训练轨迹逐位一致"是观测事实不是机制保证 |
| G8 | **val 一鱼三吃**（PianoLLM）：同一 val 同时用于 9 阈值扫描 + best 选模 + 早停 | `train_bridge.py:656-746,766,776-782` | 阈值/选模过拟合 val；无独立校准集 |
| G9 | **py 现行链无阈值校准**：thr 固定 0.5，THR_SWEEP 不存在；设计文档承诺未兑现 | py 全仓 grep THR_SWEEP 零命中；`二阶段 PianoSoundLLM.md:169` | 交叉评估已证代价（对方权重过其链路 P 0.643） |
| G10 | **离线 CLI 阈值旁路**（PianoLLM）：`infer_stageB.py` CLI 默认 thr 0.5，不读 ckpt["thr_note"]；只有 PianoInference 跟随 | `infer_stageB.py:454-465` vs `inference.py:46-50,225-226` | 用 CLI 自评会绕过校准，数字系统性偏差 |
| G11 | **py 解码默认三套并存**：PianoInference 默认 (denoise,aux)、线上 echo_bridge (agg,zero)、离线 eval (agg,aux) | `inference.py:78-80` vs `echo_bridge.py:33-54` vs `eval_echo_gap.py:59-68` | 同一 ckpt 不同入口跑出不同口径；报告极易误记 |
| G12 | **无 CI/pytest/一键检查**；训练评测核心（aggregate_decode/denoise/eval 汇总）零单测；14+ 个 test 文件被自家文档标"可能过期"；`eval_acoustic_png.py:74,83` 引用已删除的 `ds.pairs`，按现行代码必崩 | PianoLLM AGENTS.md §4.2:192-198；两仓无 conftest/pytest.ini/.github | 回归靠人肉；腐化不可见 |
| G13 | **文档/常量漂移**：`ckpt_meta.py:37` `ECHO_HOP_MS=5.0`（两仓同）与训练强制 6ms（`train_acoustic.py:401/391`）冲突；INFRA.md 仍写 5ms；py README 无训练/测试流程章节 | — | hop 统一靠人守而非单一常量 |
| G14 | **数据生成器单边存在**：`gen_scale_dataset.py` 仅 PianoLLM 有；py 侧训练/评测直接用 `f:\PianoLLM\dataset\scale12b` | py 仓无 gen_scale*；py `docs/scale12b_对照实验报告.md:127-129` | 数据资产权属不清；对方盘符变化即断链 |
| G15 | **评测产物单份覆盖**：echo_gap.json 按 ckpt 目录单份，交叉评估互相覆盖（事故已发生） | PianoLLM `eval_echo_gap.py:120-127`；对照报告 §8 自述 | 历史结果丢失 |
| G16 | **选模指标与最终指标不同族**：train_bridge best 用 val 上的模拟事件 F1（pred 侧 vel/pedal 填零），eval_echo_gap 用真实音频端到端 `_gap` | `train_bridge.py:227-263` vs `echo_bridge.py:394-493` | 同一 ckpt 两个"F1"不可互换，报告须双口径声明 |

### 1.3 双方差异速览（上轮对照实验的延续）

| 维度 | PianoLLM @66e3ca6 | py-asio-sse @3b53f42 |
|---|---|---|
| 阈值校准 | THR_SWEEP 9 点，val 上扫，写 ckpt["thr_note"]（`train_bridge.py:68,763`） | 无（thr 固定 0.5） |
| off 来源 | note 下降沿 `off_from="edge"`（`infer_stageB.py:210-221`） | dur 头派生（agg 链）；上轮 off F1 0.000 |
| 迭代协议 | rounds=1 + commit=pos（红线已文档化，AGENTS.md §4.3-4） | rounds=6 + agg 聚合先验（`infer_stageB.py:192-274`） |
| 上轮成绩（各自最强链路，dev test 31 段） | on F1 0.970 / Δt 6.3ms / vel 2.6 / off 0.890 / 51ms | on F1 0.915 / Δt 6.1ms / vel 2.3 / off 0.000 / 111ms |
| 未落地的改进承诺 | —（hybrid 已落地于工作区，未在快照内） | edge-off、THR_SWEEP（写在报告清单，快照内无） |

> 注：双方工作区都在继续改进（py 侧快照后新增 `_t_hybrid.py` 等）。本规范约束的是**提交时点的快照**，以 R24 提交包的 git SHA 为准。

---

## 2. 增强测试要求

### 2.1 数据与切分

**R1（P0）数据契约与哈希——数据与代码分离**
- 数据集（pack + wav 目录 + events.jsonl）视为共享资产：委员会登记 `pack_sha256`、段数、生成命令、生成器 commit；任何一方不得在登记后重生成/改动 pack。
- `gen_scale_dataset.py` 双库同源：以 PianoLLM 现版为基线拷贝入 py 仓，双方 `md5` 必须一致（纳入 run_checks 校验）；生成种子与参数写入 pack trailer 的 meta。
- ckpt 契约新增 `pack_sha256`（现在只有 stats_md5/gain_sig，pack 重生成后校验照样通过，见 G6）。
- 验收：报告第 2 节能给出与委员会登记一致的 pack_sha256；run_checks 能发现两仓生成器 md5 漂移。

**R2（P0）切分单一权威**
- 新建 `split_manifest.json`（由独立脚本一次性生成、哈希封存）：显式列出 train / val / calib / dev_test 各段段名（探针 p* 恒归 dev_test，绝不进 train/val/calib）。
- 训练侧（`train_acoustic.py:79-85`、`train_bridge.py:102-107`）与评测侧（`eval_echo_gap.py:72-78`）**全部改为读取 manifest**；找不到或不一致直接报错退出。废除：按段名排序硬切、eval 重新 glob 取尾部。
- manifest 的 md5 记入 ckpt 契约与评测 json。
- 验收：任取一个 ckpt，能从契约反查出它训练时的 split manifest md5；eval 段集 == manifest.dev_test。

**R3（P0）归一化统计防泄漏（修 G1）**
- pack trailer 的 mean/std（及 mel/cqt 输入统计）只允许用 **train+val 段**计算；trailer meta 新增 `norm_scope` 字段（段数与段名 md5）供审计。
- 存量 scale12b.pack 用 `--stamp` 重打（范围收窄）；新数据集直接按新口径生成。
- 验收：`norm_scope` 存在且其段集与 manifest 的 train+val 交集为全集；盲测段绝不在其中。

**R4（P0，下一轮 PK 生效）数据扩量与分布**
- 现行 dev test 仅 31 段/约 172 事件，单次 F1 的 95% 置信半宽 ≈ 1.96·√(0.95·0.05/172) ≈ **±0.033**——0.9x 量级的两模型差异根本不可分辨。
- 下一版数据集（建议名 `scale25b`：C3–B5 两个八度）规模：总段 ≥1000；train ≥880 / val ≥60 / calib ≥20 / dev_test ≥60（其中探针 ≥30）；dev_test 事件总数 ≥800（半宽收窄到 ±0.015）。
- 分布扩展必含：8 档力度（现 4 档）、2 音和弦段、踏板（sustain）段、同音连击、跨八度跳进、纯静音段（防幻觉基线）。
- 验收：`pack_stats` 输出的事件数与分布直方图达到上述下限；生成参数分布写入数据集 README。

**R5（P1）探针体系版本化**
- 探针 ≥8 类，每类 ≥3 段：上行/下行音阶、同音连击、快速交替（颤音）、琶音、和弦、长音（≥2s）、力度极端（pp/ff）、跨八度跳进、静音、黑键连击（scale25b）。
- 探针清单（段名+类别）进 manifest 与数据集 README；评测报告须给**分类探针诊断表**（见模板第 7 节），不许只报总均值。

### 2.2 评测器与指标

**R6（P0）指标字典 + 统一 echo_gap JSON schema v2（修 G3/G4/G15）**
- 指标唯一权威定义见**附录 A**（匹配规则、公式、汇总口径），双方文档引用它，不再各自叙述。
- 评测输出 schema 统一为**附录 B** 的 v2：带 `schema: "echo_gap/v2"` 版本号；两侧字段完全一致（py 侧补 `off_dt_ms`、`no_off` 汇总与解码参数字段；PianoLLM 侧补 `tol_ms`、git rev、时间戳等）。
- 产物版本化：输出写 `runs/bridge/<tag>/eval/<UTC时间戳>_<decode标签>/echo_gap.json`，另维护 `latest.json` 指针；**禁止覆盖历史**（G15 事故不得重演）。
- 验收：双方对同一 ckpt 跑出的 json 除路径/时间戳外字段级一致；旧 json 无 schema 字段的视为无效存档。

**R7（P0）评测器金标准一致性测试（消灭"指标理解漂移"）**
- 构造 `tests/golden/`：固定的合成概率矩阵 + GT 事件（小 fixture，不依赖模型与 GPU）→ 双方各自评测器（`frames_to_events` + `_gap` + 汇总）跑出的指标必须与入库的期望值**逐位一致**（浮点用精确相等或 1e-12 容差并说明）。
- 期望值文件由委员会用参考实现生成后双库分发（md5 相同）；改动任何指标代码必须先更新 golden 并在报告第 0 节声明。
- 运行级校验：交叉评估矩阵的对角线自检——我用我的评测器跑对方(权重×解码)，结果须与对方自评 F1 差 ≤0.005，否则评测器不同源，当轮无效。
- 验收：`run_checks` 内含 golden 测试且绿；首轮 PK 报告附对角自检数字。

**R8（P0）匹配参数显式化并全链统一（修 G3）**
- `tol_on_ms` / `tol_off_ms` 显式参数化，**默认 50ms**（与线上一致），写入每份评测 json 的 `match` 字段。
- `echo_bridge` 线上默认、`eval_echo_gap` 离线默认、`metrics_stageA`（现 50ms）三者统一取自共享常量（见 R20）；报告叙述的容差必须与 json 记录一致。
- 如做容差敏感性分析（P1）：±25/50/100ms 三档全部入 json 附加块，主表只用 50ms。
- 验收：`eval_echo_gap.py` 中不再出现硬编码 100.0；报告的 off F1 与 json 的 match 字段可对账。

**R9（P0）覆盖率与禁止静默丢段（修 G5）**
- 汇总必须显式：`coverage.n_segments_eval / n_segments_skip / n_events_gt / n_events_pred / no_off_total`；任何指标在某段为 None 时计入 `null_cells` 计数并保留该段名列表。
- 零匹配段不再从均值中消失：dt/vel/dur 的汇总对这些段给 `n/a` 计数说明；`no_off` 率（no_off_total/n_events_pred）入汇总。
- 验收：构造一个全错 fixture 跑评测，json 的 coverage 能解释每个空值；`run_checks` 含此断言。

**R10（P0）交叉评估矩阵强制**
- 每轮报告必须含 2×2 矩阵：{我方权重, 对方权重} × {我方解码, 对方解码}，全部用**同一评测器、同一容差、同一 dev_test** 跑出。
- 目的：区分"权重差异"与"解码协议差异"（上轮对照实验已证明这是定位差异来源的唯一手段）。
- 验收：矩阵四格齐全且 json 可追溯；对角自检过 R7。

**R11（P0）统计效力与宣称规则（修单 seed 单值问题）**
- 每次提交：**≥3 个种子**（委员会统一指定，如 1234/2345/3456）独立训练，主表报 mean±std（逐 seed 明细入模板第 3 节）。
- 所有汇总指标附 **bootstrap 95% CI**（段级重采样 1000 次）。
- 胜负宣称须过 **McNemar 配对检验**（配对单元定义见附录 A.4，报不一致对数 b/c 与精确二项 p 值）；CI 重叠或 p≥0.05 只能写"平"。
- **禁止**：单 seed 单值宣称超越；用 dev test 宣称超越（dev test 只作开发参考，胜负以盲测为准，见 R23）；用 test/calib 调任何超参。
- 验收：报告第 5 节含 mean±std 与 CI；第 13 节签署含宣称检验记录。

**R12（P1）失败案例分析**
- 报告必须含 dev_test 上 F1 最差的 10 个段：每段给归因标签（漏起音/多起音/off 缺失/力度偏差/时值偏差/其它）与计数，以及一条改进假设。
- 归因标签字典进指标字典附录，双方标签可互比。

### 2.3 训练规范

**R13（P0）多种子与训练产物**
- 与 R11 呼应：`runs/<stage>/<tag>_s<seed>/` 目录结构，每目录含 `best.pt`、`last.pt`、`train.log`、`manifest.json`（R17）。
- 选模规则唯一且写入 manifest：early stop 与 best 均以 **val 事件级 F1（在 calib 阈值下）**为准（修 G16 的声明义务见 R14）。

**R14（P0）选模/校准 split 分离（修 G8）**
- 三个用途三个集合：**val**＝早停与 best 选模；**calib**＝阈值扫描（THR_SWEEP 或等效）；**dev_test**＝只读不调。
- PianoLLM：THR_SWEEP 从 val 迁到 calib（`train_bridge.py:651-746` 改读 calib split）；py 侧引入 THR_SWEEP 时直接落在 calib（R16）。
- 报告必须**双口径声明**：val 选模口径数字与端到端 eval_echo_gap 口径数字并排给出（修 G16），不许混写。

**R15（P1）确定性机制**
- 训练入口统一 `torch.backends.cudnn.deterministic=True`、`benchmark=False`（或 `torch.use_deterministic_algorithms(True, warn_only=True)` 并记录例外算子）。
- 新增 `test_determinism_smoke.py`：同一 tag 参数 2 epoch 跑两次，history 逐位一致才算过（把"逐位复现"从观测变成保证，修 G7）。

**R16（P0）阈值校准义务与旁路封堵（修 G9/G10）**
- py 侧：移植 THR_SWEEP 到 train_bridge，thr 写入 `ckpt["thr_note"]`，inference/eval 跟随——与对方同构。
- PianoLLM 侧：`infer_stageB.py` CLI 默认改为跟随 `ckpt["thr_note"]`（显式 `--thr` 才覆盖），消灭离线旁路。
- 任何形式的阈值（含 on_rel/off_rel/agg_win 等解码超参）只准在 **calib split** 上选，选择规则（网格+目标函数+平局规则）写入 ckpt 契约与报告第 4 节。
- 验收：双方用对方权重过自己链路，P/R 不得因缺校准崩塌（上轮 P 0.643 事故不得重现）；run_checks 含校准存在性断言。

**R17（P0）运行清单 manifest（修 G6）**
- 每次训练与评测自动落盘 `manifest.json`：`python/torch/cuda/cudnn/gpu/hostname/pip_freeze 关键包/git SHA(含 dirty 标志)/完整 args/数据指纹(pack_sha256、split_md5)/开始结束时间`。
- 评测 json（附录 B）内嵌同一套指纹；**缺指纹的评测结果视为无效**，不得进报告。
- requirements.txt 两侧补齐到真实依赖（torch、numpy 等具体版本）。

### 2.4 工程质量

**R18（P0）一键检查 `run_checks` + 修复腐化（修 G12）**
- 提供 `run_checks.ps1`（双仓同名同构）：跑全部单测 + 配置自检（生成器 md5、pk_contract md5、golden 测试、校准存在性、schema 版本），失败即非零退出；提交前必须全绿。
- 修复已知腐化：`eval_acoustic_png.py` 的 `ds.pairs` 引用（现必崩）；"可能过期"清单里的训练/评测相关测试（test_vst_config 等服务侧测试可维持人工档，但须在文档标注运行条件）。
- 训练/评测核心补单测：`aggregate_decode`、`window_aggregate`、`frames_to_events(off_from="edge")`、eval 汇总（None 处理）。

**R19（P0）红线回归测试化**
- 把上轮对照实验第 5 节红线固化为可执行测试（双方同名同构，进 run_checks）：
  1. `test_denoise_proto.py`（PianoLLM 已有，py 移植）：pos 不写负例、rounds=1 前向次数、aux 不写死可见 MIDI；
  2. `test_thr_calibration.py`：合成概率 fixture 上，0.5 直出 F1 必须劣于扫描阈值（守护 R16）；
  3. `test_f16_feature_parity.py`：由 py 侧 `_verify_parity.py` 改造为断言式测试，训练/推理特征口径一致；
  4. `test_hop_mismatch_raises.py`：hop 不一致必须报错退出；
  5. `test_packio_roundtrip.py`：写读往返 + 掉电对账（`.part` 截断恢复）；
  6. `test_gain_sig_mismatch.py`：标定不一致时加载必须 warning/拒绝；
  7. `test_eval_coverage.py`（R9 的全错 fixture）；
  8. `test_golden_parity.py`（R7）。

**R20（P1）共享契约常量与文档同步（修 G13）**
- 新建 `pk_contract.py`（双仓 md5 相同，run_checks 校验）：`HOP_MS`、`TOL_ON_MS/TOL_OFF_MS`、`SCHEMA_VERSION`、`SEEDS`、数据集规模下限等。`ckpt_meta.ECHO_HOP_MS=5.0` 之类的散落常量改为引用它。
- INFRA.md/README 与现行链路对齐（5ms→6ms、norm 只进 trailer、补 py 侧训练/测试流程章节——以 PianoLLM AGENTS.md §3.0 六步流程为底稿双库化）。

### 2.5 性能与线上口径

**R21（P0）延迟测量协议**
- 固定参考机（当前共享训练机），GPU 型号入 manifest；单流 batch=1；**先跑 10 段 warmup 丢弃**；对 dev_test 全量测每段墙钟，报 **p50/p95/max**；同时报整轮评测总时长。
- 禁止只报单次均值或 cherry-pick。胜负判定中延迟为门槛+平局裁定项（第 4 章），不进主指标。
- 验收：json `rows[*].ms` 齐全且 p50/p95 可由 rows 复算。

**R22（P0）解码配置单一来源（修 G11）**
- 解码参数（mode/rounds/commit/init/thr/on_rel/off_rel/agg_win/min_on/min_off/off_from）收敛为一份**命名 profile**（如 `decode_profile.json`），线上 echo_bridge、离线 eval、CLI 三处都从它读默认值；profile 全文嵌入评测 json 的 `decode` 字段。
- 验收：三个入口不改参数时行为逐位一致；报告第 5 节的 decode 字段与 profile 可对账。

### 2.6 盲测与提交

**R23（P0，PK 轮生效）盲测集**
- 委员会用未公开种子另造同分布盲测集（≥40 段，探针占 ≥1/3），段名清单与 GT 封存，公示 **manifest sha256** 与段数。
- 双方在截止时提交"提交包"（R24）；委员会用**统一评测器**（或双方通过 R7 一致性测试的各自评测器）在参考机上跑盲测，结果入报告第 13 节（委员会填写区）。
- 盲测段不得出现在任何训练/校准/选模流程中（R3 的 norm_scope 审计覆盖此点）。

**R24（P0）提交包规范**
- 每轮提交一个目录：
  ```
  submission_<队名>_<日期>/
    ckpt/            best.pt ×3 seeds（或委员会指定数量）+ 各自 manifest.json
    decode_profile.json
    echo_gap.json    （dev_test 自评，v2 schema，含全部指纹）
    report.md        （按《评比评测报告模板 v1.0》填写）
    code_sha.txt     （git rev-parse HEAD + git status --porcelain 摘要）
  ```
- 委员会按 code_sha 克隆复核；复核结果与自评不一致超过 R7 容差即判无效。

---

## 3. 训练与测试标准流程（SOP，双方统一）

每步标注【产出物】与【验收】。S0/S1/S2 由双方共同执行一次并封存；S3 起各队独立；S7 起委员会介入。

| 步 | 内容 | 产出物 | 验收 |
|---|---|---|---|
| S0 冻结 | 冻结数据集 pack、split manifest、pk_contract.py、评测器代码、decode profile；公示全部 md5/sha256 | `freeze_log.md`（委员会留档） | 哈希公示且双方记录一致 |
| S1 造数 | 按 R4/R5 生成新数据集（scale25b），生成命令+种子入库 | pack + wav + manifest | pack_sha256 登记；stats 达标（事件数/分布） |
| S2 切分 | 生成 split_manifest.json（R2），norm 按 R3 重打 | split_manifest.json + 新 trailer | norm_scope 审计通过 |
| S3 训练 | 3 seeds 独立训练声学代理 + 主模型（分段续训沿用现行 resume 语义） | `runs/.../s<seed>/`（ckpt+log+manifest） | manifest 齐全；R15 确定性测试绿 |
| S4 校准 | 在 calib split 扫 THR_SWEEP（及解码超参），写入 ckpt；选择规则入契约 | thr_note + 校准曲线 | R16 验收；py 侧首次具备 |
| S5 自评 | dev_test 全量 eval_echo_gap（v2 schema，统一容差 50ms，profile 直读） | echo_gap.json（时间戳目录） | coverage/schema/指纹齐全 |
| S6 交叉评估 | 2×2 矩阵（R10）+ 对角自检（R7） | 矩阵表 + 4 份 json | 与对方互评一致（≤0.005） |
| S7 盲测 | 双方交提交包（R24）→ 委员会跑盲测 | 盲测 json（委员会留档） | R23 流程完整 |
| S8 报告 | 按模板出报告，自评签署 | report.md | 模板第 0-12 节完整 |
| S9 归档 | runs + json + report + code_sha 入委员会档案；交叉复评签署 | 归档回执 | 对方复评无异议或异议入档 |

---

## 4. 胜负判定规则建议（委员会可调参，规则本身双方不得单方修改）

1. **有效性门槛**（任一不满足 → 当轮成绩无效，不判胜负）：P0 清单全部验收通过；金标准一致性绿；提交包完整；no_off_total = 0；延迟/环境指纹齐全。
2. **否决型门槛指标**（不达标 → 直接判负，无论主指标多高）：
   - off F1 < 0.80（上轮 0.000 对 0.890 已证明这是"可用/不可用"级差异）；
   - dur MAE > 100ms；
   - p50 推理延迟 > 100ms/段（防走回头路；现双方 51ms 与 111ms，若 py 不改 rounds 迭代将撞线）。
3. **主指标**：盲测集 on F1（3 seeds 平均，附 95% CI）。
4. **胜负判定**：主指标 CI 不重叠 **且** McNemar p<0.05 → 高者胜；否则进入平局裁定，依次比较 Δt → vel MAE → off F1 → p50 延迟；全部并列记平。
5. **禁止事项**：单 seed 宣称；dev test 宣称超越；混用容差口径；隐藏 no_off/coverage；在 dev_test/calib 上调参后不声明。

---

## 5. 分工与里程碑建议

**共同项（联合产出，双库 md5 同源）**：`pk_contract.py`、指标字典（附录 A）、schema v2（附录 B）、golden vectors、run_checks 骨架、scale25b 生成器双库化、盲测协议。

**PianoLLM 侧专项**：R3 norm 泄漏修复（重打 trailer）、R2 切分接入训练侧、R8 离线容差改 50ms、R16 CLI 阈值旁路封堵、`eval_acoustic_png.py` 腐化修复、INFRA.md 5ms 旧口径清理。

**py-asio-sse 侧专项**：R16 THR_SWEEP 移植（含写入 ckpt）、edge-off 解码选项（上轮清单遗留）、`_verify_parity.py` 测试化、R22 解码 profile 收敛、schema v2 补齐字段（off_dt_ms/no_off/decode 参数）、README 补训练/测试流程章节、生成器双库接收。

**里程碑**：
- T0+3 天：指标字典与 schema v2 评审通过（双方确认附录 A/B）；
- T0+7 天：P0 中检（R1/R2/R3/R6/R8/R9/R17 落地，run_checks 可跑）；
- T0+14 天：P0 全部验收（含 R7 golden、R19 红线测试、R16 双侧校准）；
- T0+21 天：scale25b 冻结 + 盲测集封存（S0–S2 完成）；
- T0+28 天：新体系首轮正式 PK（S3–S9）。

---

## 附录 A 指标字典（唯一权威口径）

### A.1 时间轴与单位
- hop 全链路统一 6ms（pk_contract.HOP_MS）；帧 i 的时刻 = i·hop。事件时间为帧索引×hop。
- 力度为 1–127 整数域；MAE 单位为 MIDI 力度单位；时长/时刻单位 ms。

### A.2 事件匹配
- **on 匹配**：预测 note_on 与 GT note_on，同 MIDI 键且 |Δt| ≤ tol_on_ms（默认 50ms）者可配；按 |Δt| 升序贪心配对，一对一，配过即占。
- **off 匹配**：同规则，tol_off_ms（默认 50ms），仅在已配对 on 的音上评估。
- 匹配在**段内**进行（跨段不配）。

### A.3 指标定义（对每段计算，再宏平均；事件微平均并列给出）
- precision = matched_on / pred_on；recall = matched_on / gt_on；F1 = 2PR/(P+R)。
- Δt = 匹配对 |pred_t − gt_t| 的均值（ms）。
- vel MAE = 匹配对 |pred_vel − gt_vel| 的均值。
- off F1 / off recall：off 侧同式；off Δt 同 Δt 式。
- dur MAE：仅取 on、off 均匹配的音，|（pred_off−pred_on）−（gt_off−gt_on）| 均值（ms）。
- no_off：预测起音但该键整窗无任何预测 off 的音数；no_off 率 = no_off_total / pred_total。
- 延迟：R21 协议下的 p50/p95/max（ms/段）。

### A.4 显著性检验
- **bootstrap 95% CI**：以段为重采样单元，有放回抽 1000 次，指标取每次重采样的宏平均，取 2.5/97.5 分位。
- **McNemar 配对**：对同一盲测/测试集，模型 A、B 在每个 GT 音符上的检出（1/0）构成配对；令 b=仅 A 检出、c=仅 B 检出，报 b、c 与精确二项双侧 p=2·P(X≥max(b,c)|n=b+c, p=0.5)。误报侧同理以预测音符为单元补一份。p<0.05 视为显著。
- 两个统计量都过才可宣称"超越"；只过一个写"弱优势"；都不过写"平"。

### A.5 汇总口径
- 主表＝宏平均（逐段算再平均，与现行一致）；附表＝事件微平均。两口径并排，差值 >0.01 时须在报告里解释（通常由段大小不均引起）。

---

## 附录 B echo_gap JSON schema v2

```json
{
  "schema": "echo_gap/v2",
  "created_at": "2026-11-05T08:30:00Z",
  "git": {"repo": "<队名>", "rev": "<40位SHA>", "dirty": false},
  "ckpt": {"path": "...", "sha256": "...", "stage": "bridge", "thr_note": 0.95,
            "gain_sig": "...", "hop_ms": 6.0, "contract_md5": "..."},
  "decode": {"mode": "denoise|agg|hybrid", "rounds": 1, "commit": "pos",
              "init": "zero|aux", "on_rel": 0.6, "off_rel": null,
              "off_from": "edge|dur", "agg_win": null,
              "min_on": 6, "min_off": 3, "profile_md5": "..."},
  "match": {"tol_on_ms": 50.0, "tol_off_ms": 50.0},
  "data": {"root": "...", "pack_sha256": "...", "split_md5": "...",
            "n_segments_gt": 60, "test_scope": "dev_test|blind"},
  "env": {"python": "3.10.7", "torch": "2.6.0+cu126", "cuda": "12.6",
           "gpu": "...", "hostname": "..."},
  "rows": [{"name": "m012", "pred_notes": 5, "gt_notes": 5, "matched": 5,
             "precision": 1.0, "recall": 1.0, "f1": 1.0, "dt_ms": 4.2,
             "vel_mae": 2.0, "off_matched": 4, "off_f1": 0.888,
             "off_recall": 0.8, "off_dt_ms": 18.0, "dur_mae_ms": 31.0,
             "no_off": 0, "clip": "0:05", "frames": 833, "ms": 47.1}],
  "mean": {"f1": 0.955, "precision": 0.96, "recall": 0.95, "dt_ms": 6.3,
            "vel_mae": 2.6, "ms": 50.2, "off_f1": 0.89, "off_recall": 0.87,
            "off_dt_ms": 21.3, "dur_mae_ms": 57.0, "no_off_rate": 0.0,
            "f1_ci95": [0.941, 0.967], "dt_ms_ci95": [5.1, 7.8]},
  "micro": {"f1": 0.958, "precision": 0.962, "recall": 0.954},
  "coverage": {"n_segments_eval": 60, "n_segments_skip": 0,
                "n_events_gt": 812, "n_events_pred": 798,
                "no_off_total": 0, "null_cells": {}},
  "mcnemar": {"b_only_self": 21, "c_only_other": 57, "p": 0.0002}
}
```
（字段缺省值必须显式 null；新增字段必须升版本号 schema/v3 并双库同步。）

---

## 附录 C 验收 checklist（委员会与交叉复评共用）

| 项 | 要求 | 通过条件 |
|---|---|---|
| C1 | R1 数据契约 | pack_sha256 与登记一致；生成器双库 md5 同 |
| C2 | R2 切分 | 训练/评测均读 manifest；三套旧定义代码已删 |
| C3 | R3 norm 泄漏 | norm_scope 审计通过；盲测段不在统计集 |
| C4 | R6/R9 schema 与覆盖率 | json v2 字段齐；全错 fixture 测试绿 |
| C5 | R7 金标准 | golden 测试绿；对角自检差 ≤0.005 |
| C6 | R8 容差 | 无硬编码 100ms；match 字段与叙述一致 |
| C7 | R11 统计 | 3 seeds + CI + McNemar 齐全 |
| C8 | R14 校准分离 | calib split 存在且被 THR_SWEEP 使用 |
| C9 | R16 阈值 | 双方 ckpt 均带 thr_note；交叉换权重不崩 |
| C10 | R17 manifest | 训练/评测 manifest 齐全 |
| C11 | R18/R19 | run_checks 全绿（含 8 项红线测试） |
| C12 | R21/R22 | 延迟 p50/p95 可复算；decode profile 三入口一致 |
| C13 | R23/R24 | 盲测由委员会执行；提交包完整 |

（签署栏见《评比评测报告模板 v1.0》第 13 节。）
