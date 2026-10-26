# chroma12 结构改造任务（v1，2026-10-26 落盘）

> 自包含任务文档：不看会话历史即可执行。角色 = **参赛方 §4.1B**
> （模型/监督结构改造——本轮全部改动在 `echo_loss.py`/目标构造/
> 解码消费层，不动 §4.1A 口径层文件）。
> 上位依据：AGENTS.md；证据链：`docs/PK_合规改造说明.md` §-2 批次
> 20–25、`docs/chroma12_委员会强化任务_v1.md`（E9–E13）。
>
> **前置依赖（未完成不得启动 S0）**：委员会任务 P0-2（eval schema
> v4 含 failure_attribution 三分类归因块）与 P1-3（难度阶梯探针集
> `tests/probe_ladder/`）已落地。完成一项回写本文「结果」小节并
> 单独 commit；结果无论阴阳一律续编 E 表（申报委员会复核）。

## 0. 起点事实快照（2026-10-26）

**参考模型**：`runs/bridge/chroma12_b1/best.pt`（seed 1234，早停
@ep128/best ep113，thr_note 0.97）。dev_test 354 段（v3 口径）：
on F1 **0.515**（CI 0.486–0.542）、Δt 9.7ms、vel MAE 15.4、
off F1 **0.181**（no_off 28.5%）、chord_full 0.27、reattack 0.39、
分层 low/mid/high = 0.441/0.640/0.570、逐族 F2 0.412 / F6 0.408。

**四路杠杆已证死（勿重试）**：
- B1 解码 off 网格 24 组合：现行配置即最优，off_rel 死旋钮（E10）
- B2 dur_over_w=3.0：on 回退 0.051、McNemar p=2e-06（E11）
- C1 low-w=2.0 采样加权：strata.low 仅 +0.005、mid/high 双回退（E12）
- 多种子方差 ±0.05、弱族 spread 0.069——弱族比较必须同 seed 配对（E 轮 A）

**监督信号现状**（`echo_loss.py::compute_loss`，五头）：
note/onset 逐帧 BCE（pos_weight 闭式自动）、dur/vel 仅起音格
smooth-L1、pedal 逐帧 BCE。**三个空白**：
1. **无 off 监督头**——off 全靠解码时 note 概率下降沿（`off_from=
   "edge"`，窄域实测 0.887）或 dur 回归派生（0.524）的副产品；
2. **无组级信号**——和弦同时性没有监督，逐帧逐键独立判决；
3. **无 reattack 特殊处理**——长音衰减尾的同键再起混在普通负例。

**改造方向依据**：E1/E2（和弦误报 78% 是长衰减同键再触发）、
E11/E12（间接路已证死）、B1 docstring（off 信号 0.02% 正样本率
陷阱）。

## 任务 S0：归因重读（半天，不改任何东西）

**为什么**：改造顺序由数据定，不由先验定（B2/C1 教训）。

**做什么**（前置 P0-2/P1-3 已就位）：
1. 参考模型 dev_test 全量 eval（v4）：
```powershell
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/chroma12_b1/best.pt --root dataset/chroma12
```
2. 读 `failure_attribution` 块：off/和弦漏检的 no_peak vs below_thr
   vs late 占比；reattack 对 precision 的侵蚀。
3. 难度阶梯基线（对照组，改造前必跑）：
```powershell
H:\Python\Python310\python.exe eval_echo_gap.py --root dataset/probe_ladder --ckpt runs/bridge/chroma12_b1/best.pt
```
4. 逐格成绩落 `runs/bridge/chroma12_b1/probe_ladder.json` 供 S1–S3 对照。

**决策门**：若 off 漏检 no_peak 主导 → S1 先行（默认）；若
below_thr 意外主导 → 先报委员会（与 B1 结论冲突，需复核）；若
reattack 侵蚀 > 和弦漏检 → S2 提前。

**S0 结果**（2026-10-26，不改模型；eval schema v4 / harness/v0.6）：

评测产物：
- chroma12 dev_test 全量：`runs/bridge/chroma12_b1/eval/20261026T052901Z_denoise_r1_pos_onrel0.6/echo_gap.json`（`eval/latest.json` 指此）
- 阶梯对照：`runs/bridge/chroma12_b1/eval/20261026T052939Z_probe_ladder_s0/echo_gap.json` → 逐格摘要 `runs/bridge/chroma12_b1/probe_ladder.json`（与 P1-3 `baseline_chroma12b.json` 总体/最弱格逐位同量级，确定性复现成立）
- 评测根实际为 `dataset/probe_ladder`（生成器/P1-3 口径）。本文命令写 `--root tests/probe_ladder` **与实现不符**（该目录只有 GT 副本，无 wav / split_manifest）——S0 按可评路径跑，命令未改文件。

主指标（与 §0 v3 快照一致，v4 新块如下）：

| 集 | n | on F1 (P/R) | off F1 | no_off | reattack | chord_r / full | FN / FP |
|---|---|---|---|---|---|---|---|
| chroma12 dev_test | 354 | 0.515 (0.479/0.612) | 0.181 | 1508/5288 (28.5%) | 0.390 | 0.548 / 0.260 | 1181 / 2919 |
| probe_ladder | 96 | 0.605 (0.549/0.720) | 0.154 | 376/960 (39.2%) | 0.487 | 0.572 / 0.266 | 228 / 612 |

A.11 漏检归因（**口径=漏检 GT on，attr_sum≡FN**；**不覆盖 off 漏检**）：

| 集 | below_thr | late | no_peak | 主导 |
|---|---|---|---|---|
| chroma12 | 672 (56.9%) | 138 (11.7%) | 371 (31.4%) | **below_thr** |
| probe | 140 (61.4%) | 26 (11.4%) | 62 (27.2%) | **below_thr** |

逐族（chroma12；attr=below/late/no_peak）：

| 族 | on F1 | P / R | off F1 | reattack | chord_full | FN/FP | attr |
|---|---|---|---|---|---|---|---|
| F1 | 0.803 | 0.762/0.891 | 0.194 | 0.115 | — | 28/84 | 18/4/6（below 64%） |
| F2 | 0.412 | **0.301**/0.678 | 0.226 | **0.881** | 0.346 | 184/**1012** | 100/31/53 |
| F3 | 0.629 | 0.555/0.738 | 0.343 | 0.441 | 0.000 | 225/525 | 61/58/106（**no_peak 47%**） |
| F4 | 0.713 | 0.795/0.684 | 0.295 | 0.082 | — | 160/97 | 37/10/113（**no_peak 71%**） |
| F5 | 0.552 | 0.509/0.642 | 0.215 | 0.357 | 0.362 | 200/418 | 154/19/27（below 77%） |
| F6 | 0.408 | 0.396/0.454 | 0.162 | 0.737 | **0.076** | 278/413 | 218/13/47（below 78%） |
| F7 | 0.000 | 静音全对 | — | — | — | 0/0 | 0 |
| F8 | 0.557 | 0.487/0.724 | **0.064** | 0.102 | — | 106/370 | 84/3/19 |

阶梯最弱格仍是和弦规模×低音区：`cs_s4_low` F1=0.164 / `cs_s3_low`=0.177（P 低至 0.12，reattack 格均>1）；长音格 hd_d20/d40 除 `hd_d20_high`=0.451 外 0.89–1.0；专用 reattack 格 ra_* 0.70–0.81（相对健康）；和弦内 reattack `cr_c4`=0.322。

**决策门（按字面 + 口径澄清，S1 未启动）**：
1. 文档写「off 漏检 no_peak vs below_thr」。A.11 **只分类 on 漏检**，off 无三分类——与决策门用词不一致。off 侧能报的只有 off F1=0.181、no_off=28.5%（全族均匀差，F8 最差）。
2. on 漏检 **below_thr 主导（57%/61%）** → 字面「先报委员会（与 B1 冲突）」。B1 证的是 **off 解码网格/off_rel**，below_thr 是 **on 峰 < thr_note=0.97**，不是同一旋钮；是否算「与 B1 冲突」请委员会裁定。below_thr 主导**不**等于该降阈值：全局 FP=2919>FN=1181，P=0.479，降 thr 会继续灌 FP。
3. 「reattack 侵蚀 > 和弦漏检 → S2 提前」：F2 精度瓶颈明确（P=0.301、FP=1012、reattack=0.881），但探针上**专用 ra 格并不弱**，最弱是 cs×low 与 `cr_c4`。不能把 S2 提前成第一优先。
4. 在委员会未改门之前的**条件排序**（不执行，仅记录）：S1 仍默认第一——依据是 off F1/no_off（A.11 管不到的空白），不是 no_peak 主导；然后 S2（打 F2 精度/假再触发），然后 S3（cs×low + F6 chord_full=0.076）。S1 验收包里「no_peak 占比应下降」也是 on 桶，close 头是 off 监督——验收信号需在 S1 开工前改成 off F1 / no_off，否则会测错头。

**阻塞 → 已裁定（委员会，2026-10-26，原始 json 已复核）**：
1. **below_thr 主导不算与 B1 冲突，解除挂起**——B1/E10 证死的是 off
   解码网格，below_thr 是 on 峰幅度 vs thr_note（不同头不同旋钮）；
   below_thr 集中 F5 77%/F6 78%（重叠音掩蔽）= 峰被压低的结构问题
   而非阈值校准错；FP 2919 > FN 1181 下降阈值不可行（执行者判断
   采纳）。below_thr 的解药 = S3 抬组内弱峰 + S2 压假再触发。
2. **文档修正立即生效**：`--root` 路径（已改上）、A.11 口径（只分类
   on 漏检，off 侧仅有 off F1/no_off）、S1 验收信号改 off F1/no_off。
3. **顺位裁定：S2 → S3 → S1 快筛连发**（推翻条件排序"S1 仍第一"）：
   FP 主导 + F2 reattack 0.881 → S2 最先（实现最轻）；below_thr 集中
   重叠音 → S3 直接对症；S1 挪后无信息损失（A.11 不覆盖 off，机制
   验证本就靠其消融自身的 off F1/no_off 前后对比），warm 快筛使
   顺位代价仅半天。每项快筛后按结果排金标准顺序。
4. **E14 批准入表**（诊断快照，原始 json 复核一致）。

## 任务 S1：off 专用监督头（1 天，**顺位第 3**——快筛随 S2/S3 后）

**为什么**：off F1 0.18、28% 音符无松手。间接路（note 下降沿/dur
派生）内部已优化到头且 B1/B2 证死；0.02% 正样本率下唯一教科书解
= 直接监督。

**做什么**：
1. 目标构造：GT 事件 → 每键每个发声段的**结束帧**为正标签
   （`gt_events` 已含 off 事件，`dataset_torch`/目标帧化处加
   `close` 通道）。
2. `echo_loss.compute_loss` 加 close 头损失：逐帧 BCE +
   pos_weight 闭式自动（同 note 口径），mask 课程沿用。
3. `model.py` 加第 6 头 `close`（Linear(d,88)，与 note 同形）；
   `model_cfg` 标记（旧 ckpt 无此头 → 加载兼容：缺头时 close
   概率置 None，解码回退 edge——**不破坏现有 ckpt 与 CR2 schema**，
   事件输出格式不变，仅解码内部来源可换）。
4. `frames_to_events` 增 `off_from="close"`（close 概率过阈值的
   帧为 off），与 edge 并存，decode_profile 不动默认值。
5. 训练（同 seed 配对，单变量）：
```powershell
H:\Python\Python310\python.exe train_bridge.py --root dataset/chroma12 --pack F:\packs\chroma12.pack --proxy runs/acoustic/chroma12_a1/best.pt --tag chroma12_b1-offh --seed 1234 --mask_min 1.0 --dur_over_w 1.0 --epochs 130 --patience 15
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/chroma12_b1-offh/best.pt --root dataset/chroma12
```
   长训用 WMI 分离进程（抗会话重启，判活看 last.pt mtime——
   `_chain_pipeline` 经验，脚本已删需重建）。

**验收包（固化 6 条，每项消融同款）**：
1. 单变量：除 close 头外与 b1 逐项相同；
2. dev_test v4 全量 eval + 归因块复算（**主信号 = off F1↑ / no_off↓**；
   A.11 不覆盖 off，off 的机制验证就靠本项前后对比）；
3. 配对 McNemar：`pk_stats.py <b1 eval json> <本臂 eval json>`，
   off 侧 p<0.05；
4. 守线：on F1 回退 ≤0.01；
5. 阶梯探针长音格（2s/4s 档）对比；
6. E 表续编号（阴/阳都记）。

**S1 结果**（2026-10-27，快筛档，**未过门（趋势未饱和，待委员会定
金标准）**，E17/E18）：

实现链全部落地并过单测：model 第 6 头 close（`model_cfg.close_head`
条件构造，**kwargs 透传，旧 ckpt 零破坏、strict 加载）、close 目标=
每发声段最后按住帧、pos_weight 闭式自动、`frames_to_events
off_from="close"`、denoise 收尾精修前向取 close 场、inference 无头
自动回退 edge、eval `--off-from close`。旧 ckpt+新代码回归：eval 前
2 段与基线逐位一致。

**第一轮 close（pw 自动→pw_clip 200 截断，E17）**：on F1 0.5372
（守线 ✓ vs cont30 0.5343）、**off F1 0.0347 / offR 0.030——未接通**。
诊断实证：close 概率场 p95=0.02、>0.5 帧仅 0.56%——close 正样本率
~0.02%（每音符 1 格），闭式 pos_weight≈5000 被 `pw_clip=200` 截断；
200 对 0.02% 级正样本不足（note 头正样本率 2–5% 才够用），正例概率
压不到 0.5。B1 docstring 的「off 0.02% 正样本率陷阱」在 pw_clip
参数上具体再现。

**修正轮 close5k（--close_pw 5000 绕 clip，E18）**：头学起来
（prob_close max=0.998、p99=0.73），但**过阈帧连片**（单段 840 帧
vs GT off 7 个——头把「正在衰减」整段拉高而非「结束倒数」定位尖
峰），取首个过阈帧会系统性提前 ~120 帧（off F1 0.033）。修复=解码
取帧规则改**发声段内 argmax**（段内 max<thr_close 则显式 no_off；
零训练成本，ckpt 直接复用）：off F1 **0.033→0.103**（3 倍）、offR
0.091，on F1 不变（argmax 只动 off）。

| 臂 | on F1 | off F1 | offR | 阶梯 overall F1 | 阶梯 off_f1 |
|---|---|---|---|---|---|
| cont30(edge) | 0.5343 | **0.1826** | 0.218 | 0.6396 | 0.189 |
| close(clip200) | 0.5372 | 0.0347 | 0.030 | — | — |
| close5k(首过阈) | 0.5298 | 0.0326 | 0.039 | 0.6213 | 0.009 |
| close5k+argmax | 0.5298 | **0.1031** | 0.091 | 0.6213 | 0.071 |

长音格专项（argmax）：hd_d20_high=0.530 / hd_d40_low=0.722 仍弱
（cont30 edge 口径长音格 0.89–1.0），hd_d03/mid 格 0.80–1.0 正常。

**判定：快筛未过门**（主指标 off F1 0.103 < 对照臂 edge 0.183）。
但机制部分成立且改善单调（0.035→0.033→0.103，每次修复都有明确归
因）：①close 头在 0.02% 正样本率下可学（pw 5000 + argmax 取帧）；
②on 全程守线（close 损失不伤主任务）；③「欠训练」混淆未排除——
close 头从零学仅 30ep warm（早停@ep14，主任务 val stale 先触发，
close 头还没收敛；协议预警过「close 头从零学，30ep 可能不够」）。
**请示委员会**：是否启动一次 fresh 130ep 金标准（~3.5h，close 头
充分收敛后 off F1 能否过 edge）？趋势未饱和但快筛门未过，按协议
不自行启动。E 表：E17（clip 截断缺陷）、E18（argmax 修复 + 快筛
未过门）。

评测产物：`runs/bridge/chroma12_b1-{close,close5k}/eval/<UTC>_s1_*/
echo_gap.json` + `*_probe_s1_*/` + `probe_ladder.json`；诊断脚本
`_t_close_diag*.py`（概率场/位置对齐，任务结束删）。

## 任务 S2：发声窗难负例加权（1 天，**顺位第 1**——S0 裁定：FP 主导 + F2 reattack 0.881，实现最轻先行）

**为什么**：reattack 0.39 同时污染和弦误报（E1/E2：78%）与幻觉。

**做什么**：
1. `echo_loss.compute_loss` 加权重项：GT 长音（持续 >
   `HELD_MIN_MS`=300ms）发声窗 (on+tol_on, off+tol_off] 内同键
   onset 负例 ×λ（消融 λ∈{2,5}，tag `chroma12_b1-reatt<λ>`）。
2. 训练/验收同 S1 验收包，主指标 reattack_rate↓ + precision↑，
   off/和弦格阶梯对照。

**S2 结果**（2026-10-26，快筛档，**阴性**，E15）：

三臂（warm 自 `chroma12_b1/best.pt` seed1234，77/77 继承，30ep
patience 8，lr 1e-4=默认×0.5，单变量=只差 `--reattack_w`；reatt2
早停@ep17/best ep9/thr0.97，cont30/reatt5 满 30ep/thr0.95）：

| 臂 | dev_test on F1 (P/R) | off F1 | reattack | chord_r / full | Δt | vel MAE | 阶梯 overall F1 |
|---|---|---|---|---|---|---|---|
| cont30 对照 | 0.5343 (0.4865/0.6503) | 0.1826 | 0.3606 | 0.611 / 0.324 | 8.8 | 19.9 | 0.6396 |
| reatt2 | 0.5365 (0.5075/0.6204) | 0.1837 | **0.3838↑** | 0.537 / 0.234 | 9.1 | 16.2 | 0.6274↓ |
| reatt5 | 0.5434 (0.5076/0.6433) | 0.1781 | 0.3600（持平） | 0.589 / 0.290 | 8.8 | 18.2 | 0.6402 |

配对 McNemar（354 段）：reatt5 vs cont30 —— pred_fp 55:59
p=0.779（FP 无显著变化）；**gt 156:106 p=0.0024（对照臂 GT 检出显著
更多，recall 侧实质性吃亏）**。reatt2 vs cont30 同型（fp 45:49
p=0.757）。F2 专项：P 0.339→0.321/0.326（不升反降），F2 reattack_rate
0.827→0.872/0.937（恶化）；阶梯 cs_s*_low 微幅混合（reatt2 在
s2/s3/s4_low +0.02~0.05，reatt5 混合），ra_* 格持平。

**判定：阴性。**主指标 reattack_rate 未降（reatt5 持平、reatt2 反升）、
F2 precision 未升、FP 池 McNemar 无显著变化——「发声窗难负例加权压
假再触发」的机制假设在 0.02%→1.6% 的难负例增强下**不成立**：加权让
模型在同键发声窗内更保守，代价是 recall（McNemar gt 侧显著），而非
消灭误触发源。E1/E2 的「和弦误报 78% 是长衰减同键再触发」描述的是
**误报的构成**，不是**样本加权能治的病因**——再触发的真正驱动在
note 头对「长音衰减尾概率回升」的建模结构（衰减尾的声学特征与弱
起音同分布），逐格 BCE 权重改变不了分布重叠。λ∈{2,5} 均未过门，
S2 关闭，金标准 fresh 不启动。

**副产品（重要，后续快筛归因必须扣除）**：对照臂 warm continue 30ep
自身 on F1 0.515→0.5343（+0.019）、reattack 0.390→0.361、阶梯
0.605→0.640——b1 的 evF1 选模点不是 dev_test 最优点，多训 30ep 有
系统性自然增益。**后续各臂的「提升」宣称必须以 cont30 为基线，不得
直接与 b1（ep113 best）比**。E 表：E14（S0 诊断快照，已申报）、
E15（本条，阴性）。

评测产物：`runs/bridge/chroma12_b1-{cont30,reatt2,reatt5}/eval/
<UTC>_denoise_r1_pos_onrel0.6/echo_gap.json` + `eval/<UTC>_probe_*/
echo_gap.json` + `probe_ladder.json`（32 格摘要脚本
`_task_probe_summary.py`，与 S0 产物 32 格 diff=0 逐位同构）。

## 任务 S3：和弦组召回辅助损失（1 天，**顺位第 2**——S0 裁定：below_thr 集中 F5/F6 重叠掩蔽，weakest-first 直接对症）

**为什么**：整和弦全对仅 0.27；逐帧独立 BCE 学不到"同时性"。

**做什么**：
1. GT 组构造：30ms 锚组窗（同 `pk_stats` A.7 口径）≥2 音成组。
2. 组级辅助损失（实现二选一，写进「结果」）：
   a. 组内 weakest-first：`-log(min_键 onset 概率)`（拉最弱音）；
   b. 组召回软计数：`-log(mean_键 onset 概率)`。
   权重 w_group 消融 {0.5, 1.0}，tag `chroma12_b1-grp<w>`。
3. 训练/验收同 S1 验收包，主指标 chord_recall/chord_full↑ +
   F2/F6 族，同 seed 配对。

**S3 结果**（2026-10-26，快筛档，**未过门（混合信号）**，E16）：

实现说明：组级辅助损失按文档「weakest-first：`-log(min_键 onset 概率)`」
实现为 **note 概率**（`chord_group_loss`，`index_reduce(amin)` 梯度只流
各组 argmin）——A.11 归因的 prob 场就是 note 概率（eval_echo_gap→
infer with_prob），below_thr = note 峰 < thr_note；onset 头不进解码
（起音由 note 上升沿派生）且已证学不出（0.02% 正样本率）。文档字面
「onset 概率」按口径校正执行，写进本节。

臂配置：grpw1（`--group_w 1.0`，warm 自 b1/best seed1234，77/77 继承，
30ep patience 8 lr 1e-4，早停@ep14/best ep6/thr0.98，组损失
grpL≈0.093/ep·4584 组正常运转；对照 = S2 的 cont30）：

| 指标 | cont30 | grpw1 | Δ |
|---|---|---|---|
| dev_test on F1 | 0.5343 | 0.5426 | +0.008 |
| chord_recall | 0.6106 | **0.6359** | +0.025 |
| chord_full_rate | 0.3242 | **0.3904** | **+0.066** |
| F2 (P/R) | 0.339/0.728 | 0.310/**0.854** | P↓ R↑F1 平 |
| F6 F1 | 0.4282 | **0.4527** | +0.025 |
| reattack | 0.3606 | 0.4813↑ | +0.121 |
| Δt | 8.8ms | 11.2ms | +2.4 |
| 阶梯 overall F1 | 0.6396 | 0.6251 | **-0.015** |

配对 McNemar（354 段）：gt 172:195 p=0.251、pred_fp 87:95 p=0.604
——**两侧均不显著**。归因：below_thr 55.2%→53.6%（微降）、no_peak
33.8%→36.4%（微升），方向性存在但未过显著门。

**判定：未过门。**组级指标确有正向移动（chord_full +0.066、F6
+0.025、F2 recall +0.126——weakest-first 在拉组内弱音这件事上
机制方向成立），但 ①McNemar 两侧 p>0.2 无显著；②阶梯 overall
-0.015（cs_s4_low 0.328→0.243 等弱格回退）；③reattack +0.121 与
Δt +2.4ms 回退（thr0.98 混杂不能完全排除，但按字面记回退）。
金标准 fresh 不启动；w_group=0.5 消融不再展开（方向信号弱于代价）。
若委员会认为 chord_full 信号值得追，建议换实现路径（组损失只作用于
被掩格子/组内对比排序），那是另一轮立项。E 表：E16（本条）。

评测产物：`runs/bridge/chroma12_b1-grpw1/eval/20261026T143637Z_*/
echo_gap.json` + `20261026T143647Z_probe_grpw1/` +
`probe_ladder.json`。

## Warm 短训协议（S1–S4 通用省时选项）

**前置工作（✅ 已完成，git 577bad0，2026-10-26）**：`train_bridge` 增
`--init <ckpt>`
——加载父 ckpt 的 state_dict **部分加载**（`strict=False`：新增头
如 close 缺权重则随机初始化，旧头全继承），lineage 记 warm 帧指向
父 ckpt（ckpt_meta v0.4 溯源栈原生支持，intake/盲测不歧视 warm 链）。
注意 628 行现状是"bridge 无 --init，从零起步"——本次扩展即移除该
限制，改动属 §4.1B。

**协议**（消融省 ~5h/项、3 seeds 省 ~6–8h）：
1. **快筛档**：`--init <对应 seed 臂 best.pt>` + 新头/新损失 +
   短训 N=30 ep（patience 8）+ **对照臂 = 同起点同 N ep 的
   continue 臂（无改动）**——对照不同协议，提升归因即被污染
   （等价于 B2 的"多训了几轮"混淆）；
2. **金标准档**：S1 至少一项跑 fresh 130 ep 完整对照——防止 warm
   短训系统性低估新头价值（close 头从零学，30 ep 可能不够）；S4
   换代候选必须 fresh；
3. **3 seeds 的省法**：warm 自**各自 seed** 的既有臂（b1→s1234、
   b1_s2345、b1_s3456）——种子多样性保留，每臂 ~1–1.5h vs 3–4h；
4. lr：warm 起点在最优点附近，建议降 lr（如 ×0.5）或对新头单独
   param group 大 lr——写进「结果」小节供复现。

**风险注记**：warm 短训结论只用于筛方向；凡进 E 表的显著宣称，
金标准档 fresh 复核后才可写"确定提升"。

## 任务 S4：组合 × 3 种子（~2 周）

**做什么**：
1. 存活改造叠加为一个新配置，跑 seed 1234/2345/3456（同命令换
   `--seed`/tag 后缀 `_s<seed>`；GPU 串行一臂一臂，WMI 分离进程）；
2. 三种子主指标 mean±CI（`pk_stats.bootstrap_ci`，R11）；
3. 与 b1 同 seed 配对 McNemar；弱族比较禁裸均值；
4. 阶梯探针逐格三种子对照；
5. `run_checks.ps1` 全绿。

**决策门**：3 种子 CI 不重叠地超过现参考 → 提名换代；否则回到
S1–S3 换下一候选。

**S4 结果**：（待填）

## 任务 S5：参考实现换代（半天流程 + 委员会节点）

**做什么**：
1. 新 ckpt 过 `pk_intake.py` 同通道自检（契约/decode 信封/canary）；
2. 提交委员会：盲测 → 榜单 → CR5.1 锚定表更新（P0-1 决议后为
   相对锚定，无 0.93 事故）；
3. 换代后 `echo_replay_report --frozen smoke_261026` 复跑真实输入
   回归集，确认线上场景无回退。

**S5 结果**：（待填）

## 执行顺序与纪律

- 顺序 **S0 → S1 → S2/S3（S0 定序）→ S4 → S5**；S1/S2/S3 每项
  独立成臂、互不嵌套（单变量纪律），只有通过决策门的改动才叠加。
- GPU：一臂一臂串行；单臂 ~3–4h（1347 步/ep × ~90 轮）；
  eval ~5min。长训一律 WMI 分离进程。
- 统计：p<0.05 才宣称显著；跨种子只认 mean±CI；弱族禁裸均值。
- 落盘：tag 命名 `chroma12_b1-<variant>(_s<seed>)?`（taglint 正则）；
  eval 产物版本化目录；本文件「结果」小节 + E 表续编。
- Python 一律 `H:\Python\Python310\python.exe`。
