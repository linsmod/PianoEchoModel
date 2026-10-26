# chroma12 第二轮迭代任务（v1，2026-10-25 落盘）

> 自包含任务文档：不看会话历史即可执行。上位依据：AGENTS.md（操作
> 规则/命令/纪律）、docs/PK_合规改造说明.md §-2（第一轮全记录）。
> 完成一项就回写合规说明 §-2 续编号（当前到 21），并把结论表贴回本文
> 对应任务的「结果」小节。

## 0. 起点事实快照（2026-10-25 收盘）

**数据**（已登记，R1 禁重生成）：
- `dataset/chroma12`：2752 段八族（F1–F8），覆盖审计全项 PASS
- pack：`F:\packs\chroma12.pack` sha256
  `9b7ad94598506188fabaca3dca20ce7263526cb4ab9a6351dcbbde60a5578b9f`
- split_manifest md5 `3b7523dd…`（train 2169 / val 127 / calib 102 /
  dev_test 354；f8 诊断族全在 dev_test）；norm_scope 2296 = train+val
- F3 扫奏已修为 onset 步进口径（p50=0.055s）；F8 不进 train（CR8）

**模型**：
- `chroma12_a1`（声学代理）：暖启自 scale12h_a4，80ep，best val wMAE
  **3.89dB**（契约 lineage：warm→legacy 两帧）
- `chroma12_b1`（主模型）：seed 1234，mask_min 1.0 / dur_over_w 1.0，
  早停 @ep128、**best ep113**、thr_note 0.97；lineage 4 帧连续
  （legacy→10 / 11→40 / 41→80 / 81→113）

**三轮自评轨迹**（dev_test 354 段，v3 schema，eval 目录
`runs/bridge/chroma12_b1/eval/{20261025T045037Z,061613Z,075654Z}_…`）：

| 指标 | ep40 | ep80 | ep113 终态 |
|---|---|---|---|
| on F1 | 0.435 | 0.498 | **0.515** |
| F1 mono | 0.695 | 0.781 | **0.803** |
| F2/F3/F4/F5/F6 | .319/.495/.674/.471/.355 | .376/.582/.691/.555/.401 | .412/.629/.713/.552/.408 |
| 分层 low/mid/high | .354/.555/.424 | .425/.604/.513 | **.441**/.640/.570 |
| off F1 | 0.174 | 0.169 | **0.181** |
| off recall / no_off | .216 / 41% | .204 / 34% | .219 / 28.5% |
| reattack / F7 幻觉 | .457 / 0.0 | .398 / 0.0 | .390 / **0.0** |

McNemar 链：ep40→80 b=216/c=356 **p≈0**（显著）；ep80→113 b=254/c=244
**p=0.69**（噪声内）→ **欠训红利吃尽，剩余差距是结构性的**。

**速率参考**：b1 ~110s/ep（1347 步/ep）；a1 ~49s/ep；全量 eval ~5min。

**harness**：v0.5（冻结于 a782c66，freeze_log 五版连续）。

## 0.5 交接快照（2026-10-26 收官更新，任务全链完成）

- **任务 A/B/C 全部收官**：A 多种子方差刻画（批次 23：锚 0.93 不可达
  定论，排序 3456≈1234>2345）、B1 解码扫描（22：现行配置即最优）、
  B2 dur 加权（24：阴性，杠杆废弃）、C1 loww2 采样加权（25：阴性，
  C2 不启动）——四路杠杆全部排除，剩余差距（F1 mono 0.788 vs 锚
  0.93 差 0.142 / off F1 ~0.18 / low 0.441 垫底）均为**结构性**，
  立项二轮评审（off 专用监督口径/close 事件头、低音数据侧偏置、
  锚可达性重估）。
- 迭代产物：`runs/bridge/chroma12_b1{,_s2345,_s3456,-dow3,-loww2}`
  各含 dev_test 354 段全量 v3 eval（latest.json 指向终态）；B1 另有
  `runs/bridge/chroma12_b1/calib_sweep/` 24 组网格产物。
- 管线脚本（`_chain_pipeline.py`/`_chain_c1.py`/`_launch_*.ps1`/
  `_seed_ci.py`/`_sweep_off_decode.py`）已按 §1.4 处置删除；三种子
  表与 McNemar 数字已固化进「A 结果」与合规说明。
- 从零接手：读本文件 §0 起点快照 + 合规说明 §-2 批次 20–25 即可
  还原全部结论与证据路径；下划线遗留脚本（_diag_*/_curate_*/等）
  属更早轮次，另行处置。

## 任务 A：多种子方差刻画（先做，~6h GPU）

**为什么**：R11 正式宣称须 ≥3 seeds；当前全部结论是单种子；scale12h
历史教训（20ep/patience8 三种子 0.70–0.93 大方差）说明方差本身是结论。
另外 0.93 不回退锚（源自 scale12 窄域基线）在 chroma12 全音域 F1 族上
的可达性，需要三种子均值±CI 才能定量回答。

**做什么**：现有 chroma12_b1 即 seed 1234 臂（train_bridge --seed 默认
1234，tag 无后缀）；补 s2345/s3456 两臂：

```powershell
H:\Python\Python310\python.exe train_bridge.py --root dataset/chroma12 --pack F:\packs\chroma12.pack --proxy runs/acoustic/chroma12_a1/best.pt --tag chroma12_b1_s2345 --seed 2345 --mask_min 1.0 --dur_over_w 1.0 --epochs 130 --patience 15
# 同样跑 --tag chroma12_b1_s3456 --seed 3456
# 评估（每臂完成后）：
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/chroma12_b1_s2345/best.pt --root dataset/chroma12
```

注意：一臂训完再起下一臂（GPU 独占）；中断用 `--resume`（--epochs 是
绝对值，续训给 上段结束轮数+本段轮数）。

**产出/验收**：
- 3 份 v3 eval json（tag 正规带 _s 后缀）；
- 逐族 + 主指标三种子 mean±CI 表（bootstrap，`pk_stats.bootstrap_ci`
  以段为单元）落本文档「A 结果」与合规说明；
- 回答：F1 mono 三种子均值 vs 0.93 锚的差距及其 CI；chaos/chord 族的
  方差是否吞掉族间差异（影响后续实验的显著性判读）。

**A 结果**（2026-10-26 完成，3 seeds × dev_test 354 段，详见合规说明 §-2 批次 23）：

- 训练动态种子间差异大：best ep 分别 **113（早停@128）/ 61（早停@76）/
  123（跑满 130 cap）**，best val evF1 0.461/0.421/0.463。
- 主表（seed 1234 / 2345 / 3456 → 三种子均值；每臂段级 bootstrap 95% CI
  半宽 ~±0.03，全表见 `_seed_ci.py` 输出，产物 eval json 三份）：

| 指标 | s1234 | s2345 | s3456 | mean |
|---|---|---|---|---|
| on F1 | 0.515 | 0.482 | 0.528 | **0.508** |
| F1 mono | 0.803 | 0.764 | 0.797 | **0.788** |
| off F1 | 0.181 | 0.181 | 0.193 | 0.185 |
| off recall | 0.219 | 0.221 | 0.229 | 0.223 |
| dur MAE ms | 226 | 300 | 220 | 248 |
| strata low | 0.441 | 0.417 | 0.474 | **0.444** |
| strata mid / high | .640/.570 | .596/.476 | .635/.587 | .624/.544 |

- **F1 mono 三种子均值 0.788 vs 0.93 锚：差 0.142，锚在当前结构下不可达**
  （最强单种子 0.797 也差 0.133，远超 CI 半宽 → 是均值问题不是方差问题；
  差距定性与 ep80→113 McNemar p=0.69 的"结构性"结论一致）。
- 配对 McNemar（GT 检出侧）：1234>2345 **p=0.0016**；3456>2345
  **p=1e-06**；1234≈3456 p=0.097 → 排序 **3456≈1234>2345**，on F1
  种子极差 ~0.05——单种子结论的漂移幅度就是它。
- **方差是否吞掉族间差异**：F2 种子 spread 0.069 大于 F2 与 F6 均值差
  （0.395 vs 0.399，不可分）；但强族（F1 0.788 / F4 0.731）与弱族差距
  >> spread，稳固。→ **后续消融判读必须同 seed 配对 McNemar**（弱族间
  裸均值比较无意义）。
- off F1 三种子 0.181/0.181/0.193 极稳 + 低音区三种子垫底稳定 →
  off 短板、低音短板均跨种子复现，B2/C 打击目标正确。

## 任务 B：off 侧结构短板（~2h 便宜实验 + ~3h 训练消融）

**证据**：off F1 三轮 0.174/0.169/0.181 持平（与 epoch 无关）；off
recall 0.219；no_off 28.5%；dur MAE 226ms。on 侧 0.515 vs off 0.181
严重失衡。off_from=edge 已是历史最优（vs dur 派生 0.89 vs 0.52），
但那是 scale12 窄域结论，宽域下未复查。

**B1 解码侧扫描（先做，零训练成本）**：off 判决相关超参在
decode_profile.json（off_rel/min_off/agg_win/off_from）。纪律：扫描
必须在 **calib split**（R14），dev_test 只读——eval_echo_gap 目前只跑
dev_test，需先给它加 `--split` 参数（实现层小改：dev_test_wavs 读
manifest 指定 split；默认仍 dev_test）。然后网格扫 off_rel
{0, 0.3, 0.5, 0.7} × min_off {3, 6, 12} × off_from {edge, dur}，
选 off F1 最优组合，写回 decode_profile.json（口径层文件，改动须
harness 升版 + run_checks 全绿 + 双库记录）。
```powershell
# 加完 --split 后：
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/chroma12_b1/best.pt --root dataset/chroma12 --split calib --off-rel 0.5 --label calib_offrel05
```

**B2 训练侧消融**：dur 头监督加权（现 dur_over_w=1.0）：
```powershell
H:\Python\Python310\python.exe train_bridge.py --root dataset/chroma12 --pack F:\packs\chroma12.pack --proxy runs/acoustic/chroma12_a1/best.pt --tag chroma12_b1-dow3 --dur_over_w 3.0 --mask_min 1.0 --epochs 130 --patience 15
```
（variant 命名合规：AGENTS §8；参数自动进 manifest。）

**产出/验收**：off F1 / off recall / no_off 提升且 dev_test 上与
chroma12_b1 配对 McNemar p<0.05，同时 on F1 回退 ≤0.01（A.5 纪律）；
获胜配置写回 decode_profile（若属口径改动走升版）。

**B 结果**：

**B1 已完成（2026-10-25，详见合规说明 §-2 批次 22）**：
- 前置小改（git 1e1c4b3）：eval_echo_gap 加 `--split`/`--min-off`/
  `--off-from` 覆盖项（默认行为逐位不变，run_checks 全绿）；顺带修复
  `off_from` 从未接进 PianoInference 的隐性断点（此前靠函数默认值巧合一致）。
- 24 组合网格（chroma12_b1/best.pt，calib 102 段，产物
  `runs/bridge/chroma12_b1/calib_sweep/`）：

| 配置（off_rel/min_off/off_from） | off F1 | off recall | no_off |
|---|---|---|---|
| **0/3/edge（现行）** | **0.2211** | 0.2505 | 0.350 |
| 0/6/edge | 0.1997 | 0.2111 | 0.367 |
| 0/12/edge | 0.2051 | 0.2089 | 0.366 |
| 0/3/dur | 0.1494 | 0.1693 | 0.350 |
| 0/12/dur | 0.1419 | 0.1434 | 0.369 |

- **off_rel 维度全网格逐位不变（死旋钮）**：显式 off 回溯是
  frames_to_events 的 `elif` 备用口径，仅 on_rel≤0 时激活；现行
  on_rel=0.6 下 off 走时长守恒平移，off_rel 不可达（设计使然非 bug）。
- **结论**：现行配置即网格最优，**解码侧无红利，off 短板结构性**；
  decode_profile 无写回（无口径改动、不升版），杠杆移至 B2 训练侧。

**B2 已完成（2026-10-26，阴性结果，详见合规说明 §-2 批次 24）**：
- `chroma12_b1-dow3`（dur_over_w=3.0，同 seed 1234 与 b1 配对控制变量）：
  早停 @ep110、best ep95（val evF1 0.391）。
- dev_test：on F1 **0.464**（b1 0.515，回退 0.051，超 0.01 守线 5 倍）、
  off F1 0.183（0.181，+0.002 无意义）、off recall 0.225（+0.006）、
  dur MAE 242ms（226ms 反而更差）、strata.low 0.380（0.441 更差）。
- 配对 McNemar（vs b1）：GT 检出 b=379/c=258 **p=2e-06**——dow3 显著
  少检出；FP 侧 p=0.064。
- **验收判定：全项不通过**（off 无提升、on 大回退）。dur 头单边罚 ×3
  挤压 note 头学习、换不来 off 收益，此杠杆废弃。
- **任务 B 总结论：off 短板经解码侧（B1）与训练侧 dur 加权（B2）两路
  均未撬动，确认更深结构性**（off 信号在 note 下降沿里本身稀疏——
  0.02% 正样本率陷阱，见 infer_stageB docstring）。下一轮候选：off
  专用监督口径（如 note_off 帧头/持续头）或显式 close 事件头，属
  模型结构改动，超出本轮迭代范围，建议立项二轮评审。

## 任务 C：低音区补强（视 B 后余量，~3h）

**证据**：分层 low 0.441 垫底（mid 0.640 / high 0.570）；乱按计划 E4
的低音区缺口在全音域分布下复现。

**C1 采样加权（首选，不动 pack）**：BridgeDataset 的采样概率按段的
低音区音符占比加权（low ×2~3）——WeightedRandomSampler 按段 meta 的
seq 统计；实现层改动，消融 tag `chroma12_b1-loww2`。
**C2 数据侧（最后手段）**：低音区偏置新增段——pack 已登记禁重生成，
只能升数据集版本 chroma12v2（重新走 造数→审计→pack→登记 全链），
成本高，仅当 C1 无效且 low 差距阻塞门槛时启动。

**产出/验收**：strata.low 显著提升（配对 McNemar 或 CI 不重叠），
总体 on F1 不降。

**C 结果**（2026-10-26 收官，阴性结果，详见合规说明 §-2 批次 25）：

- `chroma12_b1-loww2`（--low-w 2.0，同 seed 1234 配对）：早停 @ep89、
  best ep74（val evF1 0.428）。
- dev_test vs b1：

| 指标 | b1（基线） | loww2 | 判定 |
|---|---|---|---|
| strata.low | 0.441 | 0.447 | +0.005 噪声内，无显著提升 ❌ |
| strata.mid / high | 0.640 / 0.570 | 0.586 / 0.467 | 双回退（份额被挤占）❌ |
| on F1 | 0.515 | 0.486 | **回退 0.029，守线 3 倍** ❌ |
| off F1 / no_off | 0.181 / 28.5% | 0.168 / 34.4% | 均更差 ❌ |

- 配对 McNemar（354 段全配对）：GT 检出 b=309/c=281 **p=0.266**
  （检出总量无显著差）、FP 侧 p=0.493。
- **验收判定：全项不通过**。§0.5 先验警示验证成立：训练段低音起音
  占比 0.449 已达均值，低音短板非采样稀缺所致，采样加权无效。
- **C2 不启动**：条件「C1 无效 且 low 差距阻塞门槛」仅满足前者——
  门槛阻塞主因是整体结构（批次 23：F1 mono 0.788 vs 锚 0.93，均值
  问题），low 单独不阻塞。低音补强并入二轮立项评审。

**任务 A/B/C 全部收官（2026-10-26）**：A 多种子（批次 23）、B1 解码
扫描（22）、B2 dur 加权（24）、C1 采样加权（25）——四路杠杆全部
排除，剩余差距（F1 mono 差锚 0.142 / off 短板 / low 0.441 垫底）均
为结构性，需 off 专用监督口径、close 事件头、低音数据侧偏置等
模型/监督结构改造，立项二轮评审。

## 执行顺序与通用纪律

- 顺序 **A → B1 → B2 → C**：A 定方差地基（B/C 的显著性判读都靠它）；
  B1 零成本先榨解码红利；B2/C 各为单变量消融。
- 统计宣称：配对比较一律 `pk_stats.py a.json b.json`（McNemar），宣称
  显著须 p<0.05；三种子宣称须 mean±CI（R11/CR9）。
- tag 命名：`chroma12_b1_s<seed>` / `chroma12_b1-<variant>`（§8 正则
  强制）；variant 参数写进 run manifest。
- 机器共享：单训练进程放量（GPU 一臂一臂跑），不并行多臂；长训分段
  `--resume`。
- 每步后 `run_checks.ps1` 全绿再提交；口径层文件（pk_* / decode_profile
  / split_manifest）任何改动 = harness 升版 + freeze_log（H7）。
- Python：`H:\Python\Python310\python.exe`；训练日志/契约/lineage 自动
  落 run 目录（ckpt 单拷走也答得上来历）。
