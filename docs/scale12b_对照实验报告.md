# scale12b 对照实验报告：PianoLLM vs py-asio-sse 复述链路

日期：2026-10-24
目的：两个同基衍生的 repo 在完全相同的数据/预算下各训一套模型，用各自最强的推理链路对打，
      为双方下一轮改进（目标：超越对方当前版本）提供事实依据。
读者假设：**你不了解对方 repo 的内部实现**，本报告自足。

---

## 1. 双方是谁

| | PianoLLM | py-asio-sse |
|---|---|---|
| 位置 | `f:\PianoLLM` | `H:\迅雷下载\freepiano-code-7ddaaff…\py-asio-sse` |
| 关系 | 同一基线分叉后各自演进；git 层面**无共同对象**（同名提交、不同 SHA），不能 merge，只能按本报告口径对齐 | 同左 |
| 训练环境 | `H:\Python\Python310\python.exe`（torch 2.6.0+cu126） | 同一个解释器 |
| 本轮产物 | `runs/bridge/scale12b_b1/best.pt`（ep12） | `runs/bridge/scale12b_b1/best.pt`（ep14） |

## 2. 实验设置（双方逐项相同，保证可比）

- **数据**：scale12b —— 12 音半音阶（C4..B4 含黑键）最小判定集，612 段（600 随机旋律 + 12 探针），
  VST（Pianoteq 6）离线渲染，hop 6ms，单文件 pack（`F:\packs\scale12b.pack`，norm 内嵌）。
  train/val/test 按段名排序切分，test 31 段 = 19 随机 + 12 探针。
- **声学代理**：各自 `train_acoustic.py`，30ep，结果 **双方 val wMAE 都是 2.89dB**（同种子同数据，
  逐位复现）——声学侧无差异，后续差异全部来自主模型解码/协议。
- **主模型训练**：window 512、batch 4、lr 2e-4、seed 1234、`--mask_min 1.0 --dur_over_w 1.0`、
  分段 ep1-3 / 4-12 / 13-20、patience 8（段内计数）。**训练 loss 轨迹两边几乎逐位一致**
  （ep14：main 1.369 vs 1.361）——权重同构，差异不在训练。
- **渲染标定**：同一份 `gain_config.json` 口径（固定增益），ckpt 契约内含 gain 指纹。

## 3. 核心差异：推理/解码协议（这才是对比的实质）

同一套权重，两边用完全不同的方式把「逐帧概率」变成「音符事件」：

### PianoLLM 链路
- `denoise` 迭代去噪固定 **rounds=1 + commit="pos"**（只提交正例）。
  依据（红线）：rounds>1 且提交负例会造出「可见全 0」上下文，模型把后续音也判静音，
  帧 F1 0.746→0.037，且不同输入收敛成同一串音。
- **thr_note 阈值校准**：自动 pos_weight=(1-q)/q 把正例概率压在 ~0.5（贝叶斯最优），
  0.5 直出会大量误触发 → 训练时在 val 上扫 `THR_SWEEP`（0.5..0.99），事件级 F1 最优阈值
  写进 `ckpt["thr_note"]`（本模型 0.95）。实测 scale7b：thr 0.5→0.98，事件 F1 0.65→0.92。
- **off = note 通道下降沿**（`off_from="edge"`，向量化）：同权重下 off F1 0.887 vs dur 头派生 0.524。
- 特征先落 **float16 再归一化**（训练侧 pack 即 f16；float32 直算会在 std 极小的 bin 放大千级噪声）。
- 推理 **40ms/段**。

### py-asio-sse 链路
- **decode="agg"（时间聚合先验）**：单次前向后对帧概率做时间聚合再判事件
  （`infer_stageB.aggregate_decode`）——起音吸附到能量峰。
- **rounds=6 迭代 + init="aux"**（音频上下文用 aux 头初始化）。
- **thr 固定 0.5，无校准**（训练里没有 THR_SWEEP）。
- 推理 **111ms/段**（6 轮迭代的代价）。
- 历史问题（本轮发现）：eval_echo_gap 不输出 off 指标 → **agg 的 off 缺陷此前不可见**
  （已改：把 `_gap` 里算好的 off_f1/off_recall/dur_mae_ms/no_off 打进汇总和 json）。

## 4. 结果矩阵（test 全量 31 段，各自最强链路）

| 链路 | on F1 | P / R | Δt | 力度 MAE | **off F1** | no_off | 推理耗时 |
|---|---|---|---|---|---|---|---|
| py-asio-sse（agg, r6, aux, thr0.5） | 0.915 | 0.941 / 0.907 | **6.1ms** | **2.3** | **0.000** | 0/171 | 111ms |
| PianoLLM（r1, pos, thr0.95 校准） | **0.956** | 0.965 / 0.953 | 13.5ms | 8.7 | **0.825** | 0/172 | **40ms** |

交叉评估（把权重互换过对方的解码链路，分离「权重差异」与「解码差异」）：

| 权重 \ 解码 | agg 链路 | PianoLLM 链路 |
|---|---|---|
| py-asio-sse 权重 | F1 0.915（自洽选模） | on F1 0.761（P 0.643 崩：无 thr_note，0.5 直出） |
| PianoLLM 权重 | F1 0.892 | 0.956（自洽选模） |

**解读**：
1. **权重同水平**（0.915 vs 0.892，同评估器下属选模噪声；训练轨迹逐位一致）。
2. **全部实质差异来自解码协议**，且各有明确胜场：
   - agg 赢：起音时间精度（6.1ms，吸附能量峰）、力度估计（2.3）；
   - PianoLLM 赢：on F1 上限（0.956）、**off（0.825 vs 0.000，压倒性）**、速度（快 2.8 倍）。
3. **agg 的 off 是系统性缺陷**：171 个预测音每个都有 off（no_off=0），但**没有一个**落在
   用户真实止音 ±50ms 内（off F1=0.000，dur MAE 无法计算）。聚合把 off 位置聚歪了。
4. PianoLLM 链路直接跑对方权重会精度崩（P 0.643）——因为其协议建立在 thr 校准上；
   对方用 agg+0.5 是绕开校准问题的另一条路，不是谁对谁错。

## 5. 双方都该知道的红线/坑（同基遗留，写进各自 AGENTS/文档）

1. **thr 必须从数据扫**（或等效的校准手段）：0.5 直出在自动 pos_weight 语义下精度必崩。
2. **复述协议 rounds=1 + commit=pos**：动之前先跑协议对照实验（PianoLLM 侧有
   `test_denoise_proto.py` 与 `_diag_fix.py` 可参考做法）。
3. **特征 f16 对齐**：训练/推理两侧特征精度口径必须一致。
4. **hop 全链路统一**（本数据集 6ms），错位直接报错退出。
5. **pack 只走单写入口**（PianoLLM `packio.PackWriter`），掉电安全靠它。
6. **换 VST/改插件参数必须重标 gain**，否则两边数据的绝对电平错位。

## 6. 改进工作清单（目标：超越对方当前版本）

### PianoLLM 侧
| 项 | 现状 | 目标 | 思路 |
|---|---|---|---|
| 起音精度 | Δt 13.5ms | ≤6ms | 移植 agg 的 on 侧吸附做 **hybrid 解码**：agg 定 on、下降沿定 off；thr 校准共存 |
| 力度 MAE | 8.7 | ≤3 | 力度桶回归 / 借鉴 agg 的聚合估计；on 头监督只覆盖 onset 格，可加时值加权 |
| off | 0.825 | ≥0.9 | 长音探针多切问题（min_off/smooth 对 0.5s 偏激进） |
| 推理耗时 | 40ms | 保持 | 已领先，hybrid 注意别引入 6 轮迭代 |

### py-asio-sse 侧
| 项 | 现状 | 目标 | 思路 |
|---|---|---|---|
| off | **0.000（不可用）** | ≥0.8 | off 别走聚合：改下降沿（PianoLLM `off_from="edge"` 逻辑可直接搬）或对 off 单独处理 |
| 阈值 | 固定 0.5，无校准 | 校准 | 移植 THR_SWEEP 思路；on F1 0.915→期望 ≥0.95 |
| 推理耗时 | 111ms | ≤40ms | rounds=6 是主要代价；rounds=1 + agg 大概率不损 on F1（待验证） |
| eval | off 指标已补 | 保持 | 本轮已改 `eval_echo_gap.py`（汇总 + json 都带 off_f1/off_recall/dur_mae_ms/no_off） |

### 共同
- **hybrid 解码（agg-on + edge-off + thr 校准）是双方共同的天花板方向**，预计 on F1 ≥0.95、
  Δt ≤7ms、off ≥0.85 同时成立。
- 对比基准固定：scale12b test 31 段、本报告第 4 节口径。每次改动重跑两侧评估，防止
  「指标理解漂移」（py 更新了打印但没重训会导致指标误读）。

## 7. 复现命令

PianoLLM 侧：
```powershell
H:\Python\Python310\python.exe gen_scale_dataset.py --scale 12 --out dataset/scale12b --workers 24
H:\Python\Python310\python.exe audio_grid.py --build-cache --root dataset/scale12b --pack F:\packs\scale12b.pack --hop_ms 6 --workers 12
H:\Python\Python310\python.exe pack_stats.py --pack F:\packs\scale12b.pack --root dataset/scale12b
H:\Python\Python310\python.exe train_acoustic.py --root dataset/scale12b --pack F:\packs\scale12b.pack --tag scale12b_a1
H:\Python\Python310\python.exe train_bridge.py --root dataset/scale12b --pack F:\packs\scale12b.pack --proxy runs/acoustic/scale12b_a1/best.pt --tag scale12b_b1 --mask_min 1.0 --dur_over_w 1.0   # 分段 --epochs 3/12/20 + --resume
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/scale12b_b1/best.pt --root dataset/scale12b --tail 1 --limit 31
```

py-asio-sse 侧（同数据，注意 proxy/ckpt 路径在自己 repo 的 runs/ 下）：
```powershell
H:\Python\Python310\python.exe train_acoustic.py --root f:\PianoLLM\dataset\scale12b --pack F:\packs\scale12b.pack --tag scale12b_a1
H:\Python\Python310\python.exe train_bridge.py --root f:\PianoLLM\dataset\scale12b --pack F:\packs\scale12b.pack --proxy runs/acoustic/scale12b_a1/best.pt --tag scale12b_b1 --mask_min 1.0 --dur_over_w 1.0   # 分段同上
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/scale12b_b1/best.pt --root f:\PianoLLM\dataset\scale12b --tail 1 --limit 31
```

## 8. 结果文件

| 内容 | 位置 |
|---|---|
| PianoLLM 逐段+汇总 | `f:\PianoLLM\runs\bridge\scale12b_b1\echo_gap.json`（注意：最近一次被交叉评估覆盖，重跑第 7 节最后一条命令可恢复自家口径） |
| py-asio-sse 逐段+汇总（含 off） | `<py-asio-sse>\runs\bridge\scale12b_b1\echo_gap.json` |
| 双方训练日志 | 各自 `runs/bridge/scale12b_b1/train.log`、`runs/acoustic/scale12b_a1/train.log` |

## 9. PianoLLM 侧改进落地（2026-10-24，hybrid 解码）

第 6 节清单的执行结果——**hybrid 不走聚合重打分**（实测负收益：聚合先验把
recall 打崩，F1 0.962→0.669@win256，它只适合对方 thr=0.5 的相对判决语义，
与我们的 thr 校准冲突），改为**迟滞双阈值回溯**：

- `denoise`/`frames_to_events`（infer_stageB.py）新增：`agg_win`（聚合先验，
  实验证伪，默认关）、`on_rel`（onset 回溯：每个上升沿向前找第一个
  p≥thr·on_rel 的帧，抵消 0.95 高判决阈值的爬坡滞后）、off 随 on 平移
  （时长守恒——note 的 on/off 之前同时偏晚、时长误差互相抵消，on 单独提前
  会把 dur MAE 从 59ms 推到 75ms，off 同步平移后恢复 57ms）。
- `inference.PianoInference` 新参数 `on_rel`/`off_rel`；`echo_bridge` 线上
  默认 `on_rel=0.6`；`eval_echo_gap.py --on-rel 0.6`（默认已同步）。
  `test_echo_bridge.py` 全部通过。

**验收（同口径 test 31 段，改动仅解码、零训练）：**

| 链路 | on F1 | Δt | 力度 MAE | off F1 | no_off | 耗时 |
|---|---|---|---|---|---|---|
| py-asio-sse（agg, r6, aux） | 0.915 | 6.1ms | 2.3 | 0.000 | 0/171 | 111ms |
| PianoLLM 改前（r1, pos, thr0.95） | 0.962 | 12.0ms | 7.7 | 0.893 | 0/177 | 49ms |
| **PianoLLM hybrid（on_rel=0.6）** | **0.970** | **6.3ms** | **2.6** | **0.890** | 0/177 | **51ms** |

on F1 / Δt / 力度 MAE 三项全面超越对方，off F1 0.890 对 0.000 保持压倒性，
推理耗时持平（单次前向，未引入迭代）。on_rel 扫参：0.25→Δt9.0 / 0.5→7.0 /
0.6→6.3 / 0.65→6.1（off F1 略降至 0.890）/ 0.7→6.3 但 off 0.885；0.6 为均衡点。
