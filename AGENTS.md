# AGENTS.md — 给 AI/协作者的仓库约束

本文件约束**产物放哪里**和**什么时候该提示清理**。违反这些规则的直接后果是：
页面看不到模型、推理装不上 ckpt、监督信号时间错位、旧数据越积越乱。

---

## 1. run 数据放哪

一切"训练/评估产生的文件"只允许落在下面这些位置，**不许散落到项目根目录**：

| 类别 | 位置 | 内容 |
|---|---|---|
| 阶段A（纯 MIDI 掩码补全） | `runs/stageA/<tag>/` | `best.pt` `last.pt` `history.json` `baseline_test.json` `train.log` |
| 阶段B（音频条件） | `runs/stageB/<tag>/` | 同上 |
| 主模型 + 声学桥接 | `runs/bridge/<tag>/` | 同上 + `echo_gap.json`（`eval_echo_gap.py` 的输出） |
| 声学代理 | `runs/acoustic/<tag>/` | 同上 |
| 数据集（MIDI→音频→特征） | `dataset/ardour8/{chords,progressions}/<照搬源目录层级>/<曲名>/` | `out.wav` `events.jsonl` `meta.json` `features.npz` |
| 旧合成数据（保留作对照） | `dataset/chords/` | 同上 |
| 音频网格缓存 | `cache/grid_<数据集名>/` | `*.npz`（每段一个）+ `norm.json` |
| 实时采集 | `recordings/` | `recorder.py` 的产物 |

规则：

1. **每个训练脚本必须 `import trainlog; trainlog.setup(out_dir)`**，把 stdout/stderr
   写进 `runs/<stage>/<tag>/train.log`（带时间前缀）。训练不许只在控制台打日志。
2. **每份训练 ckpt 必须写契约**：`preset` / `model_cfg` / `contract`
   （`ckpt_meta.make_contract`）。缺这三样，`model_index` 会标"架构不一致"、
   页面选不了、`inference.py` 拒绝加载——这是反复踩过的坑。
3. **hop 必须统一 5ms**：`features.npz`、CQT 缓存（`cache/grid_*`）、推理
   （`inference.py HOP_MS`）都是 5ms。生成缓存/特征前先确认这个值，发现不一致
   **直接报错退出**，不许静默错位。
4. **临时/调试脚本用 `_` 前缀**（如 `_dbg_*.py`、`_list.py`），任务结束前删掉；
   不要用它们写正式产物。
5. 评估结果（`baseline_test.json`、`echo_gap.json`、`grid_meta.json`）放在**对应
   ckpt/缓存的目录里**，不要另起目录。

---

## 2. 模型变化后要提示清理（但不主动删）

"模型变了"指以下任一项变化，此时**旧 run 已不可复用**：

- 架构变化（增删头、`audio_dim`、层数/宽度、`n_vel`）
- 训练数据根变化（`--root` 换了，或数据集重新生成）
- 时间网格 / 归一化统计变化（hop_ms、`dataset_stats.json` 重建）
- 训练脚本的损失或输入口径变化（例如新增声学损失、新增 offset 头）

**每次跑新训练之前**，先扫一遍 `runs/`，并在回答里明确告诉用户：

```
哪些旧 run 已被这次改动取代（不可复用）、各自占多少 MB、
哪些必须保留（当前 --proxy 依赖、当前页面默认 ckpt、A/B 基线）。
```

### 明确禁止

- **不主动删除 `runs/`、`cache/`、`dataset/` 里的任何东西**，一律先问。
- 批量删除（>500 个文件，或递归删目录）必须得到用户明确同意；被拒绝后不许
  换方式（删父目录、逐个删、换命令）绕过。
- 不许为了让"新模型出现在页面上"而删掉正在被引用的 ckpt——先改默认路径，
  或在页面里切换。

### 删除前必须检查的引用

| 引用点 | 说明 |
|---|---|
| `train_bridge.py --proxy` → `runs/acoustic/<tag>/best.pt` | 删了要重训代理 |
| `inference.py` 的默认 ckpt | 删了页面加载失败，需先改默认或切换 |
| `train_stageB.py --init` | 若计划热启动，对应 stageA ckpt 要留 |

---

## 3. 常用命令（写文档/回答时引用这些，别造新路径）

```powershell
# 数据生成（一对一，深度照搬源目录）
H:\Python\Python310\python.exe make_dataset.py --workers 64

# 音频网格缓存（hop 必须 5ms）
H:\Python\Python310\python.exe audio_grid.py --build-cache --hop_ms 5 --workers 12

# 声学代理 / 主模型 + 声学桥接
H:\Python\Python310\python.exe train_acoustic.py --cache cache/grid_<set> ...
H:\Python\Python310\python.exe train_bridge.py --cache cache/grid_<set> --proxy runs/acoustic/<tag>/best.pt ...

# 复述 gap（页面同口径）
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/<tag>/best.pt --limit 8
```
