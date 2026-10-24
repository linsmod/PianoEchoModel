## 1. Pipeline（ASCII）

```
                      ┌─────────────── 源素材 ───────────────┐
   H:\...\media\MIDI Chords      MIDI Progressions           │
                      └──────┬─────────────────┬────────────┘
                             │ gen_chord_dataset.py / make_dataset.py
                             │ (一对一目录、深度照搬、断点续跑、fail-fast)
                             ▼                 ▼
   dataset/ardour8/chords/...   dataset/ardour8/progressions/...
        <子目录>/<曲名>/{out.wav, events.jsonl, meta.json}
                             │
        ┌────────────────────┴────────────────────┐
        │ serialize.py / build_dataset.py         │  ← 也吃 recordings/（实时采集）
        ▼                                         ▼
   features.npz                          manifest.json + dataset_stats.json
   [note,onset,vel,pedal,mel_in,cqt_in]   (划分/归一化/统计指纹)
        │                                         ▲
        │ audio_grid.py --build-cache             │
        │ (CQT 3bin/半音 295 bin, hop=6ms, 清 NaN)│
        │ norm 嵌 pack trailer（不再写 norm.json）│
        ▼                                         │
   cache/grid_<set>/*.npz + norm.json ────────────┘
        │
        ├──────────────┬───────────────────┬──────────────────────┐
        ▼              ▼                   ▼                      ▼
  train_stageA.py  train_stageB.py   train_acoustic.py       recorder.py
  (纯MIDI掩码)     (音频条件+aux)     (MIDI→295bin dB网格)     (实时采集)
        │              │                   │                      │
        ▼              ▼                   ▼                      ▼
  runs/stageA/    runs/stageB/       runs/acoustic/         recordings/
  <tag>/            <tag>/             <tag>/                    │
  best/last/       best/last/         best/last/                │ serialize
  history.json     history.json       history.json              ▼
        │              │                   │              features.npz（回流到左上）
        │              └─────────┬─────────┘
        │                        ▼
        │             train_bridge.py（主模型 + 冻结代理 + L_ac + aux）
        │                        │
        ▼                        ▼
   eval_stageA.py         runs/bridge/<tag>/{best,last}.pt  ← 必须带 contract
   (random/tail/blind)              │
        │                           ▼
        ▼                  inference.py（迭代去噪 init=aux）← server.py ← piano.html
   baseline_test.json               │
                                    ▼
                          eval_echo_gap.py ──► echo_gap.json（与页面同口径）
                                    │
                                    ▼
                        AGENTS.md §2：模型变了 → 提示清理（不主动删）
```

## 2. 节点清单

| # | 节点 | 输入 | 输出 | 脚本 |
|---|---|---|---|---|
| N1 | 素材→录制 | 源 MIDI 目录 | `dataset/ardour8/**/{out.wav,events.jsonl,meta.json}` | `gen_chord_dataset.py`、`make_dataset.py` |
| N2 | 录制→张量 | N1 + `recordings/` | `features.npz`、`manifest.json`、`dataset_stats.json` | `serialize.py`、`build_dataset.py` |
| N3 | 音频→网格缓存 | N1 的 wav | `cache/grid_*/​*.npz`、`norm.json` | `audio_grid.py`（+`cqt_spectrum.py`） |
| N4 | 阶段A 训练 | N2 | `runs/stageA/<tag>/` | `train_stageA.py` |
| N5 | ECHO模型 训练 | N2 | `runs/stageB/<tag>/` | `train_stageB.py` |
| N6 | 声学代理训练 | N2+N3 | `runs/acoustic/<tag>/` | `train_acoustic.py` |
| N7 | 桥接训练 | N2+N3+N6 | `runs/bridge/<tag>/` | `train_bridge.py` |
| N8 | 推理/复述 | ckpt + 实时 PCM | MIDI 事件、页面 gap | `inference.py`、`infer_stageB.py`、`echo_bridge.py` |
| N9 | 评估 | ckpt + N2/N3 | `baseline_test.json`、`echo_gap.json` | `eval_stageA.py`、`eval_echo_gap.py` |
| N10 | 体检/选型 | `runs/**` | 列表 + 兼容性 | `model_index.py`、`check_ckpts.py`、`ckpt_meta.py` |
| N11 | 清理提示 | N10 + AGENTS.md §2 | 文本建议（不执行删除） | — |

## 3. 场景分组（建议把 AGENTS.md §4 改成这个结构）

| 场景 | 入口 | 输入→输出 | 脚本 |
|---|---|---|---|
| **S0 归档/可能过期** | 无（只读） | — | `render_vst.py`、`record.py`、`analyze_render.py`、`smoke_serialize.py`、`probe_*.py`、旧 `test_*.py` |
| **S1 数据生产** | 我要一批数据 | 源 MIDI → `dataset/ardour8/**` | `gen_chord_dataset.py`、`make_dataset.py`、`build_dataset.py`、`serialize.py`、`vst_render.py`、`slim_dataset.py`、`make_subset.py` |
| **S2 音频侧特征/缓存** | 要训练音频分支 | wav → `features.npz` / `cache/grid_*` | `audio_feats.py`、`audio_grid.py`、`cqt_spectrum.py` |
| **S3 训练** | 要训/续训一个模型 | 缓存+特征 → `runs/<stage>/<tag>/` | `dataset_torch.py`、`model.py`、`stageA_loss.py`、`metrics_stageA.py`、`train_stageA.py`、`train_stageB.py`、`train_acoustic.py`、`train_bridge.py`（全部支持 `trainlog` 落盘 + `--resume`，见 §4） |
| **S4 评估/验收** | 这个模型能不能用 | ckpt → 指标 JSON | `eval_stageA.py`、`eval_echo_gap.py`、`metrics_stageA.py` |
| **S5 实时运行** | 要弹琴/采集 | 设备+PCM → 声音/`recordings/` | `server.py`、`asio_engine.py`、`vst_host.py`、`midi_input.py`、`sessions.py`、`recorder.py` |
| **S6 复述/页面** | 页面要复述 | PCM → MIDI + gap 卡片 | `inference.py`、`infer_stageB.py`、`echo_bridge.py`、`model_index.py`、`ckpt_meta.py`、`check_ckpts.py`、`static/piano.html` |
| **S7 维护/清理** | 乱了/要体检 | `runs/`+`cache/` → 报告 | `trainlog.py`、`check_ckpts.py`、`model_index.py`、`AGENTS.md` |

分组原则：**按"我现在想干什么"分，而不是按技术层分**——这样新人/agent 第一句问的是场景，不是文件名。S0 单列出来就是为了让"可能过期了"的东西永远不污染 S1–S7 的引用。

## 4. 训练落盘与断点续跑（所有 `train_*.py` 的硬契约）

### 4.1 日志落盘

每个训练脚本启动后**第一件事**就是：

```python
import trainlog
trainlog.setup(out_dir)      # stdout/stderr 同时进 runs/<stage>/<tag>/train.log
```

- 日志**追加**不覆盖，带 `[ 12.3s]` 相对时间前缀；中断后重跑同 tag 新旧记录都在。
- 只许用 `trainlog.py` 这一种 tee；不许只往控制台打（AGENTS.md §1 规则 1）。

### 4.2 ckpt 三件套

每份 ckpt 必须带 `preset` / `model_cfg` / `contract`（`ckpt_meta.make_contract`）。
缺 contract 的 `runs/bridge/*`、`runs/stageB/*` 会被 `model_index` 判"架构不一致"：
页面选不了、`inference.py` 拒载（历史坑：`runs/bridge/bridge5`）。

### 4.3 `--resume`（断点续训）

一律从**同 tag 同目录**的 `last.pt` 恢复，不是什么新入口：

| 脚本 | 恢复内容 |
|---|---|
| `train_stageA.py` | model + opt + lr sched + step + history + best + 早停计数 |
| `train_stageB.py` | 同上（`eval_every>1` 的非评估 epoch 也写 `last.pt`，任何时刻可续） |
| `train_acoustic.py` | model + opt + best + history |
| `train_bridge.py` | model + opt + best_val + history |

注意：

- `--epochs` 是**总** epoch 数（不是"再训几个"）；last.pt 的 epoch ≥ `--epochs` 会直接退出。
- 换 tag = 从头训；要热启动上一阶段的权重用 `--init`（如 stageB 吃 stageA 的 `best.pt`），那不是 resume。
- 换了数据/架构/统计（AGENTS.md §2 四种"模型变了"）时不要 resume 旧 last.pt，直接新 tag。

### 4.4 旧基线命令（ardour8 全量数据，5ms 时代——**已过期，仅留档**）

> 2026-10 起 seoul_aug 管线统一 hop=6ms，norm 嵌 pack trailer（不再写
> cache/norm.json），数据切分读 split_manifest.json（R2）。本节命令是
> 5ms 旧口径的留档，现行链路照 AGENTS.md §3.0 六步走。

缓存：`cache/grid_prog_all`（5280 段，hop=5ms，norm.json 全量统计）：

```powershell
# 全量网格缓存（5280 段；断点续算，已完成段自动跳过）
H:\Python\Python310\python.exe audio_grid.py --build-cache --limit 0 \
    --hop_ms 5 --workers 12 --cache cache/grid_prog_all
```

```powershell
# 1) 声学代理：MIDI → 295bin CQT dB（验收：val MAE / 每八度 R² / 力度敏感度）
H:\Python\Python310\python.exe train_acoustic.py --cache cache/grid_prog_all \
    --root dataset/ardour8/progressions --epochs 50 --batch 8 --tag prog_all

# 2) 桥接：主模型 + 冻结代理 + L_ac + aux（验收：eval_echo_gap 的 F1/Δt/vel MAE）
H:\Python\Python310\python.exe train_bridge.py --cache cache/grid_prog_all \
    --root dataset/ardour8/progressions --proxy runs/acoustic/prog_all/best.pt \
    --epochs 50 --batch 4 --tag bridge_all

# 3) 复述 gap（与页面同口径，结果落在 ckpt 同目录）
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/bridge_all/best.pt --limit 8
```

顺带可补的真·阶段A/B 基线（同口径、可与上面的 bridge 对比）：

```powershell
H:\Python\Python310\python.exe train_stageA.py --root dataset/ardour8/progressions \
    --preset mid --epochs 150 --tag prog_all
H:\Python\Python310\python.exe train_stageB.py --root dataset/ardour8/progressions \
    --preset mid --init runs/stageA/prog_all/best.pt --epochs 60 --tag prog_all
```

## 5. 每个场景的固定出口（和 §1 落盘规则对齐）

- S1 → `dataset/ardour8/**` + 各自 `manifest.json`/`dataset_stats.json`
- S2 → pack（`F:\packs\<set>.pack`，hop 必须 6ms，norm/norm_scope 嵌 trailer；旧 cache/ 目录模式仅遗留链路）
- S3 → `runs/{stageA,stageB,acoustic,bridge}/<tag>/`（`train.log`、`contract`、`last.pt` 可 `--resume`，见 §4）
- S4 → 指标 JSON 放**被评估 ckpt 的同目录**
- S5/S6 → 无磁盘产物（除 `recordings/`）
- S7 → 只输出文本报告，**不删任何文件**