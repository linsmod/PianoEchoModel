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
| 数据集（单音） | `dataset/single/<段名>/` | `out.wav` `events.jsonl` `meta.json` `features.npz`；段名与内容无关（train/val 按段名排序切分，名字按音高排会让 val 全是最高音） |
| 旧合成数据（保留作对照） | `dataset/chords/` | 同上 |
| 组合生成音乐（主模型数据） | `dataset/music_composed/progressions/*.mid` → `dataset/music_composed/<composed_XXXX>/` | `out.wav` `events.jsonl` `meta.json`（**不产 features.npz**，pack 时由 events.jsonl 就地派生）；`cache/norm.json` |
| 音频网格缓存 | `cache/grid_<数据集名>/` | 只存 `norm.json`；网格本身进 pack（`F:\packs\<数据集名>.pack`，PACKv01），**不再落每段 npz/npy** |
| 实时采集 | `recordings/` | `recorder.py` 的产物 |
| 渲染标定（项目级） | `gain_config.json` | 全局固定增益的标定记录（ref_peak/target_peak/gain/标定内容/VST/时间）；接口在 `gain_config.py` |

| MIDI 时间线导出 | `recordings/roll_*.mid` | 页面卷轴传输停止时一句一档（`POST /api/roll/save`；format 0，通道 0/1 = 本页/MIDI 键盘） |
| 复述结果导出 | `recordings/echo_*.mid` | 一次复述结果一档（`POST /api/echo/save`；通道 2 = 模型这一批的输出）——1 个结果 - 1 个文件。模型的批次边界和"句"的边界对不上，不混进 `roll_*.mid` |

规则：

1. **每个训练脚本必须 `import trainlog; trainlog.setup(out_dir)`**，把 stdout/stderr
   写进 `runs/<stage>/<tag>/train.log`（带时间前缀）。训练不许只在控制台打日志。
2. **每份训练 ckpt 必须写契约**：`preset` / `model_cfg` / `contract`
   （`ckpt_meta.make_contract`）。缺这三样，`model_index` 会标"架构不一致"、
   页面选不了、`inference.py` 拒绝加载——这是反复踩过的坑。
   契约里还自动带**渲染标定**（`gain_sig` + `render_gain`）：标定变了 = 训练
   数据的绝对电平尺度变了 → 声学代理与主模型的 CQT 口径错位（静默学歪）。
   `train_bridge.py` 加载代理时硬校验两者标定是否一致，不一致直接退出；
   `ckpt_meta.verify`（推理/前端列表都会跑）在标定不一致时给出 warning。
3. **hop 必须同管线统一**：features.npz、CQT 缓存（cache/grid_* 或
   F:\packs\*.pack）、训练、推理用同一口径——ardour8/旧数据 5ms；
   seoul_aug 管线 6ms（2026-10 起，seoul_src 派生的 features 与
   `F:\packs\seoul_aug.pack` 均为 6ms）。发现不一致**直接报错退出**，
   不许静默错位。
4. **临时/调试脚本用 `_` 前缀**（如 `_dbg_*.py`、`_list.py`），任务结束前删掉；
   不要用它们写正式产物。
5. 评估结果（`baseline_test.json`、`echo_gap.json`、`grid_meta.json`）放在**对应
   ckpt/缓存的目录里**，不要另起目录。
6. **pack 写入只走 `packio.PackWriter`**（`audio_grid --build-cache --pack` 与
   `packio.pack_dataset` 都只是它的调用方）：续传对账（`.part` + `.idx.jsonl`）、
   每段双 flush、trailer、结构自检只有这一份实现。不许再手写第二套——历史上
   三套并存、flush 纪律不一致（只 flush 清单不 flush 数据），掉电后会把未落盘的
   段误判为已完成，坏数据静默进 pack。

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

# 渲染增益标定（换 VST / 改插件默认参数后必跑；写回 gain_config.json）
H:\Python\Python310\python.exe gain_config.py --calibrate

# 音频网格缓存（已全面转向 pack 格式，--pack 必填）
H:\Python\Python310\python.exe audio_grid.py --build-cache --cache cache/grid_<set> --root dataset/<set> --pack F:\packs\<set>.pack --hop_ms 5 --workers 12

# 组合生成音乐（主模型数据，Ardour8 碎片 + 音乐理论组合）：分析 -> 组合 -> 渲染直出 pack
H:\Python\Python310\python.exe chord_pattern_analyzer.py
H:\Python\Python310\python.exe rhythm_pattern_analyzer.py
H:\Python\Python310\python.exe fragment_combiner.py --num-pieces 50 --num-fragments 4
H:\Python\Python310\python.exe render_to_pack.py --src dataset/music_composed/progressions --out dataset/music_composed --pack-path F:\packs\music_composed.pack --workers 32 --workers-pack 12
# features=False 的 pack 没有 features.npz：用 pack_stats 就地补 dataset_stats.json
# （norm 已在 pack trailer 内嵌，train_* 直接读，无需 --cache）
H:\Python\Python310\python.exe pack_stats.py --pack F:\packs\music_composed.pack --root dataset/music_composed

# 单音数据集（模型学单音复述用）：造数 -> pack -> 训练
H:\Python\Python310\python.exe gen_single_note_dataset.py --out dataset/single --workers 48 --build
H:\Python\Python310\python.exe audio_grid.py --build-cache --root dataset/single --cache cache/grid_single --pack F:\packs\single.pack --hop_ms 6
H:\Python\Python310\python.exe train_bridge.py --cache cache/grid_single --root dataset/single --pack F:\packs\single.pack --proxy runs/acoustic/<tag>/best.pt --tag single_b1

# 声学代理 / 主模型 + 声学桥接（已全面转向 pack 格式，--pack 必填）
H:\Python\Python310\python.exe train_acoustic.py --cache cache/grid_<set> --pack F:\packs\<set>.pack ...
H:\Python\Python310\python.exe train_bridge.py --cache cache/grid_<set> --pack F:\packs\<set>.pack --proxy runs/acoustic/<tag>/best.pt ...

# 复述 gap（页面同口径）
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/<tag>/best.pt --limit 8
```

---

## 4. 脚本清单（用途 + 时效）

标注 **可能过期了** 的：跑之前先看文件头上的结论日期，或直接问用户是否还需要；
它们**不许**被当成现行链路的依据，也不要在回答里引用其结论。

### 4.1 现行链路（有效）

| 脚本 | 用途 |
|---|---|
| `server.py` | HTTP 服务 + 页面 + 引擎门面（所有 `/api/*`） |
| `asio_engine.py` | ASIO 引擎核心：回调、缓冲、MIDI 转发、电平统计（含 NaN 清零） |
| `vst_host.py` | VST3 宿主：AEffect 虚表分发、processReplacing、程序/参数 |
| `vst_render.py` | 离线批量渲染 MIDI→WAV（数据集在用，写盘前清 NaN）；**固定增益**（不再是逐段峰值归一化） |
| `gain_config.py` / `gain_config.json` | 全局渲染增益标定：py 是接口+标定入口（`--calibrate` 实测并写回 json），json 是标定数据（ref_peak/target_peak/gain/标定内容/VST/时间）。渲染统一乘 `gain_config.GAIN`；换 VST 或改插件参数后必须重标 |
| `gen_chord_dataset.py` | 一对一数据生成：`--preset ardour8` 两套源目录，深度照搬命名 |
| `gen_single_note_dataset.py` | 单音训练集生成（每段一个音；音高 21..108 × 5 力度档 × 4 时长档全覆盖；**不归一化**渲染，否则力度标签被峰值归一化抹掉；前置静音随机，防位置捷径） |
| `aug_mids.py` | seg mid 派生「节奏不变」的随机变体曲（音高八度×五度 / 力度 / 抖动），内存拼装只落盘成品 |
| `split_midi_silence.py` | 按静音间隙把长 MIDI 切成小段（seoul 数据源的来源） |
| `eval_acoustic_png.py` | 声学代理可视化：GT/pred/误差三联图 + 加权 MAE（与 loss 同口径） |
| `test_acoustic_loss.py` | `masked_db_loss` 算子单测（dbfs 门控 / db_floor / 相对阈值） |
| `make_dataset.py` | 一键：渲染两套 → 重建 manifest/stats → 汇总（断点续跑、fail-fast） |
| `build_dataset.py` | 递归扫录制目录 → `features.npz` + `manifest.json` + `dataset_stats.json` |
| `pack_stats.py` | 从 PACKv01 pack 就地算 `<root>/dataset_stats.json`（mel_in/cqt_in 归一化统计）；features=False 的 pack（music_composed 等）没有 features.npz，`train_bridge`/`inference` 要的统计由它补 |
| `serialize.py` | 单录制序列化（note/onset/velocity/pedal + mel/cqt） |
| `make_subset.py` | 从大数据集抽 N 段做小根（快速判定实验） |
| `audio_feats.py` | 纯 numpy 音频前端：`log_mel` / `log_cqt` |
| `audio_grid.py` | 离线 CQT 网格（3 bin/半音）、`keyenv()` 逐键包络、`--build-cache`；`--build-cache --pack` 收尾把 norm 同时写 `cache/norm.json` 并 **stamp 进 pack trailer** |
| `cqt_spectrum.py` | CQT 频谱核心（常量 Q 核 + 分组矩阵 + 抽取），被 `audio_grid` 复用 |
| `packio.py` | PACKv01 单文件读写：`PackWriter`（**唯一写入口**：续传对账/每段双 flush/结构自检）+ `PackReader`（mmap 视图）；trailer 可**内嵌整包 norm**（hop/mean/std/gain_sig，随 pack 走，训练/推理不用再找 cache/norm.json），`stamp_norm()` 给旧 pack 补录（只重写尾部 JSON）；`pack_dataset()` 是旧 cache 目录模式（npz+features.npz）的适配层 |
| `dataset_torch.py` | torch Dataset（整段/滑窗、变长 collate、pad_mask） |
| `model.py` | `PianoSoundLLM`：4 头 + 可选音频分支与 aux 头 |
| `stageA_loss.py` | 掩码 + 4 头损失（`pos_weight`） |
| `metrics_stageA.py` | `MaskSampler` + P/R/F1/AP、事件级匹配、velocity 指标 |
| `train_stageA.py` | 阶段A 训练（epoch/val/早停/ckpt/history） |
| `train_stageB.py` | 阶段B 训练（音频条件 + aux + 有/无音频对比） |
| `train_acoustic.py` | 声学代理：MIDI 帧 → 295 bin CQT dB |
| `train_bridge.py` | 主模型 + 冻结代理的声学损失（含 aux、`contract`） |
| `trainlog.py` | stdout/stderr tee 进 run 目录 `train.log` |
| `ckpt_meta.py` | ckpt 契约（阶段/架构/hop/统计指纹/**渲染标定指纹**）与校验 |
| `model_index.py` | 扫 `runs/**/*.pt` 给页面列表（含兼容性判定） |
| `check_ckpts.py` | CLI：按「能否直接用于复述」列出所有 ckpt |
| `inference.py` | 复述推理（加载/热替换/`infer(pcm)`） |
| `infer_stageB.py` | 迭代去噪 + 帧→MIDI 事件 |
| `echo_bridge.py` | 复述桥：触发、播放回弹、gap 统计 |
| `eval_stageA.py` | 阶段A 三种掩码口径评估 |
| `eval_echo_gap.py` | 离线量复述 gap（与页面同口径） |
| `recorder.py` | 实时采集（RMS 触发、MIDI+音频同时钟） |
| `midi_input.py` | MIDI 输入（会话+槽位、幂等） |
| `sessions.py` | 会话/TTL 管理 |
| `test_echo_bridge.py` | 复述桥自测（无硬件） |
| `test_fake_vst.py` | 伪造 AEffect，自测 `vst_host` 代码路径 |
| `test_fake_vtable.py` | 伪造 IASIO 虚表，自测 `asio_engine` 分发与回调 |

### 4.2 可能过期了

| 脚本 | 曾经的用途 | 为什么可能过期 |
|---|---|---|
| `render_vst.py` | 离线把插件输出渲染成 WAV | 现行渲染走 `vst_render.py`（经 `gen_chord_dataset`）；本文件**没有 NaN 清零**，且写盘口径旧 |
| `record.py` | 一键录制（默认设备+VST+键盘+RMS 触发） | 现行采集走页面/`recorder.py`；脚本里的默认值早于当前会话机制 |
| `analyze_render.py` | 检查渲染结果"每块接缝断点" | 针对当年 `mains on` 瞬态问题；`asio_engine` 已加 prime block 抑制，结论未必仍成立 |
| `smoke_serialize.py` | 合成录制冒烟序列化 | `recorder.py`/`serialize.py` 的字段口径此后改过（例如 `audio_out_dup`） |
| `probe_exit.py` | Kontakt 各加载路径下的进程退出行为 | 一次性调查，结论写在文件头；`vst_host` 生命周期已改 |
| `probe_reinstantiate.py` | VST 实例化/卸载行为受控验证 | 同上；其"并发竞态才是崩因"的结论已被 `--workers`/锁机制吸收 |
| `test_vst_config.py` `test_vst_state.py` | VST 配置/状态断言 | 早于 `audio_grid`/NaN 防护等改动，断言可能已不匹配 |
| `test_session*.py`（5 个） | 会话/TTL/HTTP 行为 | `sessions.py` 与 `server.py` 已改（TTL 可配、端点变动） |
| `test_midi*.py`（5 个） | MIDI 队列/TTL/积压/双通道 | 早于当前"会话+槽位+索引幂等"实现 |
| `test_open_idempotent.py` `test_switch_api.py` | open 幂等 / 驱动切换 | 与当前 `doConnect`/`doVstLoad` 顺序假设可能不一致 |
| `test_concurrent_load.py` `test_parallel_init.py` `test_stress_concurrency.py` | 并发加载压测 | 结论形成于旧的加载路径；并发策略已变 |
| `test_resource_lifecycle.py` | 资源生命周期 | 同上 |
| `test_note_visual.py` | 旧的可视化自测 | 页面已重写，选择器/类名大概率对不上 |
| `_conv_npy.py` | npz转npy转换工具 | 已删除（2026-10-23）：全面转向 pack 格式 |
| `slim_dataset.py` | npz瘦身工具 | 已删除（2026-10-23）：全面转向 pack 格式 |
| `_pack_dataset.py` | 旧 cache 目录模式（npz/npy + features.npz）打 pack 的 CLI | 现行链路走 `audio_grid --build-cache --pack` 从 wav 直出；仅保留给旧 cache 手工打包（内部即 `packio.PackWriter`） |
| `_fix_pack_trailer.py` | 一次性把旧布局 trailer 的 pack 重写成新布局 | 已完成；现存 pack 均为新布局（[JSON][4B len]），除非再发现旧文件否则不用 |

### 4.3 使用规则

1. 回答里**只引用 4.1 的脚本**作为现行依据；要动 4.2 的脚本，先说明"可能过期了"并跑一次确认。
2. 新建脚本一律进 4.1（写用途），并遵守第 1 节的落盘规则。
3. 连续多会话未被引用的 4.2 脚本，在"模型变化提示清理"时**一并列出**（仍不主动删）。

