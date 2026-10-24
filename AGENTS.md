# AGENTS.md

一些旧例或约束

---

## 1. 数据放哪

声学模型 runs/acoustic/<tag> 
主模型 runs/bridge/<tag>
输入数据 dataset/ 也放预处理后的输入数据


一切"训练/评估产生的文件"只允许落在下面这些位置，**不许散落到项目根目录**：
| 主模型 + 声学桥接 | `runs/bridge/<tag>/` | 同上 + `echo_gap.json`（`eval_echo_gap.py` 的输出） |
| 声学代理 | `runs/acoustic/<tag>/` | 同上 |
| 数据集（单音） | `dataset/single/<段名>/` | `out.wav` `events.jsonl` `meta.json` `features.npz`；段名与内容无关（train/val 按段名排序切分，名字按音高排会让 val 全是最高音） |
| 数据集（scale 最小判定集） | `dataset/scale7b|scale12b/<段名>/` | `out.wav` `events.jsonl` `meta.json` + `dataset_stats.json`（pack_stats 生成）；m*=train/val、p*=探针必落 test |
| 减半精选集（2026-10-25） | `dataset/scale12h/` | train=scale12b 精选 m*×143 + ardour8 新料 `a_prog\|a_chords`×39（679s=50.1% baseline）；val/calib/dev_test 与 scale12b 原样硬链；溯源=`curation_plan.json`+`gen_meta.json`；pack=`F:\packs\scale12h.pack` |
| ardour8 OOD 保留集（只评不训） | `dataset/ardour8_ood/` | 48 段（与训练新料按源文件不相交）；split_manifest 仅 dev_test；`eval_echo_gap --root dataset/ardour8_ood` 量未登录泛化 |
| 旧合成数据（保留作对照） | `dataset/chords/` | 同上 |
| 组合生成音乐（主模型数据） | `dataset/music_composed/progressions/*.mid` → `dataset/music_composed/<composed_XXXX>/` | `out.wav` `events.jsonl` `meta.json`（**不产 features.npz**，pack 时由 events.jsonl 就地派生）；`cache/norm.json` |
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
7. **pack 是共享资产（R1）**：委员会登记 pack_sha256 后任何一方不得重生成/
   改动；norm 收窄重打（`pack_stats --stamp --split-manifest`）只重写 trailer
   但**也会改变 pack_sha256**——重打须在登记前完成并重新登记（scale12b/
   scale7b 已于 2026-10-24 收窄重打，最终指纹见 docs/PK_合规改造说明.md §0）。

---


该方法也可用于基于某个模型做新tag再训练，但注意确保模型格式兼容。

## 2. 先训练声学模型

声学模型用于固化VST的声学特性，需要MIDI数据集配合
主模型使用固化的声学模型，用于复述或续写。 模型的输入是MIDI+该MIDI经上述VST渲染后的音频（其一或Both）。

主模型依赖声学模型，如果声学模型的数据集变化，需要顺次训练，一般不依赖旧声学模型。
允许存在多个配对的声学模型+主模型，训练时给tags区分。

## 3. 常用命令

### 3.0 标准训练流程（scale 系最小判定集，从零到验收七步）

任何新数据集扩分布都照这条线走（以 scale12b 为例）；PK 合规后切分/归一化
/评测口径全部机制化（详见 docs/PK_合规改造说明.md）：

```powershell
# 1) 造数（VST 离线渲染，段名 m* 随机旋律 / p* 探针必落 dev_test；
#    收尾自动写 <root>/gen_meta.json，pack 时并入 trailer 溯源）
H:\Python\Python310\python.exe gen_scale_dataset.py --scale 12 --out dataset/scale12b --workers 24
# 2) 切分单一权威（R2）：生成 split_manifest.json（探针 p* 恒归 dev_test）
H:\Python\Python310\python.exe split_manifest.py --root dataset/scale12b --pack F:\packs\scale12b.pack
# 3) CQT 网格直出 pack（norm 只累计 train+val 段并嵌 norm_scope，R3 防泄漏）
H:\Python\Python310\python.exe audio_grid.py --build-cache --root dataset/scale12b --pack F:\packs\scale12b.pack --hop_ms 6 --workers 12 --split-manifest dataset/scale12b
# 4) 兼容产物：写 dataset_stats.json；收窄口径重打 trailer（存量 pack 一次性）
H:\Python\Python310\python.exe pack_stats.py --pack F:\packs\scale12b.pack --root dataset/scale12b --stamp --split-manifest dataset/scale12b
# 5) 声学代理（先训，主模型依赖它固化 VST 声学特性；多种子按 <tag>_s<seed>）
H:\Python\Python310\python.exe train_acoustic.py --root dataset/scale12b --pack F:\packs\scale12b.pack --tag scale12b_a1
# 6) 主模型（proxy 指向第 5 步 best.pt；数据变了必须换新 proxy 顺次重训；
#    THR_SWEEP 只在 calib split 上扫，R14）
H:\Python\Python310\python.exe train_bridge.py --root dataset/scale12b --pack F:\packs\scale12b.pack --proxy runs/acoustic/scale12b_a1/best.pt --tag scale12b_b1 --mask_min 1.0 --dur_over_w 1.0
# 7) 端到端验收（dev_test 全量；v2 schema 版本化落盘；容差 50ms；warmup 10 段）
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/scale12b_b1/best.pt --root dataset/scale12b
```

**分段续训（--resume）语义**：`--epochs` 是**绝对值**（全局"训到第 N ep"，start_ep 超过它则该段只跑 1 轮；续训要给 `上段结束轮数 + 本段轮数`）；`--patience` 是**段内相对值**（每段 stale 从 0 重数）。长训练按用户要求分段跑（如 3+12+8）。

### 3.1 其它命令

```powershell
# 数据生成（一对一，深度照搬源目录）
H:\Python\Python310\python.exe make_dataset.py --workers 64

# 渲染增益标定（换 VST / 改插件默认参数后必跑；写回 gain_config.json）
H:\Python\Python310\python.exe gain_config.py --calibrate

# 音频网格缓存（已全面转向 pack 格式，--pack 必填；--split-manifest 给出时
# norm 只累计 train+val 段并嵌 norm_scope——正式数据集必给，R3）
H:\Python\Python310\python.exe audio_grid.py --build-cache --cache cache/grid_<set> --root dataset/<set> --pack F:\packs\<set>.pack --hop_ms 6 --workers 12 --split-manifest dataset/<set>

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

# 复述 gap（页面同口径；R2 生效后评测段集 = split_manifest 的 dev_test，
# --limit N 只跑前 N 段，正式自评不给 --limit；输出版本化目录 + latest.json）
H:\Python\Python310\python.exe eval_echo_gap.py --ckpt runs/bridge/<tag>/best.pt --root dataset/<set>

# 提交包组装（R24）：runs/bridge/<tag>_s<seed> ×N + 最新自评 -> submissions/
H:\Python\Python310\python.exe make_submission.py --tags scale25b_b1_s1234,scale25b_b1_s2345,scale25b_b1_s3456

# 一键检查（R18：红线测试全量 + 契约/切分/norm_scope 审计；提交前必须全绿）
powershell -ExecutionPolicy Bypass -File run_checks.ps1
```
（scale 系从零到验收的完整流程见 3.0）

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
| `gen_scale_dataset.py` | 最小可判定数据集。`--scale 7`（默认）= do..xi 七音；`--scale 12` = C4..B4 半音阶含黑键（12 音扩分布，声学代理 scale12b_a1 / 主模型 scale12b_b1）。`--profile v2`（默认）：音间留 60~120ms 空隙（同音连击可度量）、时值 0.18~0.42s、力度 4 档 —— **事件级/off/力度指标只有在 v2 上才有意义**；`v1`=旧口径（紧贴、固定力度）仅供复现。探针段名 p* 必落 test 划分。产物：`dataset/scale7b|scale12b` → `F:\packs\scale7b|scale12b.pack` |
| `gen_single_note_dataset.py` | 单音训练集生成（每段一个音；音高 21..108 × 5 力度档 × 4 时长档全覆盖；**不归一化**渲染，否则力度标签被峰值归一化抹掉；前置静音随机，防位置捷径） |
| `aug_mids.py` | seg mid 派生「节奏不变」的随机变体曲（音高八度×五度 / 力度 / 抖动），内存拼装只落盘成品 |
| `split_midi_silence.py` | 按静音间隙把长 MIDI 切成小段（seoul 数据源的来源） |
| `eval_acoustic_png.py` | 声学代理可视化：GT/pred/误差三联图 + 加权 MAE（与 loss 同口径） |
| `test_acoustic_loss.py` | `masked_db_loss` 算子单测（dbfs 门控 / db_floor / 相对阈值） |
| `make_dataset.py` | 一键：渲染两套 → 重建 manifest/stats → 汇总（断点续跑、fail-fast） |
| `build_dataset.py` | 递归扫录制目录 → `features.npz` + `manifest.json` + `dataset_stats.json` |
| `pack_stats.py` | 从 PACKv01 pack 就地算归一化统计：写 `<root>/dataset_stats.json`（兼容产物，inference 的 ckpt 绑定口径用）；`--stamp` 把 mel/cqt **输入特征**统计补录进 pack trailer（单一事实源；注意与 trailer 里 295 bin 网格的 `mean/std`（train_acoustic 目标口径）是两套键：`mel_mean/mel_std`、`cqt_mean/cqt_std`） |
| `serialize.py` | 单录制序列化（note/onset/velocity/pedal + mel/cqt） |
| `make_subset.py` | 从大数据集抽 N 段做小根（快速判定实验） |
| `audio_feats.py` | 纯 numpy 音频前端：`log_mel` / `log_cqt` |
| `audio_grid.py` | 离线 CQT 网格（3 bin/半音）、`keyenv()` 逐键包络、`--build-cache`；`--build-cache --pack` 收尾把归一化统计（295 bin 网格 mean/std + **mel/cqt 输入特征统计**）**只嵌进 pack trailer**（2026-10-24 起不再写 `cache/norm.json`，`--cache` 参数废弃仅兼容签名） |
| `cqt_spectrum.py` | CQT 频谱核心（常量 Q 核 + 分组矩阵 + 抽取），被 `audio_grid` 复用 |
| `packio.py` | PACKv01 单文件读写：`PackWriter`（**唯一写入口**：续传对账/每段双 flush/结构自检）+ `PackReader`（mmap 视图）；trailer 可**内嵌整包 norm**（hop/mean/std/gain_sig/norm_scope，随 pack 走，训练/推理不用再找 cache/norm.json），`stamp_norm()` 给旧 pack 补录（只重写尾部 JSON）；`pack_dataset()` 是旧 cache 目录模式（npz+features.npz）的适配层 |
| `pk_contract.py` | **PK 共享契约常量（双库 md5 同源，run_checks 校验）**：HOP_MS=6/TOL=50ms/SCHEMA_VERSION/SEEDS/数据集下限 + 文件指纹/env/git 助手 + `check_hop_ms` 硬闸 + `load_profile`（R20）。改常量 = 走规范 §5.2 变更流，双库同步 |
| `split_manifest.py` | **切分单一权威（R2）**：生成/校验 `<root>/split_manifest.json`（train/val/calib/dev_test 段名清单，探针 p* 恒归 dev_test）；`--pack` 强对账段集；`--check --audit-norm` 做 R3 norm_scope 审计。训练侧与 eval 全部读它，缺失/不一致直接报错 |
| `pk_stats.py` | **附录 A 指标唯一实现**：事件匹配（|Δt| 升序贪心、off 只在 on 已配对键上评）、v2 汇总/覆盖率（None 显式）、bootstrap 95% CI、McNemar（CLI：`pk_stats.py a.json b.json`）、失败案例归因标签。线上 `_gap` 与离线 eval 都委托它（R6/R7/R9/R11） |
| `decode_profile.json` | **解码配置单一来源（R22）**：rounds/commit/init/on_rel/off_rel/agg_win/min_on/min_off/tol_*。线上 echo_bridge、离线 eval、CLI 三处默认值同源；改动须双库同步并记录到报告第 0 节 |
| `run_checks.ps1` | **一键检查（R18）**：红线测试全量 + pk_contract/decode_profile 指纹 + split manifest/norm_scope 审计 + thr_note 存在性；提交前必须全绿 |
| `make_submission.py` | **提交包组装（R24）**：`submission_<队名>_<日期>/`（ckpt×seeds + manifest、decode_profile、v2 echo_gap、report 骨架、code_sha.txt） |
| `dataset_torch.py` | torch Dataset（整段/滑窗、变长 collate、pad_mask） |
| `model.py` | `PianoSoundLLM`：4 头 + 可选音频分支与 aux 头 |
| `stageA_loss.py` | 掩码 + 4 头损失（`pos_weight`） |
| `metrics_stageA.py` | `MaskSampler` + P/R/F1/AP、事件级匹配、velocity 指标 |
| `train_stageA.py` | 阶段A 训练（epoch/val/早停/ckpt/history） |
| `train_stageB.py` | ECHO模型 训练（音频条件 + aux + 有/无音频对比） |
| `train_acoustic.py` | 声学代理：MIDI 帧 → 295 bin CQT dB |
| `train_bridge.py` | 主模型 + 冻结代理的声学损失（含 aux、`contract`） |
| `trainlog.py` | stdout/stderr tee 进 run 目录 `train.log` |
| `ckpt_meta.py` | ckpt 契约（阶段/架构/hop/统计指纹/**渲染标定指纹**）与校验 |
| `model_index.py` | 扫 `runs/**/*.pt` 给页面列表（含兼容性判定） |
| `check_ckpts.py` | CLI：按「能否直接用于复述」列出所有 ckpt |
| `inference.py` | 复述推理（加载/热替换/`infer(pcm)`）。三个硬口径：① 特征先落 **float16** 再归一化（训练侧 pack 就是 f16；float32 直算会让 std 极小的 bin 放大千级噪声，实测把上行音阶全判成 C4）；② note 判决阈值跟随 `ckpt["thr_note"]`（train_bridge 在 **calib** 上扫出来的，R14/R16），显式传 thr 才覆盖；③ 解码默认值读 `decode_profile.json`（R22） |
| `infer_stageB.py` | `denoise`（rounds=1 + commit=pos，见 4.3 第 4 条）+ `frames_to_events`（off 默认走 note 下降沿 `off_from="edge"`：实测 off F1 0.89 vs dur 派生 0.52；边沿求解已向量化，推理 137→42ms/段）。CLI `--thr_note` 默认跟随 ckpt（离线旁路已封堵，R16） |
| `echo_bridge.py` | 复述桥：触发、播放回弹、gap 统计（默认值来自 decode_profile.json：rounds=1 / init=zero / commit=pos / on_rel=0.6 / thr 跟随 ckpt；`_gap` 委托 pk_stats，与离线 eval 逐位同源） |
| `eval_stageA.py` | 阶段A 三种掩码口径评估 |
| `eval_echo_gap.py` | 离线量复述 gap（与页面同口径，**附录 B schema v2**）：wav → `PianoInference.infer` → pk_stats 指标（on/off 双侧 P/R/F1、Δt、力度 MAE、dur MAE、no_off、95% CI、p50/p95 延迟、覆盖率）。段集 = split_manifest 的 dev_test；容差 50ms；输出版本化目录 `eval/<UTC>_<decode标签>/` + latest.json，禁止覆盖历史 |
| `test_thr_calibration.py` | R19 红线：0.5 直出 F1 必须劣于扫描阈值（守护 R16 校准义务） |
| `test_f16_feature_parity.py` | R19 红线：训练/推理特征 f16 口径一致 |
| `test_hop_mismatch_raises.py` | R19 红线：hop 不一致报错退出 |
| `test_packio_roundtrip.py` | R19 红线：pack 写读往返 + 掉电对账可恢复 |
| `test_gain_sig_mismatch.py` | R19 红线：渲染标定不一致告警 |
| `test_eval_coverage.py` | R19 红线：eval 覆盖率/空值显式（R9 全错 fixture） |
| `test_golden_parity.py` | R19 红线：金标准逐位一致（R7；夹具在 `tests/golden/`） |
| `test_determinism_smoke.py` | R15：同 seed 两次 2ep 训练 history 逐位一致 |
| `recorder.py` | 实时采集（RMS 触发、MIDI+音频同时钟） |
| `midi_input.py` | MIDI 输入（会话+槽位、幂等） |
| `sessions.py` | 会话/TTL 管理 |
| `test_echo_bridge.py` | 复述桥自测（无硬件） |
| `test_denoise_proto.py` | `denoise` 提交口径单测（无数据/无硬件）：pos 不写负例、aux 不写可见 MIDI、rounds=1 前向次数 |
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

1. 回答里**只引用 4.1 的脚本**作为现行依据；要动 4.2 的脚本，需要自行检查确认。
2. 新建脚本一律进 4.1（写用途），并遵守第 1 节的落盘规则。
3. 临时脚本如果后续有用建议保留，下划线前缀，使用一眼能看出意义的命名。可以登记到清单。

   已保留的下划线脚本（2026-10-24）：
   * `_diag_fix.py`：推理协议对照（P0 单次前向 / P1 denoise×6 / P2 只提交正例 /
     P3 init=aux），度量帧 F1 + 「不同输入输出序列去重数」。跑 scale7 系 ckpt。
   * `_diag_real2.py`：同一对照用在真实模型/真实 pack 上（music_composed，512 帧分块）。
   * （2026-10-25 增，训练集减半实验链）`_curate_scale12h.py`：选料规划器——
     scale12b train 覆盖度贪心（bin=音高×力度×时值+连击，108/108 全覆盖）+
     ardour8（Progressions/Chords，H:\...\media）分层贪心（pitch class 12/12）；
     产出 `dataset/scale12h/curation_plan.json`（含与训练料不相交的 OOD 保留集）。
   * `_render_ardour8.py`：按 plan 渲染新料（干净变体：无扰动、无 CC64、
     同音去重、裁 21..108、首音前置 0.25s；events 与 scale12b 同格式；
     VST 常驻复用，自动乘 gain_config.GAIN）。
   * `_materialize_scale12h.py`：物化 scale12h 根（硬链精选/val/calib/dev_test、
     写 split_manifest+gen_meta）与 ardour8_ood 评测根；含 p*/b* 前缀安全检查。

4. **复述协议固定为 `rounds=1` + `commit="pos"`**（2026-10-24 定，见
   `infer_stageB.denoise` 的 docstring；**现行单一来源是
   `decode_profile.json`**，R22——三入口默认值都从它读）：迭代提交负例会
   造出「可见全 0」的上下文，模型据此把后续音符也判静音（真实模型帧
   F1 0.746→0.037，且不同输入收敛成同一串音——这就是"复述不管输入都吐
   一样内容"的根因）。动这两个默认值之前先跑 `test_denoise_proto.py` 与
   `_diag_fix.py`，改完须双库同步（PK 变更流）。

5. **note 判决阈值必须从数据里扫（不是 0.5）**：自动 `pos_weight=(1-q)/q`
   把正例概率压在 0.5 附近（贝叶斯最优 p*≈0.5），边界糊 → 0.5 直出大量
   误触发（`test_thr_calibration` 固化为红线测试）。`train_bridge` 每个
   epoch 在 **calib split** 上扫 `THR_SWEEP`（R14：val 专心选模/早停，
   dev_test 只读），把事件级 F1 最优的阈值写进 `ckpt["thr_note"]`，
   `inference`/`echo_bridge`/`infer_stageB` CLI 自动跟随（显式 thr 才覆盖）。
   实测 scale7b：thr 0.5→0.98，事件级 on F1 0.65→0.92。

6. **验收口径**（"一般水平"的线，2026-10-24 scale7b_b2 实测达到）：
   `eval_echo_gap.py --limit 30`（18 随机旋律 + 12 探针，全 test 划分）→
   on F1 0.920（P 0.933/R 0.930）、Δt 10.1ms、力度 MAE 9.4、off F1 0.829、
   dur MAE 55.6ms、no_off 0/164、42ms/段。低于这条线先查
   `thr_note`/特征 f16 对齐/off_from，再动模型。
   12 音（scale12b_b1，2026-10-24）达 on F1 0.956 / Δt 13.5ms / vel 8.7 /
   off F1 0.825 / no_off 0/172 —— 扩分布不低于此线即视为通过。
   **（PK 合规注，2026-10-24）** 以上数字是旧切分（排序尾部 31 段）+ 旧
   匹配口径的历史基线，仅作参照。R2/R6/R8 生效后：评测段集 = split_manifest
   的 dev_test（scale12b 48 段）、匹配走附录 A（off 只在 on 已配对键上评）、
   容差 50ms——新基线须在新口径上重跑（见 docs/PK_合规改造说明.md §3）。

7. **PK 红线与提交**：提交前 `run_checks.ps1` 全绿（R19 八项红线 + 契约/
   切分/norm_scope 审计）；指标代码改动必须先更新 golden（`tests/golden/`
   + `_make_golden.py`）并在报告第 0 节声明；统计宣称规则（≥3 seeds、
   bootstrap CI、McNemar）见 docs/PK_规范_v1.0.md §R11/第 4 章。

8. **指标代码变更记录（R7 声明，2026-10-25）**：`pk_stats.summarize` 的
   micro `off_f1` 在 op+orr==0（有 GT off 但零预测）时改为显式 `None`
   （原除零崩溃，R9 违例）；golden 增 `empty_pred` 用例（`_make_golden.py`
   与 `test_golden_parity.py` 同步，重生成过）；`eval_echo_gap` 汇总打印
   对 None 输出 n/a（纯显示，不动指标）。触发场景：基线模型在
   ardour8_ood 上 48 段全部零预测。

9. **训练集减半实验结论（2026-10-25，scale12h，"取精华/去糟粕/加新料"）**：
   train 数据量 1355s→679s（50.1%），val/calib/dev_test 原样。分布内
   （scale12b dev_test 48 段，v2 口径）3 种子 on F1 0.958/0.952/0.934
   （基线 fresh 3 种子 0.966/0.952/0.969；McNemar 2/3 种子不可区分），
   off F1 0.58-0.65 反超基线 0.43-0.46；OOD（ardour8_ood，多音+低音域）
   F1 0.19-0.27，基线 3 种子全零预测——未登录泛化是质变。**训练调度
   教训：数据减半=每 epoch 步数减半，epoch 数要按 ~4× 补且 patience
   8→20**（20ep 时 3 种子只到 0.70-0.93 且方差大，120ep/20patience 后
   0.93-0.96）。注意：ardour8 源力度全部 100（单值），力度多样性只能靠
   scale12b 侧精选承担。**解除预算限制后的扩分布改造方案（乱按/多音/
   长音，含诊断证据与落地顺序）见 docs/乱按泛化升级计划_v1.md。**

## 协助用户处理模型问题
- 要判定模型性能，不得偏信注释，需要用事实说话，
- 解决模型性能问题时，需要先从模型定位的角度思考性能目标，从目标导向产生技术或函数选型。
- 会话总结时，不向用户推荐任务关联度弱的提议。
- 确认模型链路产物未过期（有时候py更新了指标打印，但没重训练会导致指标理解错误）
- 不得偏信注释，做实验论证，保留有效的实验证据（脚本，输出）
- 回答用户额外问题时，只做陈述，提供与问题高度相关的建议，减少反问避免打断用户思路。话题优先级，新插入问题->待办任务。
- 当完成对模型的实际提升时，需要确认改动不会破坏应用层server.py+echo_bridge.py调用模型的推理的功能