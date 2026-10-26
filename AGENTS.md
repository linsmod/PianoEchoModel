# AGENTS.md

仓库操作规则。本仓库**双角色**：委员会 harness 源 + 参赛方工作区（见 §0）。

---

## 0. 角色声明与文档层级

本仓库身兼两职：**委员会 harness 源**（口径与评测代码的权威实现，动它 = 动标准）
+ **参赛方工作区**（模型研发、造数、提交）。

上位治理文档（冲突时以上位为准；本文件是仓库层实施规则）：

| 文档 | 管什么 | 位置（权威源 / 本仓库拷贝） |
|---|---|---|
| chroma12 评比内容定义 v1.0（CR） | 评什么：场景族、指标、门槛 | `F:\ModelPK-chroma12v1\` / `docs/PK_chroma12_内容定义_v1.0.md` |
| chroma12 运作模式建议 v1.0（OM） | 怎么运转：提交、反馈、榜单、双角色治理 | `F:\ModelPK-chroma12v1\` / `docs/PK_chroma12_运作模式_v1.0.md` |
| chroma12 harness 建设方案 v1.0（H） | 用什么代码保证：三层架构、版本发布 | `F:\ModelPK-chroma12v1\` / `docs/PK_chroma12_harness建设方案_v1.0.md` |
| PK 规范 v1.0（R1–R24） | 历史规范，继续有效 | `docs/PK_规范_v1.0.md` |

接手任务先判断角色（§5）；**动 §4.1A 口径/评测层文件之前先看其义务三件套**。

---

## 1. 数据放哪

声学模型 runs/acoustic/<tag>
主模型 runs/bridge/<tag>
输入数据 dataset/ 也放预处理后的输入数据

一切"训练/评估产生的文件"只允许落在下面这些位置，**不许散落到项目根目录**：

| 用途 | 位置 | 产物 / 规则 |
|---|---|---|
| 主模型 + 声学桥接 | `runs/bridge/<tag>/` | 同上 + `echo_gap.json`（`eval_echo_gap.py` 的输出） |
| 声学代理 | `runs/acoustic/<tag>/` | 同上 |
| 数据集（单音） | `dataset/single/<段名>/` | `out.wav` `events.jsonl` `meta.json` `features.npz`；段名与内容无关（train/val 按段名排序切分，名字按音高排会让 val 全是最高音） |
| 数据集（scale 最小判定集） | `dataset/scale7b\|scale12b/<段名>/` | `out.wav` `events.jsonl` `meta.json` + `dataset_stats.json`（pack_stats 生成）；m*=train/val、p*=探针必落 test |
| 减半精选集（2026-10-25） | `dataset/scale12h/` | train=scale12b 精选 m*×143 + ardour8 新料 `a_prog\|a_chords`×39（679s=50.1% baseline）；val/calib/dev_test 与 scale12b 原样硬链；溯源=`curation_plan.json`+`gen_meta.json`；pack=`F:\packs\scale12h.pack` |
| ardour8 OOD 保留集（只评不训） | `dataset/ardour8_ood/` | 48 段（与训练新料按源文件不相交）；split_manifest 仅 dev_test；`eval_echo_gap --root dataset/ardour8_ood` 量未登录泛化 |
| chroma12 数据集（chroma12 轮） | `dataset/chroma12/` → `F:\packs\chroma12.pack` | **已生成并登记（2026-10-25）**：2752 段八族，覆盖审计全项 PASS，pack_sha256 `9b7ad945…8b9f`/split_md5 `3b7523dd…`（freeze_log 登记，R1 禁重生成）；质量审计返工记录见 docs/PK_合规改造说明.md §-2 批次 G/H |
| 旧合成数据（保留作对照） | `dataset/chords/` | 同上 |
| 组合生成音乐（主模型数据） | `dataset/music_composed/progressions/*.mid` → `dataset/music_composed/<composed_XXXX>/` | `out.wav` `events.jsonl` `meta.json`（**不产 features.npz**，pack 时由 events.jsonl 就地派生）；`cache/norm.json` |
| ardour8 外部素材库（按需读取） | `H:\Program Files\Ardour8\share\ardour8\media`（**项目外**） | 按需读取渲染（Progressions/Chords 可用，Beats 为鼓轨不用）；**禁整体拷入项目**——`dataset/ardour8/` 只留 README 指路 |
| 外部/自选训练数据（申报制，CR7） | 参赛方自定 | 允许，须 `data_manifest.json`（来源/生成参数/指纹）+ gain_sig/hop 契约；**禁盲测/dev_test 派生** |
| 实时采集 | `recordings/` | `recorder.py` 的产物 |
| 渲染标定（项目级） | `gain_config.json` | 全局固定增益的标定记录（ref_peak/target_peak/gain/标定内容/VST/时间）；接口在 `gain_config.py`；**换标定 = 换数据集版本**（CR3） |
| MIDI 时间线导出 | `recordings/YYMMDD_<rid>-up-<N>n.mid` | 一次传输一句一档（`POST /api/roll/save`；ch0 本页/ch1 用户设备；`<rid>`=这句关联复述批的 request_id；孤儿句——没配上复述批的句——前端现造 rid 且 meta 注明原因，**照存不丢**） |
| 复述结果导出 | `recordings/YYMMDD_<rid>-<in\|tag-LAST\|BEST>-<N>n.mid` | 一次复述一组两档（`POST /api/echo/save`）：`in`=输入窗内用户实弹键（服务端 `echo_notes` 按音频窗精确切，ch0/ch1）、`out`=模型输出（模型身份取 ckpt 路径末两段 `<tag>-<LAST\|BEST>`；ch2；**0 音也存 0n**——模型判静音是调试要看的结果）；in/out 同坐标系（相对输入窗起点）；落盘由前端驱动（vsync 式：UI 看到了才算数，页面不在就没有输入）；推理失败/超时由服务端 error 帧（`error_request_id`）触发前端把挂起句按孤儿存盘 |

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
8. **盲测纪律（chroma12 轮）**：盲测资产（`b*` 段名、盲测 pack 指纹、生成种子）
   只存在委员会 vault（`F:\ModelPK-chroma12v1\_vault\`），**禁入本仓库任何
   位置**；代码与数据不引用 vault 路径；盲测窗口期 vault 只读；`pk_audit`
   （建成后）可自扫工作区对账。

---

## 2. 先训练声学模型

声学模型用于固化VST的声学特性，需要MIDI数据集配合
主模型使用固化的声学模型，用于复述或续写。 模型的输入是MIDI+该MIDI经上述VST渲染后的音频（其一或Both）。

主模型依赖声学模型，如果声学模型的数据集变化，需要顺次训练，一般不依赖旧声学模型。
允许存在多个配对的声学模型+主模型，训练时给tags区分。

## 3. 常用命令

（以下流程均在实现层 §4.1B；切分/pack/评测的口径由 §4.1A 定义——动口径先看
§4.1A 的义务三件套。）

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

## 4. 脚本清单（按层归属）

- **4.1A 口径/评测层 = 委员会资产，动 = 动标准**。义务三件套：
  ①指标/口径改动 golden 先行（R7：`tests/golden/` + `_make_golden.py`，报告
  第 0 节声明）；②`run_checks.ps1` 全绿；③harness 指纹登记 + 变更流（H7：
  双库同步 → 版本发布制；赛季中变更走规范 §5.2）。
- **4.1B 实现层 = 参赛自由**。不变的红线只有：落盘规则（§1）与应用层兼容
  （`server.py`+`echo_bridge.py` 实链路验证）。
- 旧脚本（原"可能过期"清单）已归档至 `docs/脚本考古.md`，不作为现行依据。

### 4.1A 口径与评测层（委员会资产）

| 脚本 | 用途 |
|---|---|
| `pk_contract.py` | **PK 共享契约常量（H7 版本发布制，当前冻结 harness/v0.5）**：HOP_MS=6/TOL=50ms/SCHEMA_VERSION（echo_gap/v3）/HARNESS_VERSION/SEEDS/DATASET_MIN（chroma12 覆盖下限 CR3 §2.2）/SCENARIOS（F1–F8）/CR4 指标常量（CHORD_WIN_MS=30/HELD_MIN_MS=300/分层桶）+ 文件指纹/env/git 助手 + `check_hop_ms` 硬闸 + `load_profile`（R20）。改常量 = 走规范 §5.2 变更流 + harness 版本重发布 |
| `pk_stats.py` | **附录 A 指标唯一实现（A.1–A.10）**：事件匹配（\|Δt\| 升序贪心、off 只在 on 已配对键上评）、汇总/覆盖率（None 显式）、bootstrap 95% CI、McNemar（CLI：`pk_stats.py a.json b.json`）、失败案例归因标签；CR4 增补 reattack_rate/和弦完整率/F7 幻觉率/Δt p95（事件池）/分层 F1（strata 块，评测器直接产出，禁参赛方后处理分层）+ per_scenario 逐族块。线上 `_gap` 与离线 eval 都委托它（R6/R7/R9/R11/CR4） |
| `split_manifest.py` | **切分单一权威（R2）**：生成/校验 `<root>/split_manifest.json`（train/val/calib/dev_test 段名清单，探针 p* 恒归 dev_test）；`--by-family` 按族前缀 `f[1-8]` 分层切 + 每族 dev_test 保底（CR3 chroma12 用，`--dev-test-min` 默认 40）；`--pack` 强对账段集；`--check --audit-norm` 做 R3 norm_scope 审计。训练侧与 eval 全部读它，缺失/不一致直接报错 |
| `packio.py` | PACKv01 单文件读写：`PackWriter`（**唯一写入口**：续传对账/每段双 flush/结构自检）+ `PackReader`（mmap 视图）；trailer 可**内嵌整包 norm**（hop/mean/std/gain_sig/norm_scope，随 pack 走，训练/推理不用再找 cache/norm.json），`stamp_norm()` 给旧 pack 补录（只重写尾部 JSON）；`pack_dataset()` 是旧 cache 目录模式（npz+features.npz）的适配层 |
| `pack_stats.py` | 从 PACKv01 pack 就地算归一化统计：写 `<root>/dataset_stats.json`（兼容产物，inference 的 ckpt 绑定口径用）；`--stamp` 把 mel/cqt **输入特征**统计补录进 pack trailer（单一事实源；注意与 trailer 里 295 bin 网格的 `mean/std`（train_acoustic 目标口径）是两套键：`mel_mean/mel_std`、`cqt_mean/cqt_std`）。chroma12 轮兼作分布审计取数源（CR3 覆盖下限） |
| `eval_echo_gap.py` | 离线量复述 gap（与页面同口径，**附录 B schema v3**）：wav → `PianoInference.infer` → pk_stats 指标（on/off 双侧 P/R/F1、Δt+p95、力度 MAE、dur MAE、no_off、95% CI、延迟、reattack/和弦/F7 幻觉率、strata 分层、per_scenario 逐族）。段集 = split_manifest 的 dev_test；容差 50ms；rows 带 scenario（段 meta.json 族标签，旧数据集显式 null）；输出版本化目录 `eval/<UTC>_<decode标签>/` + latest.json，禁止覆盖历史；doc 内嵌 harness 版本（H7 pin） |
| `ckpt_meta.py` | ckpt 契约（阶段/架构/hop/统计指纹/**渲染标定指纹**/**harness 版本**/**data_manifest 外部数据申报**/**lineage 训练溯源栈**：TOP=当前 run，warm(--init)/resume 链不断，旧 ckpt 落 legacy 截断帧；帧=实例级 tag+时间起止+ep 起止+pack/gain/hop/seed）与校验 |
| `decode_profile.json` | **解码配置单一来源（R22）**：rounds/commit/init/on_rel/off_rel/agg_win/min_on/min_off/tol_*。线上 echo_bridge、离线 eval、CLI 三处默认值同源；改动须双库同步并记录到报告第 0 节 |
| `gain_config.py` / `gain_config.json` | 全局渲染增益标定：py 是接口+标定入口（`--calibrate` 实测并写回 json），json 是标定数据（ref_peak/target_peak/gain/标定内容/VST/时间）。渲染统一乘 `gain_config.GAIN`；换 VST 或改插件参数后必须重标；**换标定 = 换数据集版本**（CR3） |
| `run_checks.ps1` | **一键检查（R18）**：红线测试全量 + pk_contract/decode_profile 指纹 + split manifest/norm_scope 审计 + thr_note 存在性；提交前必须全绿 |
| `pk_intake.py` | **H2 提交准入（委员会动作，P2）**：OM1 结构/逐 seed 契约（stage/hop/thr_note/gain_sig 对账/harness pin）/CR6 decode 信封静态扫描/canary 实跑（格式/取值域/延迟粗筛 + F1 功能性）/CR7 data_manifest；intake 记录版本化写 `F:\ModelPK-chroma12v1\intake\`；本队提交同通道自检（dogfood） |
| `pk_blind_eval.py` | **H4 盲测评测（委员会动作，P2）**：CR2 喂段（评测器控制切分，runner 不感知段名/族/GT）→ pk_stats v3 → 双份输出：委员会完整 json（vault 归档，含 rows/strata/worst/逐族 McNemar vs 参考/exact_coinc 载体）+ 参赛侧**聚合-only** json（OM2 裁剪白名单：逐族 mean±CI/coverage/延迟/vs 参考差值；无 rows/worst/strata/段名）；盲测根显式传参（b* 段只存 vault，代码不写死路径） |
| `pk_registry.py` | **H5 榜单登记（委员会动作，P2）**：盲测完整 json ×N + 参考 json → 族×指标矩阵 + vs 参考逐族 McNemar **Holm 校正**（CR9）+ CR5 门槛状态列（参考−容许带 + F1 mono ≥0.93 不回退锚）+ 延迟列 + 达标族计数；版本化追加写 `leaderboard/<赛季>/`（同秒冲突递增后缀，禁覆盖） |
| `pk_audit.py` | **H6 污染审计三查（委员会动作，P2）**：申报∩盲测资产求交（CR7）/参赛工作区扫 b* 段名与盲测指纹/统计异常（blind−dev_test 落差 + 事件时刻精确重合率，复核标记不等于裁定 OM6.3）；vault 清单显式喂入，本仓库不存盲测资产 |
| `pk_runner.py` | **CR2 推理接口契约（内容定义 §4.1）**：`load(ckpt_dir)->runner` / `runner.infer(pcm,sr)->{ok,events,latency_ms}`；参考适配包 `inference.PianoInference`，通用加载器按 `runner/runner_spec.json` 动态 import 第三方 runner；`validate_events` 取值域校验。torch 只经 load 边界进入 |
| `tests/runner_canary/` | **公开 canary 探针段（H2，委员会资产可入 git；非盲测）**：F1/F2/F7 三段确定性合成（纯音+衰减，`_make_canary.py` 重生成；sha256 清单 `canary_manifest.json`，改动须走变更流） |
| `test_denoise_proto.py` | R19 红线：`denoise` 提交口径单测（无数据/无硬件）——pos 不写负例、aux 不写可见 MIDI、rounds=1 前向次数 |
| `test_thr_calibration.py` | R19 红线：0.5 直出 F1 必须劣于扫描阈值（守护 R16 校准义务） |
| `test_f16_feature_parity.py` | R19 红线：训练/推理特征 f16 口径一致 |
| `test_hop_mismatch_raises.py` | R19 红线：hop 不一致报错退出 |
| `test_packio_roundtrip.py` | R19 红线：pack 写读往返 + 掉电对账可恢复 |
| `test_gain_sig_mismatch.py` | R19 红线：渲染标定不一致告警 |
| `test_eval_coverage.py` | R19 红线：eval 覆盖率/空值显式（R9 全错 fixture） |
| `test_pk_intake.py` | R19 红线：提交准入五查（H2）——纯 numpy CR2 桩 runner 走通 canary 全链（接口对第三方开放）+ 5 类负例驳回（schema/gain_sig/vault 引用/事件越域/零检出） |
| `test_pk_blind_eval.py` | R19 红线：盲测评测（H4）——反馈 json 白名单裁剪 + 段名零泄漏 + 逐族指标/vs 参考 McNemar（夹具用中性段名，b* 禁入本仓库） |
| `test_pk_registry.py` | R19 红线：榜单（H5）——CR5 门槛列/Holm 校正显著性路径/版本化追加（禁覆盖） |
| `test_pk_audit.py` | R19 红线：污染审计（H6）——clean 三查通过 + 申报相交/b* 痕迹/落差+背题重合率分别触发 review |
| `test_lineage_chain.py` | R19 红线：ckpt 契约训练溯源栈（v0.4）——scratch/legacy 截断/warm 链/resume 续号（栈序 resume→warm→legacy）/同名重训实例级可分 |
| `test_golden_parity.py` | R19 红线：金标准逐位一致（R7；夹具在 `tests/golden/`） |
| `test_determinism_smoke.py` | R15：同 seed 两次 2ep 训练 history 逐位一致 |

### 4.1B 实现层（参赛自由；两条不变红线：落盘规则、应用层兼容）

**应用侧（App）**——模型研发一般不动。动它的验收：server 起得来、页面
模型列表/复述可用（`check_ckpts` ✓ 的 ckpt 能加载）、`test_echo_bridge`
过。与模型侧红线对称：模型改动不破坏 App，App 改动不破坏模型加载
（加载只经 `inference.PianoInference`）。

| 脚本/目录 | 用途 |
|---|---|
| `server.py` | HTTP 服务 + 页面 + 引擎门面（所有 `/api/*`）；模型应用的唯一进程入口 |
| `static/` | 页面前端资产：`piano.html`（单页应用——设备/VST 控制、模型列表、REC 采集窗、复述窗、卷帘）+ `piano-roll.js`（钢琴卷帘 canvas 组件）；产物经 `recordings/YYMMDD_<rid>-*.mid` 落盘（见 §1 表） |
| `asio_engine.py` | ASIO 引擎核心：回调、缓冲、MIDI 转发、电平统计（含 NaN 清零） |
| `vst_host.py` | VST3 宿主：AEffect 虚表分发、processReplacing、程序/参数 |
| `midi_input.py` | MIDI 输入（会话+槽位、幂等） |
| `sessions.py` | 会话/TTL 管理 |
| `recorder.py` | 实时采集（RMS 触发、MIDI+音频同时钟）；页面采集链路的采集端 |
| `echo_bridge.py` | 复述桥：触发、播放回弹、gap 统计（默认值来自 decode_profile.json：rounds=1 / init=zero / commit=pos / on_rel=0.6 / thr 跟随 ckpt；`_gap` 委托 pk_stats，与离线 eval 逐位同源）——**模型推理的线上出口，改动必须过 test_echo_bridge + 线上实链路验证** |
| `test_echo_bridge.py` | 复述桥自测（无硬件） |
| `test_fake_vst.py` | 伪造 AEffect，自测 `vst_host` 代码路径 |
| `test_fake_vtable.py` | 伪造 IASIO 虚表，自测 `asio_engine` 分发与回调 |

**研发侧（数据 / 训练 / 推理）**：

| 脚本 | 用途 |
|---|---|
| `vst_render.py` | 离线批量渲染 MIDI→WAV（数据集在用，写盘前清 NaN）；**固定增益**（不再是逐段峰值归一化） |
| `gen_chord_dataset.py` | 一对一数据生成：`--preset ardour8` 两套源目录，深度照搬命名 |
| `gen_chroma12_dataset.py` | **chroma12 场景族数据集生成器（CR3）**：F1–F8 八族规划器（计分 7 族 + F8 踏板诊断不计分），段名 `f<N>m<idx>` 族前缀、探针 `p*`、meta.json 带 `scenario`（eval v3 消费）；力度 8 档均匀、F2 每和弦最低键 2–4s 长持续（保长音占比）、F5 力度分层 ≥15；`--dry-run` 结构自检；`--audit` 覆盖下限验收（DATASET_MIN 单一来源，落 coverage_report.json，过线才允许 pack）；`--scale` 调试缩放 |
| `gen_ardour8_music.py` | Ardour8 批量渲染（保留目录结构与音乐语义，复用 `gen_chord_dataset` 的 run_pair 多进程 VST 渲染）；chroma12 的 ardour8 多力度/移调变体渲染候选工具（2026-10-25 登记） |
| `gen_scale_dataset.py` | 最小可判定数据集。`--scale 7`（默认）= do..xi 七音；`--scale 12` = C4..B4 半音阶含黑键（12 音扩分布，声学代理 scale12b_a1 / 主模型 scale12b_b1）。`--profile v2`（默认）：音间留 60~120ms 空隙（同音连击可度量）、时值 0.18~0.42s、力度 4 档 —— **事件级/off/力度指标只有在 v2 上才有意义**；`v1`=旧口径（紧贴、固定力度）仅供复现。探针段名 p* 必落 test 划分。产物：`dataset/scale7b\|scale12b` → `F:\packs\scale7b\|scale12b.pack` |
| `gen_single_note_dataset.py` | 单音训练集生成（每段一个音；音高 21..108 × 5 力度档 × 4 时长档全覆盖；**不归一化**渲染，否则力度标签被峰值归一化抹掉；前置静音随机，防位置捷径） |
| `aug_mids.py` | seg mid 派生「节奏不变」的随机变体曲（音高八度×五度 / 力度 / 抖动），内存拼装只落盘成品 |
| `split_midi_silence.py` | 按静音间隙把长 MIDI 切成小段（seoul 数据源的来源） |
| `eval_acoustic_png.py` | 声学代理可视化：GT/pred/误差三联图 + 加权 MAE（与 loss 同口径） |
| `echo_replay_report.py` | **线上复述回放诊断（2026-10-26 登记）**：扫 `recordings/` 的 in 档（GT 权威）→「Pianoteq 离线渲染 → `PianoInference` 官方推理 → `pk_stats` 指标」封闭复现（不经 app/线上解码链路）；按 (tag, BEST/LAST) 分组对比；`diagnose()` 自动归因（reattack/幻觉音名/和弦摊平/off 失效/**音域分层漏检集中**（口径=PITCH_BUCKETS））；模型总览带 95% CI 防小样本误读；`--freeze`/`--frozen` 把真实输入沉淀为固定回归集（路径存文件名，迁移不失效）；产出 `runs/echo_replay/<UTC>/` 版本化禁覆盖 + latest.json |
| `test_acoustic_loss.py` | `masked_db_loss` 算子单测（dbfs 门控 / db_floor / 相对阈值） |
| `make_dataset.py` | 一键：渲染两套 → 重建 manifest/stats → 汇总（断点续跑、fail-fast） |
| `build_dataset.py` | 递归扫录制目录 → `features.npz` + `manifest.json` + `dataset_stats.json` |
| `serialize.py` | 单录制序列化（note/onset/velocity/pedal + mel/cqt） |
| `make_subset.py` | 从大数据集抽 N 段做小根（快速判定实验） |
| `audio_feats.py` | 纯 numpy 音频前端：`log_mel` / `log_cqt` |
| `audio_grid.py` | 离线 CQT 网格（3 bin/半音）、`keyenv()` 逐键包络、`--build-cache`；`--build-cache --pack` 收尾把归一化统计（295 bin 网格 mean/std + **mel/cqt 输入特征统计**）**只嵌进 pack trailer**（2026-10-24 起不再写 `cache/norm.json`，`--cache` 参数废弃仅兼容签名） |
| `cqt_spectrum.py` | CQT 频谱核心（常量 Q 核 + 分组矩阵 + 抽取），被 `audio_grid` 复用 |
| `make_submission.py` | **提交包组装（R24/OM1）**：`submission_<队名>_<日期>/`（`ckpt/<seed>/best.pt+manifest` ×N + `runner/`（CR2 参考适配+环境声明）+ decode_profile + data_manifest（CR7，无外部数据显式 null）+ v3 echo_gap + report 骨架 + code_sha 含 harness pin）；组完用 `pk_intake.py` 同通道自检 |
| `dataset_torch.py` | torch Dataset（整段/滑窗、变长 collate、pad_mask） |
| `model.py` | `PianoSoundLLM`：4 头 + 可选音频分支与 aux 头 |
| `echo_loss.py` | ECHO 模型 4 头掩码损失（note/onset/dur/velocity/pedal，pos_weight + dur_over 未 close 惩罚；2026-10-25 自 stageA_loss 收敛，掩码课程 make_masks/sample_rate 随 train_stageA 退役） |
| `echo_metrics.py` | ECHO 模型训练/推理指标（`MaskSampler` 评估掩码、`BinPRF` 阈值无关 PR/AP、`MetricAccumulator` 帧级+事件级、`format_metrics`；2026-10-25 自 metrics_stageA 更名，train_bridge/infer_stageB 共用） |
| `train_acoustic.py` | 声学代理：MIDI 帧 → 295 bin CQT dB |
| `train_bridge.py` | 主模型 + 冻结代理的声学损失（含 aux、`contract`）；`--init <ckpt>` warm 暖启（2026-10-26 起）：部分加载同名头全继承/新增头随机初始化、stage 与渲染标定硬校验、lineage 记 warm 帧，与 `--resume` 互斥——结构改造消融的省时通道（协议见 `docs/chroma12_结构改造任务_v1.md`） |
| `trainlog.py` | stdout/stderr tee 进 run 目录 `train.log` |
| `model_index.py` | 扫 `runs/**/*.pt` 给页面列表（含兼容性判定） |
| `check_ckpts.py` | CLI：按「能否直接用于复述」列出所有 ckpt |
| `taglint.py` | run tag 命名规范校验（AGENTS §8）：正则 `^.+_[ab]\d+(-\w+)?(_s\d+)?$` + 数据集特征字母登记表 `DATASETS` + role 位/目录一致性；`--scan` 扫 runs/，**run_checks 集成（不合规=红）** |
| `inference.py` | 复述推理（加载/热替换/`infer(pcm)`）。三个硬口径：① 特征先落 **float16** 再归一化（训练侧 pack 就是 f16；float32 直算会让 std 极小的 bin 放大千级噪声，实测把上行音阶全判成 C4）；② note 判决阈值跟随 `ckpt["thr_note"]`（train_bridge 在 **calib** 上扫出来的，R14/R16），显式传 thr 才覆盖；③ 解码默认值读 `decode_profile.json`（R22）。**CR2 runner 接口的参考适配基于它——动接口须过 intake/canary 一致性（H2/H4）** |
| `infer_stageB.py` | `denoise`（rounds=1 + commit=pos，见 4.3 第 4 条）+ `frames_to_events`（off 默认走 note 下降沿 `off_from="edge"`：实测 off F1 0.89 vs dur 派生 0.52；边沿求解已向量化，推理 137→42ms/段）。CLI `--thr_note` 默认跟随 ckpt（离线旁路已封堵，R16） |

### 4.2 已归档

原"可能过期"清单已迁至 `docs/脚本考古.md`；动归档脚本前自行检查确认，
不作为现行依据，不引用其结论。

### 4.3 使用规则

1. 回答里**只引用 4.1A/4.1B 的脚本**作为现行依据；要动归档脚本
   （docs/脚本考古.md），需要自行检查确认。
2. 新建脚本一律登记进 4.1A（仅当属于口径/评测层）或 4.1B（实现层，写用途），
   并遵守第 1 节的落盘规则。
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
   `_diag_fix.py`，改完须 harness 版本发布 + 双库同步（PK 变更流，H7）。
5. **note 判决阈值必须从数据里扫（不是 0.5）**：自动 `pos_weight=(1-q)/q`
   把正例概率压在 0.5 附近（贝叶斯最优 p*≈0.5），边界糊 → 0.5 直出大量
   误触发（`test_thr_calibration` 固化为红线测试）。`train_bridge` 每个
   epoch 在 **calib split** 上扫 `THR_SWEEP`（R14：val 专心选模/早停，
   dev_test 只读），把事件级 F1 最优的阈值写进 `ckpt["thr_note"]`，
   `inference`/`echo_bridge`/`infer_stageB` CLI 自动跟随（显式 thr 才覆盖）。
   实测 scale7b：thr 0.5→0.98，事件级 on F1 0.65→0.92。
6. **验收口径（chroma12 轮起）**：验收线由内容定义 **CR5 锚定机制**决定——
   门槛 = 参考实现逐族成绩 − 容许带（当期公示），另有**不回退条款**：
   F1 mono 族盲测 on F1（3 种子均值）≥ scale12 轮 fresh 3 种子基线均值
   − 2×CI 半宽 ≈ **0.93**。低于线先查 `thr_note`/特征 f16 对齐/`off_from`，
   再动模型。历史基线数字（旧口径参照）见 docs/PK_合规改造说明.md §3、
   docs/乱按泛化升级计划_v1.md 附录 A。
7. **PK 红线与提交**：提交前 `run_checks.ps1` 全绿（R19 八项红线 + 契约/
   切分/norm_scope 审计）；指标代码改动必须先更新 golden（`tests/golden/`
   + `_make_golden.py`）并在报告第 0 节声明；统计宣称规则（≥3 seeds、
   bootstrap CI、McNemar）见 docs/PK_规范_v1.0.md §R11/第 4 章。
8. **调度随数据量缩放（2026-10-25 实验固化）**：训练数据量 ×k ⇒ 每 epoch
   步数 ×k，epoch 需按 ~k× 补偿且 patience ≥20（数据减半时 20ep/patience8
   三种子 0.70–0.93 大方差，120ep/patience20 后 0.93–0.96）；声学代理同理
   （30→200ep，val wMAE 4.66→3.09dB）。扩分布方案与实验证据见
   docs/乱按泛化升级计划_v1.md。

---

## 5. 双角色操作规程（委员会 = 参赛方之一）

1. **身份纪律**：委员会动作（harness 发布、vault 读写、盲测执行、榜单登记）
   只落 `F:\ModelPK-chroma12v1\`；参赛动作（造数/训练/提交包）落本仓库。
   两边产物与提交信息标明身份，不混写。
2. **盲测纪律**：`b*` 段名与盲测 pack 指纹禁入本仓库（§1 规则 8）；代码不
   引用 vault 路径；盲测窗口期 vault 只读；`pk_audit`（建成后）可自扫工作区。
3. **提交通道（dogfood）**：本队提交与外部参赛方走同一 intake 通道
   （`pk_intake` 建成前按 R24 提交包结构，`make_submission.py` 组装），
   一视同仁，intake 记录公开。
4. **外部数据**：自选数据须 `data_manifest.json` 申报 + gain_sig/hop 契约；
   禁盲测/dev_test 派生（CR7/OM6）。
5. **证据回流**：我们的实验优先走标准链路（split_manifest → pack → 训练 →
   校准 → eval → McNemar），结论归档 docs/；经评审后进上位文档/规范——
   这是"检验过的流程升格为标准"的日常通道。

---

## 6. 协助用户处理模型问题

- 要判定模型性能，不得偏信注释，需要用事实说话，
- 解决模型性能问题时，需要先从模型定位的角度思考性能目标，从目标导向产生技术或函数选型。
- 会话总结时，不向用户推荐任务关联度弱的提议。
- 确认模型链路产物未过期（有时候py更新了指标打印，但没重训练会导致指标理解错误）
- 不得偏信注释，做实验论证，保留有效的实验证据（脚本，输出）
- 回答用户额外问题时，只做陈述，提供与问题高度相关的建议，减少反问避免打断用户思路。话题优先级，新插入问题->待办任务。
- 当完成对模型的实际提升时，需要确认改动不会破坏应用层server.py+echo_bridge.py调用模型的推理的功能

---

## 7. 环境与机器使用注意事项（原 README 迁入，2026-10-25）

- **Python/torch**：`H:\Python\Python310\python.exe`（3.10.7，torch 2.6.0+cu126，
  CUDA 可用）；`pytorch.bat` 只是它的别名入口；依赖清单 `requirements.txt`。
- **默认渲染 VST**：Pianoteq 6（`C:\Program Files\Vstplugins\`）；换 VST / 改
  插件参数必须重标定（§1 表 gain_config 行）。
- 本项目与 FreePiano 无关（只是历史目录位置曾在其下）。
- **机器共享纪律**：本机 CPU/MEM/GPU 与其他任务共享，不保证独占——合理
  规划用量用时，减少低效用法；允许空闲时全量占用，但**避免长时间满量
  占用**。决定用就放量（吞吐铺到 ~80%、给系统留余量），不要拉起进程又
  不放量纯排队。训练轮数多时建议二分/三分分段（`--resume` 语义见 §3.0）。
- **Warm Start（跨 tag 初始化，≠ --resume 续训）**：只改日志/history 格式
  且模型结构兼容时，可用 `train_acoustic --init <旧tag>/last.pt --ft_lr <lr>`
  从既有权重起步（历史示例见 git 旧 README，原命令工作目录已失效）。

---

## 8. run tag 与数据集命名规范（2026-10-25 定，taglint 正则校验强制）

新训练 run 的 tag 一律：

```
<dataset>_<role><gen>[-<variant>][_s<seed>]
```

**字母含义**（role 位固定，只有以下两个）：

| 字母 | 含义 | 产物位置 |
|---|---|---|
| `a` | **a**coustic 声学代理（`train_acoustic`） | `runs/acoustic/<tag>/` |
| `b` | **b**ridge ECHO 主模型（`train_bridge`） | `runs/bridge/<tag>/` |
| `<gen>` 数字 | 谱系代数：换数据版本 / 换 proxy / 改 model_cfg 才 +1 | — |
| `-<variant>` | 消融/尝试短标签（`-e200`/`-lam03`/`-d384`），**不占代数位** | 写进该 run 的 manifest.json |
| `_s<seed>` | R11 正式种子（`pk_contract.SEEDS`=1234/2345/3456） | 正式提交/多种子宣称 |

**解析规则（消歧关键）**：从右往左——先剥 `_s<seed>`，再剥 `-variant` 与
`_<role><gen>`，剩余**全部**是数据集名。数据集名可含下划线与自己的代数/
特征字母（`scale7b`、`scale12h`、`chroma12v2`），永远在数据集名内部，
与 role 位不冲突。

**数据集特征字母必须登记**（先登记、再开训；`taglint.py` 的 `DATASETS`
表与本表同步维护）：

| 数据集名 | 特征字母 | 含义 | 状态 |
|---|---|---|---|
| `scale7` | —（无标记 = 第一代 v1 profile） | 紧贴、固定力度 | 已归档 `H:\pk_archive` |
| `scale7b` | `b` | 第二代数据集口径（v2 profile：音间留隙 60–120ms、4 档力度） | 现行（run_checks 审计依赖） |
| `scale12b` | `b` | 同 `scale7b`，12 半音 | 现行 |
| `scale12h` | `h` | **h**alf：训练集减半精选（`curation_plan.json` 溯源） | 实验 |
| `single` | — | 单音训练集 | 现行 |
| `music` | — | 组合生成音乐（music_composed 链） | 归档 |
| `chroma12` | —（升版用 `v2` 后缀，如 `chroma12v2`） | chroma12 轮场景族数据集 | 现行（已登记，pack `9b7ad945…`） |

**校验（强制）**：正则 `^.+_[ab]\d+(-\w+)?(_s\d+)?$`；`taglint.py` 校验
正则 + 数据集登记表 + role 位与所在目录一致性，`--scan` 扫 `runs/`，
**已集成 run_checks（不合规 = 提交门红）**。

纪律：
1. 代数位只留给谱系迭代；消融一律 `-variant`，且参数写进该 run 的
   manifest.json 可追溯；
2. 历史 tag 不回改（eval json / ckpt 契约引用路径）；存量孤例
   `music_c1`/`music_c2`（c=bridge 规范前字母）在 taglint 白名单，
   **只许存量、不许新增**；
3. 未登记的数据集前缀（含新特征字母）直接 FAIL——新数据集先在本表与
   `taglint.DATASETS` 登记，再开训。
