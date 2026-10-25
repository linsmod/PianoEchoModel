# INFRA.md —— 架构与工作流

- 定位：阐明系统的**架构分层**与**数据/训练/推理工作流**——"长什么样、
  怎么流动"。操作规则与命令见 `AGENTS.md`（§3 常用命令、§4 脚本清单、
  §7 环境与机器使用）。
- 2026-10-25 重构：对齐双角色结构与现行 pack 链路（原图为 ardour8 全量 +
  两阶段 + cache 特征时代快照，已过时）；场景分组职责移交 AGENTS §4；
  5ms 旧命令留档迁 `docs/脚本考古.md`。

## 1. 系统架构（三层 + 一条边界）

| 层 | 内容 | 变更义务 |
|---|---|---|
| **口径/评测层**（委员会 harness 源，当前冻结 **harness/v0.5**） | `pk_contract.py`（契约常量/指纹/hop 硬闸，schema echo_gap/v3）、`pk_stats.py`（指标唯一实现 A.1–A.10）、`pk_intake.py`/`pk_blind_eval.py`/`pk_registry.py`/`pk_audit.py`（H2/H4/H5/H6 提交准入→盲测→榜单→审计）、`pk_runner.py`（CR2 接口）、`split_manifest.py`（切分权威）、`packio.py`/`pack_stats.py`（pack 标准 + 分布审计）、`eval_echo_gap.py`、`ckpt_meta.py`（含 lineage 溯源栈）、`decode_profile.json`、`tests/golden/` + `tests/runner_canary/` + 红线 15 项、`run_checks.ps1` | 动 = 动标准：golden 先行 + run_checks 全绿 + 指纹登记/变更流（AGENTS §4.1A；H7 版本发布） |
| **研发层**（数据/训练/推理，参赛自由） | 造数 `gen_*` / `vst_render.py`；训练 `train_acoustic.py` → `train_bridge.py`（`model.py` / `echo_loss.py` / `echo_metrics.py` / `dataset_torch.py`）；推理 `inference.py` / `infer_stageB.py` | 落盘规则（AGENTS §1）+ 应用层实链路验证 |
| **应用层（App）** | `server.py` + `static/`（单页应用）、`asio_engine.py`、`vst_host.py`、`midi_input.py`、`sessions.py`、`recorder.py`、`echo_bridge.py` | 模型研发一般不动；对称红线（AGENTS §4.1B 应用侧） |

**唯一模型边界**：App 层加载模型只经 `inference.PianoInference`（ckpt 契约
校验 + thr_note 跟随 + f16 特征口径 + decode_profile 解码默认）。应用层
不含任何训练/数据处理逻辑。

## 2. 数据与训练工作流（管线图）

现行主链（命令版七步流程见 AGENTS §3.0）：

```
 源素材                                          实时采集
 ├ gen_scale_dataset.py（scale 系场景造数）      recorder.py / 页面 REC
 ├ gen_ardour8_music.py（ardour8 按需变体）           │
 └ H:\...\media（外部素材库，按需读取，禁拷入）       │
       │                                             │
       ▼                                             │
 dataset/<set>/<段>/{out.wav, events.jsonl,          │
                     meta.json}（+根级 gen_meta.json）│
       │                                             ▼
       ▼                                       recordings/（AGENTS §1 表）
 split_manifest.py ──► split_manifest.json           │
 （train/val/calib/dev_test；p* 探针恒归 dev_test）   └─（遗留支线）──► serialize.py /
       │                                                   build_dataset.py → features.npz
       ▼
 audio_grid.py --build-cache --pack
 （CQT 295bin、hop=6ms、清 NaN；norm 只累计 train+val
  并嵌 trailer：norm/norm_scope —— R3 防泄漏）
       │
       ▼
 F:\packs\<set>.pack ◄── pack_stats.py（分布审计 + dataset_stats.json + stamp）
       │
       ├───────────► train_acoustic.py ──► runs/acoustic/<tag>/
       │               （声学代理：MIDI 帧 → 295bin CQT dB）     │ best.pt（冻结）
       ▼                                                          │
 train_bridge.py ◄────────────────────────────────────────────────┘
 （ECHO 模型：4 头 + 冻结代理 L_ac + aux；
   calib 上扫 THR_SWEEP → ckpt["thr_note"]，R14）
       │
       ▼
 runs/bridge/<tag>/{best,last}.pt + contract（契约三件套，AGENTS §1 规则 2）
       │
       ├──────────► eval_echo_gap.py ──► eval/<UTC>_<decode>/echo_gap.json
       │              （dev_test 全量；pk_stats 指标 = 与线上逐位同口径）
       ├──────────► model_index.py / check_ckpts.py（体检 / 页面模型列表）
       ▼
 inference.py（PianoInference：f16 特征 / thr 跟随 / decode_profile 默认）
       │
       ▼
 echo_bridge.py（线上复述出口：rounds=1 + commit=pos；_gap 委托 pk_stats）
       │
       ▼
 server.py ◄── static/piano.html（App：ASIO 引擎 + VST 宿主 + MIDI 键盘 + 卷帘）
```

要点：

- **pack 是数据枢纽**：wav+events → CQT 特征 + norm（只累计 train+val）+
  norm_scope 单文件落 `F:\packs\<set>.pack`；切分权威 split_manifest 与 pack
  强对账（R2），不一致直接报错退出；pack 写入只走 `packio.PackWriter`。
- **声学代理 → ECHO 模型是顺次依赖**：数据变了必须换新 proxy 重训
  （AGENTS §2）；gain_sig 渲染标定不一致时 train_bridge 硬退出。
- **评测与线上逐位同源**：eval_echo_gap 与 echo_bridge._gap 都委托
  pk_stats；容差/解码默认统一取自 pk_contract / decode_profile（R22）。
- **recordings → serialize/build_dataset → features.npz 是遗留回流支线**
  （旧目录模式，仅历史链路；现行数据一律 pack）。

## 3. 节点清单

| # | 节点 | 输入 → 输出 | 脚本 |
|---|---|---|---|
| N1 | 场景造数 | 源 MIDI/参数 → `dataset/<set>/<段>/`（wav+events+meta，根级 gen_meta） | `gen_scale_dataset.py`、`gen_ardour8_music.py`、`gen_single_note_dataset.py`、`gen_chord_dataset.py`（按需）、`vst_render.py`（渲染内核） |
| N2 | 切分权威 | 数据根 → `split_manifest.json` | `split_manifest.py` |
| N3 | pack 构建 | 数据根 → `F:\packs\<set>.pack`（数据+特征+norm/norm_scope） | `audio_grid.py`、`cqt_spectrum.py`、`packio.py`（唯一写入口） |
| N4 | 分布审计 | pack → `dataset_stats.json` + trailer stamp | `pack_stats.py` |
| N5 | 声学代理 | pack → `runs/acoustic/<tag>/` | `train_acoustic.py` |
| N6 | ECHO 模型 | pack + 代理 best.pt → `runs/bridge/<tag>/`（thr_note 随 ckpt） | `train_bridge.py`（`model.py` / `echo_loss.py` / `echo_metrics.py` / `dataset_torch.py`） |
| N7 | 评测 | ckpt + dev_test → `echo_gap.json`（版本化目录） | `eval_echo_gap.py` + `pk_stats.py` |
| N8 | 推理 | ckpt + PCM → MIDI 事件流 | `inference.py`、`infer_stageB.py`（`decode_profile.json`） |
| N9 | 线上出口 / App | 设备 + PCM → 声音、复述、gap、MIDI 导出 | `echo_bridge.py`、`server.py`、`static/`、`asio_engine.py`、`vst_host.py`、`midi_input.py`、`sessions.py`、`recorder.py` |
| N10 | 体检 / 选型 | `runs/**` → 列表 + 兼容性判定 | `model_index.py`、`check_ckpts.py`、`ckpt_meta.py` |
| N11 | 提交包 | ckpt×3 seeds + 自评 → `submissions/` | `make_submission.py` |
| — | 口径层（横切全链） | 契约常量 / 指标 / 金标准 / 一键检查 | `pk_contract.py`、`pk_stats.py`、`tests/golden/`、`run_checks.ps1` |
| — | 遗留回流支线 | `recordings/` → `features.npz`（旧目录模式） | `serialize.py`、`build_dataset.py` |

（原"场景分组（S0–S7）"一节已删：按"想干什么"分组的职责由 AGENTS §4
承担——4.1A 口径层 / 4.1B 应用侧+研发侧，与双角色治理对齐。）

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
缺 contract 的 `runs/bridge/*` 会被 `model_index` 判"架构不一致"：页面选不了、
`inference.py` 拒载（历史坑：`runs/bridge/bridge5`）。契约自动携带渲染标定
指纹（gain_sig），标定不一致硬校验退出。

### 4.3 `--resume`（断点续训）

一律从**同 tag 同目录**的 `last.pt` 恢复，不是新入口：

| 脚本 | 恢复内容 |
|---|---|
| `train_acoustic.py` | model + opt + best + history |
| `train_bridge.py` | model + opt + best_val + history |

注意：

- `--epochs` 是**总** epoch 数；`last.pt` 恢复出的 start_ep > `--epochs` 时
  抬高到 start_ep、该段**只跑 1 轮**（`train_bridge.py:613` /
  `train_acoustic.py:521`）——续训要给"上段结束轮数 + 本段轮数"。
- `--patience` 是**段内相对值**（每段 stale 从 0 重数）。
- 换 tag = 从头训；跨 tag 热启动用 `--init`（+`--ft_lr`，AGENTS §7），那
  不是 resume。
- 换了数据/架构/统计（AGENTS §2 的依赖变化）时不要 resume 旧 last.pt，
  直接新 tag。
- 调度纪律：训练数据量 ×k ⇒ epoch 按 ~k× 补偿、patience ≥20
  （AGENTS §4.3 第 8 条，2026-10-25 实验固化）。
