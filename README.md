本项目与FreePiano 无关，只是放在该目录下

一阶段，采样框架基础，
界面：server.py + static/piano.html



二阶段 PianoSoundLLM.md
MIDI +vst渲染 + =测试数据，
H:\Program Files\Ardour8\share\ardour8\media\MIDI Chords
创建测试数据时，随机扰动原始notes音高/力度/时延，制造多样性测试数据
工具要支持并发渲染

## 环境
torch：pytorch.bat

## 默认VST目标
Pianoteq 6

产物：
vst_render.py
build_dateset.py
model.py

## 数据生成（Ardour8 素材，一对一）

一个源 MIDI 目录 = 一个数据集根，一个 .mid = 一个目录（层级照搬源目录，去掉 .mid）：

| 源目录 | 输出 |
| :--- | :--- |
| `H:\Program Files\Ardour8\share\ardour8\media\MIDI Chords` | `dataset/ardour8/chords/<…子目录>/<曲名>/{out.wav,events.jsonl,meta.json,features.npz}` |
| `H:\Program Files\Ardour8\share\ardour8\media\MIDI Progressions` | `dataset/ardour8/progressions/<…子目录>/<曲名>/…` |

```powershell
# 全量（两对一起；先 Progressions 后 Chords；渲染完可直接 --build 生成 manifest/stats）
H:\Python\Python310\python.exe gen_chord_dataset.py --preset ardour8 --workers 10 --features --build
# 断点续跑：已完成的目录自动 skip；只重算特征不用重渲染
H:\Python\Python310\python.exe gen_chord_dataset.py --preset ardour8 --workers 10
```

- **VST 实例常驻**：每个 worker 进程 load 一次插件，从队列里连续领任务，收工才 unload
  （每段付 ~2.5s 初始化的浪费已消除；实测 3.3s/段 → 0.9s/段）。
  复用前会跑 3s 静音（all-sound-off/踏板抬起）清混响尾巴；`--no-reuse-vst` 可退回每段新建。
- 目录名过长（绝对路径 >240，Windows 260 限制）时**逐层等长缩写**（深度不变），末层加 8 位路径哈希。
- 扰动（移调/力度/起音抖动/时长/丢音/八度）由「数据集 seed + 路径哈希」决定，重跑一致。
- `features.npz` 在渲染进程内直接算（纯 numpy mel/cqt），不用二次读盘。

## 复述（echo）：我弹什么，模型弹什么

单进程：模型推理直接跑在 server 里（`inference.PianoInference`，torch 延迟加载）。

```powershell
# 必须用带 torch 的 Python 启动 server（否则复述卡会报"没有 torch"，其余功能正常）
H:\Python\Python310\python.exe server.py 8080
# 打开 http://127.0.0.1:8080/ → 加载页会多一步「加载 LLM 复述模型」（~2.4s，
# 与设备/音源/MIDI 并行；这一步是可选的，失败也照常进入）
# 进入后点「LLM 复述」卡片启动 → 弹几句 → 停手约 0.7s 自动复述
```

链路：引擎音频回调把**插件输出**写进 30s 环形缓冲 → 复述时取最近 N 秒 →
`PianoInference.infer()`（mel/cqt → 迭代去噪 → MIDI 事件）→ 回到引擎按事件时间重弹
（`src="echo"`，不计入 ground truth）→ 同时用按键日志（`src="user"`）算 gap。

卡片显示（gap 口径与离线评估一致，±50ms 同键匹配）：

| 显示项 | 含义 |
| :--- | :--- |
| 副标题 F1 / 命中 / 时延 / 力度 | 复述出来的音 vs 你实际弹的音（起音按 note 上升沿，与写入 MIDI 一致） |
| 灯色 | 灰=未启动、蓝=推理中、绿=就绪、红=模型/音频出错（悬停看原因） |

接口：`POST /api/echo/{config,trigger,panic,model}`、`GET /api/echo/state`
（`/api/echo/model` 的 `action=load|unload` 对应模型的懒加载/释放显存）。

### ckpt 契约（训练 / model.py / infer 三者一致）

训练时把契约写进 `ckpt["contract"]`（`ckpt_meta.py`）：阶段、`arch_sig`（state_dict 的
key+shape 指纹）、preset/model_cfg、`n_vel/n_notes/n_pedal`、`hop_ms`、
`stats_md5`（dataset_stats.json 指纹）、`code`（model.py / infer_stageB.py 的 md5）。

加载前校验，任一项不符就**拒绝**（保留旧模型）：

| 检查 | 失败含义 |
| :--- | :--- |
| stage == B | 阶段A/声学代理没有音频分支，不能做复述 |
| arch_sig（用当前 model.py 重建后比对） | pt 与现在的模型结构不同（改过层数/维度） |
| hop_ms / n_vel | 时间网格或力度桶不一致，事件时间/力度会整体错 |
| stats_md5 | 训练用的归一化统计与当前 `dataset_stats.json` 不同（最隐蔽的"过期"） |
| code 指纹（warn） | model.py 训练后被改过，建议重训 |

```powershell
H:\Python\Python310\python.exe check_ckpts.py --refresh   # 列出所有 ckpt 能不能用及原因
```

前端「模型…」里不兼容的行会置灰、标红原因，点击拒绝切换；`POST /api/echo/model`
即使绕过前端也会被服务端拒绝。

### 模型热替换（训练时不用重启 server）

server 启动即开始监听 ckpt（`ECHO_CKPT` 或 inference.py 默认路径）与 stats：

```powershell
$env:ECHO_WATCH_SEC="2"       # 轮询间隔（秒）
$env:ECHO_WATCH_MIN_SEC="15"  # 两次热替换的最小间隔（训练中每 epoch 刷 best.pt 时防抖动）
```

- torch.save 写完（同一签名连续两次轮询）才加载；正在跑的推理用旧模型跑完，**之后的请求自动用新模型**；
- 加载失败（文件写了一半/不是 ckpt）→ 记 `watch.error`，**继续用旧模型**，同一份坏文件不重试；
- 状态：`GET /api/echo/state` → `state.model.watch = {enabled,reloads,error,ckpt_mtime,loaded_mtime}`，
  以及 `state.model.{epoch, ckpt_time}`；卡片副标题显示在用模型的 `ep24 · 10-21 09:42`（ckpt 文件时间戳）。

注意：
- 采样率建议 48k（模型训练在 48k，不做重采样）。
- 复述是**乐句级**：默认取最近 5 秒，推理实测 **~0.6s**，然后整段重弹（不是逐音实时跟随）。
- `inference.py` 的 stats 要与训练数据一致（默认 progressions 的 dataset_stats.json）。

## 阶段B（M3）音频条件 + 迭代去噪推理

```powershell
# 训练：音频(mel+cqt)条件 + audio_dropout + 辅助头(音频->在响哪些键)
.\pytorch.bat train_stageB.py --root dataset/ardour8/progressions --preset mid \
    --init runs/stageA/chords_baseline/best.pt --epochs 30 --batch 4 \
    --window_sec 8 --hop_sec 4 --tag prog_audio
# 推理：音频 -> 全[MASK] -> N 轮迭代去噪 -> MIDI，并输出无音频对照
.\pytorch.bat infer_stageB.py --ckpt runs/stageB/prog_audio/best.pt \
    --root dataset/ardour8/progressions --split test --rounds 6 --init aux --save-midi out_midi
```

链路要点：
- 音频融合：`LN(audio_proj(audio))` 加到帧 embedding（§4.3 起步方案），`--audio_dropout 0.15`。
- 防忽略：①训练时整段音频置零；②辅助头 `aux_note`（音频→该帧在响哪些键，**必须带 pos_weight**，
  否则塌成常数）；③val 同时算「有/无音频」loss，差值 = §9 条件依赖。
- 推理：`init=aux` 用辅助头粗预测当初始 MIDI（§6 允许），再按置信度逐轮解锁；
  收尾再前向一次专门取力度；起音由 note 上升沿派生（onset 头目前无 key 判别力）；
  `min_on/min_off` 去抖（默认 30ms/15ms）。

60 段探针（48/6/6，mid 5.05M，24 epoch）实测：

| 指标 | 有音频 | 无音频（对照） |
| :--- | :--- | :--- |
| note F1（全掩起步推理） | 0.227 (P0.13/R0.88) | 0.008 |
| onset 事件 F1（派生上升沿） | 0.099 | 0.006 |
| velocity MAE (0-127) | 21.5 | 21.7 |
| pedal F1 | 0.625 | 0.608 |
| 辅助头 note F1 / AP | 0.370 / 0.243 | – |

结论：链路通了、音频依赖明确（28×），但绝对精度低 —— 48 段训练数据 + onset 头架构缺陷，待优化。

## 阶段A（M2）真训练 + 量化基线

```powershell
# 训练（整段输入，val 选模型，存 best/last/history）
.\pytorch.bat train_stageA.py --root dataset/chords --preset mid --epochs 150 --batch 8
# 单独评估（random/tail/blind 三种掩码口径，阈值在 val 上扫完套到 test）
.\pytorch.bat eval_stageA.py --ckpt runs/stageA/chords_baseline/best.pt --split test
```

产物：`runs/stageA/<tag>/{best.pt,last.pt,history.json,baseline_test.json}`

基线（dataset/chords 100 段，mid=5.05M，best=ep145，test 10 段，掩码率 0.5）：

| 口径 | note F1@.5 / best-F1 / AP | onset 事件级 F1 | velocity MAE(0-127) | pedal F1 / AP |
| :--- | :--- | :--- | :--- | :--- |
| random（与训练同分布） | 0.442 / 0.469 / 0.429 | 0.000 | 28.2 | 0.954 / 0.984 |
| tail（后半段全掩） | 0.490 / 0.490 / 0.466 | – | – | 0.844 / 0.897 |
| blind（全掩，无上下文） | 0.005 / 0.265 / 0.161 | 0.000 | 27.5 | 0.691 / 0.644 |

已知问题（M3 前必须处理）：
- **onset 头学不出来**：帧和式 embedding（§3.2 各 key 相加）丢掉 key 身份，
  实测 frame0 被掩正/负样本的 onset 概率完全相同（均 0.057）→ 无 key 判别力；
  帧级正样本仅 0.008%，pos_weight 上调到 1000 仍无效（见 runs/stageA/chords_pw1000）。
- **数据没有时间结构**：每段录制 = 1 个和弦（t=0 按下、3s 抬起），onset 全在 frame0，
  因此 onset 指标在本数据上不可信；M3 需要多和弦序列（同一 MIDI 里的和弦序进拼接）。
- 100 段/6 分钟数据量下 val/test 各只有 10 段，指标方差大，仅作相对参考。





