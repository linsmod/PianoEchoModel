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

- 目录名过长（绝对路径 >240，Windows 260 限制）时**逐层等长缩写**（深度不变），末层加 8 位路径哈希。
- 扰动（移调/力度/起音抖动/时长/丢音/八度）由「数据集 seed + 路径哈希」决定，重跑一致。
- `features.npz` 在渲染进程内直接算（纯 numpy mel/cqt），不用二次读盘。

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





