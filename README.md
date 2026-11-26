# PianoLLM —— 钢琴复述（Echo）模型与其应用

一句话：把"听到的钢琴声"复述成 MIDI 事件——声学模型固化 VST 钢琴的声学
特性，ECHO 模型在此基础上从音频实时输出音符事件；页面 App 提供采集、
渲染、复述的全流程操作。
![alt text](image.png)
## App（应用侧）
- **`server.py` + `static/piano.html`**：单页应用，模型应用的唯一进程入口。
  - ASIO 音频引擎（`asio_engine.py`）+ VST3 宿主（`vst_host.py`，默认
    Pianoteq 6）+ MIDI 键盘输入（`midi_input.py`）；
  - 实时采集（`recorder.py`：RMS 触发、音频+MIDI 同时钟）；
  - 模型列表热替换（`model_index.py` 扫 `runs/`，兼容性判定）；
  - 复述窗（echo_bridge 复述桥：播放一段，模型跟着复述；gap 统计与
    离线评测逐位同源）；
  - 钢琴卷帘（`piano-roll.js`）；页面卷轴与复述结果一键导出
    `recordings/roll_*.mid`、`recordings/echo_*.mid`。
- 应用层不含任何训练/数据处理逻辑；模型加载只经 `inference.PianoInference`
  （ckpt 契约校验 + thr_note 跟随 + f16 特征口径）。

## 背后的实现（简述）

两级模型 + 一条数据管线：

1. **声学代理（acoustic）**：MIDI 帧 → 295-bin CQT dB，在固定渲染标定
   （`gain_config`）下固化 VST 的声学特性；
2. **ECHO 模型（bridge）**：冻结代理 + 4 头（note/onset/velocity/pedal，
   另有 dur 头），音频条件、denoise 解码（rounds=1 + commit=pos），
   note 判决阈值在 calib split 上扫出并写入 ckpt。

数据链：MIDI（场景生成器 / 实时采集）→ VST 离线渲染（固定增益）→
PACK 单文件（`packio`，CQT 特征与归一化统计随 pack 走）→
`split_manifest` 切分（单一权威）→ 训练（`train_acoustic` →
`train_bridge`）→ `eval_echo_gap` 评测（与线上同口径，附录 A 指标）。

本仓库同时是 **PK harness 源**（口径与评测代码的权威实现，AGENTS.md
§4.1A）与**参赛方工作区**——角色与治理见 AGENTS.md §0 / §5。

## 延伸阅读

| 文档 | 内容 |
|---|---|
| `AGENTS.md` | 仓库操作规则：角色与文档层级 / 数据落盘 / 常用命令 / 脚本清单（口径层 vs 实现层 vs App） / 双角色规程 / 环境与机器使用 |
| `INFRA.md` | 架构与工作流：三层架构（口径/评测层 · 研发层 · App）+ 管线图 + 节点清单 + 训练落盘与断点续跑契约 |
| `docs/` | PK 治理文档（chroma12 内容定义/运作模式/harness 方案）、乱按泛化升级计划、脚本考古等 |
| `diray/` | 开发日志（含模型定位与数据要求的讨论） |
