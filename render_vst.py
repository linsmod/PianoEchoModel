# -*- coding: utf-8 -*-
"""render_vst.py -- 离线把插件输出渲染成 WAV（完全不经过 ASIO）。

用途：把“插件自己渲染出来的声音”和“我们写进驱动缓冲的声音”两条链路分开。
  * WAV 也是放屁声  -> 问题在插件侧（通道数 / 块大小 / 采样率 / 状态块）
  * WAV 干净        -> 问题在 ASIO 写出路径（格式 / 块长度 / 回调时序）

用法：
  python -u render_vst.py                          # 自动找插件 + 用已保存的音色
  python -u render_vst.py "D:\\...\\Kontakt.dll" --sr 48000 --block 528 --seconds 3
  python -u render_vst.py --no-state               # 不恢复音色（Kontakt 会是空的，没声音）

分析内容：峰值/RMS/NaN/削波、每 100ms 的 RMS 包络、块边界不连续度
（后者专门用来判断“按块频率的爆音/放屁”）。
"""
import os
import sys
import wave

import numpy as np

import vst_host as vh
from asio_engine import AsioEngine
from vst_host import VSTPlugin, enumerate_vst_plugins

ARGS = {"path": "", "sr": 48000.0, "block": 528, "seconds": 3.0,
        "out": "render_out.wav", "note": 60, "state": True, "perblock": False}

argv = sys.argv[1:]
i = 0
while i < len(argv):
    a = argv[i]
    if a == "--no-state":
        ARGS["state"] = False
    elif a == "--perblock-startstop":
        ARGS["perblock"] = True
    elif a.startswith("--"):
        key = a[2:]
        i += 1
        if key not in ARGS:
            raise SystemExit("未知参数: %s" % a)
        ARGS[key] = type(ARGS[key])(argv[i]) if not isinstance(ARGS[key], str) else argv[i]
    else:
        ARGS["path"] = a
    i += 1

sr = float(ARGS["sr"])
block = int(ARGS["block"])
note = int(ARGS["note"])

path = ARGS["path"] or (enumerate_vst_plugins()[0]["path"] if enumerate_vst_plugins() else "")
if not path or not os.path.exists(path):
    raise SystemExit("找不到插件，请把 Kontakt 的 dll 路径作为第一个参数传入")

print("插件: %s" % path, flush=True)
print("配置: %.0f Hz / %d 样本/块 / %.1fs" % (sr, block, ARGS["seconds"]), flush=True)

v = VSTPlugin(path).load()
info = v.info()
print("通道: in=%d out=%d  is_synth=%s  flags=0x%x"
      % (v.num_in, v.num_out, info.get("is_synth"), int(v.effect.flags)), flush=True)

restored = 0
if ARGS["state"]:
    eng = AsioEngine()                      # 只用它的命名规则算状态文件，不启动线程
    eng.vst_info = {"path": path}
    f = eng._vst_state_file()
    if f and os.path.exists(f):
        data = open(f, "rb").read()
        ok = v.set_chunk(data)
        restored = len(data) if ok else 0
        print("状态块: %s (%d 字节, 恢复=%s)" % (os.path.basename(f), len(data), ok), flush=True)
    else:
        print("状态块: 没有保存的音色（Kontakt 内会是空机架）", flush=True)

if v.refresh_io():
    print("恢复后通道: in=%d out=%d" % (v.num_in, v.num_out), flush=True)

v.start(sr, block)
print("start 完成: sr=%.0f block=%d running=%s" % (v.sample_rate, v.block_size, v.running), flush=True)

# 一个和弦，保证有持续音，便于观察包络与块边界
for n, vel in ((note, 100), (note + 4, 96), (note + 7, 92)):
    v.note_on(n, vel, 0)

nblk = int(round(ARGS["seconds"] * sr / block))
left, right = [], []
for k in range(nblk):
    if ARGS["perblock"]:
        # 复现旧行为：每块都 start/stop process（VST2 里这属于“整条流”的边界，
        # 不是每块一次；用来验证它是否会把插件声音撕成按块的咕噜声）
        v.dispatch(vh.EFF_START_PROCESS, 0, 0, None, 0.0)
    outs = v.process([], block)
    if ARGS["perblock"]:
        v.dispatch(vh.EFF_STOP_PROCESS, 0, 0, None, 0.0)
    if not outs:
        print("第 %d 块没有输出（插件未 running？）" % k, flush=True)
        break
    left.append(np.array(outs[0], dtype=np.float32, copy=True))
    right.append(np.array(outs[1], dtype=np.float32, copy=True)
                 if len(outs) > 1 else np.zeros(block, dtype=np.float32))

v.note_off(note, 0)
v.stop()
v.unload()

if not left:
    raise SystemExit("没有渲染到任何数据")

L = np.concatenate(left)
R = np.concatenate(right)


def stats(x, name):
    bad = int(np.count_nonzero(~np.isfinite(x)))
    clip = int(np.count_nonzero(np.abs(x) > 1.0))
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    print("  %s: peak=%.4f rms=%.4f 非有限=%d 削波样本=%d"
          % (name, float(np.max(np.abs(x))) if x.size else 0.0, rms, bad, clip), flush=True)


def envelope(x, win):
    m = len(x) // win
    if m < 2:
        return np.array([0.0])
    seg = x[:m * win].reshape(m, win)
    return np.sqrt(np.mean(seg * seg, axis=1))


def block_seams(x, bs):
    """块边界处的样本跳变 / 块内典型跳变：>1 说明每块接缝有明显断点。"""
    if len(x) <= bs * 2:
        return 0.0, 0.0
    seams = np.abs(np.diff(x[bs - 1::bs]))
    inner = np.abs(np.diff(x[:len(x) // bs * bs].reshape(-1, bs), axis=1)).ravel()
    s = float(np.median(seams)) if seams.size else 0.0
    t = float(np.median(inner)) if inner.size else 1e-9
    return s, s / (t + 1e-12)


print("渲染完成: %d 块 / %d 样本" % (len(left), L.size), flush=True)
stats(L, "L")
stats(R, "R")

win = int(sr * 0.1)
env = envelope(L, win)
if env.size > 1:
    print("  100ms 包络: min=%.4f 中位=%.4f max=%.4f  (min/中位=%.2f，接近 0 说明有断音)"
          % (env.min(), np.median(env), env.max(), env.min() / (np.median(env) + 1e-12)),
          flush=True)

seam, ratio = block_seams(L, block)
print("  块边界跳变: 中位=%.6f / 块内中位跳变=%.6f  (比值 %.2f，>1 即每块接缝有断点)"
      % (seam, seam / (ratio + 1e-12), ratio), flush=True)

data = np.stack([L, R], axis=1)
pcm = np.clip(data, -1.0, 1.0)
pcm = (pcm * 32767.0).astype(np.int16)
with wave.open(ARGS["out"], "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(int(sr))
    w.writeframes(pcm.tobytes())
print("已写出: %s" % os.path.abspath(ARGS["out"]), flush=True)
