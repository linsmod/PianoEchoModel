# -*- coding: utf-8 -*-
"""analyze_render.py -- 检查渲染结果里“每块接缝是否断点”。

用法: python analyze_render.py render_pianoteq.wav 528
报告：
  * 每个接缝处的跳变，与前后 32 个样本的局部电平比较（归一化，避免被衰减干扰）
  * 接缝后若干样本是否像"上一块残留"（与接缝前样本的相关性）
"""
import sys
import wave

import numpy as np

path = sys.argv[1]
bs = int(sys.argv[2]) if len(sys.argv) > 2 else 528

with wave.open(path, "rb") as w:
    nch, sw, sr, nframes = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
    raw = w.readframes(nframes)
x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
x = x.reshape(-1, nch)[:, 0]          # 取左声道

print("文件: %s  %d Hz  %d 帧  %d 通道  块=%d" % (path, sr, nframes, nch, bs))

seams = list(range(bs, len(x), bs))
print("接缝数: %d" % len(seams))

rows = []
for s in seams:
    lo, hi = max(1, s - 32), min(len(x) - 1, s + 32)
    local = x[lo:hi]
    local_diff = np.abs(np.diff(local))
    jump = abs(float(x[s] - x[s - 1]))
    lvl = float(np.median(np.abs(local))) + 1e-9
    rel = jump / lvl
    rows.append((s, jump, rel, float(np.median(local_diff))))

rel = np.array([r[2] for r in rows])
print("接缝跳变/局部电平: 中位=%.2f  90分位=%.2f  最大=%.2f"
      % (float(np.median(rel)), float(np.percentile(rel, 90)), float(rel.max())))
print("比值>2 的接缝: %d / %d" % (int(np.count_nonzero(rel > 2)), len(rel)))

print("\n最跳的 5 个接缝（样本号, 跳变, 相对电平）:")
for r in sorted(rows, key=lambda t: -t[2])[:5]:
    print("  #%d  jump=%.4f  rel=%.2f" % (r[0], r[1], r[2]))

print("\n接缝前后各 6 个样本（前 3 个接缝）:")
for s, _, _, _ in rows[:3]:
    print("  #%d ... %s | %s ..." % (
        s,
        " ".join("%+.3f" % v for v in x[s - 6:s]),
        " ".join("%+.3f" % v for v in x[s:s + 6])))

# 接缝后一小段是否为“上一块开头”的残留（周期 bs 自相关）
if len(x) > bs * 8:
    seg = x[bs * 2: bs * 6]
    lag_corr = []
    for lag in range(bs - 3, bs + 4):
        a, b = seg[:-lag], seg[lag:]
        m = min(len(a), len(b))
        a, b = a[:m], b[:m]
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        lag_corr.append((lag, c))
    best = max(lag_corr, key=lambda t: t[1])
    print("\n自相关最强 lag=%d (相关 %.3f)  块大小=%d" % (best[0], best[1], bs))
    print("  lag 528 附近: %s" % ", ".join("%d:%.2f" % t for t in lag_corr))
