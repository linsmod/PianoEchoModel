# -*- coding: utf-8 -*-
"""
vst_render.py -- 用 vst_host 离线渲染 MIDI 事件为 WAV（二阶段测试数据目标音色）

为什么要这个模块：训练目标音频必须是「真实 VST 渲染」，不是加性合成（见 README.md
第 6-9 行：MIDI + vst渲染 + 环境录音 = 测试数据）。加性合成出的是平顶假音色，
会让模型学错目标。这里复用一阶段的 vst_host.VSTPlugin，走 processReplacing 离线
渲染（不需要 ASIO/音频硬件）。

用法：
  from vst_render import render_midi
  wav = render_midi(midi_events, sr=48000, vst_path=..., block=512)
  # midi_events: [(sample_pos, b0, b1, b2), ...] 按 sample_pos 升序
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vst_host import VSTPlugin, enumerate_vst_plugins

SR = 48000
BLOCK = 512


def _default_piano_vst():
    """挑一个钢琴音源：优先 Pianoteq，否则取枚举到的第一个。"""
    ps = enumerate_vst_plugins()
    if not ps:
        raise RuntimeError("没枚举到任何 VST（检查注册表 VSTPluginsPath）")
    for p in ps:
        if "pianoteq" in p["name"].lower():
            return p["path"]
    return ps[0]["path"]


def render_midi(midi_events, sr=SR, vst_path=None, block=BLOCK, tail_s=0.6,
                normalize=0.9):
    """离线渲染 midi_events -> float32 mono WAV（已峰值归一化）。

    midi_events: [(sample_pos:int, b0:int, b1:int, b2:int), ...]
                 sample_pos 以采样点计；b0/b1/b2 为标准 MIDI 状态字节。
                 必须在 block 颗粒度内按时间顺序送进插件（VSTPlugin 的 deltaFrames
                 固定为 0，所以这里按块边界量化，块越小越准）。
    """
    if vst_path is None:
        vst_path = _default_piano_vst()

    vst = VSTPlugin(vst_path)
    vst.load()
    vst.start(sr, block)

    evs = sorted(midi_events, key=lambda e: e[0])
    ne = len(evs)
    # 总时长 = 最后一个事件之后再留 tail（释放/混响尾音）
    last = evs[-1][0] if ne else 0
    n_total = int(last + tail_s * sr)
    n_blocks = max(1, (n_total + block - 1) // block)

    out = np.zeros(n_total, dtype=np.float32)
    ei = 0
    for b in range(n_blocks):
        bs = b * block
        n = min(block, n_total - bs)        # 本块实际采样数（末块更短）
        be = bs + n
        # 把落在本块时间窗内的事件送入插件（deltaFrames=0 -> 块首生效）
        while ei < ne and evs[ei][0] < be:
            _, b0, b1, b2 = evs[ei]
            vst.send_midi(b0, b1, b2)
            ei += 1
        bufs = vst.process(n=n)
        if bufs:
            ch = len(bufs)
            seg = bufs[0].astype(np.float32)
            for k in range(1, ch):
                seg = seg + bufs[k].astype(np.float32)
            if ch > 1:
                seg = seg / ch
            out[bs:be] = seg[:n]

    vst.stop()
    vst.unload()

    peak = float(np.abs(out).max())
    if peak > 0:
        out = out * (normalize / peak)
    return out


def notes_to_midi_events(notes, sr, pedal=True, seed=0):
    """notes:[(pitch,start,end,vel)] -> midi_events(含可选延音踏板 CC64)。

    与 gen_chord_dataset.notes_to_events 保持一致，确保音频与 events.jsonl 同源。
    """
    import random
    evs = []
    for pitch, start, end, vel in notes:
        s = max(0, int(round(start * sr)))
        e = max(0, int(round(end * sr)))
        evs.append((s, 0x90, pitch, int(vel)))
        evs.append((e, 0x80, pitch, 0))
    if pedal and notes:
        rng = random.Random(seed)
        total = max(end for _, _, end, _ in notes)
        for k in range(max(1, int(total // 1.5))):
            tt = rng.uniform(0, total)
            evs.append((int(round(tt * sr)), 0xB0, 64, 127 if k % 2 == 0 else 0))
    evs.sort(key=lambda x: x[0])
    return evs


if __name__ == "__main__":
    # 自测：渲染一个 C 大三和弦，打印逐块 RMS 看是否真的有包络（非平顶）
    test = [(60, 0.2, 2.0, 100), (64, 0.2, 2.0, 90), (67, 0.2, 2.0, 80)]
    evs = notes_to_midi_events(test, SR)
    wav = render_midi(evs, SR)
    # 每 50ms 一桶的 RMS
    hop = int(0.05 * SR)
    rms = []
    for i in range(0, len(wav) - hop, hop):
        rms.append(float(np.sqrt(np.mean(wav[i:i + hop] ** 2))))
    print("VST:", _default_piano_vst())
    print("len=%.2fs  peak=%.3f" % (len(wav) / SR, float(np.abs(wav).max())))
    print("RMS(每50ms):", " ".join("%.3f" % x for x in rms))
    dbfs = [max(-120, 20 * np.log10(x + 1e-9)) for x in rms]
    print("dBFS(每50ms):", " ".join("%6.1f" % x for x in dbfs))
