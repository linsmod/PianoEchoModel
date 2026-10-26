# -*- coding: utf-8 -*-
"""排查「模型输出音符位于窗口后半」的成因。

三步对照（2026-10-26 会话 261026_pa1701133）：
  1. 解析落盘的输入窗 MIDI（in，窗口坐标系）；
  2. 用与训练/线上同一管线（Pianoteq + 全局增益，无踏板）把它渲染成音频——
     输入窗内容按原位置重建（含前段静音）；
  3. 直接调 PianoInference.infer，比对预测 t_sec 与输入音符位置、与落盘的
     模型输出 MIDI。
结论口径：若预测与输入逐音对齐 -> 模型无平移，"后半"是输入本来就落在
窗口后半（停手 0.3s 才触发 + 3s 滚动窗的自然结果）；保存处理看输出 MIDI
与 in/预测的对齐。

跑：python _diag_output_timing.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vst_render import render_midi, notes_to_midi_events

IN_MID = os.path.join(HERE, "recordings", "261026_pa1701133-in-8n.mid")
OUT_MID = os.path.join(HERE, "recordings",
                       "261026_pa1701133-chroma12_b1_s3456-BEST-8n.mid")
CKPT = os.path.join(HERE, "runs", "bridge", "chroma12_b1_s3456", "best.pt")
SR = 48000
TPB = 480          # 保存 MIDI 的 ticks_per_beat
SEC_PER_TICK = 0.5 / TPB   # tempo 500000us/beat -> 0.5s/beat


def read_notes(path, ch=None):
    import mido
    mid = mido.MidiFile(path)
    notes = []          # (pitch, start_s, end_s, vel)
    on = {}
    for tr in mid.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if ch is None or msg.channel == ch:
                    on[(msg.channel, msg.note)] = (t, msg.velocity)
            elif msg.type in ("note_off", "note_on"):
                if ch is None or msg.channel == ch:
                    k = (msg.channel, msg.note)
                    if k in on:
                        t0, vel = on.pop(k)
                        notes.append((msg.note, t0 * SEC_PER_TICK,
                                      t * SEC_PER_TICK, vel))
    notes.sort(key=lambda n: n[1])
    return notes


def main():
    ins = read_notes(IN_MID, ch=0)
    outs = read_notes(OUT_MID, ch=2)
    print("[1] 输入窗音符（窗口坐标系，秒）:")
    for p, s, e, v in ins:
        print("    note=%-3d start=%.3f end=%.3f vel=%d" % (p, s, e, v))
    print("[1b] 落盘模型输出音符:")
    for p, s, e, v in outs:
        print("    note=%-3d start=%.3f end=%.3f vel=%d" % (p, s, e, v))

    total = max(e for _, _, e, _ in ins + outs) + 0.5
    print("[2] 渲染输入窗音频（Pianoteq + 全局增益，无踏板，%.2fs）..." % total)
    evs = notes_to_midi_events([(p, s, e, v) for p, s, e, v in ins],
                               SR, pedal=False)
    pcm = render_midi(evs, sr=SR)
    need = int(total * SR)
    if pcm.size < need:
        pcm = np.concatenate([pcm, np.zeros(need - pcm.size, np.float32)])
    print("    peak=%.3f len=%.2fs" % (float(np.max(np.abs(pcm))), pcm.size / SR))

    print("[3] 直接调用模型推理（%s）..." % os.path.basename(os.path.dirname(CKPT)))
    from inference import PianoInference
    pi = PianoInference(ckpt=CKPT)
    st = pi.ensure_loaded_async()
    import time
    while not pi.ready:
        s = pi.status()
        if s.get("error"):
            raise SystemExit("模型加载失败: " + s["error"])
        time.sleep(0.5)
    js = pi.infer(pcm, SR)
    assert js.get("ok"), js
    evs_out = [e for e in js["events"] if e["status"] == "note_on"]
    print("    预测 note_on（t_sec）:")
    for e in evs_out:
        print("    note=%-3d t=%.3f vel=%d" % (e["note"], e["t_sec"],
                                               e["velocity"]))

    print("[4] 逐音对齐（预测 vs 输入，|dt|<80ms 贪心配对）:")
    used = set()
    for p, s, e, v in ins:
        best, bd = None, 1e9
        for i, ev in enumerate(evs_out):
            if i in used or ev["note"] != p:
                continue
            d = abs(ev["t_sec"] - s)
            if d < bd:
                best, bd = i, d
        if best is not None and bd < 0.08:
            used.add(best)
            print("    note=%-3d 输入=%.3f 预测=%.3f dt=%+7.1fms"
                  % (p, s, evs_out[best]["t_sec"],
                     (evs_out[best]["t_sec"] - s) * 1000))
        else:
            print("    note=%-3d 输入=%.3f 无匹配预测(最近%.0fms)"
                  % (p, s, bd * 1000))
    print("[4b] 逐音对齐（落盘输出 vs 输入）:")
    used = set()
    for p, s, e, v in ins:
        best, bd = None, 1e9
        for i, (p2, s2, e2, v2) in enumerate(outs):
            if i in used or p2 != p:
                continue
            d = abs(s2 - s)
            if d < bd:
                best, bd = i, d
        if best is not None and bd < 0.08:
            used.add(best)
            print("    note=%-3d 输入=%.3f 落盘OUT=%.3f dt=%+7.1fms"
                  % (p, s, outs[best][1], (outs[best][1] - s) * 1000))
        else:
            print("    note=%-3d 输入=%.3f 无匹配(最近%.0fms)" % (p, s, bd * 1000))


if __name__ == "__main__":
    main()
