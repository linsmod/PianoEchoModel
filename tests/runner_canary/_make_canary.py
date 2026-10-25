# -*- coding: utf-8 -*-
"""_make_canary.py -- 生成 CR2 提交准入的公开探针段（tests/runner_canary/）

H2/canary：pk_intake 对提交的 runner 实跑 3 个**公开**探针段（非盲测资产，
可入 git），校验 events 格式/取值域/延迟粗筛与最基本的功能性（F1 段检出）。

F1/F2 段用**标准 VST 真渲染**（Pianoteq，gain 契约内）：canary 的功能性
粗筛假设音频在钢琴模型训练域内——2026-10-25 dogfood 证明合成纯音对任何
钢琴模型都是音色域外（recall 0.2 被误驳），纯音版作废。F7 静音段无音符，
低电平噪声合成即可（与音色无关）。确定性：MIDI 由段定义固定，渲染经 VST
固定程序参数；重生成后 sha 变化须走变更流重登记。

跑法：H:\\Python\\Python310\\python.exe tests\\runner_canary\\_make_canary.py
"""
import hashlib
import json
import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
SR = 48000
SEED = 20261025


def render_noise(total_s, noise_db=-72.0):
    """F7 静音段：低电平噪声底（与音色无关，合成即可）。"""
    total = int(total_s * SR)
    rng = np.random.RandomState(SEED)
    x = rng.randn(total) * (10.0 ** (noise_db / 20.0))
    x = np.clip(x, -0.99, 0.99)
    return (x * 32767.0).astype(np.int16)


def render_vst(segs, total_s):
    """F1/F2：标准 VST 真渲染（功能性粗筛要求音频在钢琴模型训练域内）。"""
    from vst_render import close_renderer, get_renderer
    midi = []
    for note, vel, dur_s, t_on in segs:
        midi.append((int(round(t_on * SR)), 0x90, int(note), int(vel)))
        midi.append((int(round((t_on + dur_s) * SR)), 0x80, int(note), 0))
    try:
        audio = get_renderer().render(midi, tail_s=0.3)
    finally:
        close_renderer()
    x = np.asarray(audio, dtype=np.float32)
    if not np.isfinite(x).all():
        x = np.nan_to_num(x)
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)


def write_seg(name, scenario, segs, total_s):
    d = os.path.join(HERE, name)
    os.makedirs(d, exist_ok=True)
    pcm = render_vst(segs, total_s) if segs else render_noise(total_s)
    wav = os.path.join(d, "out.wav")
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    with open(os.path.join(d, "events.jsonl"), "w", encoding="utf-8") as f:
        for note, vel, dur_s, t_on_s in sorted(segs, key=lambda s: s[3]):
            f.write(json.dumps({"status": "note_on", "note": int(note),
                                "velocity": int(vel),
                                "sample": int(t_on_s * SR)}) + "\n")
            f.write(json.dumps({"status": "note_off", "note": int(note),
                                "velocity": 0,
                                "sample": int((t_on_s + dur_s) * SR)}) + "\n")
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name, "scenario": scenario, "sr": SR,
                   "dur_sec": round(total_s, 3)}, f, ensure_ascii=False)
    return name


def main():
    segs_def = [
        # F1 mono：5 音上行旋律（音高/时刻/力度都有辨识度）
        ("canary_f1_mono", "F1", 2.2,
         [(60, 70, 0.22, 0.10), (64, 82, 0.22, 0.44), (67, 90, 0.24, 0.78),
          (62, 76, 0.22, 1.12), (65, 88, 0.24, 1.46)]),
        # F2 chord：C 大三和弦，10/20ms 滚奏 + 长持续（考验同刻多音）
        ("canary_f2_chord", "F2", 1.8,
         [(60, 80, 0.9, 0.15), (64, 78, 0.9, 0.16), (67, 82, 0.9, 0.17)]),
        # F7 silence：纯底噪（考验幻觉与不崩溃）
        ("canary_f7_silence", "F7", 1.5, []),
    ]
    names = [write_seg(n, sc, segs, total) for n, sc, total, segs in segs_def]

    man = {"purpose": "CR2 提交准入 canary 探针段（H2；公开资产，非盲测）",
           "sr": SR, "seed": SEED, "segments": {}}
    for name in names:
        d = os.path.join(HERE, name)
        entry = {}
        for fn in sorted(os.listdir(d)):
            h = hashlib.sha256()
            with open(os.path.join(d, fn), "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            entry[fn] = h.hexdigest()
        man["segments"][name] = entry
    with open(os.path.join(HERE, "canary_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    print("canary 已生成：%s（sha256 见 canary_manifest.json）" % ", ".join(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
