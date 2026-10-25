# -*- coding: utf-8 -*-
"""_make_canary.py -- 生成 CR2 提交准入的公开探针段（tests/runner_canary/）

H2/canary：pk_intake 对提交的 runner 实跑 3 个**公开**探针段（非盲测资产，
可入 git），校验 events 格式/取值域/延迟粗筛与最基本的功能性（F1 段检出）。
段内容刻意简单（纯音+指数衰减），让"无参考实现"的第三方 runner 也有机会
用能量+FFT 通过——它挡的是接口/格式/取值域错误，不是模型质量。

确定性合成（固定种子，无随机）：stdlib wave 写 16bit PCM mono 48k。
重生成后 canary_manifest.json 的 sha256 会变——冻结纪律与 pack 同：改动
须走变更流并重登记（本目录是委员会资产）。

跑法：H:\\Python\\Python310\\python.exe tests\\runner_canary\\_make_canary.py
"""
import hashlib
import json
import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 48000
SEED = 20261025


def midi_hz(n):
    return 440.0 * 2.0 ** ((n - 69) / 12.0)


def synth_note(note, vel, dur_s, t_on_s, total):
    """纯音 + 指数衰减 + 轻微二次谐波，幅度随力度。"""
    n0 = int(t_on_s * SR)
    n1 = min(int((t_on_s + dur_s) * SR), total)
    t = np.arange(n1 - n0) / float(SR)
    f = midi_hz(note)
    amp = 0.04 + 0.20 * (vel / 127.0)
    env = np.exp(-t * 4.0)
    x = (np.sin(2 * np.pi * f * t) + 0.15 * np.sin(4 * np.pi * f * t)) \
        * env * amp
    out = np.zeros(total)
    out[n0:n1] += x.astype(np.float64)
    return out


def render(segments, total_s, noise_db=-72.0):
    """segments: [(note, vel, dur_s, t_on_s)]；底噪固定低电平（F7 用）。"""
    total = int(total_s * SR)
    x = np.zeros(total)
    for note, vel, dur_s, t_on_s in segments:
        x += synth_note(note, vel, dur_s, t_on_s, total)
    rng = np.random.RandomState(SEED)
    x += rng.randn(total) * (10.0 ** (noise_db / 20.0))
    x = np.clip(x, -0.99, 0.99)
    return (x * 32767.0).astype(np.int16)


def write_seg(name, scenario, segs, total_s):
    d = os.path.join(HERE, name)
    os.makedirs(d, exist_ok=True)
    pcm = render(segs, total_s)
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
