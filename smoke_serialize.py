# -*- coding: utf-8 -*-
"""
smoke_serialize.py -- 无真实录制也能验证 P2 整条链（synthetic）。

造一个 tmp_smoke/rec_000001/：
  out_with_env.wav / out.wav  (16bit, 48k, 合成多音)
  events.jsonl                 (严格对齐 recorder.py 字段)
跑 serialize_recording -> build_dataset.main -> 数据集窗口(numpy 等价)，
断言形状 / dtype / 归一化有限值；成功自动清理 tmp_smoke/。
"""
import json
import os
import shutil
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from serialize import N_NOTES, VEL_BUCKETS
import build_dataset as bd


SR = 48000
DUR = 6.0
HOP_MS = 5.0
HOP_SAMPLES = int(round(SR * HOP_MS / 1000.0))   # 240


def _write_wav(path, x, sr=SR):
    x = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _synth(freqs, dur=DUR, sr=SR, seed=0):
    rng = np.random.RandomState(seed)
    n = int(dur * sr)
    t = np.arange(n) / sr
    sig = np.zeros(n, dtype=np.float32)
    for f, amp in freqs:
        env = np.ones(n)
        # 简单 attack/decay 包络，让 mel/cqt 有瞬态
        a = int(0.01 * sr)
        env[:a] = np.linspace(0, 1, a)
        env[-a:] = np.linspace(1, 0, a)
        sig += (amp * env * np.sin(2 * np.pi * f * t)).astype(np.float32)
    sig += 0.002 * rng.randn(n).astype(np.float32)
    sig /= max(1.0, np.abs(sig).max())
    return sig


def _make_events():
    # 严格对齐 recorder.py 写出的字段
    evs = []
    def add(sample, status, **kw):
        rec = {"sample": int(round(sample)),
               "t_sec": round(sample / float(SR), 4),
               "b0": 0, "b1": 0, "b2": 0,
               "status": status, "channel": 0}
        rec.update(kw)
        evs.append(rec)
    # C4(60) 力度100, 帧10~200; E4(64) 力度80, 帧20~400
    add(10 * HOP_SAMPLES, "note_on", note=60, velocity=100)
    add(20 * HOP_SAMPLES, "note_on", note=64, velocity=80)
    add(200 * HOP_SAMPLES, "note_off", note=60)
    add(400 * HOP_SAMPLES, "note_off", note=64)
    # 延音踏板 CC64：帧50踩下、帧600抬起
    add(50 * HOP_SAMPLES, "cc", controller=64, value=100)
    add(600 * HOP_SAMPLES, "cc", controller=64, value=0)
    return evs


def main():
    root = os.path.join(HERE, "tmp_smoke")
    if os.path.exists(root):
        shutil.rmtree(root)
    rec = os.path.join(root, "rec_000001")
    os.makedirs(rec)

    env = _synth([(261.63, 0.6), (329.63, 0.4)])
    render = _synth([(261.63, 0.7), (392.0, 0.3)], seed=7)
    _write_wav(os.path.join(rec, "out_with_env.wav"), env)
    _write_wav(os.path.join(rec, "out.wav"), render)
    with open(os.path.join(rec, "events.jsonl"), "w", encoding="utf-8") as f:
        for e in _make_events():
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # 1) serialize
    fp = serialize_recording_safe(rec)
    print("[1] serialize ->", os.path.basename(fp))

    # 2) build_dataset (产出 manifest + stats)
    sys.argv = ["build_dataset", root, "--hop-ms", str(HOP_MS)]
    bd.main()
    print("[2] build_dataset -> manifest.json / dataset_stats.json")

    # 3) 数据集窗口 (numpy 等价 dataset_torch 的 __getitem__)
    with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    with open(os.path.join(root, "dataset_stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    e = manifest[0]
    d = np.load(os.path.join(root, e["features"]), allow_pickle=False)
    mel = (d["mel_in"] - np.array(stats["mel_in_mean"])) / (np.array(stats["mel_in_std"]) + 1e-6)
    cqt = (d["cqt_in"] - np.array(stats["cqt_in_mean"])) / (np.array(stats["cqt_in_std"]) + 1e-6)
    audio = np.concatenate([mel, cqt], axis=1).astype(np.float32)   # [T,256]

    win = int(round(10.0 * 1000 / HOP_MS))
    T = d["note"].shape[0]
    n_win = 1 if T < win else (T - win) // int(round(1.0 * 1000 / HOP_MS)) + 1

    # 断言
    assert d["note"].shape == (T, N_NOTES), d["note"].shape
    assert d["onset"].shape == (T, N_NOTES)
    assert d["velocity"].shape == (T, N_NOTES)
    assert d["pedal"].shape == (T, 3)
    assert d["mel_in"].shape == (T, 128) and d["cqt_in"].shape == (T, 128)
    assert audio.shape == (T, 256), audio.shape
    assert np.isfinite(audio).all(), "归一化出现非有限值"
    # 检查 onset 帧确实落在事件处（帧10/帧20），且 note 在 [10,200) 为按下
    assert d["onset"][10, 60 - 21] == 1, "C4 onset 未落到帧10"
    assert d["onset"][20, 64 - 21] == 1, "E4 onset 未落到帧20"
    assert d["note"][100, 60 - 21] == 1, "C4 在帧100应仍按下"
    assert d["note"][300, 60 - 21] == 0, "C4 在帧300应已抬起"
    assert d["velocity"][10, 60 - 21] == int(round(100 / 127.0 * 31)), "C4 力度桶错"
    assert d["pedal"][100, 0] > 0.5, "帧100 延音踏板应已踩下"
    assert d["pedal"][700, 0] < 0.5, "帧700 延音踏板应抬起"
    assert n_win >= 1

    print("[3] dataset 窗口校验:")
    print("    T=%d  audio=%s  note=%s  pedal=%s  windows=%d"
          % (T, tuple(audio.shape), tuple(d["note"].shape),
             tuple(d["pedal"].shape), n_win))
    print("\nPASS ✅  P2 整条链 (serialize→build_dataset→dataset窗口) 在合成数据上验证通过")
    print("  - 事件对齐 / onset / note 持续 / velocity 分桶 / 踏板前向填充 均正确")
    print("  - 音频 mel_in/cqt_in [T,128] 归一化到 [T,256] 无 NaN/Inf")

    shutil.rmtree(root)
    print("已清理 %s" % root)


def serialize_recording_safe(rec_dir, hop_ms=HOP_MS):
    from serialize import serialize_recording
    return serialize_recording(rec_dir, hop_ms=hop_ms, force=True)


if __name__ == "__main__":
    main()
