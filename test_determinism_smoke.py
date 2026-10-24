# -*- coding: utf-8 -*-
"""test_determinism_smoke.py -- R15 确定性冒烟：同 seed 同参数 2 epoch 跑两次，
history 逐位一致才算过（把「训练轨迹逐位复现」从观测事实变成机制保证）。

搭法：临时目录里造 2 段合成 pack（T=64 帧）+ split manifest，CPU 上跑
train_acoustic.main() 两次（d=16/layers=1/window=32，几秒级），比对
history.json。cudnn deterministic/benchmark 由 set_seed 固定（R15）；
--deterministic 0 的关闭路径会记进 manifest，不在本测试范围。

跑法：H:\\Python\\Python310\\python.exe test_determinism_smoke.py
"""
import json
import os
import shutil
import sys
import tempfile
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import packio                                         # noqa: E402
import split_manifest                                 # noqa: E402
import train_acoustic                                 # noqa: E402

SR = 48000
HOP_MS = 6.0
T = 64


def _seg_arrays(seed):
    rng = np.random.RandomState(seed)
    note = (rng.rand(T, 88) > 0.85).astype(np.uint8)
    onset = (rng.rand(T, 88) > 0.9).astype(np.uint8)
    return {"db": rng.randn(T, 295).astype(np.float16),
            "dbfs": rng.randn(T).astype(np.float32),
            "note": note, "onset": onset,
            "velocity": rng.randint(0, 32, (T, 88)).astype(np.uint8),
            "pedal": rng.rand(T, 3).astype(np.float32),
            "mel_in": rng.randn(T, 128).astype(np.float16),
            "cqt_in": rng.randn(T, 128).astype(np.float16)}


def make_env(tmp):
    """2 段合成数据（m000/m001）+ pack（trailer 内嵌 hop=6 norm）+ manifest。"""
    root = os.path.join(tmp, "ds")
    os.makedirs(root, exist_ok=True)
    for name, seed in (("m000", 1), ("m001", 2)):
        seg_dir = os.path.join(root, name)
        os.makedirs(seg_dir, exist_ok=True)
        with wave.open(os.path.join(seg_dir, "out.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(b"\x00\x00" * SR)          # 1s 静音（占位即可）
    pack = os.path.join(tmp, "tiny.pack")
    w = packio.PackWriter(pack)
    for name, seed in (("m000", 1), ("m001", 2)):
        w.add_segment(name, _seg_arrays(seed))
    w.close()
    packio.stamp_norm(pack, {"n_bins": 295, "hop_ms": HOP_MS, "bpo": 36,
                             "frames": 2 * T,
                             "mean": np.zeros(295).tolist(),
                             "std": np.ones(295).tolist()})
    # 2 段测试数据用小比例：train/val 各 1 段（默认比例会把 val 切空）
    split_manifest.generate(root, ratios=(0.5, 0.25, 0.125, 0.125), pack=pack)
    return root, pack


def run_once(root, pack, tmp, tag):
    argv = ["train_acoustic.py",
            "--pack", pack, "--root", root,
            "--out", os.path.join(tmp, "runs"), "--tag", tag,
            "--epochs", "2", "--batch", "2", "--window", "32", "--stride", "32",
            "--d", "16", "--layers", "1", "--device", "cpu",
            "--preload", "1", "--workers", "0", "--patience", "0",
            "--log_every", "1", "--seed", "1234"]
    old = sys.argv
    sys.argv = argv
    try:
        rc = train_acoustic.main()
    finally:
        sys.argv = old
    assert rc == 0, "训练返回 %d" % rc
    with open(os.path.join(tmp, "runs", tag, "history.json"),
              encoding="utf-8") as f:
        return json.load(f)


def main():
    if not hasattr(train_acoustic, "main"):
        print("!! train_acoustic 不可导入")
        return 1
    tmp = tempfile.mkdtemp(prefix="pk_determinism_")
    try:
        root, pack = make_env(tmp)
        a = run_once(root, pack, tmp, "det_a")
        b = run_once(root, pack, tmp, "det_b")
        if a["history"] != b["history"]:
            for ha, hb in zip(a["history"], b["history"]):
                if ha != hb:
                    print("!! history 不一致：\n  %r\n  %r" % (ha, hb))
            return 1
        print("test_determinism_smoke OK：同 seed 两次 2ep 训练 history "
              "逐位一致（%d 条记录，best=%.4f）"
              % (len(a["history"]), a["best"]))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
