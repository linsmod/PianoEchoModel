# -*- coding: utf-8 -*-
"""pack_stats.py -- 从 PACKv01 pack 就地算 <root>/dataset_stats.json。

为什么：features=False 的渲染流程（render_to_pack / gen_* --build，如
music_composed）不产 features.npz，build_dataset.py 无从统计；而
train_bridge / inference 需要 <root>/dataset_stats.json 里的
mel_in/cqt_in 归一化参数（BridgeDataset 硬性读取，缺了直接崩）。
本脚本直接读 pack 里的 mel_in/cqt_in 数组做全量统计，口径与
build_dataset 一致（float64 累计、总体 std），输出同名同键的
dataset_stats.json，放在数据集根目录。

norm（db 的 per-bin mean/std、hop 等）已在 pack trailer 内嵌
（audio_grid --build-cache --pack 自动 stamp），不用本脚本管。

用法：
  H:\Python\Python310\python.exe pack_stats.py --pack F:\\packs\\music_composed.pack --root dataset/music_composed
"""
import argparse
import json
import os
import time

import numpy as np

import packio

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True,
                    help="PACKv01 单文件（packio.PackReader 可读）")
    ap.add_argument("--root", required=True,
                    help="数据集根目录，统计写 <root>/dataset_stats.json")
    args = ap.parse_args()

    rd = packio.PackReader(args.pack)
    hop_ms = float((rd.norm or {}).get("hop_ms", 6.0))
    names = sorted(rd.segs.keys())
    print("pack=%s  段数=%d  hop=%.1fms  内嵌norm=%s"
          % (args.pack, len(names), hop_ms, "有" if rd.norm else "无"),
          flush=True)

    s = {"mel_in": None, "cqt_in": None}     # 每键 [sum, sumsq, n]
    n_frames = 0
    t0 = last = time.time()
    for i, name in enumerate(names):
        a = rd.arrays(name)
        T = rd.segs[name][1]
        n_frames += T
        for key in ("mel_in", "cqt_in"):
            x = a[key].astype(np.float64)
            acc = s[key]
            if acc is None:
                acc = s[key] = [np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0]
            acc[0] += x.sum(axis=0)
            acc[1] += (x * x).sum(axis=0)
            acc[2] += x.shape[0]
        now = time.time()
        if (i + 1) % 20 == 0 or (i + 1) == len(names) or now - last >= 10:
            last = now
            print("  [%d/%d] frames=%d  已用 %.1fmin"
                  % (i + 1, len(names), n_frames, (now - t0) / 60),
                  flush=True)

    stats = {
        "n_recordings": len(names),
        "total_frames": int(n_frames),
        "total_duration_sec": round(n_frames * hop_ms / 1000.0, 1),
        "hop_ms": hop_ms,
        "source_pack": os.path.abspath(args.pack),
    }
    for key in ("mel_in", "cqt_in"):
        acc = s[key]
        if acc is None or acc[2] == 0:
            raise SystemExit("pack 里没有 %s 数据，无法统计" % key)
        mean = acc[0] / acc[2]
        var = np.maximum(acc[1] / acc[2] - mean * mean, 0.0)
        stats[key + "_mean"] = mean.tolist()
        stats[key + "_std"] = np.sqrt(var).tolist()

    out = os.path.join(args.root, "dataset_stats.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False)
    print("完成：%d 段 / %d 帧 / %.1fs 音频 -> %s"
          % (len(names), n_frames, stats["total_duration_sec"], out),
          flush=True)


if __name__ == "__main__":
    main()
