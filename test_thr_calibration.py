# -*- coding: utf-8 -*-
"""test_thr_calibration.py -- R19 红线：0.5 直出必须劣于扫描阈值（守护 R16）

自动 pos_weight 把正例概率压在 ~0.5 附近（贝叶斯最优），但「糊在 0.5 附近
的噪声格子」也会过 0.5 判决 -> 大量误触发。本测试用合成概率场复现该机制并
固化为断言：在「GT 音符概率高、噪声 blob 概率糊在 0.55~0.7」的 fixture 上，
THR_SWEEP 扫出的事件级 F1 最优阈值必须显著优于 0.5。

这就是 train_bridge 在 calib split 上扫 thr_note 的机制依据（R14/R16）；
上轮交叉评估 py 侧 P 0.643 事故（thr 固定 0.5）即此类缺陷。

跑法：H:\\Python\\Python310\\python.exe test_thr_calibration.py
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_bridge import THR_SWEEP, event_f1, gt_on_events  # noqa: E402

HOP_MS = 6.0


def build_fixture(seed=1234):
    """合成 [B=4, T=400, 88]：每 batch 一条旋律 + 噪声 blob（概率糊在 0.5~0.7）。"""
    rng = np.random.RandomState(seed)
    B, T, N = 4, 400, 88
    note = np.zeros((B, T, N), np.float32)
    vel = np.zeros((B, T, N), np.float32)
    pedal = np.zeros((B, T, 3), np.float32)
    p_clean = np.zeros((B, T, N), np.float32)      # GT 音符概率（高）
    p_noise = np.zeros((B, T, N), np.float32)      # 噪声 blob 概率（糊在 0.5+）
    for b in range(B):
        t = 4
        while t < T - 60:
            k = int(rng.randint(0, N))
            d = int(rng.randint(20, 45))
            note[b, t:t + d, k] = 1.0
            vel[b, t:t + d, k] = rng.randint(5, 30)
            p_clean[b, t:t + d, k] = 0.95          # 高置信正例
            t += d + int(rng.randint(5, 12))
        # 噪声 blob：10~14 帧的短促块（能活过 smooth/min_on 清理），概率糊
        for _ in range(10):
            t2 = int(rng.randint(0, T - 14))
            k2 = int(rng.randint(0, N))
            if note[b, t2:t2 + 12, k2].any():
                continue                           # 别压在真音符上
            p_noise[b, t2:t2 + int(rng.randint(8, 14)), k2] = \
                rng.uniform(0.55, 0.70)
    return note, vel, pedal, p_clean, p_noise


def main():
    note, vel, pedal, p_clean, p_noise = build_fixture()
    B, T, N = note.shape
    vgt = {"note": torch.from_numpy(note),
           "velocity": torch.from_numpy(vel),
           "pedal": torch.from_numpy(pedal),
           "onset": torch.zeros_like(torch.from_numpy(note))}
    # vlog["note"] = logit(合并概率)：GT 处 0.95、噪声处 0.55~0.7、其余 ~0.01
    p = np.maximum(p_clean, p_noise)
    p = np.clip(p + np.random.RandomState(7).uniform(-0.01, 0.01, p.shape),
                0.005, 0.995)
    vlog = {"note": torch.from_numpy(np.log(p / (1 - p))).float(),
            "dur": torch.zeros(B, T, N)}
    gons = gt_on_events(vgt, hop_ms=HOP_MS)

    by_thr = {}
    for th in THR_SWEEP:
        tp, fp, fn = event_f1(vlog, vgt, hop_ms=HOP_MS, thr=th, gons=gons)
        by_thr[th] = (tp, fp, fn, 2 * tp / max(1e-9, 2 * tp + fp + fn))
    f1_05 = by_thr[0.5][3]
    thr_best = max(by_thr, key=lambda th: by_thr[th][3])
    f1_best = by_thr[thr_best][3]

    print("thr 扫描：" + "  ".join("%.2f:F1=%.3f(fp=%d)"
                                  % (th, v[3], v[1])
                                  for th, v in sorted(by_thr.items())))
    # 红线断言（R16）：0.5 直出必须劣于扫描最优，且最优阈值 > 0.5
    assert f1_best > f1_05 + 0.05, \
        "扫描最优 F1 %.3f 没有显著优于 0.5 直出 %.3f" % (f1_best, f1_05)
    assert thr_best > 0.5, "最优阈值 %s 不应落在 0.5" % thr_best
    # 0.5 直出的误触发必须显著多于最优阈值（机制复核）
    assert by_thr[0.5][1] > by_thr[thr_best][1] * 2, \
        "0.5 直出的 FP(%d) 未显著多于 thr=%.2f 的 FP(%d)" % (
            by_thr[0.5][1], thr_best, by_thr[thr_best][1])
    print("test_thr_calibration OK：thr 0.5 F1=%.3f -> thr=%.2f F1=%.3f"
          "（FP %d -> %d）" % (f1_05, thr_best, f1_best,
                               by_thr[0.5][1], by_thr[thr_best][1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
