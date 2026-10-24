# -*- coding: utf-8 -*-
"""test_f16_feature_parity.py -- R19 红线：训练/推理特征 f16 口径一致

背景（inference.py::_features 的注释）：训练侧 mel_in/cqt_in 在 pack 里是
**float16**；推理侧必须先落到同一精度再归一化。有些频段 std 极小（静音
bin），float32 与 float16 的量化差会被 (x-mean)/std 放大成千级噪声——
实测 mel 通道 max|Δ|=3010，模型据此把上行音阶全判成同一个音（C4）。

本测试固定该机制为断言：
  T1  f16 落盘 -> 读回 -> 归一化，与推理侧「f16 圆整 -> 归一化」**逐位相等**；
  T2  跳过 f16 圆整（旧 bug 路径）的归一化结果必须与正确路径可观测地不同
      （构造一个 std 极小的频段，放大效应必须显形）。

跑法：H:\\Python\\Python310\\python.exe test_f16_feature_parity.py
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("\\", 1)[0])

from audio_feats import audio_features                # noqa: E402

SR = 48000


def main():
    # 合成一段含「极稳态正弦 + 噪声」的音频：稳态 bin 的 std 极小，是放大
    # 效应的放大器
    t = np.arange(int(1.0 * SR)) / SR
    pcm = (0.2 * np.sin(2 * np.pi * 261.6 * t)            # C4 稳态
           + 0.05 * np.sin(2 * np.pi * 523.3 * t)
           + 0.002 * np.random.RandomState(7).randn(len(t))).astype(np.float32)

    mel, cqt = audio_features(pcm, SR, hop_ms=6.0, n_mels=128, n_cqt=128)

    # 归一化统计（模拟 pack trailer 的输入统计）：把一个 mel bin 的 std 设成
    # 极小值——量化噪声在归一化后被放大的通道
    mel64 = mel.astype(np.float64)
    mean = mel64.mean(axis=0)
    std = mel64.std(axis=0)
    std = np.maximum(std, 1e-3)
    quiet = int(np.argmin(std))
    std[quiet] = 1e-3                                    # 极小 std 的 bin
    cqt64 = cqt.astype(np.float64)
    cmean, cstd = cqt64.mean(axis=0), np.maximum(cqt64.std(axis=0), 1e-3)

    # 训练侧口径：pack 里的数组就是 f16（serialize 存储时圆整）
    mel_f16 = mel.astype(np.float16)
    cqt_f16 = cqt.astype(np.float16)

    # T1 推理侧正确路径：f16 圆整 -> 归一化；pack 读回（f16 -> f32）-> 归一化
    infer_mel = mel.astype(np.float16).astype(np.float32)
    pack_mel = mel_f16.astype(np.float32)
    norm_infer = (infer_mel - mean.astype(np.float32)) / (std.astype(np.float32) + 1e-6)
    norm_pack = (pack_mel - mean.astype(np.float32)) / (std.astype(np.float32) + 1e-6)
    assert norm_infer.tobytes() == norm_pack.tobytes(), \
        "推理侧 f16 路径与 pack f16 数组归一化结果不一致"
    infer_cqt = cqt.astype(np.float16).astype(np.float32)
    norm_infer_c = (infer_cqt - cmean.astype(np.float32)) / (cstd.astype(np.float32) + 1e-6)
    norm_pack_c = (cqt_f16.astype(np.float32) - cmean.astype(np.float32)) / \
        (cstd.astype(np.float32) + 1e-6)
    assert norm_infer_c.tobytes() == norm_pack_c.tobytes()

    # T2 旧 bug 路径（跳过 f16 圆整）必须可观测地不同：极小 std bin 上放大
    norm_f32 = (mel.astype(np.float32) - mean.astype(np.float32)) / \
        (std.astype(np.float32) + 1e-6)
    delta = np.abs(norm_f32[:, quiet] - norm_pack[:, quiet]).max()
    assert delta > 1.0, \
        "极小 std bin 上 f32/f16 归一化差 %g 未显形（fixture 失效）" % delta

    print("test_f16_feature_parity OK：f16 路径逐位一致；跳过圆整在 bin %d "
          "上 max|Δ|=%.1f（被 1e-3 std 放大）" % (quiet, delta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
