#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cqt_spectrum.py — 从 server.py 抽出的 CQT 频谱计算核心（自包含）

只做一件事：PCM → CQT → dBFS → 0..255 字节频谱（可选 A 计权 + EMA 平滑）。
不依赖 Flask / sounddevice / 全局配置；smoothing 与 a_weighting 是实例属性。

用法:
    from cqt_spectrum import CQTSpectrum
    spec = CQTSpectrum(fs=48000)
    b = spec.compute(x)            # x: 长度 >= spec.window 的 float 数组
    print(spec.bin_freqs, spec.window, spec.kind)

    # 运行时调参（等价于原 server.py 的 /set_smoothing、/set_aweight）
    spec.smoothing = 0.0
    spec.set_a_weighting(True)
    spec.set_a4(432.0)

单独运行（自检）:
    python cqt_spectrum.py
"""
import numpy as np

# ---- CQT 栅格常量（对准钢琴 88 键，两端各外扩 1 个 bin） ----
CQT_BINS_PER_OCTAVE = 36          # 每八度 bin 数：36 → 每个半音 3 个 bin
CQT_PAD_BINS = 1                  # 栅格向两端各外扩的 bin 数（0 = 严格 A0..C8）
CQT_FMIN = 27.5 * 2.0 ** (-CQT_PAD_BINS / CQT_BINS_PER_OCTAVE)    # ≈26.98Hz
CQT_FMAX = 4186.01 * 2.0 ** (CQT_PAD_BINS / CQT_BINS_PER_OCTAVE)  # ≈4267Hz

# ---- 字节频谱映射（对应 getByteFrequencyData 默认 min/maxDecibels） ----
MIN_DB, MAX_DB = -100.0, -30.0


def a_weight_db(freqs):
    """IEC 61672 A 计权曲线（dB，1kHz 归零）。直接加在 dB 上使用。"""
    f = np.maximum(np.asarray(freqs, dtype=np.float64), 1e-6)
    f2 = f * f
    ra = (12194.0 ** 2 * f2 ** 2) / (
        (f2 + 20.6 ** 2)
        * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194.0 ** 2)
    )
    return 20.0 * np.log10(ra) + 2.00


class CQTSpectrum:
    """PCM → CQT → dBFS → 0..255 字节频谱（对数等距 bin）。

    FFT 的 bin 线性均匀（48kHz/8192 → 5.86Hz/bin），低频段一个 bin 横跨数个半音，
    音级分拣在低频完全失真。CQT 每八度固定 bpo 个 bin（默认 36 → 每半音 3 个），
    各 bin 窗长 N_k = Q·fs/f_k 随频率升高而缩短，全部右对齐到"当前帧"。

    幅值定标与 FFT 路径一致：核 = Hann 窗 × 复指数，响应除以 窗和/2，
    于是满幅正弦落在该 bin 中心频率时 mag ≈ 1.0（0 dBFS），
    MIN_DB/MAX_DB 字节映射可直接沿用。

    性能：低通抽取（DECIM）。CQT 最高 bin（4186Hz）远低于 fs/DECIM/2（6kHz），
    先把整窗信号降采样到 fs_d = fs/DECIM 再算核，核长 N_k 同步 ÷DECIM。
    核形不变（hanning(N)·exp(2πi f N/fs_d) 即全速率核按 DECIM 抽取），
    带外只有核旁瓣本就要抑制的成分，幅值误差可忽略。

    分组矩阵：核长按 2 的幂分桶，组内左侧补零、共用一个右对齐信号段，
    整组一次 ZGEMV —— 262 个核的点积从 ~9.6ms 降到 ~1ms。
    """

    kind = "cqt"                       # 对数等距 bin
    DECIM = 4                          # 低通抽取倍数（fs_d = fs/4 = 12kHz）

    def __init__(self, fs, fmin=CQT_FMIN, fmax=CQT_FMAX,
                 bpo=CQT_BINS_PER_OCTAVE, a4=440.0,
                 a_weighting=False, smoothing=0.6):
        """
        fs            : 采样率（Hz）
        fmin / fmax   : 标称频率范围（Hz，a4=440 时）
        bpo           : 每八度 bin 数
        a4            : 音准参考（/set_a4 可切，整条 CQT 栅格随其缩放）
        a_weighting   : 是否启用 A 计权（低频读数随人耳响度下降）
        smoothing     : EMA 平滑系数 0..1（模拟 AnalyserNode.smoothingTimeConstant）
        """
        self.fs = fs
        self.bpo = bpo
        self.a4 = a4
        self.fmin0, self.fmax0 = fmin, fmax
        self.a_weighting = bool(a_weighting)
        self.smoothing = float(smoothing)
        self.smoothed = None
        self.last_mags = None
        self._lp_len = -1
        self._lp_mask = None
        self._build()
        # 预热：触发 FFT 计划与矩阵内存首触，避免首帧尖峰
        self.compute(np.zeros(self.window, dtype=np.float64))
        self.smoothed = None

    # ---- 栅格与核 ----
    def _build(self):
        """按当前 a4 重建 CQT 栅格与全部核。

        fmin/fmax 同比缩放（×a4/440）→ fmax/fmin 比值不变 → n_bins 不变，
        仅整条频率表平移；bin 数恒定使 smoothed EMA 长度兼容，可直接续用。
        """
        fs, bpo = self.fs, self.bpo
        scale = self.a4 / 440.0
        fmax = min(self.fmax0 * scale, fs / 2.0 * 0.98)
        fmin = min(max(self.fmin0 * scale, 20.0), fmax / 2.0)
        n_bins = int(np.floor(bpo * np.log2(fmax / fmin))) + 1
        bin_freqs = fmin * 2.0 ** (np.arange(n_bins) / bpo)
        q = 1.0 / (2.0 ** (1.0 / bpo) - 1.0)         # 恒定 Q（1/3 半音间距 → Q≈50.4）
        d = self.DECIM
        fs_d = fs / d
        ideal_window = int(np.ceil(q * fs_d / fmin))
        window = min(int(np.ceil(q * fs / fmin)), fs)  # 最长窗不超过 1 秒（=环形缓冲上限）
        window_d = max(1, window // d)
        kernels, gains = [], []
        for f in bin_freqs:
            n = min(window_d, int(np.ceil(q * fs_d / f)))
            w = np.hanning(n)
            kernels.append((w * np.exp(2j * np.pi * f * np.arange(n) / fs_d)).conj())
            gains.append(2.0 / w.sum())              # 满幅正弦 → 1.0
        # 分组矩阵：核长按 2 的幂分桶，组内左侧补零、共用一个右对齐信号段
        buckets = {}
        for k, c in enumerate(kernels):
            g = 1 << max(0, (len(c) - 1).bit_length())
            buckets.setdefault(g, []).append(k)
        groups = []
        for g, idxs in sorted(buckets.items()):
            width = max(len(kernels[k]) for k in idxs)
            K = np.zeros((len(idxs), width), dtype=np.complex128)
            gns = np.empty(len(idxs))
            for row, k in enumerate(idxs):
                c = kernels[k]
                K[row, width - len(c):] = c
                gns[row] = gains[k]
            groups.append((np.asarray(idxs), K, gns))
        # 一次性赋值（与读线程并发时至多一帧旧新混用，无害）
        self.bin_freqs = bin_freqs
        self.fs_d = fs_d
        self.window = window
        self.window_d = window_d
        self.window_clamped = ideal_window > window_d
        self._kernels, self._gain = kernels, gains
        self._groups = groups
        self.a_weight = a_weight_db(bin_freqs) if self.a_weighting else None

    # ---- 运行时调参 ----
    def set_a4(self, a4):
        """切换音准参考并重建 CQT 栅格（bin 数不变，smoothed EMA 可续用）。"""
        if a4 != self.a4:
            self.a4 = a4
            self._build()

    def set_a_weighting(self, on):
        """开/关 A 计权（不重建栅格，只重建加权曲线）。"""
        on = bool(on)
        if on == self.a_weighting:
            return
        self.a_weighting = on
        self.a_weight = a_weight_db(self.bin_freqs) if on else None

    # ---- 低通抽取 ----
    def _lowpass_decimate(self, x):
        """FFT 砖壁低通（截止 fs_d/2）→ 按 DECIM 抽取：目标频段 ≤4186Hz 全保留。"""
        n = len(x)
        if self._lp_len != n:
            fr = np.fft.rfftfreq(n, 1.0 / self.fs)
            self._lp_mask = fr <= self.fs_d / 2.0
            self._lp_len = n
        X = np.fft.rfft(x)
        X[~self._lp_mask] = 0
        return np.fft.irfft(X, n=n)[::self.DECIM]

    # ---- 主计算 ----
    def compute(self, x):
        """x: 长度 >= self.window 的实值数组；返回 0..255 uint8 字节频谱。"""
        x = np.asarray(x, dtype=np.float64)
        xd = self._lowpass_decimate(x)              # 48000 → 12000 样本
        L = len(xd)
        mags = np.empty(len(self._kernels))
        for idxs, K, gains in self._groups:
            seg = xd[L - K.shape[1]:]               # 组内公共右对齐段
            mags[idxs] = np.abs(K @ seg) * gains    # 整组一次 ZGEMV
        self.last_mags = mags                       # 原始线性幅度，供 onset 等下游用
        db = 20.0 * np.log10(mags + 1e-12)
        if self.a_weight is not None:
            db = db + self.a_weight                 # A 计权：显示随人耳响度
        b = np.clip((db - MIN_DB) / (MAX_DB - MIN_DB), 0, 1) * 255.0
        a = self.smoothing
        if a > 0 and self.smoothed is not None:
            b = a * self.smoothed + (1 - a) * b     # 同型 EMA
        self.smoothed = b
        return b.astype(np.uint8)


# ---- 自检 ----
if __name__ == "__main__":
    fs = 48000
    spec = CQTSpectrum(fs)
    print(f"fs={fs}  bin 数={len(spec.bin_freqs)}  "
          f"范围={spec.bin_freqs[0]:.2f}–{spec.bin_freqs[-1]:.1f}Hz  "
          f"window={spec.window}  window_clamped={spec.window_clamped}")

    # 440Hz 满幅正弦应落在 A4 附近的 bin 上，峰值字节接近 255
    t = np.arange(spec.window) / fs
    x = 0.999 * np.sin(2 * np.pi * 440.0 * t)
    spec.smoothing = 0.0
    b = spec.compute(x)
    k = int(np.argmax(spec.last_mags))
    print(f"440Hz 峰值 bin: idx={k}  f={spec.bin_freqs[k]:.2f}Hz  "
          f"mag={spec.last_mags[k]:.3f}  byte={b[k]}")

    # A 计权对比：低频同一物理电平，读数应更低
    x_low = 0.999 * np.sin(2 * np.pi * 55.0 * t)   # A1
    spec.set_a_weighting(False); b_off = spec.compute(x_low)
    spec.set_a_weighting(True);  b_on  = spec.compute(x_low)
    print(f"55Hz 无计权 peak byte={b_off.max()}  有计权 peak byte={b_on.max()}  "
          f"（A 计权下应更低）")

    # 切 A4 后栅格平移、bin 数不变
    n0 = len(spec.bin_freqs)
    spec.set_a4(432.0)
    print(f"set_a4(432): bin 数 {n0} -> {len(spec.bin_freqs)}  "
          f"f0={spec.bin_freqs[0]:.2f}Hz")