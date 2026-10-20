# -*- coding: utf-8 -*-
"""
audio_feats.py -- 纯 numpy 音频前端（无 scipy/librosa 依赖）

对应 PianoSoundLLM.md §4.1：波形 -> 分帧(窗 20-40ms, hop 5ms) -> Mel(128) / CQT(128)
每帧一个连续向量，作为「soft token」与 MIDI 帧 embedding 融合。

说明：
  * CQT 这里用「对数频率 STFT 近似」（把线性 FFT 幅值按对数中心频率重采样到 128 个
    log 频率 bin）。钢琴低音区分辨率够用，且纯 numpy 可跑大规模离线数据集。
    若环境装了 librosa，可在 serialize 里替换为 librosa.cqt（一行）。
  * 输出均为 log 幅值（log(x + eps)），便于按数据集做均值方差归一化。
"""
import numpy as np


def load_wav_mono(path):
    """读 16/24/32bit WAV，下混为单声道 float32 [-1,1]。返回 (samples, sr)。"""
    import wave
    with wave.open(path, "rb") as w:
        nch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        # 24bit 打包：每 3 字节一个小端 int24
        a = np.frombuffer(raw, dtype=np.uint8)
        a = a.reshape(-1, 3).astype(np.int32)
        x = (a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)).astype(np.float32)
        x[x >= (1 << 23)] -= (1 << 24)
        x /= float(1 << 23)
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / float(1 << 31)
    else:
        raise ValueError("不支持的位深: %d" % sw)
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    return x.astype(np.float32), int(sr)


def stft_mag(x, n_fft, hop, win=None):
    """返回幅值谱 [n_frames, n_fft//2 + 1]。"""
    if win is None:
        win = np.hanning(n_fft).astype(np.float32)
    n = len(x)
    if n < n_fft:
        x = np.pad(x, (0, n_fft - n))
        n = len(x)
    n_frames = 1 + (n - n_fft) // hop
    if n_frames <= 0:
        return np.zeros((0, n_fft // 2 + 1), dtype=np.float32)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * win[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    return np.abs(spec).astype(np.float32)


def mel_filterbank(sr, n_fft, n_mels=128, fmin=30.0, fmax=8000.0):
    """标准 Mel 三角滤波器组 [n_mels, n_fft//2 + 1]。"""
    n_bins = n_fft // 2 + 1
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bin_hz = np.arange(n_bins) * sr / n_fft
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for i in range(n_mels):
        f_l, f_c, f_r = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        left = (bin_hz - f_l) / (f_c - f_l + 1e-9)
        right = (f_r - bin_hz) / (f_r - f_c + 1e-9)
        tri = np.maximum(0.0, np.minimum(left, right))
        s = tri.sum()
        if s > 0:
            fb[i] = (tri / s).astype(np.float32)
    return fb


def log_mel(x, sr, n_fft=1024, hop=None, n_mels=128, fmin=30.0, fmax=8000.0,
            hop_ms=5.0):
    """返回 log-mel [n_frames, n_mels]。"""
    if hop is None:
        hop = max(1, int(round(sr * hop_ms / 1000.0)))
    mag = stft_mag(x, n_fft, hop)
    fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax)
    mel = mag @ fb.T
    return np.log(mel + 1e-6).astype(np.float32)


def log_cqt(x, sr, n_fft=1024, hop=None, n_bins=128, fmin=32.0, fmax=4186.0,
            hop_ms=5.0):
    """对数频率 STFT 近似 CQT：把 FFT 幅值按 128 个 log 中心频率重采样。

    返回 [n_frames, n_bins] 的 log 幅值（CQT 近似）。
    """
    if hop is None:
        hop = max(1, int(round(sr * hop_ms / 1000.0)))
    mag = stft_mag(x, n_fft, hop)          # [F, B]
    B = mag.shape[1]
    fft_freq = np.arange(B) * sr / n_fft
    log_freq = fmin * (fmax / fmin) ** (np.arange(n_bins) / max(1, n_bins - 1))
    idx = np.searchsorted(fft_freq, log_freq)
    idx = np.clip(idx, 1, B - 1)
    # 在相邻两个 FFT bin 间线性插值，比最近邻更平滑
    lo = idx - 1
    hi = idx
    w_hi = (log_freq - fft_freq[lo]) / (fft_freq[hi] - fft_freq[lo] + 1e-9)
    cqt = (1.0 - w_hi)[None, :] * mag[:, lo] + w_hi[None, :] * mag[:, hi]
    return np.log(cqt + 1e-6).astype(np.float32)


def audio_features(x, sr, hop_ms=5.0, n_mels=128, n_cqt=128):
    """一次性算出 mel + cqt 两路 [n_frames, D] 特征（已 log 缩放）。"""
    mel = log_mel(x, sr, n_mels=n_mels, hop_ms=hop_ms)
    cqt = log_cqt(x, sr, n_bins=n_cqt, hop_ms=hop_ms)
    n = min(mel.shape[0], cqt.shape[0])
    return mel[:n], cqt[:n]
