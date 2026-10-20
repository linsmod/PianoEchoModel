# -*- coding: utf-8 -*-
"""
dataset_torch.py -- 训练侧 Dataset（PianoSoundLLM.md §3 + §4）

依赖 torch（在训练环境里装）。读取 build_dataset.py 产出的 manifest.json +
dataset_stats.json + 各 rec_*/features.npz，做 per-dataset 归一化，并返回：
  note [T,88]  onset [T,88]  velocity [T,88]  pedal [T,3]
  audio [T,256]  = concat(mel_in, cqt_in) 归一化后
  pad_mask [T]   1=真实帧

两种取窗方式：
  window_sec > 0  固定长滑窗（§3.1，默认 10s/1s 步进）
  window_sec <= 0 整段录制作为一个样本（变长；由 collate 补到 batch 内最大长度）
短片段数据（如 3~4s 的和弦录制）必须用整段模式，否则一个 10s 窗里 60%+ 是补零，
既浪费算力又让 pad_mask 之外的统计失真。

用法：
  from dataset_torch import PianoDataset, collate
  ds = PianoDataset("dataset/chords", split="train", window_sec=0)
  dl = torch.utils.data.DataLoader(ds, batch_size=8, collate_fn=collate)
"""
import json
import os

import numpy as np

import torch
import torch.utils.data as tud


def _norm(x, mean, std, eps=1e-6):
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    return (x - mean) / (std + eps)


class PianoDataset(tud.Dataset):
    def __init__(self, root, split="train", window_sec=10.0, hop_sec=1.0,
                 hop_ms=5.0, n_mels=128, n_cqt=128, cache_files=4):
        self.root = root
        self.hop_ms = hop_ms
        self.n_mels = n_mels
        self.n_cqt = n_cqt
        self.full = window_sec is None or float(window_sec) <= 0
        self.win = None if self.full else max(
            1, int(round(float(window_sec) * 1000.0 / hop_ms)))
        self.stride = max(1, int(round(float(hop_sec) * 1000.0 / hop_ms)))
        self._cache = {}
        self._cache_order = []
        self._cache_files = max(1, int(cache_files))

        with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        with open(os.path.join(root, "dataset_stats.json"), encoding="utf-8") as f:
            stats = json.load(f)
        self.stats = stats
        self.entries = [e for e in manifest if e["split"] == split]

        # 预生成滑窗索引 (file_idx, start)
        self.idx = []
        for fi, e in enumerate(self.entries):
            T = e["n_frames"]
            if self.win is None or T < self.win:
                self.idx.append((fi, 0))
            else:
                for s in range(0, T - self.win + 1, self.stride):
                    self.idx.append((fi, s))

    def __len__(self):
        return len(self.idx)

    def _load(self, fi):
        e = self.entries[fi]
        if fi in self._cache:
            return self._cache[fi]
        d = np.load(os.path.join(self.root, e["features"]), allow_pickle=False)
        st = self.stats
        mel = _norm(d["mel_in"], st["mel_in_mean"], st["mel_in_std"])
        cqt = _norm(d["cqt_in"], st["cqt_in_mean"], st["cqt_in_std"])
        audio = np.concatenate([mel, cqt], axis=1).astype(np.float32)  # [T,256]
        out = (d["note"].astype(np.float32),
               d["onset"].astype(np.float32),
               d["velocity"].astype(np.float32),
               d["pedal"].astype(np.float32),
               audio)
        # 小 LRU 缓存：同一录制会切出多个窗，避免反复解压 npz
        if len(self._cache_order) >= self._cache_files:
            self._cache.pop(self._cache_order.pop(0), None)
        self._cache[fi] = out
        self._cache_order.append(fi)
        return out

    def __getitem__(self, i):
        fi, s = self.idx[i]
        note, onset, velocity, pedal, audio = self._load(fi)
        T = note.shape[0]

        if self.full:
            W = T
            real_len = T
        else:
            W = self.win
            real_len = min(T - s, W)

        def crop(arr):
            seg = arr[s:s + W]
            if seg.shape[0] < W:                 # 短录音/结尾窗 -> 尾补零到固定长度
                pad = np.zeros((W - seg.shape[0],) + seg.shape[1:],
                               dtype=seg.dtype)
                seg = np.concatenate([seg, pad], axis=0)
            return seg

        pad_mask = np.zeros(W, dtype=np.float32)
        pad_mask[:real_len] = 1.0
        return {
            "note": torch.from_numpy(crop(note)),
            "onset": torch.from_numpy(crop(onset)),
            "velocity": torch.from_numpy(crop(velocity)),
            "pedal": torch.from_numpy(crop(pedal)),
            "audio": torch.from_numpy(crop(audio)),
            "pad_mask": torch.from_numpy(pad_mask),
        }


_KEYS = ("note", "onset", "velocity", "pedal", "audio", "pad_mask")


def collate(batch):
    """batch 内变长（整段模式）时右侧补零到最大 T，pad_mask 同时补 0。"""
    T = max(int(b["note"].shape[0]) for b in batch)
    out = {}
    for k in _KEYS:
        rows = []
        for b in batch:
            x = b[k]
            n = int(x.shape[0])
            if n < T:
                pad = torch.zeros((T - n,) + tuple(x.shape[1:]), dtype=x.dtype)
                x = torch.cat([x, pad], dim=0)
            rows.append(x)
        out[k] = torch.stack(rows, dim=0)   # [B,T,*]
    return out


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "dataset/chords"
    for split in ("train", "val", "test"):
        ds = PianoDataset(root, split=split, window_sec=0)
        print("%s items: %d" % (split, len(ds)))
        if len(ds) > 0:
            sample = ds[0]
            for k, v in sample.items():
                print("  %s" % k, tuple(v.shape))
