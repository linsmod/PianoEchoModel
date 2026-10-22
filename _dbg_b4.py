# -*- coding: utf-8 -*-
"""_dbg_b4.py -- 临时：定位帧F1(0.49) -> 事件F1(0.009) 的差距在哪一级，用完即删"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_bridge import BridgeDataset   # noqa: E402
from model import build_model             # noqa: E402
from audio_feats import load_wav_mono, audio_features   # noqa: E402
from inference import PianoInference     # noqa: E402
from infer_stageB import denoise, smooth_note, clean_note  # noqa: E402

ck = torch.load(os.path.join(HERE, "runs", "bridge", "seoul_aug_b4", "best.pt"),
                map_location="cpu", weights_only=False)
model = build_model(ck.get("preset", "mid"), **ck["model_cfg"])
model.load_state_dict(ck["model"])
model.eval().cuda()

REC = "seg_021__v049"
ds = BridgeDataset(os.path.join(HERE, "cache", "grid_seoul_aug"),
                   os.path.join(HERE, "dataset", "seoul_aug"),
                   split="train", window=512, stride=512, ratios=(1.0, 0.0, 0.0),
                   pack=r"F:\packs\seoul_aug.pack")
names = [os.path.splitext(os.path.basename(cp))[0] for cp, _ in ds.pairs]
i = names.index(REC)
wins = [(s, j) for j, (ii, s, w) in enumerate(ds.idx) if ii == i]
print("%s: %d 窗" % (REC, len(wins)))


def prf(pred, gt):
    tp = float((pred & gt).sum())
    p = tp / max(1.0, float(pred.sum()))
    r = tp / max(1.0, float(gt.sum()))
    return p, r, 2 * p * r / max(1e-9, p + r)


# 1) fill 模式（全 mask + 音频）逐窗帧指标
Ps = Rs = 0.0
for s, j in wins:
    b = ds[j]
    b = {k: v.unsqueeze(0).cuda() for k, v in b.items()
         if k in ("note", "onset", "vel", "pedal", "audio")}
    T, N = b["note"].shape[1], b["note"].shape[2]
    m_all = torch.ones(1, T, N, dtype=torch.bool, device="cuda")
    m_ped = torch.ones(1, T, 3, dtype=torch.bool, device="cuda")
    with torch.no_grad():
        lg = model(b["note"], b["onset"], b["vel"], b["pedal"],
                   masks={"note": m_all, "onset": m_all, "vel": m_all,
                          "pedal": m_ped}, audio=b["audio"])
    pred = (torch.sigmoid(lg["note"])[0].cpu().numpy() > 0.5)
    gt = b["note"][0].cpu().numpy() > 0.5
    p, r, _ = prf(pred, gt)
    Ps += p
    Rs += r
p1, r1 = Ps / len(wins), Rs / len(wins)
print("1) fill 帧: 平均 P=%.3f R=%.3f F1=%.3f"
      % (p1, r1, 2 * p1 * r1 / max(1e-9, p1 + r1)))

# 2) 完整推理管道（PianoInference，aux 初始化 + 复议）
eng = PianoInference(os.path.join(HERE, "runs", "bridge", "seoul_aug_b4", "best.pt"),
                     os.path.join(HERE, "dataset", "seoul_aug", "dataset_stats.json"))
eng.load()
wav = os.path.join(HERE, "dataset", "seoul_aug", REC, "out.wav")
pcm, sr = load_wav_mono(wav)
r = eng.infer(pcm, sr)
print("2) 管道事件: %d 个" % len(r["events"]))

# 3) 管道的 note 帧 vs GT note 帧
st = eng._stats
mel, cqt = audio_features(pcm, sr, hop_ms=eng.hop_ms)
mel = (mel - st["mel_mean"]) / (st["mel_std"] + 1e-6)
cqt = (cqt - st["cqt_mean"]) / (st["cqt_std"] + 1e-6)
feats = torch.from_numpy(
    np.concatenate([mel, cqt], axis=1).astype(np.float32))[None].to(eng.device)
with torch.no_grad():
    note, onset, vel, pedal = denoise(eng.model, feats, int(feats.shape[1]),
                                      rounds=6, thr_note=0.5, init="aux", B=1)
nb = note[0].cpu().numpy() > 0.5
f = np.load(os.path.join(HERE, "dataset", "seoul_aug", REC, "features.npz"))
gt_note = f["note"] > 0.5
T = min(len(nb), len(gt_note))
nb, gt_note = nb[:T], gt_note[:T]
p, r_, f1 = prf(nb, gt_note)
print("3) 管道 note 帧 vs GT: P=%.3f R=%.3f F1=%.3f (T=%d pred=%d gt=%d)"
      % (p, r_, f1, T, int(nb.sum()), int(gt_note.sum())))
nbs = clean_note(smooth_note(nb, 3), min_on=6, min_off=3)
p, r_, f1 = prf(nbs, gt_note)
print("   清理后: P=%.3f R=%.3f F1=%.3f (cells=%d)"
      % (p, r_, f1, int(nbs.sum())))
