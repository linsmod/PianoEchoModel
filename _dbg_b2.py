# -*- coding: utf-8 -*-
"""_dbg_b2.py -- 临时：b2 的 fill/ctx 概率分布与阈值扫描，用完即删"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_bridge import BridgeDataset   # noqa: E402
from model import build_model             # noqa: E402

ck = torch.load(os.path.join(HERE, "runs", "bridge", "seoul_aug_b2", "best.pt"),
                map_location="cpu", weights_only=False)
model = build_model(ck.get("preset", "mid"), **ck["model_cfg"])
model.load_state_dict(ck["model"])
model.eval().cuda()

ds = BridgeDataset(os.path.join(HERE, "cache", "grid_seoul_aug"),
                   os.path.join(HERE, "dataset", "seoul_aug"),
                   split="val", window=512, stride=512,
                   pack=r"F:\packs\seoul_aug.pack")
names = [os.path.splitext(os.path.basename(cp))[0] for cp, _ in ds.pairs]
print("val 段:", names)

for j in range(min(3, len(ds))):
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
    p = torch.sigmoid(lg["note"])[0].cpu().numpy()
    gt = b["note"][0].cpu().numpy() > 0.5
    q = np.percentile(p, [50, 90, 99, 99.9, 100])
    print("\n[%s] T=%d GT cells=%d" % (names[0], T, int(gt.sum())))
    print("  fill: p50=%.3f p90=%.3f p99=%.3f p99.9=%.3f max=%.3f"
          % tuple(q))
    for thr in (0.5, 0.3, 0.2, 0.1):
        pred = p > thr
        tp = float((pred & gt).sum())
        prec = tp / max(1.0, float(pred.sum()))
        rec = tp / max(1.0, float(gt.sum()))
        print("  thr=%.1f  cells=%d  P=%.3f R=%.3f"
              % (thr, int(pred.sum()), prec, rec))
