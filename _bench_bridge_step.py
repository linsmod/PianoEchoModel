# -*- coding: utf-8 -*-
"""_bench_bridge_step.py -- train_bridge 单 step 时间分解（临时，回答"GPU 为什么不满"）

用法：H:\\Python\\Python310\\python.exe _bench_bridge_step.py
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import packio
from model import build_model
from stageA_loss import compute_loss
from train_acoustic import AcousticProxy
from train_bridge import (AUDIO_DIM, BridgeDataset, collate, sample_masks,
                          soft_midi, set_seed)

PACK = r"F:\packs\scale7b.pack"
ROOT = "dataset/scale7b"
CK = r"runs/bridge/scale7b_b2/best.pt"
dev = "cuda"


def main():
    set_seed(0)
    ds = BridgeDataset("cache/grid_scale7b", ROOT, "train", 512, 256,
                       preload=True, pack=PACK)
    print("windows=%d" % len(ds), flush=True)
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    model = build_model(ck["preset"], **(ck.get("model_cfg") or {})).to(dev)
    model.train()
    pck = torch.load(r"runs/acoustic/scale7b_a1/best.pt", map_location=dev,
                     weights_only=False)
    cfg = pck["cfg"]
    proxy = AcousticProxy(cfg["n_bins"], d=cfg["d"], n_layers=cfg["n_layers"],
                          max_len=cfg["window"] + 8).to(dev)
    proxy.load_state_dict(pck["model"])
    proxy.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)

    for B in (4, 8, 16):
        loader = torch.utils.data.DataLoader(
            ds, batch_size=B, shuffle=True, collate_fn=collate, drop_last=True,
            num_workers=0)
        n = 0
        t_data = t_fwd = t_bwd = t_sync = t_all = 0.0
        for b in loader:
            t0 = time.perf_counter()
            gt = {"note": b["note"].to(dev), "onset": b["onset"].to(dev),
                  "dur": b["dur"].to(dev), "velocity": b["vel"].to(dev),
                  "pedal": b["pedal"].to(dev)}
            audio = b["audio"].to(dev)
            pad = b["pad_mask"].to(dev)
            T = gt["note"].shape[1]
            masks = {k: v.to(dev) for k, v in
                     sample_masks(B, T, dev, 1.0).items()}
            cell = masks["note"] & pad.bool().unsqueeze(-1)
            q = float(((gt["note"] > 0.5) & cell).sum()) / float(cell.sum())
            pw = {"note": min(max((1 - q) / max(q, 1e-6), 1.0), 200.0),
                  "onset": 20.0, "pedal": 1.0}
            t1 = time.perf_counter()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            logits = model(gt["note"], gt["onset"], gt["velocity"], gt["pedal"],
                           masks=masks, audio=audio)
            loss, parts = compute_loss(logits, gt, masks, pad,
                                       n_vel=model.n_vel, pos_weight=pw,
                                       dur_over_w=1.0)
            txin = torch.cat(soft_midi(logits, vel_mode="last_onset")[:5], -1)
            lac = proxy(txin).abs().mean()
            e1.record()
            (loss + 0.1 * lac).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            e2.record()
            t2 = time.perf_counter()
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            t_data += t1 - t0
            t_fwd += e0.elapsed_time(e1)
            t_bwd += e1.elapsed_time(e2)
            t_sync += (t3 - t2) * 1000.0
            t_all += (t3 - t0) * 1000.0
            n += 1
            if n >= 20:
                break
        print("B=%2d  step=%.1fms  data=%.1f  gpu_fwd=%.1f  gpu_bwd=%.1f  "
              "sync=%.1f  other=%.1f  -> %.1f it/s  %.0f items/s"
              % (B, t_all / n, t_data / n * 1000, t_fwd / n, t_bwd / n,
                 t_sync / n, (t_all - t_data * 1000 - t_fwd - t_bwd) / n,
                 1000.0 / (t_all / n), B * 1000.0 / (t_all / n)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
