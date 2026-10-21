# -*- coding: utf-8 -*-
"""定位瓶颈：纯 GPU 前反向 vs 真实数据加载，各测几步。"""
import sys
import time

import torch

sys.path.insert(0, ".")
from model import build_model

dev = "cuda"
print(torch.cuda.get_device_name(0),
      "%.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))

for T, B in ((1600, 8), (800, 16), (400, 32)):
    m = build_model("mid", dropout=0.1).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4)
    x = torch.randn(B, T, 88, device=dev)
    on = (torch.rand(B, T, 88, device=dev) > 0.999).float()
    vel = torch.randint(0, 32, (B, T, 88), device=dev)
    ped = torch.zeros(B, T, 3, device=dev)
    masks = {"note": torch.ones(B, T, 88, dtype=torch.bool, device=dev),
             "onset": torch.ones(B, T, 88, dtype=torch.bool, device=dev),
             "vel": torch.ones(B, T, 88, dtype=torch.bool, device=dev),
             "pedal": torch.ones(B, T, 3, dtype=torch.bool, device=dev)}
    pad = torch.ones(B, T, dtype=torch.bool, device=dev)
    for i in range(3):                      # 预热
        out = m(x, on, vel, ped, masks=masks)
        loss = sum(v.float().sum() * 1e-9 for v in out.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    n = 5
    for i in range(n):
        out = m(x, on, vel, ped, masks=masks)
        loss = sum(v.float().sum() * 1e-9 for v in out.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print("T=%4d B=%2d  %.3fs/step   %.1f 样本/s" % (T, B, dt, B / dt))
