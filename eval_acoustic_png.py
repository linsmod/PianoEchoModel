# -*- coding: utf-8 -*-
"""
eval_acoustic_png.py -- 声学代理可视化验证：预测 CQT vs 真实 CQT 拼图

加载 runs/acoustic/<tag>/best.pt，对验证段（或 --rec 指定段）逐窗推理，
按时间轴拼回整段，画三联图（真实 dB / 预测 dB / 误差热图），
并打印与训练同口径的加权 MAE（masked_db_loss，mask 全 1）。

用法：
  pytorch.bat eval_acoustic_png.py --pack F:\packs\<set>.pack --root dataset/<set> ^
      --ckpt runs/acoustic/seoul1/best.pt [--rec seg_001]
图存到 ckpt 同目录：pred_vs_gt_<rec>.png
"""
import argparse
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                          "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_acoustic import GridDataset, AcousticProxy, masked_db_loss  # noqa: E402
import pk_contract  # noqa: E402


def note_label(bin_idx, bpo=36, fmin=27.5):
    """bin -> 音名（A0 起，每半音 bpo 个 bin；只在整数半音处标注）。"""
    f = fmin * 2.0 ** (bin_idx / float(bpo))
    midi = 69 + 12 * np.log2(max(f, 1e-9) / 440.0)
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    m = int(round(midi))
    return "%s%d" % (names[m % 12], m // 12 - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="PACKv01 单文件")
    ap.add_argument("--cache", default="", help="（已废弃，忽略）")
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rec", default="", help="段名（如 seg_001），默认=验证段")
    ap.add_argument("--out", default="", help="PNG 输出路径，默认存 ckpt 同目录")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    win = int(cfg.get("window", 512))
    mean = torch.tensor(ck["mean"]).view(1, 1, -1)
    std = torch.tensor(ck["std"]).view(1, 1, -1)
    model = AcousticProxy(n_bins=cfg["n_bins"], d=cfg["d"],
                          n_layers=cfg.get("n_layers", 4),
                          max_len=int(ck["model"]["pos"].shape[1]))
    model.load_state_dict(ck["model"])
    model.eval()

    # 找段：默认验证段；--rec 时在 val/dev_test/train 三个划分里搜
    # （2026-10-24 R18 修：ds.pairs 引用已随 pack 格式删除，按 pack 段名搜）
    found = None
    for split in (("val",) if not args.rec else ("val", "dev_test", "train")):
        ds = GridDataset("", args.root, split=split,
                         window=win, stride=win, preload=True, pack=args.pack)
        if not args.rec:
            if ds.idx:
                found = (ds, ds.idx[0][0])
                break
            continue
        if args.rec in ds.segs:
            found = (ds, ds.segs.index(args.rec))
            break
    if not found:
        sys.exit("没找到段 %r（val/dev_test/train 划分里都没有）" % args.rec)
    ds, rec_i = found
    rec = ds.segs[rec_i]

    # 该段的全部窗口（非训练划分 stride=window：不重叠，直接拼）
    wins = sorted((s, w, j) for j, (i, s, w) in enumerate(ds.idx) if i == rec_i)
    preds, pnorms, gts, dbfs_all = [], [], [], []
    with torch.no_grad():
        for s, w, j in wins:
            b = ds[j]
            pn = model(b["x"].unsqueeze(0))                    # [1,t,295] 归一化域
            preds.append((pn * std + mean)[0].numpy())         # dB 域，画图用
            pnorms.append(pn[0].numpy())                       # loss 用（算子内部自己反归一化）
            gts.append(b["db"].numpy())
            dbfs_all.append(b["dbfs"].numpy())
    pred = np.concatenate(preds)
    pnorm = np.concatenate(pnorms)
    gt = np.concatenate(gts)
    dbfs = np.concatenate(dbfs_all)
    T = min(len(pred), len(gt))
    pred, pnorm, gt, dbfs = pred[:T], pnorm[:T], gt[:T], dbfs[:T]

    # 与训练同口径的加权 MAE（mask 全 1：这一段没有 padding；dbfs/db_floor 门控同训练）
    loss = masked_db_loss(torch.from_numpy(pnorm).unsqueeze(0),
                          torch.from_numpy(gt).unsqueeze(0),
                          torch.ones(1, T, dtype=torch.bool), mean, std,
                          dbfs=torch.from_numpy(dbfs).unsqueeze(0))
    # hop 按 ckpt 契约自适应（2026-10-24 修：旧 0.005 硬编码与 6ms 管线冲突）
    hop_ms = float((ck.get("contract") or {}).get("hop_ms")
                   or pk_contract.HOP_MS)
    hop_s = hop_ms / 1000.0
    err = np.abs(pred - gt)
    active = gt > (gt.max(axis=-1, keepdims=True) - 50.0)
    print("段 %s  %d 帧（%.1fs）  加权MAE %.2fdB  活跃bin MAE %.2fdB  全bin MAE %.2fdB"
          % (rec, T, T * hop_s, float(loss),
             float(err[active].mean()) if active.any() else float("nan"),
             float(err.mean())))

    hop_s = hop_ms / 1000.0
    ext = [0.0, T * hop_s, 0, cfg["n_bins"]]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1]})
    for ax, img, ttl in zip(axes, (gt.T, pred.T, err.T),
                            ("真实 CQT (dB)", "代理预测 (dB)", "|误差| (dB)")):
        im = ax.imshow(img, origin="lower", aspect="auto", extent=ext,
                       cmap="magma" if ttl != "|误差| (dB)" else "inferno",
                       vmin=-100 if "误差" not in ttl else 0,
                       vmax=0 if "误差" not in ttl else max(1.0, float(np.percentile(err, 98))))
        ax.set_title(ttl, fontsize=10, loc="left")
        ax.set_ylabel("bin")
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    # 纵轴标音名（每半音 3 bin，标 C）
    bpo = 36
    ticks = list(range(0, cfg["n_bins"], bpo * 3))
    axes[0].set_xticks([])
    for ax in axes:
        ax.set_yticks(ticks)
        ax.set_yticklabels([note_label(b, bpo) for b in ticks], fontsize=8)
    axes[-1].set_xlabel("时间 (s)")
    fig.suptitle("acoustic proxy: %s  seg=%s  加权MAE=%.2fdB"
                 % (os.path.basename(args.ckpt), rec, float(loss)), fontsize=11)
    fig.tight_layout()
    out = args.out or os.path.join(os.path.dirname(args.ckpt),
                                   "pred_vs_gt_%s.png" % rec)
    fig.savefig(out, dpi=130)
    print("图已存:", out)


if __name__ == "__main__":
    main()
