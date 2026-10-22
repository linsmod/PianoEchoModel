# -*- coding: utf-8 -*-
"""
train_acoustic.py -- 声学代理：MIDI 帧 -> CQT dB 网格（295 bin，3 bin/半音）

为什么需要它：Pianoteq 不可微，没法把「MIDI 弹出来的声音对不对」直接变成梯度。
这里用一个小因果 Transformer 学「MIDI -> 渲染音频的谱」这个确定性映射，
冻结后当作主模型 loss 里的虚拟合成器（§5B 的声学条件）。

输入（逐帧，全部来自 MIDI）：note(88) onset(88) offset(88) vel_now(88) pedal(3)
输出：[T,295] 归一化 dB（每 bin 减均值除方差）

损失：只在 dBFS>-50 的帧上算，按 bin 加权（活跃 1 / 静音 0.2），
      并在 dB 域比较（不是归一化域），这样 1dB 就是 1dB。

用法：
  # 1) 先缓存网格（audio_grid.py --build-cache）
  # 2) 训练
  H:\\Python\\Python310\\python.exe train_acoustic.py --cache cache/grid_prog \
      --root dataset/ardour8/progressions --epochs 30 --batch 8
  # 只验证
  ... --eval_only runs/acoustic/best.pt
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import trainlog                                  # noqa: E402
import packio                                    # noqa: E402
from ckpt_meta import make_contract      # noqa: E402

N_KEYS = 88
NOTE_MIN = 21


# ---------------------------------------------------------------- 数据
def _rel_to_key(rel):
    return rel.replace(os.sep, "__")


class GridDataset(torch.utils.data.Dataset):
    """配对：cache/*.npz（音频网格）+ dataset/**/features.npz（MIDI 帧）。"""

    def __init__(self, cache_dir, root, split="train", window=512, stride=256,
                 seed=0, ratios=(0.9, 0.05, 0.05), preload=True,
                 vel_mode="last_onset", pack=None):
        self.cache_dir = cache_dir
        self.root = root
        self.window = int(window)
        self.stride = int(stride)
        self.split = split
        self.vel_mode = vel_mode
        self.pack = packio.PackReader(pack) if pack else None
        feats = {}
        for p in glob.glob(os.path.join(root, "**", "features.npz"), recursive=True):
            rel = os.path.relpath(os.path.dirname(p), root)
            feats[_rel_to_key(rel)] = p
        if self.pack is not None:
            # pack 是显式数据源：段名一律取自 pack 索引。不要先枚举 cache 里的
            # npz——历史遗留的残留 npz 会把数据量截成零头（踩过：65/1100 段）
            files = [s + ".npz" for s in sorted(self.pack.segs)]
        else:
            files = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
            if not files:  # npz 已删（npy 化后）：按 .db.npy 枚举，stem 口径不变
                files = [p[:-len(".db.npy")] + ".npz"
                         for p in sorted(glob.glob(os.path.join(cache_dir, "*.db.npy")))]
        pairs = []
        for p in files:
            stem = os.path.splitext(os.path.basename(p))[0]
            fp = feats.get(stem)
            if fp:
                pairs.append((p, fp))
        if not pairs:
            raise RuntimeError("缓存与 features.npz 没配上（%s / %s）"
                               % (cache_dir, root))
        n = len(pairs)
        n_tr = int(round(n * ratios[0]))
        n_va = int(round(n * ratios[1]))
        sl = {"train": pairs[:n_tr],
              "val": pairs[n_tr:n_tr + n_va],
              "test": pairs[n_tr + n_va:]}[split]
        self.pairs = sl
        # 数据源优先级：pack 单文件（packio）> .npy（mmap 直读）> .npz。
        # 三者内容逐字节一致，只是读取路径不同；文件枚举顺序不变，划分不变。
        self.src = []
        n_pack = n_npy = 0
        for cp, _fp in self.pairs:
            stem = os.path.splitext(os.path.basename(cp))[0]
            if self.pack is not None and stem in self.pack:
                self.src.append(("pack", stem, None))
                n_pack += 1
                continue
            dbn = cp[:-4] + ".db.npy"
            if os.path.exists(dbn):
                self.src.append(("npy", dbn, cp[:-4] + ".dbfs.npy"))
                n_npy += 1
            else:
                self.src.append(("npz", cp, None))
        print("数据源：pack=%d npy=%d npz=%d"
              % (n_pack, n_npy, len(self.pairs) - n_pack - n_npy), flush=True)
        # 窗口索引（先在 __init__ 里读一遍长度，避免 __getitem__ 反复打开）
        self.idx = []
        for i, (cp, fp) in enumerate(self.pairs):
            kind, p1, _p2 = self.src[i]
            if kind == "pack":
                T = self.pack.segs[p1][1]          # 索引里直接有帧数，零 I/O
            elif kind == "npy":
                T = int(np.load(p1, mmap_mode="r").shape[0])
            else:
                T = int(np.load(cp, mmap_mode="r")["db"].shape[0])
            if T <= self.window:
                self.idx.append((i, 0, T))
            else:
                step = self.stride if split == "train" else self.window
                for s in range(0, T - self.window + 1, step):
                    self.idx.append((i, s, self.window))
        self._cache = {}
        self._order = []
        self.rng = np.random.RandomState(seed)
        self.preload = bool(preload)
        if self.preload:
            # npz 解压是训练里最大的固定开销（每段 1.5MB，随机取样几乎必 miss），
            # 段数不多时直接全量读进内存；db 保持 float16，切片时再转 float32
            for i in range(len(self.pairs)):
                self._cache[i] = self._load_raw(i)

    def __len__(self):
        return len(self.idx)

    def _load(self, i):
        if i in self._cache:
            return self._cache[i]
        item = self._load_raw(i)
        if not self.preload:
            if len(self._order) >= 8:
                self._cache.pop(self._order.pop(0), None)
            self._order.append(i)
        self._cache[i] = item
        return item

    def _load_raw(self, i):
        cp, fp = self.pairs[i]
        kind, p1, p2 = self.src[i]
        if kind == "pack":               # 单文件：按段取视图，零解压零打开
            a = self.pack.arrays(p1)
            db, dbfs = a["db"], a["dbfs"]
            note, onset = a["note"], a["onset"]
            velocity, pedal = a["velocity"], a["pedal"]
        else:
            if kind == "npy":            # mmap 直读，无解压开销
                db = np.load(p1, mmap_mode="r")
                dbfs = np.load(p2, mmap_mode="r")
            else:
                g = np.load(p1)
                db = g["db"]             # [T,295] float16
                dbfs = g["dbfs"]
            f = np.load(fp)
            note, onset = f["note"], f["onset"]
            velocity, pedal = f["velocity"], f["pedal"]
        T = min(len(db), len(note))
        note = note[:T].astype(np.float32)
        onset = onset[:T].astype(np.float32)
        vel = velocity[:T].astype(np.float32) / 31.0
        pedal = pedal[:T].astype(np.float32)
        # 下降沿：note 从 1 变 0（offset 不在 features 里，派生即可）
        off = np.zeros_like(note)
        off[1:] = note[:-1] * (1.0 - note[1:])
        # 当前按住音的力度 = 最近一次 onset 的力度（前向填充）。
        # 不能用 cummax：抬键后更轻的重触会保留旧的更大力（信息丢失，代理只能
        # 输出条件平均）。cummax 口径仅留作对照（--vel_mode cummax）。
        # 实现：int32 索引 + 原地 accumulate + 单次 gather，避免 int64 [T,88]
        # 临时数组（实测比朴素写法快一倍以上；seen 掩码代替 clip/where 双掩码）。
        if self.vel_mode == "cummax":
            vnow = np.maximum.accumulate(vel * onset, axis=0) * note
        else:
            v = vel * onset                              # 仅 onset 帧非零
            idx = np.where(v > 0, np.arange(T, dtype=np.int32)[:, None], 0)
            np.maximum.accumulate(idx, axis=0, out=idx)  # 每键：最近 onset 帧号
            seen = np.maximum.accumulate(v > 0, axis=0)  # 该键此前有没有 onset
            vnow = np.take_along_axis(v, idx, axis=0) * seen * note
        return (db[:T], dbfs[:T].astype(np.float32), note, onset, off, vnow,
                pedal)

    def __getitem__(self, j):
        i, s, w = self.idx[j]
        db, dbfs, note, onset, off, vnow, pedal = self._load(i)
        e = min(len(db), s + w)
        sl = slice(s, e)
        x = np.concatenate([note[sl], onset[sl], off[sl], vnow[sl], pedal[sl]],
                           axis=1).astype(np.float32)       # [t, 267]
        return {"x": torch.from_numpy(x),
                "db": torch.from_numpy(db[sl].astype(np.float32)),
                "dbfs": torch.from_numpy(dbfs[sl])}


_MASK_CACHE = {}


def _full_mask(T):
    """全 True 的 mask（等长 batch 共用一份，collate 热路径）。"""
    m = _MASK_CACHE.get(T)
    if m is None:
        m = torch.ones(T, dtype=torch.bool)
        _MASK_CACHE[T] = m
    return m


def collate(batch):
    T = max(b["x"].shape[0] for b in batch)
    out = {"x": [], "db": [], "dbfs": [], "mask": []}
    for b in batch:
        t = b["x"].shape[0]
        pad = T - t
        # 窗口恒为 window（idx 生成保证 s+window<=T），pad=0 是热路径：
        # 跳过 F.pad 的整量拷贝直接 stack；尾段（T<window）才走 pad 分支
        out["x"].append(b["x"] if pad == 0 else F.pad(b["x"], (0, 0, 0, pad)))
        out["db"].append(b["db"] if pad == 0 else F.pad(b["db"], (0, 0, 0, pad)))
        out["dbfs"].append(b["dbfs"] if pad == 0 else F.pad(b["dbfs"], (0, pad)))
        out["mask"].append(_full_mask(T) if pad == 0 else
                           F.pad(torch.ones(t, dtype=torch.bool), (0, pad)))
    return {k: torch.stack(v) for k, v in out.items()}


# ---------------------------------------------------------------- 模型
class Block(nn.Module):
    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                         batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x, causal_mask):
        h = self.ln1(x)
        a, _ = self.att(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class AcousticProxy(nn.Module):
    """MIDI 帧 -> CQT dB 网格（因果，只看过去）。"""

    def __init__(self, n_bins, d=256, n_layers=4, n_heads=8, dropout=0.1,
                 in_dim=N_KEYS * 4 + 3, max_len=2048):
        super().__init__()
        self.inp = nn.Linear(in_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, n_heads, dropout)
                                     for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_bins)
        self.max_len = max_len

    def forward(self, x):
        T = x.shape[1]
        h = self.inp(x) + self.pos[:, :T]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        for b in self.blocks:
            h = b(h, mask)
        return self.head(self.ln(h))


# ---------------------------------------------------------------- 训练
def masked_db_loss(pred_norm, db, mask, mean, std, w_active=1.0, w_quiet=0.2,
                   dbfs=None, dbfs_min=-50.0, db_floor=-120.0):
    """在 dB 域算 L1（pred_norm 反归一化），按帧 dBFS 与 bin 活跃度加权。

    三层门控：
      * 帧级：dbfs（逐帧 RMS dBFS）低于 dbfs_min 的整帧剔除——真静音帧的
        bin 会低到 -150dB 以下（log(0) 类），0.2 的静音权重也压不住
        150dB 的误差，不剔会把 loss 变成「比谁更会预测底噪」；
      * bin 级：有声帧内，比本帧 max 低 50dB 以内的 bin 权重 1.0，
        更低的 bin 权重 w_quiet；
      * 可听下限：db < db_floor（-120dB，人耳无感）的 bin 权重 0——
        谷底 bin 的误差（几十上百 dB）哪怕乘 0.2 也会淹没 audible 区域，
        而且它们是训练后期才被慢慢拟合的（best.pt 按普通 MAE 选会落在
        拟合完成前，loss 看起来虚高）。
    """
    pred = pred_norm * std + mean                     # [B,T,B_bins]
    m = mask.unsqueeze(-1).float()
    if dbfs is not None:
        m = m * (dbfs.unsqueeze(-1) > dbfs_min).float()
    active = (db > (db.amax(dim=-1, keepdim=True) - 50.0)).float()
    w = (w_quiet + (w_active - w_quiet) * active) * m
    w = w * (db > db_floor).float()
    return (torch.abs(pred - db) * w).sum() / w.sum().clamp(min=1.0)


@torch.no_grad()
def evaluate(model, loader, mean, std, device, oct_idx):
    """按八度报 MAE(dB) 与 R²：R² 用「每 bin 的均值为基准」，>0 表示学到东西。"""
    model.eval()
    tot_abs = tot_n = 0.0
    per_oct_abs, per_oct_n = {}, {}
    ss_res, ss_tot, s_g, s_g2, s_n = {}, {}, {}, {}, {}
    octs = np.unique(oct_idx)
    for o in octs:
        per_oct_abs[o] = per_oct_n[o] = 0.0
        ss_res[o] = ss_tot[o] = 0.0
        s_g[o] = np.zeros(int((oct_idx == o).sum()))
        s_g2[o] = np.zeros(int((oct_idx == o).sum()))
        s_n[o] = 0
    for b in loader:
        x = b["x"].to(device)
        db = b["db"].to(device)
        mask = b["mask"].to(device)
        # 与 masked_db_loss 同口径：静音帧（dbfs <= -50）整帧不进指标
        m = (mask & (b["dbfs"].to(device) > -50.0)).unsqueeze(-1).float()
        pred = model(x) * std + mean
        tot_abs += float((((pred - db).abs() * m).sum()))
        tot_n += float(m.sum() * db.shape[-1])
        p = pred.cpu().numpy()
        g = db.cpu().numpy()
        mk = mask.cpu().numpy()[:, :, None]
        for o in octs:
            sel = oct_idx == o
            d = np.abs(p[:, :, sel] - g[:, :, sel]) * mk
            per_oct_abs[o] += float(d.sum())
            per_oct_n[o] += float(mk.sum() * int(sel.sum()))
            gg = g[:, :, sel]
            s_g[o] += gg.sum(axis=(0, 1))
            s_g2[o] += (gg ** 2).sum(axis=(0, 1))
            s_n[o] += gg.shape[0] * gg.shape[1]
            ss_res[o] += float(((p[:, :, sel] - gg) ** 2).sum())
    out = {"mae_db": tot_abs / max(1e-9, tot_n)}
    for o in octs:
        n = max(1, s_n[o])
        mu = s_g[o] / n
        var = np.maximum(s_g2[o] / n - mu * mu, 0.0)
        ss_tot[o] = float(var.sum() * n)
        out["oct%d_mae" % o] = per_oct_abs[o] / max(1e-9, per_oct_n[o])
        out["oct%d_r2" % o] = 1.0 - ss_res[o] / max(1e-9, ss_tot[o])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/grid_prog")
    ap.add_argument("--root", default="dataset/ardour8/progressions")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--out", default="runs/acoustic")
    ap.add_argument("--tag", default="prog3")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval_only", default="")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--hop_ms", type=float, default=0.0,
                    help="时间网格（0=用缓存 norm.json 里的值）")
    ap.add_argument("--preload", type=int, default=1, help="把网格全读进内存（默认开）")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader 进程数")
    ap.add_argument("--resume", action="store_true", help="从 last.pt 继续")
    ap.add_argument("--vel_mode", default="last_onset",
                    choices=["cummax", "last_onset"],
                    help="vel_now 口径：last_onset=最近一次 onset 前向填充"
                         "（修抬键后轻触重触的信息丢失）；cummax=历史最大（旧口径，仅对照）")
    ap.add_argument("--init", default="",
                    help="warm start：加载 ckpt 的模型权重（特征口径变更后的微调；"
                         "不恢复 opt/best/history，best 重置，按 --ft_lr 重建调度）")
    ap.add_argument("--ft_lr", type=float, default=0.0,
                    help="warm start 时 OneCycle 的峰值 lr（0=用 --lr）")
    ap.add_argument("--pack", default="",
                    help="单文件打包数据（packio PACKv01，_pack_dataset.py 生成）；"
                         "给了就优先走它（零解压、单次 mmap），段不在包里则退回 npy/npz")
    ap.add_argument("--log_every", type=int, default=20, help="每多少 step 报一次进度")
    args = ap.parse_args()

    cache = args.cache if os.path.isabs(args.cache) else os.path.join(HERE, args.cache)
    root = args.root if os.path.isabs(args.root) else os.path.join(HERE, args.root)
    out_dir = os.path.join(HERE, args.out, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    log_path = trainlog.setup(out_dir)
    trainlog.lock_run(out_dir, "train_acoustic --tag %s" % args.tag)
    print("=" * 70, flush=True)
    print("run=%s  日志=%s" % (args.tag, log_path), flush=True)
    print("args: %s" % vars(args), flush=True)

    with open(os.path.join(cache, "norm.json"), encoding="utf-8") as f:
        norm = json.load(f)
    if not args.hop_ms:
        args.hop_ms = float(norm.get("hop_ms", 6.0))
    if abs(args.hop_ms - 6.0) > 1e-6:
        print("!! 缓存 hop=%.1fms，与 features.npz 的 6ms 网格不一致："
              "帧 t 会和 MIDI 帧错位（监督整体错位）。\n"
              "   请用同口径 hop 重建特征与缓存" % args.hop_ms, flush=True)
        return 2
    mean_np = np.array(norm["mean"], dtype=np.float32)
    std_np = np.array(norm["std"], dtype=np.float32).clip(min=0.5)
    n_bins = len(mean_np)
    print("cache=%s  n_bins=%d  有声帧=%d  hop=%.1fms"
          % (cache, n_bins, norm["frames"], args.hop_ms), flush=True)

    freq_min = 27.5
    bpo = int(norm["bpo"])
    freqs = freq_min * 2.0 ** (np.arange(n_bins) / bpo)
    oct_idx = np.floor(np.log2(freqs / 27.5)).astype(int)

    pack = args.pack if args.pack else None
    if pack and not os.path.exists(pack):
        print("!! --pack 指定的文件不存在：%s" % pack, flush=True)
        return 2
    ds_tr = GridDataset(cache, root, "train", args.window, args.stride, seed=1,
                        preload=bool(args.preload), vel_mode=args.vel_mode,
                        pack=pack)
    ds_va = GridDataset(cache, root, "val", args.window, args.stride, seed=2,
                        preload=bool(args.preload), vel_mode=args.vel_mode,
                        pack=pack)
    print("train=%d val=%d 窗口=%d preload=%d"
          % (len(ds_tr), len(ds_va), args.window, args.preload), flush=True)
    if len(ds_tr) == 0 or len(ds_va) == 0:
        print("样本不足", flush=True)
        return 1
    ld_tr = torch.utils.data.DataLoader(
        ds_tr, batch_size=args.batch, shuffle=True, collate_fn=collate,
        drop_last=True, num_workers=args.workers,
        persistent_workers=bool(args.workers > 0),
        prefetch_factor=4 if args.workers > 0 else None)
    ld_va = torch.utils.data.DataLoader(ds_va, batch_size=max(1, args.batch // 2),
                                        shuffle=False, collate_fn=collate)
    device = args.device
    mean_t = torch.tensor(mean_np, device=device).view(1, 1, -1)
    std_t = torch.tensor(std_np, device=device).view(1, 1, -1)

    model = AcousticProxy(n_bins, d=args.d, n_layers=args.layers,
                          dropout=args.dropout, max_len=args.window + 8).to(device)
    print("params=%.2fM  device=%s" % (sum(p.numel() for p in model.parameters()) / 1e6,
                                       device), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(1, args.epochs * len(ld_tr)))

    best = 1e9
    history = []
    start_ep = 1
    last_path = os.path.join(out_dir, "last.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception:      # noqa: BLE001
                print("优化器状态没对上，只恢复权重", flush=True)
        best = float(ck.get("best", 1e9))
        history = list(ck.get("history") or [])
        start_ep = int(ck.get("epoch", 0)) + 1
        print("从 %s 继续：ep %d 起，best=%.2fdB" % (last_path, start_ep, best),
              flush=True)
    if start_ep > args.epochs:
        args.epochs = start_ep
    if args.init:
        # warm start：特征口径（vel_now）变更后，旧权重当微调起点，不当第 N+1 个 epoch。
        # 只加载模型；opt/best/history 全部重置，OneCycle 按本次 --epochs 重建。
        ipath = args.init if os.path.isabs(args.init) else os.path.join(HERE, args.init)
        ck = torch.load(ipath, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ft_lr = args.ft_lr if args.ft_lr > 0 else args.lr
        opt = torch.optim.AdamW(model.parameters(), lr=ft_lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=ft_lr, total_steps=max(1, args.epochs * len(ld_tr)))
        best = 1e9
        history = []
        print("warm start %s：载入 ep%d val=%.2fdB 的权重（仅模型；opt/best/history "
              "重置；ft_lr=%.2g，共 %d ep）"
              % (ipath, ck.get("epoch", -1),
                 (ck.get("val") or {}).get("mae_db", float("nan")),
                 ft_lr, args.epochs), flush=True)
    t0 = time.time()
    for ep in range(start_ep, args.epochs + 1):
        model.train()
        tr = 0.0
        nb = 0
        tot_steps = len(ld_tr)
        tep = time.time()
        for b in ld_tr:
            x = b["x"].to(device)
            db = b["db"].to(device)
            mask = b["mask"].to(device)
            pred = model(x)
            loss = masked_db_loss(pred, db, mask, mean_t, std_t,
                                  dbfs=b["dbfs"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr += float(loss)
            nb += 1
            if nb % max(1, args.log_every) == 0 or nb == tot_steps:
                el, rate, eta = trainlog.fmt_eta(nb, tot_steps, tep)
                print("    ep %d  %d/%d (%.0f%%)  loss=%.2fdB  %.2f it/s  "
                      "已用 %.1fmin  剩余 %.1fmin"
                      % (ep, nb, tot_steps, 100.0 * nb / tot_steps,
                         tr / nb, rate, el / 60.0, eta / 60.0), flush=True)
            if args.max_steps and nb >= args.max_steps:
                break
        tr /= max(1, nb)
        if True:      # 每个 epoch 都报，别让命令静默太久
            vm = evaluate(model, ld_va, mean_t, std_t, device, oct_idx)
            msg = "  ep %3d train=%.2fdB  val=%.2fdB  " % (ep, tr, vm["mae_db"])
            octs = sorted(int(k[3:].split("_")[0]) for k in vm
                          if k.startswith("oct") and k.endswith("_mae"))
            msg += "  ".join("o%d %.2f/%.2f" % (o, vm["oct%d_mae" % o],
                                                vm["oct%d_r2" % o]) for o in octs)
            print(msg + "  %.1fmin" % ((time.time() - t0) / 60.0), flush=True)
            history.append({"epoch": ep, "train": tr, **vm})
            acfg = {"n_bins": n_bins, "d": args.d,
                    "n_layers": args.layers, "window": args.window}
            ck = {"model": model.state_dict(), "cfg": acfg,
                  "vel_mode": args.vel_mode,
                  "contract": make_contract(
                      "acoustic", model, args=vars(args),
                      stats_path=os.path.join(cache, "norm.json"),
                      preset=None, model_cfg=acfg, hop_ms=args.hop_ms),
                  "mean": mean_np, "std": std_np, "norm": norm,
                  "val": vm, "epoch": ep, "best": best, "history": history,
                  "opt": opt.state_dict()}
            if vm["mae_db"] < best:
                best = vm["mae_db"]
                ck["best"] = best
                torch.save(ck, os.path.join(out_dir, "best.pt"))
                print("    ^ best 更新：val MAE %.2fdB" % best, flush=True)
            torch.save(ck, last_path)
            with open(os.path.join(out_dir, "history.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"args": vars(args), "history": history, "best": best},
                          f, ensure_ascii=False, indent=2)
    print("DONE best val MAE %.2f dB  %s" % (best, out_dir), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
