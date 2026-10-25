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
  # 1) 先缓存网格（audio_grid.py --build-cache --pack）
  # 2) 训练
  H:\\Python\\Python310\\python.exe train_acoustic.py --cache cache/grid_prog \
      --pack F:\\packs\\prog.pack --root dataset/ardour8/progressions --epochs 30 --batch 8
  # 只验证
  ... --eval_only runs/acoustic/best.pt
"""
import argparse
import glob
import json
import os
import random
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
import pk_contract                               # noqa: E402
from ckpt_meta import load_lineage, make_contract   # noqa: E402

N_KEYS = 88
NOTE_MIN = 21


def set_seed(seed):
    """全局种子：初始化/DataLoader/窗口采样可复现（seed 记进 args ->
    ckpt 契约的 train_hparams，换 seed 的 run 指纹会不同）。
    R15：cudnn deterministic 开启后「训练轨迹逐位一致」从观测事实变成
    机制保证（关掉用 --deterministic 0，会记进 manifest）。"""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if getattr(set_seed, "deterministic", True):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------- 数据
def _rel_to_key(rel):
    return rel.replace(os.sep, "__")


class GridDataset(torch.utils.data.Dataset):
    """PACKv01 单文件（音频网格 + MIDI 帧）。切分读 split_manifest.json（R2
    切分单一权威：train/val/calib/dev_test 显式段名清单，与 pack 段集强
    对账；旧「按段名排序硬切」已废除，缺清单直接报错）。"""

    def __init__(self, cache_dir, root, split="train", window=512, stride=256,
                 seed=0, preload=True, vel_mode="last_onset", pack=None):
        if not pack:
            raise RuntimeError("--pack 参数必填（已全面转向 pack 格式）")
        self.cache_dir = cache_dir
        self.root = root
        self.window = int(window)
        self.stride = int(stride)
        self.split = split
        self.vel_mode = vel_mode
        self.pack = packio.PackReader(pack)
        # R2：切分单一权威。manifest 缺失/与 pack 不一致直接报错退出。
        import split_manifest as _sm
        man = _sm.load(root)
        _problems = _sm.check_against_pack(man, pack)
        if _problems:
            raise RuntimeError(
                "split_manifest 与 pack 不一致：\n  - " + "\n  - ".join(_problems))
        sp = man["splits"]
        if split == "test":               # 旧名兼容 -> dev_test
            split = "dev_test"
        if split not in sp:
            raise RuntimeError("split_manifest 没有 split=%r（有 %s）"
                               % (split, ", ".join(sp.keys())))
        self.segs = list(sp[split])
        print("数据源：pack=%d 段  split=%s: %d 段（manifest md5=%s）"
              % (len(self.pack), split, len(self.segs),
                 man.get("names_md5", "?")[:8]), flush=True)
        # 窗口索引（先在 __init__ 里读一遍长度，避免 __getitem__ 反复打开）
        self.idx = []
        for i, seg in enumerate(self.segs):
            T = self.pack.segs[seg][1]          # 索引里直接有帧数，零 I/O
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
            for i in range(len(self.segs)):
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
        seg = self.segs[i]
        # pack 单文件：按段取视图，零解压零打开
        a = self.pack.arrays(seg)
        db, dbfs = a["db"], a["dbfs"]
        note, onset = a["note"], a["onset"]
        velocity, pedal = a["velocity"], a["pedal"]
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
    """val 指标（全部帧门控：dbfs<=-50 的静音帧整帧不进任何指标）。

    mae_db    普通 MAE（与旧口径一致，便于对比历史）
    wmae_db   加权 MAE——与 masked_db_loss 完全同口径（bin 活跃度
              0.2/1.0 + db_floor=-120）。**best 选模用它**：实测同一模型
              普通 6.79dB vs 加权 6.11dB，普通口径约一半误差落在静音/
              谷底 bin 上（quiet 档占 46%），选它会挑到"更会预测底噪"的轮次
    oct*_mae / oct*_r2  分八度。R² 的残差与基线都只按门控后的格子算——
              旧实现 ss_res 没乘掩码，静音帧把 R² 从 ~0.9 压到 ~0.2，
              训练日志里那列数字一直是错的（2026-10-23 修，与旧日志不可比）
    """
    model.eval()
    tot_abs = tot_n = 0.0
    w_abs = w_n = 0.0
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
        # 帧门控：静音帧（dbfs <= -50）整帧不进指标（与 masked_db_loss 同）
        m = (mask & (b["dbfs"].to(device) > -50.0)).unsqueeze(-1).float()
        pred = model(x) * std + mean
        ae = (pred - db).abs()
        tot_abs += float((ae * m).sum())
        tot_n += float(m.sum() * db.shape[-1])
        # 加权口径：与 masked_db_loss 的三层门控逐层一致
        active = (db > (db.amax(dim=-1, keepdim=True) - 50.0)).float()
        w = (0.2 + 0.8 * active) * m * (db > -120.0).float()
        w_abs += float((ae * w).sum())
        w_n += float(w.sum())
        p = pred.cpu().numpy()
        g = db.cpu().numpy()
        mk = m.cpu().numpy()                      # [B,T,1] 帧门控后的掩码
        for o in octs:
            sel = oct_idx == o
            d = np.abs(p[:, :, sel] - g[:, :, sel]) * mk
            per_oct_abs[o] += float(d.sum())
            per_oct_n[o] += float(mk.sum() * int(sel.sum()))
            gg = g[:, :, sel] * mk                # mk∈{0,1}：掩码外格子贡献 0
            s_g[o] += gg.sum(axis=(0, 1))         # 每 bin：门控内帧的 g 和
            s_g2[o] += (gg ** 2).sum(axis=(0, 1))
            s_n[o] += float(mk.sum())             # 门控内帧数（R² 基线口径）
            ss_res[o] += float(((p[:, :, sel] - g[:, :, sel]) ** 2
                                * mk).sum())      # 残差也要门控（旧 bug）
    out = {"mae_db": tot_abs / max(1e-9, tot_n),
           "wmae_db": w_abs / max(1e-9, w_n)}
    for o in octs:
        n = max(1.0, s_n[o])                      # 门控内帧数
        mu = s_g[o] / n                           # 每 bin 的门控内均值
        var = np.maximum(s_g2[o] / n - mu * mu, 0.0)
        ss_tot[o] = float(var.sum() * n)          # 与 ss_res 同格子集
        out["oct%d_mae" % o] = per_oct_abs[o] / max(1e-9, per_oct_n[o])
        out["oct%d_r2" % o] = 1.0 - ss_res[o] / max(1e-9, ss_tot[o])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="",
                    help="（已废弃）norm 优先读 pack trailer；仅老 pack 回退"
                         " <cache>/norm.json 时才需要")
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
    ap.add_argument("--patience", type=int, default=8,
                    help="早停：best（加权 MAE）多少轮不降就停（0=不早停，"
                         "跑满 epochs）")
    ap.add_argument("--resume", action="store_true", help="从 last.pt 继续")
    ap.add_argument("--vel_mode", default="last_onset",
                    choices=["cummax", "last_onset"],
                    help="vel_now 口径：last_onset=最近一次 onset 前向填充"
                         "（修抬键后轻触重触的信息丢失）；cummax=历史最大（旧口径，仅对照）")
    ap.add_argument("--seed", type=int, default=1234,
                    help="全局种子（初始化/DataLoader 可复现）；"
                         "换 seed = 换训练口径，契约指纹会不同")
    ap.add_argument("--init", default="",
                    help="warm start：加载 ckpt 的模型权重（特征口径变更后的微调；"
                         "不恢复 opt/best/history，best 重置，按 --ft_lr 重建调度）")
    ap.add_argument("--ft_lr", type=float, default=0.0,
                    help="warm start 时 OneCycle 的峰值 lr（0=用 --lr）")
    ap.add_argument("--pack", required=True,
                    help="单文件打包数据（packio PACKv01，必填）")
    ap.add_argument("--log_every", type=int, default=20, help="每多少 step 报一次进度")
    ap.add_argument("--deterministic", type=int, default=1,
                    help="R15 确定性机制：cudnn deterministic=True / "
                         "benchmark=False（0=关闭，会记进 manifest.json）")
    args = ap.parse_args()
    set_seed.deterministic = bool(args.deterministic)
    set_seed(args.seed)

    cache = args.cache if os.path.isabs(args.cache) else os.path.join(HERE, args.cache)
    root = args.root if os.path.isabs(args.root) else os.path.join(HERE, args.root)
    out_dir = os.path.join(HERE, args.out, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    log_path = trainlog.setup(out_dir)
    trainlog.lock_run(out_dir, "train_acoustic --tag %s" % args.tag)
    print("=" * 70, flush=True)
    print("run=%s  日志=%s" % (args.tag, log_path), flush=True)
    print("args: %s" % vars(args), flush=True)

    # norm 随 pack 走：优先 pack trailer 内嵌统计（mel+cqt 都在里面，本训练
    # 只用 cqt 的 mean/std）；老 pack 没有才回退 <cache>/norm.json
    norm = None
    if args.pack and os.path.exists(args.pack):
        try:
            norm = packio.PackReader(args.pack).norm
        except Exception:                                 # noqa: BLE001
            norm = None
    if norm is None:
        _normp = os.path.join(cache, "norm.json") if cache else ""
        if _normp and os.path.exists(_normp):
            with open(_normp, encoding="utf-8") as f:
                norm = json.load(f)
        else:
            print("!! pack 未内嵌 norm（%s）。新 pack 由 audio_grid "
                  "--build-cache --pack 自动嵌入；老 pack 用 "
                  "pack_stats.py --stamp 补录" % args.pack, flush=True)
            return 2
    if not args.hop_ms:
        args.hop_ms = float(norm.get("hop_ms", 6.0))
    try:
        pk_contract.check_hop_ms(args.hop_ms, where="train_acoustic")
    except ValueError as e:
        print("!! %s" % e, flush=True)
        return 2
    # 归一化统计快照落 run 目录（契约 stats_md5 的指纹对象；stats 随 ckpt 走，
    # 不再依赖 cache/ 目录）
    with open(os.path.join(out_dir, "norm.json"), "w", encoding="utf-8") as f:
        json.dump(norm, f, ensure_ascii=False)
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
    # R1/R2/R17 数据指纹与运行清单：pack sha256 + split manifest md5 进
    # 契约与 manifest.json（pack 重生成后指纹校验照样通过的缺口封住）
    pack_sha = pk_contract.file_sha256(pack) if pack else ""
    split_md5 = pk_contract.file_md5(os.path.join(root, "split_manifest.json"))
    man_path = pk_contract.write_manifest(out_dir, vars(args), extra={
        "data": {"root": root, "pack": pack, "pack_sha256": pack_sha,
                 "split_md5": split_md5},
        "deterministic": bool(args.deterministic)})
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
    # 同 train_bridge：Windows spawn + preload 会把整包缓存 pickle 给每个
    # worker（GB 级 pack 直接卡死/换页），强制 workers=0
    if args.preload and args.workers > 0:
        print("!! preload=1 + workers=%d：Windows spawn 会把已预载的缓存 "
              "pickle 给每个 worker（pack 越大越糟），自动改用 workers=0"
              % args.workers, flush=True)
        args.workers = 0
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
    bad = 0
    start_ep = 1
    # v0.4 训练溯源栈：本 run 起始 + 父栈（warm=父 ckpt / resume=本 run
    # 前段；旧 ckpt 在 load_lineage 里落 legacy 截断帧）
    run_started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    lineage_parent = None
    last_path = os.path.join(out_dir, "last.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        sched_ok = False
        if ck.get("opt") is not None:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception:      # noqa: BLE001
                print("优化器状态没对上，只恢复权重", flush=True)
        # OneCycle 调度也必须恢复：不恢复的话 last_epoch=0，第一个
        # sched.step() 就把 LR 拉回 warmup 起点（max/25）再重新爬一遍
        # max——LR 断点静默发生，"从 last.pt 继续" 名不副实
        # （2026-10-23 修：运维缺口，中断续跑专用）
        if ck.get("sched") is not None:
            try:
                sched.load_state_dict(ck["sched"])
                sched_ok = True
            except Exception:      # noqa: BLE001
                print("调度状态没对上，OneCycle 将从 step 0 重启（LR 会跳变）",
                      flush=True)
        best = float(ck.get("best", 1e9))
        history = list(ck.get("history") or [])
        start_ep = int(ck.get("epoch", 0)) + 1
        bad = 0
        lineage_parent = load_lineage(last_path, fallback_tag=args.tag)
        print("从 %s 继续：ep %d 起，best=%.2fdB，OneCycle 调度%s"
              % (last_path, start_ep, best,
                 "已恢复（LR 连续）" if sched_ok else "未恢复（LR 将跳变！）"),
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
        bad = 0
        lineage_parent = load_lineage(
            ipath, fallback_tag=os.path.basename(os.path.dirname(ipath)))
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
            msg = ("  ep %3d train=%.2fdB  val=%.2fdB(wMAE %.2f)  "
                   % (ep, tr, vm["mae_db"], vm.get("wmae_db", float("nan"))))
            octs = sorted(int(k[3:].split("_")[0]) for k in vm
                          if k.startswith("oct") and k.endswith("_mae"))
            msg += "  ".join("o%d %.2f/%.2f" % (o, vm["oct%d_mae" % o],
                                                vm["oct%d_r2" % o]) for o in octs)
            print(msg + "  %.1fmin" % ((time.time() - t0) / 60.0), flush=True)
            history.append({"epoch": ep, "train": tr, **vm})
            acfg = {"n_bins": n_bins, "d": args.d,
                    "n_layers": args.layers, "window": args.window}
            ck = {"model": model.state_dict(), "cfg": acfg,
                  "args": vars(args),
                  "vel_mode": args.vel_mode,
                  "contract": make_contract(
                      "acoustic", model, args=vars(args),
                      stats_path=os.path.join(out_dir, "norm.json"),
                      preset=None, model_cfg=acfg, hop_ms=args.hop_ms,
                      pack_sha=pack_sha, split_md5=split_md5,
                      started_at=run_started_at, ep_start=start_ep, ep_end=ep,
                      lineage_parent=lineage_parent),
                  "mean": mean_np, "std": std_np, "norm": norm,
                  "val": vm, "epoch": ep, "best": best, "history": history,
                  "opt": opt.state_dict(),
                  # OneCycle 调度状态：--resume 时恢复，LR 才连续
                  # （不存的话 resume 后 LR 跳回 warmup，静默伤收敛）
                  "sched": sched.state_dict()}
            # best 口径 = 加权 MAE（与 masked_db_loss 同口径）：普通 MAE 约
            # 一半误差在静音/谷底 bin 上，选它会把 ckpt 选到"更会预测底噪"
            # 的轮次（2026-10-23 实测改）
            sel = float(vm.get("wmae_db", vm["mae_db"]))
            if sel < best - 1e-6:
                best = sel
                ck["best"] = best
                torch.save(ck, os.path.join(out_dir, "best.pt"))
                bad = 0
                print("    ^ best 更新：val wMAE %.2fdB（普通 %.2fdB）"
                      % (best, vm["mae_db"]), flush=True)
            else:
                bad += 1
            torch.save(ck, last_path)
            with open(os.path.join(out_dir, "history.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"args": vars(args), "history": history, "best": best},
                          f, ensure_ascii=False, indent=2)
            if args.patience and bad >= args.patience:
                print("早停：%d 轮无提升（best wMAE=%.2fdB）"
                      % (bad, best), flush=True)
                break
    print("DONE best val wMAE %.2f dB（选模口径=加权 MAE，与 masked_db_loss "
          "同口径）  %s" % (best, out_dir), flush=True)
    pk_contract.finish_manifest(man_path, {
        "result": {"best_val_wmae_db": best, "epochs_run": len(history)}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
