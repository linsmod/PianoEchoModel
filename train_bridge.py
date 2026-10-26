# -*- coding: utf-8 -*-
"""
train_bridge.py -- 主模型 <-> 声学代理 的端到端拉通（阶段 B + 声学损失）

数据流：
  主模型 (PianoSoundLLM)  ->  note/onset/velocity/pedal 概率
        |  软值（不采样，保证可微）
        v
  [冻结] 声学代理 AcousticProxy -> 预测 CQT dB 网格 [T,295]
        |  与 out.wav 算出的真实网格比
        v
  L_ac = masked L1(dB)      只在不低于 -50dBFS 的帧上算
  L_total = L_main + lam * L_ac

为什么用网格而不是 88 键包络：S1 实测基频带会被低音的 2/3/4 次谐波污染
（吉他/钢琴的谐波正好落在别的键的基频 bin 上），低音基频本身又弱 20dB，
所以"逐键能量"不是可靠接口。网格的锚点在**代理的输入通道**：每个键一个
通道，只能影响自己的谐波 bin，梯度天然落到键上。

用法：
  H:\\Python\\Python310\\python.exe train_bridge.py --cache cache/grid_prog \\
      --root dataset/ardour8/progressions --pack F:\\packs\\prog.pack \\
      --proxy runs/acoustic/prog3_30/best.pt \\
      --epochs 3 --batch 4 --window 512 --lam 0.1 --tag bridge1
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import trainlog                                 # noqa: E402
import packio                                   # noqa: E402
import pk_contract                              # noqa: E402
from ckpt_meta import load_lineage, make_contract  # noqa: E402
from echo_loss import _wmean, compute_loss       # noqa: E402
from echo_metrics import MaskSampler             # noqa: E402
from model import build_model                   # noqa: E402


def set_seed(seed):
    """全局种子：掩码课程/初始化/DataLoader 全部可复现（seed 记进 args ->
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
from train_acoustic import AcousticProxy, masked_db_loss    # noqa: E402

# 音频输入维度：mel(128) + cqt(128) + flux(128)。flux 是 log-CQT 的半波
# 整流差分（起音瞬态）：连击/起音在 note 通道不可见（持续中无上升沿、
# onset 头学不出），瞬态是唯一能定位 attack 的信号。训练/推理两侧都从
# 原始 cqt 现算，口径天然一致，不用改 pack 格式
AUDIO_DIM = 384

# note 判决阈值候选：自动 pos_weight 把正例概率压在 ~0.5（贝叶斯最优），
# 0.5 判决边界糊 -> 大量误触发。最优阈值写进 ckpt["thr_note"]，推理侧直接用。
# R14：扫描只在 **calib split** 上做（val 专心选模/早停，dev_test 只读）。
THR_SWEEP = (0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99)


def sample_masks(B, T, device, rate, seed=None):
    if seed is None:
        seed = int(torch.randint(0, 10 ** 6, (1,)).item())
    return MaskSampler("random", rate=rate, seed=seed)(B, T, 88, 3, device)


def reatt_mask(note, onset, hop_ms):
    """S2 发声窗难负例掩码（uint8 [T,88]，0/1）：GT 长音（持续 >
    pk_contract.HELD_MIN_MS=300ms）的发声窗 (s+tol_on, e+tol_off] 内同键
    格子=1——这些格子上模型若给 onset 开火就是假再触发。GT onset==1 的
    格子清零（真连击不是负例）。权重本体（λ）在训练循环合成，dataset
    只出 0/1 结构，与超参解耦。tol 取 pk_contract.TOL_ON_MS/TOL_OFF_MS。"""
    T_n, K = note.shape
    out = np.zeros((T_n, K), dtype=np.uint8)
    hop = max(float(hop_ms), 1e-6)
    tol_on_f = int(round(pk_contract.TOL_ON_MS / hop))
    tol_off_f = int(round(pk_contract.TOL_OFF_MS / hop))
    held_f = pk_contract.HELD_MIN_MS / hop          # 持续帧数须严格大于
    for k in range(K):
        col = np.asarray(note)[:, k].astype(np.int8)
        d = np.diff(np.concatenate([[0], col, [0]]))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if (e - s) > held_f:
                a = min(T_n, s + tol_on_f + 1)      # 半开窗 (s+tol_on, e+tol_off]
                b = max(a, min(T_n, e + tol_off_f + 1))
                out[a:b, k] = 1
    out[np.asarray(onset) > 0.5] = 0
    return out


def close_target(note):
    """S1 close 头目标：每键每个发声段 [s,e) 的**结束帧**（最后按住帧
    e-1）=1。逐帧 BCE + pos_weight 闭式自动（同 note 口径）直接监督 off，
    绕开下降沿 0.02% 正样本率的解码侧副产品路径（E10/E11 已证间接路到头）。
    note: [T,88]（uint8/float）；返回 uint8 [T,88]。"""
    nb = np.asarray(note)
    out = np.zeros(nb.shape, dtype=np.uint8)
    d = np.diff(nb.astype(np.int8), axis=0, prepend=np.zeros((1, nb.shape[1])))
    en = np.nonzero(d == -1)                        # 下降沿位置 = 段结束 e
    out[en[0] - 1, en[1]] = 1                      # 最后按住帧 e-1
    return out


def chord_groups(note, hop_ms):
    """S3 和弦组构造（对齐 pk_stats A.7 口径）：note 网格上升沿为起音
    （与 gt_on_events 同源），按帧排序、与**组首**帧差 ≤ CHORD_WIN_MS
    （30ms）的连续段归组，≥2 音成组。返回 [[(s,k),...], ...]（帧/键对）。
    段首延续音（上升沿在窗外）天然缺席——监督信号口径如此，与 GT 事件
    提取一致。"""
    hop = max(float(hop_ms), 1e-6)
    win_f = pk_contract.CHORD_WIN_MS / hop            # 30ms/6ms = 5 帧
    onsets = []
    nb = np.asarray(note)
    d = np.diff(nb, axis=0, prepend=np.zeros((1, nb.shape[1])))
    fs, ks = np.where(d > 0)
    order = np.argsort(fs, kind="stable")
    groups, cur, anchor = [], [], None
    for i in order:
        s, k = int(fs[i]), int(ks[i])
        if cur and (s - anchor) > win_f:
            if len(cur) >= 2:
                groups.append(cur)
            cur, anchor = [], None
        if not cur:
            anchor = s
        cur.append((s, int(k)))
    if len(cur) >= 2:
        groups.append(cur)
    return groups


def chord_group_loss(note_logit, groups):
    """S3 组级辅助损失（weakest-first）：每组 -log(min_键 note 概率) 的组均值。

    note_logit: [B,T,88]；groups: [[(b,s,k),...], ...]（chord_groups 输出加
    batch 维）。min 的梯度只流到组内最弱音（拉最弱音 = below_thr 的直接
    对症：A.11 归因 prob 场就是 note 概率场，below_thr = note 峰 < thr_note）。
    p 用 note 头而非文档字面的 onset 概率：onset 头不进解码（起音由 note
    上升沿派生），且 onset 头已证学不出（0.02% 正样本率）——差异写进结果。
    未掩格子的概率≈1（模型可抄 GT），不污染 min；被掩弱音自动成为 min。
    返回 (标量损失, 组数)；无组返回 0。"""
    if not groups:
        return note_logit.sum() * 0.0, 0
    dev = note_logit.device
    idx, gid = [], []
    for g_i, g in enumerate(groups):
        for (b, s, k) in g:
            idx.append((b, s, k))
            gid.append(g_i)
    tb = torch.tensor([i[0] for i in idx], device=dev, dtype=torch.long)
    ts = torch.tensor([i[1] for i in idx], device=dev, dtype=torch.long)
    tk = torch.tensor([i[2] for i in idx], device=dev, dtype=torch.long)
    tg = torch.tensor(gid, device=dev, dtype=torch.long)
    lp = F.logsigmoid(note_logit[tb, ts, tk])         # log p（数值稳定）
    mins = torch.empty(len(groups), device=dev, dtype=lp.dtype)
    mins.index_reduce_(0, tg, lp, reduce="amin", include_self=False)
    loss = -mins.mean()                               # 梯度只流各组 argmin
    return loss, len(groups)


def sample_tail_masks(B, T, device):
    """tail 课程：后半段全掩（过去可见、未来要补），与 eval 的
    MaskSampler("tail") 同口径。随机 rate 掩码只覆盖「随机填空」，
    推理里的续写/回声尾部是「前缀可见 + 后续全掩」，不把这个条件
    纳入训练分布，模型在 tail 场景下没有见过，续写质量没保障。"""
    return MaskSampler("tail")(B, T, 88, 3, device)


def _norm(x, mean, std, eps=1e-6):
    return (x - np.asarray(mean, np.float32)) / (np.asarray(std, np.float32) + eps)


class BridgeDataset(torch.utils.data.Dataset):
    """PACKv01 单文件（音频网格 + MIDI + mel/cqt）。切分读 split_manifest.json
    （R2 切分单一权威：train/val/calib/dev_test 显式段名清单，与 pack 段集
    强对账；旧「按段名排序硬切」已废除，缺清单直接报错）。"""

    def __init__(self, cache_dir, root, split="train", window=512, stride=256,
                 preload=True, pack=None):
        if not pack:
            raise RuntimeError("--pack 参数必填（已全面转向 pack 格式）")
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
        # 归一化统计：优先 pack trailer（单一事实源，audio_grid --pack 直出时
        # 内嵌 mel+cqt 两套）；老 pack 没有就用 <root>/dataset_stats.json 回退
        nm = self.pack.norm or {}
        if nm.get("mel_mean") and nm.get("cqt_mean"):
            self.stats = {"mel_in_mean": nm["mel_mean"],
                          "mel_in_std": nm["mel_std"],
                          "cqt_in_mean": nm["cqt_mean"],
                          "cqt_in_std": nm["cqt_std"]}
        else:
            with open(os.path.join(root, "dataset_stats.json"),
                      encoding="utf-8") as f:
                self.stats = json.load(f)
        self.hop_ms = float(nm.get("hop_ms")
                            or self.stats.get("hop_ms") or 6.0)
        self.window, self.stride, self.split = window, stride, split
        print("数据源：pack=%d 段  split=%s: %d 段（manifest md5=%s）"
              % (len(self.pack), split, len(self.segs),
                 man.get("names_md5", "?")[:8]), flush=True)
        self.idx = []
        for i, seg in enumerate(self.segs):
            T = self.pack.segs[seg][1]          # 索引里直接有帧数，零 I/O
            if T <= window:
                self.idx.append((i, 0, T))
            else:
                step = stride if split == "train" else window
                for s in range(0, T - window + 1, step):
                    self.idx.append((i, s, window))
        self._cache, self._order = {}, []
        self.preload = bool(preload)
        if self.preload:
            for i in range(len(self.segs)):
                self._cache[i] = self._load_raw(i)

    def __len__(self):
        return len(self.idx)

    def seg_low_ratios(self):
        """C1 低音区加权取数：每段低音区起音事件占比（边界 =
        pk_contract.PITCH_BUCKETS low 桶；note 网格键序 = MIDI 21..108）。
        pack mmap 视图现算，不依赖 preload。"""
        n_low_keys = pk_contract.PITCH_BUCKETS[0][2] - 21 + 1
        out = []
        for seg in self.segs:
            note = self.pack.arrays(seg)["note"]
            rise = np.diff(note, axis=0, prepend=0) > 0
            n_all = int(rise.sum())
            out.append(int(rise[:, :n_low_keys].sum()) / n_all
                       if n_all else 0.0)
        return out

    def _load(self, i):
        if i in self._cache:
            return self._cache[i]
        item = self._load_raw(i)
        if not self.preload:
            if len(self._order) >= 6:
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
        mel, cqt = a["mel_in"], a["cqt_in"]
        st = self.stats
        cqt_raw = cqt.astype(np.float32)      # 归一化前的原始 log-CQT
        mel = _norm(mel.astype(np.float32), st["mel_in_mean"], st["mel_in_std"])
        cqt = _norm(cqt_raw, st["cqt_in_mean"], st["cqt_in_std"])
        # 起音瞬态特征（flux）：log-CQT 的半波整流差分 /20dB。连击/起音在
        # note 通道不可见（持续中没有上升沿、onset 头又学不出），瞬态是
        # 唯一能定位 attack 的信号——包括同键连击的再起音
        flux = np.maximum(np.diff(cqt_raw, axis=0, prepend=cqt_raw[:1]),
                          0.0) / 20.0
        # dur 目标：每个起音格子上标「这个音持续多少帧」。note_off 时刻
        # = onset + dur，绕开下降沿 0.02% 正样本率的 BCE 陷阱
        dur = np.zeros_like(note, dtype=np.float32)
        for k in range(note.shape[1]):
            col = note[:, k].astype(np.int8)
            d = np.diff(np.concatenate([[0], col, [0]]))
            for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                dur[s, k] = float(e - s)
        # S2 发声窗难负例掩码：GT 长音（持续 > HELD_MIN_MS=300ms）的
        # 发声窗内同键格子——模型在此给 onset 开火就是假再触发
        # （E1/E2：和弦误报 78% 是长衰减同键再触发）。真 onset 格子清零。
        reatt = reatt_mask(note, onset, self.hop_ms)
        return {"db": db, "dbfs": dbfs,
                "note": note, "onset": onset, "dur": dur,
                "vel": velocity.astype(np.float32),
                "pedal": pedal.astype(np.float32),
                "reatt": reatt, "close": close_target(note),
                "audio": np.concatenate([mel, cqt, flux],
                                        axis=1).astype(np.float16)}

    def __getitem__(self, j):
        i, s, w = self.idx[j]
        d = self._load(i)
        T = min(len(d["db"]), len(d["note"]))
        e = min(T, s + w)
        sl = slice(s, e)
        return {"note": torch.from_numpy(d["note"][sl].astype(np.float32)),
                "onset": torch.from_numpy(d["onset"][sl].astype(np.float32)),
                "dur": torch.from_numpy(d["dur"][sl]),
                "vel": torch.from_numpy(d["vel"][sl]),
                "pedal": torch.from_numpy(d["pedal"][sl]),
                "reatt": torch.from_numpy(d["reatt"][sl].astype(np.float32)),
                "close": torch.from_numpy(d["close"][sl].astype(np.float32)),
                "audio": torch.from_numpy(d["audio"][sl].astype(np.float32)),
                "db": torch.from_numpy(d["db"][sl].astype(np.float32)),
                "dbfs": torch.from_numpy(d["dbfs"][sl])}


def collate(batch):
    T = max(b["note"].shape[0] for b in batch)
    out = {}
    for k in ("note", "onset", "dur", "vel", "pedal", "reatt", "close",
              "audio", "db"):
        out[k] = torch.stack([F.pad(b[k], (0, 0, 0, T - b[k].shape[0])) for b in batch])
    out["dbfs"] = torch.stack([F.pad(b["dbfs"], (0, T - b["dbfs"].shape[0]))
                              for b in batch])
    out["pad_mask"] = torch.stack([torch.cat([torch.ones(b["note"].shape[0]),
                                              torch.zeros(T - b["note"].shape[0])])
                                   for b in batch])
    return out


def off_timing(dur_log, note, onset, rel_tol=0.15, abs_tol=3):
    """时长预测 -> note_off 时刻命中统计（tp/fp/fn）。

    dur_log: [B,T,88] log1p 域预测；note/onset: [B,T,88] 0/1 GT。
    对每个 GT 音符（起音 s、结束 e）：pred_off = s + expm1(dur_log[s])，
    |pred_off - e| <= max(abs_tol, rel_tol*e) 算命中（释放时刻按音符自身
    长度的比例放宽：log 域 0.13 的回归误差对应长音 ±14 帧，固定 3 帧
    容差会把所有命中判负）。直接度量「释放时刻学没学会」——off 逐帧
    BCE 在 0.02% 正样本率下永远不开火（实测概率 max 0.23），换成这个
    口径才有信号。
    """
    tp = fp = fn = 0
    dl = np.expm1(np.asarray(dur_log, dtype=np.float64))
    nb = np.asarray(note) > 0.5
    for b in range(nb.shape[0]):
        for k in range(nb.shape[2]):
            col = nb[b, :, k].astype(np.int8)
            if not col.any():
                continue
            d = np.diff(np.concatenate([[0], col, [0]]))
            for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                pred = s + max(1, int(round(dl[b, s, k])))
                if abs(pred - e) <= max(abs_tol, rel_tol * (e - s)):
                    tp += 1
                else:
                    fp += 1
                    fn += 1
    return tp, fp, fn


def gt_on_events(vgt, hop_ms=6.0):
    """GT 的 note_on 列表（按 batch）：事件级指标与阈值扫描共用，避免重复计算。"""
    from infer_stageB import frames_to_events
    note_g = vgt["note"].cpu().numpy() > 0.5
    vel_g = vgt["velocity"].cpu().numpy()
    pedal_g = vgt["pedal"].cpu().numpy() > 0.5
    out = []
    for b in range(note_g.shape[0]):
        gevs = frames_to_events(note_g[b], np.zeros_like(note_g[b]), vel_g[b],
                                pedal_g[b], hop_ms=hop_ms,
                                smooth=0, min_on=1, min_off=1)
        out.append([(e["note"], e["t_sec"]) for e in gevs
                    if e["status"] == "note_on"])
    return out


def event_f1(vlog, vgt, hop_ms=6.0, tol_ms=pk_contract.TOL_ON_MS, thr=0.5,
             gons=None):
    """事件级 F1（val 选模用）：帧 -> 事件（推理同款后处理）-> 同键 ±tol 匹配。

    帧级 valF1 与事件级质量会脱钩（实测：帧 F1 0.29 的模型事件数爆炸到
    27-44，事件 F1 反而从 0.099 掉到 0.039）——best 必须按这个量选。
    pred 侧：smooth+clean 后起音取上升沿、off 走 note 下降沿（与推理同口径）；
    GT 侧：note 上升沿为起音（gons 可预计算后复用）。
    thr 是 note 概率的判决阈值：自动 pos_weight 会把正例概率压在 ~0.5 附近
    （贝叶斯最优 p*=0.5），边界糊 -> 0.5 判决大量误触发；实测 0.5→0.9 时
    事件 F1 0.65→0.97（最小集 12 探针），所以阈值必须在 calib 集上扫出来
    写进 ckpt（R14/R16）。容差 = pk_contract.TOL_ON_MS（与线上/评测同口径，
    旧 100ms 已废除，R8）。
    """
    from infer_stageB import frames_to_events, smooth_note, clean_note
    tp = fp = fn = 0
    note_p = torch.sigmoid(vlog["note"]).cpu().numpy() > thr
    dur_p = np.expm1(np.clip(vlog["dur"].cpu().numpy(), -10.0, 12.0))
    if gons is None:
        gons = gt_on_events(vgt, hop_ms)
    for b in range(note_p.shape[0]):
        pb = clean_note(smooth_note(note_p[b], 3), min_on=6, min_off=3)
        pevs = frames_to_events(pb, np.zeros_like(pb), np.zeros_like(pb),
                                np.zeros((pb.shape[0], 3)), hop_ms=hop_ms,
                                smooth=0, min_on=1, min_off=1, dur=dur_p[b],
                                off_from="edge")
        pons = [(e["note"], e["t_sec"]) for e in pevs if e["status"] == "note_on"]
        gg = gons[b]
        used = set()
        for n, t in pons:
            for j, (gn, gt_) in enumerate(gg):
                if j not in used and gn == n and abs(t - gt_) * 1000.0 <= tol_ms:
                    used.add(j)
                    tp += 1
                    break
            else:
                fp += 1
        fn += len(gg) - len(used)
    return tp, fp, fn


def soft_midi(logits, n_vel=32, vel_mode="last_onset"):
    """主模型输出 -> 代理需要的软 MIDI 帧（全部可微）。
    vel_mode 必须与训练代理时的口径一致（train_acoustic --vel_mode）。"""
    note = torch.sigmoid(logits["note"])
    onset = torch.sigmoid(logits["onset"])
    pedal = torch.sigmoid(logits["pedal"])
    p = torch.softmax(logits["velocity"], dim=-1)             # [B,T,88,32]
    centers = (torch.arange(n_vel, device=p.device,
                            dtype=p.dtype) / (n_vel - 1)).view(1, 1, 1, -1)
    vel_exp = (p * centers).sum(-1)                            # 期望力度 0..1（可微）
    s = vel_exp * onset
    if vel_mode == "cummax":        # 旧口径：历史最大
        idx = torch.cummax(s, dim=1).indices
        vnow = torch.gather(s, 1, idx) * note
    else:
        # 与 train_acoustic 对齐：最近一次 onset 前向填充。
        # onset 是软 sigmoid，用 >0.5 判「这次算 onset」；被选中帧的值经 gather 可微。
        B, T, K = s.shape
        ar = torch.arange(T, device=s.device, dtype=torch.float32).view(1, T, 1)
        sel = torch.where(onset > 0.5, ar.expand(B, T, K),
                          torch.full((B, T, K), -1.0, device=s.device))
        idx = sel.cummax(dim=1).values          # 最近一次 onset 帧号；-1=还没出现
        vnow = torch.gather(s, 1, idx.clamp(min=0).long()) * (idx >= 0).float() * note
    # offset：主模型没有 offset 头，用预测 note 的下降沿（可微）
    off = torch.zeros_like(note)
    off[:, 1:] = F.relu(note[:, :-1] - note[:, 1:])
    return note, onset, off, vnow, pedal, vel_exp


def acoustic_loss(proxy, logits, db, dbfs, pad_mask, mean, std, lam,
                  vel_mode="last_onset"):
    note, onset, off, vnow, pedal, _ = soft_midi(logits, vel_mode=vel_mode)
    xin = torch.cat([note, onset, off, vnow, pedal], dim=-1)
    pred = proxy(xin)
    frame = pad_mask.bool() & (dbfs > -50.0)
    l_ac = masked_db_loss(pred, db, frame, mean, std)
    return lam * l_ac, float(l_ac)


@torch.no_grad()
def sensitivity(proxy, logits, db, dbfs, pad_mask, mean, std,
                vel_mode="last_onset"):
    """代理对力度的敏感度：vnow ±0.3 时预测网格平均变化多少 dB。
    太小(<1dB) 说明把它接进 loss 也拿不到梯度。"""
    note, onset, off, vnow, pedal, _ = soft_midi(logits, vel_mode=vel_mode)
    base = proxy(torch.cat([note, onset, off, vnow, pedal], -1))
    up = proxy(torch.cat([note, onset, off, (vnow + 0.3).clamp(0, 1), pedal], -1))
    frame = pad_mask.bool() & (dbfs > -50.0)
    m = frame.unsqueeze(-1).float()
    dbv = (base * std + mean)
    act = (dbv > (dbv.amax(-1, keepdim=True) - 50.0)).float()
    w = m * act
    d = ((up - base).abs() * w).sum() / w.sum().clamp(min=1)
    return float(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="",
                    help="（已废弃）norm 优先读 pack trailer；仅老 pack 回退"
                         " <cache>/norm.json 时才需要")
    ap.add_argument("--root", default="dataset/ardour8/progressions")
    ap.add_argument("--proxy", default="runs/acoustic/prog3_30/best.pt")
    ap.add_argument("--preset", default="mid")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--aux_w", type=float, default=0.2, help="辅助头（音频->键）权重")
    ap.add_argument("--aux_pw", type=float, default=20.0)
    ap.add_argument("--note_pw", type=float, default=0.0,
                    help="note 头 BCE 正样本权重（0=按数据自动：w=(1-q)/q，"
                         "q=正样本率；手动覆盖才填正数）")
    ap.add_argument("--onset_pw", type=float, default=20.0)
    ap.add_argument("--pw_clip", type=float, default=200.0,
                    help="自动 pos_weight 的上下限 clamp（防极端稀疏炸梯度）")
    ap.add_argument("--patience", type=int, default=8,
                    help="早停：valF1 多少轮无提升就停（0=关）")
    ap.add_argument("--audio_dropout", type=float, default=0.15)
    ap.add_argument("--mask_rate", type=float, default=1.0,
                    help="mask 上限（默认 1.0=全遮蔽）")
    ap.add_argument("--mask_min", type=float, default=0.6,
                    help="mask 下限：每批在 [mask_min, mask_rate] 随机采样，"
                         "让训练覆盖推理的填空条件（旧行为 mask_min=mask_rate=0.6）")
    ap.add_argument("--tail_prob", type=float, default=0.0,
                    help="每批以该概率改用 tail 掩码（后半段全掩：过去可见、"
                         "未来要补），把续写/回声尾部条件纳入训练分布；"
                         "0=关闭（旧行为，纯随机率课程）")
    ap.add_argument("--seed", type=int, default=1234,
                    help="全局种子（掩码课程/初始化/DataLoader 可复现）；"
                         "换 seed = 换训练口径，契约指纹会不同")
    ap.add_argument("--dur_over_w", type=float, default=0.0,
                    help="未 close 惩罚权重：dur 头预测比 GT 长时按多握的帧数"
                         "（log1p 压缩）单边罚——over-hold 会让 off 迟到/出窗，"
                         "frames_to_events 里 off_t>=T 直接丢 note_off（黏音）。"
                         "0=关闭（旧行为，对称 smooth-L1）")
    ap.add_argument("--low-w", type=float, default=0.0,
                    help="C1 低音区采样加权：train 窗采样权重 = 1+(w-1)*段"
                         "低音起音占比，WeightedRandomSampler 有放回、每 epoch "
                         "窗数不变；0=关闭（默认行为不变）。低音区边界 = "
                         "pk_contract.PITCH_BUCKETS low 桶")
    ap.add_argument("--reattack_w", type=float, default=0.0,
                    help="S2 发声窗难负例加权：GT 长音（持续>HELD_MIN_MS="
                         "300ms）发声窗 (on+tol_on, off+tol_off] 内同键 "
                         "onset **负例**格子的 BCE 权重 ×λ（E1/E2：和弦误报 "
                         "78% 是长衰减同键再触发）。0=关闭（默认行为不变）")
    ap.add_argument("--group_w", type=float, default=0.0,
                    help="S3 和弦组召回辅助损失权重：每组 -log(min_键 note "
                         "概率) 的组均值 ×w（A.7 30ms 锚组窗 ≥2 音成组；"
                         "weakest-first 拉组内最弱音，below_thr 直接对症）。"
                         "0=关闭（默认行为不变）")
    ap.add_argument("--close_head", type=int, default=0,
                    help="S1 off 专用监督头（close）：1=模型加第 6 头并启用 "
                         "close 损失（model_cfg.close_head 标记，旧 ckpt 无头 "
                         "时解码回退 edge）；0=关闭（默认行为不变）")
    ap.add_argument("--close_pw", type=float, default=0.0,
                    help="close 头 BCE 正样本权重（0=按数据自动：w=(1-q)/q，"
                         "同 note 口径）")
    ap.add_argument("--tag", default="bridge1")
    ap.add_argument("--out", default="runs/bridge")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--preload", type=int, default=1,
                    help="数据全读进内存（默认开）。与 --workers 的配套关系"
                         "（2026-10-23 实测，music_composed 1000 段）："
                         "preload=1 必须 workers=0——Windows spawn 会把整个"
                         "派生缓存 pickle 给每个 worker（11GB pack 实测卡死）；"
                         "preload=0 + workers=4 走页缓存共享（worker 不各存"
                         "一份），实测 60.3 items/s 刚够喂 15 it/s、内存 ~8GB，"
                         "而 preload=1 是数百 items/s、19GB。单跑用默认，"
                         "要并发/省内存再切 preload=0 + workers=4")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader 进程数")
    ap.add_argument("--max_steps", type=int, default=0,
                    help="每 epoch 最多多少 step（0=整遍；冒烟用）")
    ap.add_argument("--log_every", type=int, default=10, help="每多少 step 报一次")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default="",
                    help="warm 暖启 ckpt（部分加载：同名旧头权重全继承，"
                         "新增头随机初始化；lineage 记 warm 帧指向父 ckpt。"
                         "与 --resume 互斥：resume 续本 run，init 是新 run）")
    ap.add_argument("--vel_mode", default="last_onset",
                    choices=["cummax", "last_onset"],
                    help="soft_midi 的 vel_now 口径，必须与代理 ckpt 训练时一致")
    ap.add_argument("--pack", required=True,
                    help="单文件打包数据（packio PACKv01，必填）")
    ap.add_argument("--deterministic", type=int, default=1,
                    help="R15 确定性机制：cudnn deterministic=True / "
                         "benchmark=False（0=关闭，会记进 manifest.json）")
    args = ap.parse_args()
    set_seed.deterministic = bool(args.deterministic)
    set_seed(args.seed)
    if args.init and args.resume:
        print("!! --init 与 --resume 互斥：resume 续本 run（last.pt），"
              "init 是拿别的 ckpt 暖启新 run", flush=True)
        return 2
    if args.init and not os.path.isabs(args.init):
        args.init = os.path.join(HERE, args.init)
    if args.init and not os.path.exists(args.init):
        print("!! --init 指定的暖启 ckpt 不存在：%s" % args.init, flush=True)
        return 2

    root = args.root if os.path.isabs(args.root) else os.path.join(HERE, args.root)
    pck = args.proxy if os.path.isabs(args.proxy) else os.path.join(HERE, args.proxy)
    cache = args.cache if os.path.isabs(args.cache) else os.path.join(HERE, args.cache)
    # norm 随 pack 走：优先读 pack trailer 里内嵌的整包统计；旧 pack 没有
    # 内嵌时才回退 cache/norm.json（music_composed 这类 features=False 的
    # pack 由 render_to_pack -> build_cache 自动内嵌，无需手工找 norm）
    _norm = None
    if args.pack and os.path.exists(args.pack):
        try:
            _norm = packio.PackReader(args.pack).norm
        except Exception:                                 # noqa: BLE001
            _norm = None
    if _norm is None:
        _normp = os.path.join(cache, "norm.json")
        if os.path.exists(_normp):
            with open(_normp, encoding="utf-8") as f:
                _norm = json.load(f)
        else:
            print("!! pack 未内嵌 norm，且缺少 %s（norm.json）。\n"
                  "   新 pack 由 audio_grid --build-cache --pack 自动内嵌；"
                  "旧 pack 可用 packio.stamp_norm(pack, norm) 补录" % _normp,
                  flush=True)
            return 2
    _hop = float(_norm.get("hop_ms", 6.0))
    try:
        pk_contract.check_hop_ms(_hop, where="train_bridge")
    except ValueError as e:
        print("!! %s" % e, flush=True)
        return 2
    out_dir = os.path.join(HERE, args.out, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    # 训练用的归一化统计落到 run 目录：推理/页面切换模型时按「ckpt 旁边的
    # dataset_stats.json」校验（inference._stats_for），多数据根共存才不会
    # 误报不兼容。契约里的 stats_md5 就是对这个副本算的。
    # 来源优先级：<root>/dataset_stats.json（旧链路）→ trailer norm 合成
    # （pack 直出，无需先跑 pack_stats）。
    _dst_stats = os.path.join(out_dir, "dataset_stats.json")
    _src_stats = os.path.join(root, "dataset_stats.json")
    if os.path.exists(_src_stats):
        import shutil
        shutil.copyfile(_src_stats, _dst_stats)
    elif _norm.get("mel_mean") and _norm.get("cqt_mean"):
        _syn = {"mel_in_mean": _norm["mel_mean"], "mel_in_std": _norm["mel_std"],
                "cqt_in_mean": _norm["cqt_mean"], "cqt_in_std": _norm["cqt_std"],
                "hop_ms": _hop, "source": "pack-trailer"}
        with open(_dst_stats, "w", encoding="utf-8") as f:
            json.dump(_syn, f, ensure_ascii=False)
    log_path = trainlog.setup(out_dir)
    trainlog.lock_run(out_dir, "train_bridge --tag %s" % args.tag)
    print("=" * 70, flush=True)
    print("run=%s  日志=%s" % (args.tag, log_path), flush=True)
    print("args: %s" % vars(args), flush=True)
    device = args.device

    ck = torch.load(pck, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    # 代理与本轮数据必须同一套渲染标定：代理预测的是「它那套标定」下的 CQT dB，
    # 与当前标定的数据对不上 → 声学 loss 静默失真（错十几 dB 也不报错）
    from ckpt_meta import gain_info
    _gsig, _ginfo = gain_info()
    _psig = (ck.get("contract") or {}).get("gain_sig") or ""
    if _psig and _gsig and _psig != _gsig:
        print("!! 声学代理的渲染标定与当前不一致（代理 %s… / 当前 %s…）"
              % (_psig, _gsig), flush=True)
        print("   代理是在另一套 gain 下训的（代理 gain=%s，当前 gain=%s）："
              % ((ck.get("contract") or {}).get("render_gain", {}).get("gain"),
                 _ginfo.get("gain")), flush=True)
        print("   CQT 口径错位 → 声学 loss 会失真。请用当前标定重训代理"
              "（train_acoustic.py），或换回匹配的代理。", flush=True)
        return 2
    proxy = AcousticProxy(cfg["n_bins"], d=cfg["d"], n_layers=cfg["n_layers"],
                          max_len=cfg["window"] + 8).to(device)
    proxy.load_state_dict(ck["model"])
    proxy.eval()
    for p in proxy.parameters():
        p.requires_grad_(False)
    mean_np, std_np = np.asarray(ck["mean"], np.float32), np.asarray(ck["std"], np.float32)
    mean_t = torch.tensor(mean_np, device=device).view(1, 1, -1)
    std_t = torch.tensor(std_np, device=device).view(1, 1, -1)
    print("代理 %s  n_bins=%d  val_MAE=%.2fdB" %
          (os.path.basename(os.path.dirname(pck)), cfg["n_bins"],
           ck["val"]["mae_db"]), flush=True)
    p_vel = ck.get("vel_mode", "cummax")   # 旧 ckpt 无此字段 = cummax 口径
    if p_vel != args.vel_mode:
        print("!! 代理 vel_mode=%s 与 --vel_mode=%s 不一致：声学 loss 的输入口径 "
              "会对不上（代理没见过的特征分布）。请用 --vel_mode %s"
              % (p_vel, args.vel_mode, p_vel), flush=True)
        return 2

    pack = args.pack if args.pack else None
    if pack and not os.path.exists(pack):
        print("!! --pack 指定的文件不存在：%s" % pack, flush=True)
        return 2
    # R1/R2/R17 数据指纹与运行清单：pack sha256 + split manifest md5 进
    # 契约与 manifest.json；选模规则（R13）一并落盘
    pack_sha = pk_contract.file_sha256(pack) if pack else ""
    split_md5 = pk_contract.file_md5(os.path.join(root, "split_manifest.json"))
    man_path = pk_contract.write_manifest(out_dir, vars(args), extra={
        "data": {"root": root, "pack": pack, "pack_sha256": pack_sha,
                 "split_md5": split_md5},
        "selection_rule": pk_contract.SELECTION_RULE,
        "deterministic": bool(args.deterministic)})
    ds_tr = BridgeDataset(cache, root, "train", args.window, args.stride,
                          preload=bool(args.preload), pack=pack)
    ds_va = BridgeDataset(cache, root, "val", args.window, args.stride,
                          preload=False, pack=pack)   # val 每 epoch 只取 2 窗，预载纯浪费内存
    ds_ca = BridgeDataset(cache, root, "calib", args.window, args.stride,
                          preload=False, pack=pack)   # calib 只喂阈值扫描（R14）
    # Windows spawn + preload：DataLoader 每个 worker 会把数据集整个 pickle
    # 一份（BridgeDataset._cache 已把整包读进内存）。pack 到 GB 级时
    # workers>0 = N 倍 IPC，直接卡死/换页（实测 11GB pack + 4 workers：
    # 33GB 内存顶格、CPU≈0、8 分钟没出第一个 step）。数据已在主进程内存，
    # 单进程取样本（几次 from_numpy）足够喂饱 GPU，强制 workers=0。
    if args.preload and args.workers > 0:
        print("!! preload=1 + workers=%d：Windows spawn 会把已预载的缓存 "
              "pickle 给每个 worker（pack 越大越糟），自动改用 workers=0"
              % args.workers, flush=True)
        args.workers = 0
    sampler = None
    if args.low_w > 0:
        # C1 低音区采样加权：不动 pack（R1），低音占比高的段采样概率放大
        ratios = ds_tr.seg_low_ratios()
        rw = np.asarray([ratios[i] for i, _s, _w in ds_tr.idx])
        w = 1.0 + (args.low_w - 1.0) * rw
        sampler = torch.utils.data.WeightedRandomSampler(
            w.tolist(), num_samples=len(w), replacement=True)
        print("low_w=%.2f：段低音起音占比 mean=%.3f p90=%.3f；低音窗期望占比 "
              "%.1f%% -> %.1f%%"
              % (args.low_w, float(np.mean(ratios)),
                 float(np.percentile(ratios, 90)),
                 100.0 * float(rw.mean()),
                 100.0 * float((w * rw).sum() / w.sum())), flush=True)
    ld_tr = torch.utils.data.DataLoader(
        ds_tr, batch_size=args.batch, shuffle=(sampler is None),
        sampler=sampler, collate_fn=collate,
        drop_last=True, num_workers=args.workers,
        persistent_workers=bool(args.workers > 0),
        prefetch_factor=4 if args.workers > 0 else None)
    ld_va = torch.utils.data.DataLoader(ds_va, batch_size=2, shuffle=False,
                                        collate_fn=collate)
    ld_ca = torch.utils.data.DataLoader(ds_ca, batch_size=2, shuffle=False,
                                        collate_fn=collate)
    print("train=%d val=%d calib=%d 窗口=%d  lam=%.2f"
          % (len(ds_tr), len(ds_va), len(ds_ca), args.window, args.lam),
          flush=True)
    if args.reattack_w > 0 and ds_tr._cache:
        _c = _p = 0
        for it in ds_tr._cache.values():
            _c += it["reatt"].size
            _p += int(it["reatt"].sum())
        print("reattack_w=%.1f  hop=%.1fms：train 难负例格子 %d/%d（%.3f%%）"
              % (args.reattack_w, ds_tr.hop_ms, _p, _c,
                 100.0 * _p / max(1, _c)), flush=True)
    if len(ds_tr) == 0:
        print("样本不足", flush=True)
        return 1

    model = build_model(args.preset, dropout=0.1, audio_dim=AUDIO_DIM,
                        audio_dropout=args.audio_dropout,
                        close_head=bool(args.close_head)).to(device)
    print("主模型 params=%.2fM" % (model.num_params() / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # note 正样本率 ~2%：pos_weight=1 时 BCE 最优解是恒输出 ~0（贝叶斯
    # p*=w·q/(w·q+1-q)≈0.022），模型永远不过 0.5 阈值——复述 0 事件的根因。
    # w=60 时 p*≈0.57，正常样本才有开火的激励。onset 太稀疏（q~0.02%）靠
    # BCE 加权救不回来，起音一律由 note 上升沿派生（frames_to_events 默认）。
    # pos_weight：默认按数据自动推导。BCE 的贝叶斯最优输出
    # p* = w·q/(w·q+1-q)，令 p*=0.5（判决阈值）得 w*=(1-q)/q=正负样本比。
    # 换数据集不用重调；--note_pw/--off_pw 填正数则手动覆盖。
    pos_weight = {"note": args.note_pw, "onset": args.onset_pw,
                  "pedal": 1.0, "close": args.close_pw}

    start_ep = 1
    best_val = 1e9
    best_f1 = -1.0          # best 选择：fill 帧级 F1 优先，val_main 只在 F1 打平时兜底
    best_ep = 0
    stale = 0               # 早停计数：valF1 连续无提升的轮数
    history = []
    # v0.4 训练溯源栈：resume=本 run 前段栈；--init=warm 父栈（部分加载，
    # 同名头权重全继承、新增头随机初始化——结构改造消融的省时通道）
    run_started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    lineage_parent = None
    last_path = os.path.join(out_dir, "last.pt")
    if args.init:
        ick = torch.load(args.init, map_location=device, weights_only=False)
        icon = ick.get("contract") or {}
        if (icon.get("stage") or "") != "B":
            print("!! --init 的父 ckpt 不是主模型（stage=%s），拒绝暖启"
                  % (icon.get("stage") or "无契约"), flush=True)
            return 2
        # 渲染标定硬校验（同代理纪律）：换标定 = 换数据集版本（CR3），
        # 跨标定暖启的起点口径错位
        _isig = icon.get("gain_sig") or ""
        if _isig and _gsig and _isig != _gsig:
            print("!! warm 父 ckpt 的渲染标定与当前不一致（父 %s… / 当前 %s…）"
                  "：请用同标定数据暖启" % (_isig[:8], _gsig[:8]), flush=True)
            return 2
        try:
            incompat = model.load_state_dict(ick["model"], strict=False)
        except RuntimeError as e:
            print("!! warm 父 ckpt 与当前模型结构冲突（形状不匹配）：%s" % e,
                  flush=True)
            return 2
        n_total = len(model.state_dict())
        n_new = len(incompat.missing_keys)
        n_unexp = len(incompat.unexpected_keys)
        print("warm 自 %s（父 ep=%s）：继承 %d/%d 项参数，新参数 %d 项随机初始化"
              "%s" % (args.init, ick.get("epoch"), n_total - n_new - n_unexp,
                      n_total, n_new,
                      ("；!! 意外多余键 %d 项（父有子无）：%s"
                       % (n_unexp, incompat.unexpected_keys[:4]))
                      if n_unexp else ""), flush=True)
        lineage_parent = load_lineage(
            args.init, fallback_tag=os.path.basename(os.path.dirname(args.init)))
    elif args.resume and os.path.exists(last_path):
        rck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(rck["model"])
        start_ep = int(rck.get("epoch", 0)) + 1
        best_val = float(rck.get("best_val", 1e9))
        history = list(rck.get("history") or [])
        lineage_parent = load_lineage(last_path, fallback_tag=args.tag)
        # best_f1 也必须恢复：不然续训第一轮就以 vsel > -1 覆盖 best.pt，
        # 把上一段跑出来的最优轮次挤掉
        if history:
            best_f1 = max(float(h.get("val_ev_f1", -1.0)) for h in history)
        if rck.get("opt") is not None:
            try:
                opt.load_state_dict(rck["opt"])
            except Exception as e:      # noqa: BLE001
                print("优化器状态没对上（%s），只恢复权重" % e, flush=True)
        print("从 %s 继续：ep %d 起（best_val=%.4f best_evF1=%.3f history=%d 条）"
              % (last_path, start_ep, best_val, best_f1, len(history)),
              flush=True)
    if start_ep > args.epochs:
        args.epochs = start_ep
    for ep in range(start_ep, args.epochs + 1):
        model.train()
        acc = {"total": 0.0, "note": 0.0, "onset": 0.0, "dur": 0.0,
               "dur_over": 0.0,
               "vel": 0.0, "pedal": 0.0, "close": 0.0, "ac": 0.0}
        acc_grp = 0.0        # S3 组损失记录（打印/方向性观察，不参与选模）
        n_grp_tot = 0
        nb = 0
        tot_steps = len(ld_tr)
        t0 = tep = time.time()
        for b in ld_tr:
            gt = {"note": b["note"].to(device), "onset": b["onset"].to(device),
                  "dur": b["dur"].to(device),
                  "velocity": b["vel"].to(device), "pedal": b["pedal"].to(device)}
            if args.close_head:
                gt["close"] = b["close"].to(device)
            audio = b["audio"].to(device)
            pad = b["pad_mask"].to(device)
            B, T = gt["note"].shape[:2]
            # mask 课程：每批随机 [mask_min, mask_rate]，让"全遮蔽纯音频填空"
            # （推理协议的实际条件）进入训练分布；固定 0.6 时模型永远有 40%
            # 真值可抄，fill 模式分布外，复述时输出系统性偏低（实测 0 输出）
            if args.tail_prob > 0 and np.random.random() < args.tail_prob:
                # tail 课程：前缀可见、后半段全掩（续写/回声尾部的推理条件）
                masks = {k: v.to(device) for k, v in
                         sample_tail_masks(B, T, device).items()}
            else:
                rate = float(np.random.uniform(args.mask_min, args.mask_rate))
                masks = {k: v.to(device) for k, v in
                         sample_masks(B, T, device, rate).items()}
            # pos_weight 自动推导（每个 batch 按实际监督格统计）：
            # w*=(1-q)/q 使贝叶斯最优概率落在 0.5 阈值上，换数据不用重调
            cell = masks["note"] & pad.bool().unsqueeze(-1)
            denom = float(cell.sum())
            pw_now = dict(pos_weight)
            if pw_now["note"] <= 0 and denom > 0:
                q = float(((gt["note"] > 0.5) & cell).sum()) / denom
                pw_now["note"] = min(max((1.0 - q) / max(q, 1e-6), 1.0),
                                     args.pw_clip)
            if args.close_head and pw_now.get("close", 1.0) <= 0 and denom > 0:
                q_c = float(((gt["close"] > 0.5) & cell).sum()) / denom
                pw_now["close"] = min(max((1.0 - q_c) / max(q_c, 1e-6), 1.0),
                                      args.pw_clip)
            logits = model(gt["note"], gt["onset"], gt["velocity"], gt["pedal"],
                           masks=masks, audio=audio)
            onw = None
            if args.reattack_w > 0:
                onw = 1.0 + (args.reattack_w - 1.0) * b["reatt"].to(device)
            loss, parts = compute_loss(logits, gt, masks, pad,
                                       n_vel=model.n_vel, pos_weight=pw_now,
                                       dur_over_w=args.dur_over_w,
                                       onset_neg_w=onw)
            if args.group_w > 0:                        # S3：组召回辅助损失
                groups = []
                for bi in range(B):
                    groups += [[(bi, s, k) for (s, k) in g] for g in
                               chord_groups(gt["note"][bi].cpu().numpy(), _hop)]
                gl, n_grp = chord_group_loss(logits["note"], groups)
                loss = loss + args.group_w * gl
                acc_grp += float(gl)
                n_grp_tot += n_grp
            l_ac, ac_val = acoustic_loss(proxy, logits, b["db"].to(device),
                                        b["dbfs"].to(device), pad, mean_t, std_t,
                                        args.lam, vel_mode=args.vel_mode)
            # 辅助头（音频->哪些键在响）：推理的迭代去噪用它做初值 init="aux"，
            # 不训这个头的话 init 是随机权重，复述直接崩（gap 会变成十几倍音符）
            if "aux_note" in logits and args.aux_w > 0:
                real3 = pad.bool().unsqueeze(-1).expand_as(gt["note"])
                al = F.binary_cross_entropy_with_logits(
                    logits["aux_note"], gt["note"], reduction="none",
                    pos_weight=torch.tensor(float(args.aux_pw), device=device))
                loss = loss + args.aux_w * _wmean(al, real3)
            (loss + l_ac).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            nb += 1
            for k in ("total", "note", "onset", "dur", "dur_over",
                      "vel", "pedal", "close"):
                acc[k] += parts[k]
            acc["ac"] += ac_val
            if nb % max(1, args.log_every) == 0 or nb == tot_steps:
                el, rate, eta = trainlog.fmt_eta(nb, tot_steps, tep)
                print("    ep %d  %d/%d (%.0f%%)  main=%.3f  L_ac=%.2fdB  "
                      "%.2f it/s  已用 %.1fmin  剩余 %.1fmin"
                      % (ep, nb, tot_steps, 100.0 * nb / tot_steps,
                         acc["total"] / nb, acc["ac"] / nb, rate,
                         el / 60.0, eta / 60.0), flush=True)
            if args.max_steps and nb >= args.max_steps:
                break
        nb = max(1, nb)
        msg = ("  ep %d  main=%.4f (n=%.2f o=%.2f d=%.2f ov=%.3f v=%.2f "
               "p=%.2f c=%.2f)  L_ac=%.2fdB  %.1fs") % (
            ep, acc["total"] / nb, acc["note"] / nb, acc["onset"] / nb,
            acc["dur"] / nb, acc["dur_over"] / nb, acc["vel"] / nb,
            acc["pedal"] / nb, acc["close"] / nb, acc["ac"] / nb,
            time.time() - t0)
        if args.group_w > 0:
            msg += "  grpL=%.4f(%d组)" % (
                acc_grp / max(1, nb), n_grp_tot)
        # ---- calib 阈值扫描（R14：解码超参只准在 calib split 上选；
        # val 专心选模/早停，dev_test 只读不调）----
        etp = {th: 0.0 for th in THR_SWEEP}
        efp = {th: 0.0 for th in THR_SWEEP}
        efn = {th: 0.0 for th in THR_SWEEP}
        ncb = 0
        for cb in ld_ca:
            with torch.no_grad():
                cgt = {"note": cb["note"].to(device),
                       "onset": cb["onset"].to(device),
                       "dur": cb["dur"].to(device),
                       "velocity": cb["vel"].to(device),
                       "pedal": cb["pedal"].to(device)}
                cB, cT = cgt["note"].shape[:2]
                cmasks = {k: v.to(device) for k, v in
                          sample_masks(cB, cT, device, args.mask_rate,
                                       seed=7).items()}
                clog = model(cgt["note"], cgt["onset"], cgt["velocity"],
                             cgt["pedal"], masks=cmasks,
                             audio=cb["audio"].to(device))
                _gons = gt_on_events(cgt, hop_ms=float(_hop))
                for th in THR_SWEEP:
                    e1, e2, e3 = event_f1(clog, cgt, hop_ms=float(_hop),
                                          thr=th, gons=_gons)
                    etp[th] += e1
                    efp[th] += e2
                    efn[th] += e3
                ncb += 1
        if ncb == 0:
            raise RuntimeError("calib 划分是空的（R14：阈值扫描必须落在 "
                               "calib split；检查 split_manifest.json）")
        ef1_by = {th: 2 * etp[th] / max(1e-9, 2 * etp[th] + efp[th] + efn[th])
                  for th in THR_SWEEP}
        thr_best = max(ef1_by, key=lambda th: (ef1_by[th], -th))

        # 验证：走**整个** val 划分（曾只取一个 batch=4 窗，F1 是噪声，
        # best 选择被带歪过——valF1 0.558 实际泛化只有 ~0.1）。
        # 选模/早停指标 = val 事件级 F1 @ calib 阈值（R13：early stop 与
        # best 均以 val 事件级 F1（在 calib 阈值下）为准）
        vsum = {"total": 0.0, "note": 0.0, "onset": 0.0, "dur": 0.0,
                "dur_over": 0.0, "vel": 0.0, "pedal": 0.0, "close": 0.0,
                "ac": 0.0}
        vtp = vfp = vfn = 0.0
        otp = ofp = ofn = 0.0
        etp_v = efp_v = efn_v = 0.0
        nvb = 0
        sens = 0.0
        for vb in ld_va:
            with torch.no_grad():
                vgt = {"note": vb["note"].to(device),
                       "onset": vb["onset"].to(device),
                       "dur": vb["dur"].to(device),
                       "velocity": vb["vel"].to(device),
                       "pedal": vb["pedal"].to(device)}
                if args.close_head:
                    vgt["close"] = vb["close"].to(device)
                vpad = vb["pad_mask"].to(device)
                vB, vT = vgt["note"].shape[:2]
                vmasks = {k: v.to(device) for k, v in
                          sample_masks(vB, vT, device, args.mask_rate,
                                       seed=7).items()}
                vcell = vmasks["note"] & vpad.bool().unsqueeze(-1)
                vdenom = float(vcell.sum())
                pw_va = dict(pos_weight)
                if pw_va["note"] <= 0 and vdenom > 0:
                    q = float(((vgt["note"] > 0.5) & vcell).sum()) / vdenom
                    pw_va["note"] = min(max((1.0 - q) / max(q, 1e-6), 1.0),
                                        args.pw_clip)
                if args.close_head and pw_va.get("close", 1.0) <= 0 \
                        and vdenom > 0:
                    q_c = float(((vgt["close"] > 0.5) & vcell).sum()) / vdenom
                    pw_va["close"] = min(max((1.0 - q_c) / max(q_c, 1e-6),
                                             1.0), args.pw_clip)
                vlog = model(vgt["note"], vgt["onset"], vgt["velocity"],
                             vgt["pedal"], masks=vmasks,
                             audio=vb["audio"].to(device))
                vonw = None
                if args.reattack_w > 0:
                    vonw = 1.0 + (args.reattack_w - 1.0) * vb["reatt"].to(device)
                vloss, vparts = compute_loss(vlog, vgt, vmasks, vpad,
                                             n_vel=model.n_vel,
                                             pos_weight=pw_va,
                                             dur_over_w=args.dur_over_w,
                                             onset_neg_w=vonw)
                _, vac = acoustic_loss(proxy, vlog, vb["db"].to(device),
                                       vb["dbfs"].to(device), vpad, mean_t,
                                       std_t, args.lam,
                                       vel_mode=args.vel_mode)
                # fill 模式帧级 F1（note 头 @0.5，只看被 mask 的真实帧）：
                # 加权 BCE 会偏爱"不开火"的早期模型（FP 权重 60 倍），best 选择
                # 必须换成真正关心的量，否则选出来的 ckpt 复述永远 0 事件
                p_n = torch.sigmoid(vlog["note"]) > 0.5
                g_n = vgt["note"] > 0.5
                cell = vmasks["note"] & vpad.bool().unsqueeze(-1)
                vtp += float((p_n & g_n & cell).sum())
                vfp += float((p_n & ~g_n & cell).sum())
                vfn += float((~p_n & g_n & cell).sum())
                # off 时刻命中（dur 口径）：音符不结束 = offF1=0，单独盯这项
                t1, f1_, n1 = off_timing(
                    vlog["dur"].cpu().numpy(),
                    vgt["note"].cpu().numpy(),
                    vgt["onset"].cpu().numpy())
                otp += t1
                ofp += f1_
                ofn += n1
                # 事件级 F1（与 echo_gap 同族的选模指标），在 calib 扫出的
                # 阈值上算 val 的那份（R13/R14：一个阈值，两个 split 各司其职）
                _gons = gt_on_events(vgt, hop_ms=float(_hop))
                e1, e2, e3 = event_f1(vlog, vgt, hop_ms=float(_hop),
                                      thr=thr_best, gons=_gons)
                etp_v += e1
                efp_v += e2
                efn_v += e3
                for k in vsum:
                    if k != "ac":
                        vsum[k] += vparts.get(k, 0.0)
                vsum["ac"] += vac
                nvb += 1
        if nvb == 0:
            raise RuntimeError("val 划分是空的")
        for k in vsum:
            vsum[k] /= nvb
        vf1 = 2 * vtp / max(1e-9, 2 * vtp + vfp + vfn)
        of1 = 2 * otp / max(1e-9, 2 * otp + ofp + ofn)
        ef1 = 2 * etp_v / max(1e-9, 2 * etp_v + efp_v + efn_v)
        # 选模/早停用事件级 F1：帧 F1 与事件质量会脱钩（帧 0.29 的模型
        # 事件数爆炸、事件 F1 反而更低），只有事件级才和 echo_gap 同族
        vsel = ef1
        with torch.no_grad():
            sens = sensitivity(proxy, vlog, vb["db"].to(device),
                               vb["dbfs"].to(device), vpad, mean_t, std_t,
                               vel_mode=args.vel_mode)
        print(msg + "  | val=%.4f L_ac=%.2fdB  valF1=%.3f offF1=%.3f "
              "evF1=%.3f@thr%.2f  力度敏感度=%.2fdB/0.3vel"
              % (vsum["total"], vsum["ac"], vf1, of1, ef1, thr_best, sens),
              flush=True)
        print("    thr 扫描（calib，R14）：" + "  ".join(
            "%.2f:%.3f" % (th, ef1_by[th]) for th in THR_SWEEP), flush=True)
        rec = {"epoch": ep, "train_main": acc["total"] / nb,
               "train_l_ac": acc["ac"] / nb, "val_main": vsum["total"],
               "val_l_ac": vsum["ac"], "val_f1": vf1, "val_off_f1": of1,
               "val_ev_f1": ef1, "thr_note": thr_best, "thr_source": "calib",
               "calib_ev_f1_by_thr": {("%.2f" % th): f
                                      for th, f in ef1_by.items()},
               "sens": sens}
        history.append(rec)
        mcfg = {"dropout": 0.1, "audio_dim": AUDIO_DIM,
                "audio_dropout": args.audio_dropout,
                "close_head": bool(args.close_head)}
        ck = {"model": model.state_dict(), "args": vars(args), "proxy": pck,
              "preset": args.preset, "model_cfg": mcfg,
              "contract": make_contract(
                  "B", model, args=vars(args),
                  stats_path=os.path.join(out_dir, "dataset_stats.json"),
                  preset=args.preset, model_cfg=mcfg, hop_ms=_hop,
                  pack_sha=pack_sha, split_md5=split_md5,
                  started_at=run_started_at, ep_start=start_ep, ep_end=ep,
                  lineage_parent=lineage_parent),
              "epoch": ep, "best_val": min(best_val, vsum["total"]),
              # note 判决阈值（calib 扫描选出的最优，R14）：inference 未显式
              # 指定时用它，与页面/离线评估同一口径（0.5 直出会精度崩，
              # 见 THR_SWEEP 注释）
              "thr_note": thr_best,
              "val": rec, "history": history + [rec],
              "opt": opt.state_dict()}
        if vsel > best_f1 + 1e-6 or (abs(vsel - best_f1) <= 1e-6
                                     and vsum["total"] < best_val):
            if vsel > best_f1 + 1e-6:
                best_f1 = vsel
                best_ep = ep
            best_val = min(best_val, vsum["total"])
            torch.save(ck, os.path.join(out_dir, "best.pt"))
            print("    ^ best 更新：evF1=%.3f val=%.4f"
                  % (vsel, vsum["total"]), flush=True)
            stale = 0
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                print("早停：%d 轮无提升（best=%.3f @ ep%d）"
                      % (stale, best_f1, best_ep), flush=True)
                torch.save(ck, last_path)
                break
        torch.save(ck, last_path)
    print("DONE %s" % out_dir, flush=True)
    pk_contract.finish_manifest(man_path, {
        "result": {"best_f1": best_f1, "best_ep": best_ep,
                   "best_val": best_val, "epochs_run": len(history)}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
