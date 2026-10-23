# -*- coding: utf-8 -*-
"""
stageA_loss.py -- 阶段 A 的掩码生成与损失（PianoSoundLLM.md §3.3）

从 train_stageA.py 拆出来，供 train / eval 共用，避免两份实现漂移：
  make_masks      混合粒度掩码 + 连续 span 增强
  sample_rate     掩码率课程 U(0.15,1.0)，10% 全掩码
  compute_loss    4 头损失，只算被掩位置；velocity 只在 onset 处算 CE
"""
import torch
import torch.nn.functional as F


def make_masks(note, onset, velocity, pedal, rate, p_span=0.3):
    """返回各子流的 bool 掩码（True=被掩，需预测）。
    - 基础：对每个 (t, key) 独立 Bernoulli(rate)，天然混合 帧/子流/键 级粒度；
    - span 增强：以 p_span 概率额外掩一段连续时间（所有子流），覆盖连续 span；
    - velocity 掩码 = onset 掩码（力度只在 onset 处有目标，见 §3.2）。
    """
    B, T, N = note.shape
    base = torch.rand(B, T, N, device=note.device) < rate
    mask_note = base
    mask_onset = base
    mask_vel = base
    mask_pedal = torch.rand(B, T, pedal.shape[-1], device=note.device) < rate

    if torch.rand(()).item() < p_span:
        t0 = int(torch.randint(0, max(1, T), ()).item())
        L = max(1, int((torch.rand(()).item() * 0.5) * T))
        t1 = min(T, t0 + L)
        mask_note[:, t0:t1, :] = True
        mask_onset[:, t0:t1, :] = True
        mask_vel[:, t0:t1, :] = True
        mask_pedal[:, t0:t1, :] = True

    return {
        "note": mask_note,
        "onset": mask_onset,
        "vel": mask_onset,        # = onset 掩码
        "pedal": mask_pedal,
    }


def sample_rate(r_min=0.15, full_p=0.1):
    """掩码率课程：U(r_min,1.0)，full_p 概率取 1.0（全掩码，对齐推理起点）。"""
    r = r_min + (1.0 - r_min) * float(torch.rand(()).item())
    if torch.rand(()).item() < full_p:
        r = 1.0
    return r


def _wmean(loss_elem, keep):
    """loss_elem 与 keep 同形 [B,T,*]，只在 keep=1 处加权平均。"""
    keep = keep.float()
    n = keep.sum().clamp(min=1.0)
    return (loss_elem * keep).sum() / n


def compute_loss(logits, gt, masks, pad_mask, n_vel=32, weights=None,
                 pos_weight=None, dur_over_w=0.0):
    """weights: dict(可选) note/onset/vel/pedal/dur_over 的额外权重（M3 防忽略 onset 加权用）。
    pos_weight: dict(可选) note/onset/pedal 的正样本权重（对抗极不平衡：
                note 正样本 ~5%，onset 帧级正样本 ~0.01%，不加权会塌成恒 0）。
    dur_over_w: 未 close 惩罚权重（0=关闭，旧行为）。见下方 dur_over_loss。
    """
    B, T = gt["note"].shape[:2]
    w = {"note": 1.0, "onset": 1.0, "dur": 1.0, "vel": 1.0, "pedal": 1.0}
    if weights:
        w.update(weights)
    pw = {"note": 1.0, "onset": 1.0, "pedal": 1.0, "off": 1.0}
    if pos_weight:
        pw.update(pos_weight)
    pw_t = {k: torch.tensor(float(v), device=pad_mask.device)
            for k, v in pw.items()}

    real = pad_mask.bool()                          # [B,T] 真实帧
    r3 = real.unsqueeze(-1)                         # [B,T,1] 与 key 维掩码广播

    note_loss = _wmean(F.binary_cross_entropy_with_logits(
        logits["note"], gt["note"], reduction="none",
        pos_weight=pw_t["note"]), masks["note"] & r3)
    onset_loss = _wmean(F.binary_cross_entropy_with_logits(
        logits["onset"], gt["onset"], reduction="none",
        pos_weight=pw_t["onset"]), masks["onset"] & r3)

    # dur 头：显式时长回归（log 域），只在起音格子监督——与 vel 完全同口径。
    # note_off 时刻 = onset + exp(dur)，绕开下降沿 0.02% 正样本率的
    # BCE 陷阱（加权到 5000 也过不了 0.5，实测 off 头概率 max 0.23）
    dur_over_loss = torch.zeros((), device=pad_mask.device)
    if "dur" in gt and "dur" in logits:
        keep_d = masks["vel"] & (gt["onset"] > 0.5) & r3
        tgt_d = torch.log1p(gt["dur"].clamp(min=0.0))
        dur_loss = _wmean(F.smooth_l1_loss(logits["dur"], tgt_d,
                                           reduction="none"), keep_d)
        # 未 close 惩罚（单边铰链）：dur 预测过长 -> off 迟到/出窗/撞下一次
        # 同键起音，infer_stageB.frames_to_events 里 off_t >= T 时 note_off
        # 直接丢弃 = 输出里这个音根本不 close（黏音、同键无法复奏）。over 与
        # under 后果不对称（黏音 vs 音短），所以只罚 pred > GT 一侧；
        # 帧域度量（多握多少帧）+ log1p 压缩，病态超调（几百帧）也不炸梯度。
        if dur_over_w and dur_over_w > 0:
            over = (torch.exp(logits["dur"]) - torch.exp(tgt_d)).clamp(min=0.0)
            dur_over_loss = _wmean(torch.log1p(over), keep_d)
    else:
        dur_loss = torch.zeros((), device=pad_mask.device)

    keep_v = masks["vel"] & (gt["onset"] == 1) & r3     # [B,T,88]
    vlog = logits["velocity"]                           # [B,T,88,n_vel]
    vgt = gt["velocity"].long()                         # [B,T,88]
    # 只在 onset 格上算 CE：旧实现先对**全部** B*T*88 个格子算交叉熵再用 keep_v
    # 加权平均（权重非 0/1 之外的格子全扔掉），而 onset 只占 ~0.2%——等于每步
    # 白算 99.8% 的 CE，还多背一份 [B*T*88,n_vel] 的 softmax 中间量（实测是
    # bwd 的大头）。sel.mean() 与 _wmean(cel, keep_v) 数学上完全等价。
    sel = keep_v.reshape(-1)
    if bool(sel.any()):
        vel_loss = F.cross_entropy(vlog.reshape(-1, n_vel)[sel],
                                   vgt.reshape(-1)[sel])
    else:
        vel_loss = vlog.sum() * 0.0

    pedal_loss = _wmean(F.binary_cross_entropy_with_logits(
        logits["pedal"], gt["pedal"], reduction="none",
        pos_weight=pw_t["pedal"]), masks["pedal"] & r3)

    total = (w["note"] * note_loss + w["onset"] * onset_loss
             + w["dur"] * dur_loss
             + w.get("dur_over", dur_over_w) * dur_over_loss
             + w["vel"] * vel_loss + w["pedal"] * pedal_loss)
    return total, {
        "note": float(note_loss), "onset": float(onset_loss),
        "dur": float(dur_loss),
        "dur_over": float(dur_over_loss),
        "vel": float(vel_loss), "pedal": float(pedal_loss),
        "total": float(total),
    }
