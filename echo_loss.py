# -*- coding: utf-8 -*-
"""
echo_loss.py -- ECHO 模型的 4 头掩码损失（原 stageA_loss.py，2026-10-25 收敛）

现行唯一调用方：train_bridge.py（声学代理损失之外的 4 头监督）。
历史：从 train_stageA.py 拆出、曾供 stageA/B 训练共用；两阶段入口退役后
（2026-10-25 清理，见 docs/脚本考古.md），只保留被 train_bridge 引用的
`_wmean` 与 `compute_loss`；`make_masks` / `sample_rate`（掩码课程）随
train_stageA 一并退役——bridge 侧掩码在其训练循环内自建。

  compute_loss    4 头损失，只算被掩位置；velocity 只在 onset 处算 CE；
                  dur 头 log 域回归 + dur_over 未 close 单边惩罚
  _wmean          keep=1 处的加权平均（损失与指标共用的小算子）
"""
import torch
import torch.nn.functional as F


def _wmean(loss_elem, keep):
    """loss_elem 与 keep 同形 [B,T,*]，只在 keep=1 处加权平均。"""
    keep = keep.float()
    n = keep.sum().clamp(min=1.0)
    return (loss_elem * keep).sum() / n


def compute_loss(logits, gt, masks, pad_mask, n_vel=32, weights=None,
                 pos_weight=None, dur_over_w=0.0, onset_neg_w=None):
    """weights: dict(可选) note/onset/vel/pedal/dur_over 的额外权重（M3 防忽略 onset 加权用）。
    pos_weight: dict(可选) note/onset/pedal 的正样本权重（对抗极不平衡：
                note 正样本 ~5%，onset 帧级正样本 ~0.01%，不加权会塌成恒 0）。
    dur_over_w: 未 close 惩罚权重（0=关闭，旧行为）。见下方 dur_over_loss。
    onset_neg_w: [B,T,88] 可选，onset 头**负例**格子的逐格权重（S2 发声窗
                 难负例加权：GT 长音发声窗内同键假再触发 ×λ）。正例格子一律
                 乘 1（不碰真起音监督）；None=关闭（逐位旧行为）。
    """
    B, T = gt["note"].shape[:2]
    w = {"note": 1.0, "onset": 1.0, "dur": 1.0, "vel": 1.0, "pedal": 1.0,
         "close": 1.0}
    if weights:
        w.update(weights)
    pw = {"note": 1.0, "onset": 1.0, "pedal": 1.0, "off": 1.0, "close": 1.0}
    if pos_weight:
        pw.update(pos_weight)
    pw_t = {k: torch.tensor(float(v), device=pad_mask.device)
            for k, v in pw.items()}

    real = pad_mask.bool()                          # [B,T] 真实帧
    r3 = real.unsqueeze(-1)                         # [B,T,1] 与 key 维掩码广播

    note_loss = _wmean(F.binary_cross_entropy_with_logits(
        logits["note"], gt["note"], reduction="none",
        pos_weight=pw_t["note"]), masks["note"] & r3)
    oe = F.binary_cross_entropy_with_logits(
        logits["onset"], gt["onset"], reduction="none",
        pos_weight=pw_t["onset"])
    if onset_neg_w is not None:                     # S2：难负例逐格加权
        oe = oe * torch.where(gt["onset"] > 0.5, 1.0, onset_neg_w)
    onset_loss = _wmean(oe, masks["onset"] & r3)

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

    # S1 close 头（off 专用监督）：每键发声段结束帧为正标签。逐帧 BCE +
    # pos_weight 闭式自动（同 note 口径，q~0.02%）；mask 课程沿用 note 的
    # 掩码口径。旧 ckpt / 旧数据路径无 "close" 键 -> 损失为 0（行为不变）。
    close_loss = torch.zeros((), device=pad_mask.device)
    if "close" in gt and "close" in logits:
        keep_c = masks["note"] & r3
        close_loss = _wmean(F.binary_cross_entropy_with_logits(
            logits["close"], gt["close"], reduction="none",
            pos_weight=pw_t["close"]), keep_c)

    total = (w["note"] * note_loss + w["onset"] * onset_loss
             + w["dur"] * dur_loss
             + w.get("dur_over", dur_over_w) * dur_over_loss
             + w["vel"] * vel_loss + w["pedal"] * pedal_loss
             + w["close"] * close_loss)
    return total, {
        "note": float(note_loss), "onset": float(onset_loss),
        "dur": float(dur_loss),
        "dur_over": float(dur_over_loss),
        "vel": float(vel_loss), "pedal": float(pedal_loss),
        "close": float(close_loss),
        "total": float(total),
    }
