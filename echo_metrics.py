# -*- coding: utf-8 -*-
"""
echo_metrics.py -- ECHO 模型的训练/推理指标（原 metrics_stageA.py，2026-10-25 更名）

现行调用方：train_bridge.py（MaskSampler 评估掩码）、infer_stageB.py
（MetricAccumulator / format_metrics）。历史见 docs/脚本考古.md
（2026-10-25 二阶段遗留清理）。

评估口径：只在「被掩 & 真实帧」的位置上算指标，即“模型必须自己补出来的部分”。

两类指标：
  A. 帧级（逐 (t,key) 二分类）
     note   P/R/F1 @ 固定阈值 + best-F1（阈值在 val 上扫，再套到 test）+ AP
     onset  同上（帧级正样本 ~0.01%，仅作参考）
     pedal  P/R/F1 + IoU
  B. 事件级（onset 是“事件”，帧级 F1 在极不平衡下不稳）
     预测 onset 与 GT onset 按 (同键, ±tol_ms) 贪心匹配：
     event_P = matched/pred, event_R = matched/gt, event_F1；以及 |Δt| MAE/中位数

同时在提供三种评估掩码（决定“看多少上下文”）：
  random(rate)  与训练同分布
  tail          后半段全掩（近似自回归推理：过去可见、未来要生成）
  blind         全掩（无上下文，零信息基线，M3 的必超对象）
"""
import numpy as np
import torch


# ----------------------------------------------------------------------------
# 评估掩码
# ----------------------------------------------------------------------------
class MaskSampler:
    """确定性掩码生成器（自带 generator -> 同样 seed 下每次评估可复现）。"""

    def __init__(self, mode="random", rate=0.5, seed=1234):
        assert mode in ("random", "tail", "blind"), mode
        self.mode = mode
        self.rate = float(rate)
        self.g = torch.Generator().manual_seed(int(seed))

    def __call__(self, B, T, n_notes, n_pedal, device):
        if self.mode == "blind":
            note = torch.ones(B, T, n_notes, dtype=torch.bool, device=device)
            pedal = torch.ones(B, T, n_pedal, dtype=torch.bool, device=device)
        elif self.mode == "tail":
            note = torch.zeros(B, T, n_notes, dtype=torch.bool, device=device)
            note[:, T // 2:, :] = True
            pedal = torch.zeros(B, T, n_pedal, dtype=torch.bool, device=device)
            pedal[:, T // 2:, :] = True
        else:
            note = (torch.rand(B, T, n_notes, generator=self.g)
                    < self.rate).to(device)
            pedal = (torch.rand(B, T, n_pedal, generator=self.g)
                     < self.rate).to(device)
        return {"note": note, "onset": note, "vel": note, "pedal": pedal}


# ----------------------------------------------------------------------------
# 阈值无关的 PR 统计（分桶 -> 任意阈值下的 P/R/F1 + 近似 AP）
# ----------------------------------------------------------------------------
class BinPRF:
    """把概率分桶累加，事后可在任意阈值上算 P/R/F1，并近似 AP。"""

    def __init__(self, n_bins=100):
        self.n_bins = int(n_bins)
        self.pos = np.zeros(self.n_bins, dtype=np.int64)   # GT=1 的分桶计数
        self.neg = np.zeros(self.n_bins, dtype=np.int64)   # GT=0 的分桶计数

    def add(self, prob, target, keep):
        p = prob[keep].detach().float().cpu().numpy()
        t = (target[keep].detach() > 0.5).cpu().numpy()
        if p.size == 0:
            return
        idx = np.clip((p * self.n_bins).astype(np.int32), 0, self.n_bins - 1)
        self.pos += np.bincount(idx[t], minlength=self.n_bins)
        self.neg += np.bincount(idx[~t], minlength=self.n_bins)

    # -- 累积量 ------------------------------------------------------------
    def _cum(self):
        # k = 阈值所在桶，判定 >=k 为预测正
        tp = np.cumsum(self.pos[::-1])[::-1]
        fp = np.cumsum(self.neg[::-1])[::-1]
        fn = self.pos.sum() - tp
        return tp.astype(np.float64), fp.astype(np.float64), fn.astype(np.float64)

    def at(self, thr):
        """在给定阈值上算 P/R/F1（分桶近似）。"""
        k = int(round(float(thr) * self.n_bins))
        k = min(max(k, 0), self.n_bins)
        if k >= self.n_bins:                 # thr>=1：不预测任何正
            return _prf(0.0, 0.0, float(self.pos.sum()))
        tp, fp, fn = self._cum()
        return _prf(float(tp[k]), float(fp[k]), float(fn[k]))

    def best(self):
        """返回 (best_f1, best_thr, p, r)：在分桶网格上取 F1 最大的阈值。"""
        tp, fp, fn = self._cum()
        p = np.where(tp + fp > 0, tp / np.maximum(1.0, tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / np.maximum(1.0, tp + fn), 0.0)
        f = np.where(p + r > 0, 2 * p * r / np.maximum(1e-9, p + r), 0.0)
        k = int(np.argmax(f))
        thr = k / float(self.n_bins)
        return float(f[k]), float(thr), float(p[k]), float(r[k])

    def ap(self):
        """近似 AP（分桶 PR 曲线，阈值从高到低 -> 召回单调递增，带精度包络）。"""
        tp, fp, fn = self._cum()
        n_pos = float(self.pos.sum())
        if n_pos <= 0:
            return float("nan")
        tp = tp[::-1].astype(np.float64)
        fp = fp[::-1].astype(np.float64)
        p = np.where(tp + fp > 0, tp / np.maximum(1.0, tp + fp), 0.0)
        r = tp / n_pos
        # 插值精度 p_interp(r) = max_{r'>=r} p(r')，数组已是召回升序
        p_env = np.maximum.accumulate(p[::-1])[::-1]
        dr = np.diff(np.concatenate([[0.0], r]))
        return float(np.sum(np.maximum(dr, 0.0) * p_env))


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


# ----------------------------------------------------------------------------
# 指标累加器
# ----------------------------------------------------------------------------
class MetricAccumulator:
    def __init__(self, hop_ms=5.0, thr=0.5, tol_ms=50.0, n_bins=100):
        self.hop_ms = float(hop_ms)
        # thr 可为标量，或 {"note":..,"onset":..,"pedal":..}（由 val 扫出的阈值）
        if isinstance(thr, dict):
            self.thr = {k: float(thr.get(k, 0.5))
                        for k in ("note", "onset", "pedal")}
        else:
            self.thr = {k: float(thr) for k in ("note", "onset", "pedal")}
        self.tol_frames = max(1, int(round(tol_ms / self.hop_ms)))
        self.bins = {k: BinPRF(n_bins) for k in ("note", "onset", "pedal")}
        self.vel = dict(n=0, abs=0.0, sx=0.0, sy=0.0, sxy=0.0,
                        sx2=0.0, sy2=0.0)
        self.time_errs = []
        self.n_gt_onset = 0
        self.n_pred_onset = 0
        self.n_matched = 0

    # -- 内部 --------------------------------------------------------------
    def _add_binary(self, name, logits, target, keep):
        prob = torch.sigmoid(logits)
        self.bins[name].add(prob, target, keep)

    def _match_timing(self, pred_np, gt_np, real_np, keep_np):
        """逐样本贪心匹配 onset 事件（同键、|Δ|<=tol），收集 |Δt|(ms)。"""
        B = pred_np.shape[0]
        for b in range(B):
            k = keep_np[b]                             # [T,88]，只看被掩区
            real = real_np[b][:, None]                 # [T,1]
            gt = np.argwhere(gt_np[b] & k & real)      # [[frame,key],...]
            pr = np.argwhere(pred_np[b] & k & real)
            self.n_gt_onset += len(gt)
            self.n_pred_onset += len(pr)
            if len(gt) == 0 or len(pr) == 0:
                continue
            used = np.zeros(len(gt), dtype=bool)
            for pf, pk in pr:
                d = np.abs(gt[:, 0] - pf)
                d = np.where(gt[:, 1] == pk, d, 10 ** 9)
                d = np.where(used, 10 ** 9, d)
                j = int(d.argmin())
                if d[j] <= self.tol_frames:
                    used[j] = True
                    self.n_matched += 1
                    self.time_errs.append(float(d[j]) * self.hop_ms)

    # -- 对外 --------------------------------------------------------------
    @torch.no_grad()
    def update(self, logits, gt, masks, pad_mask):
        real = pad_mask.bool()
        r3 = real.unsqueeze(-1)

        keep_note = masks["note"] & r3
        keep_onset = masks["onset"] & r3
        self._add_binary("note", logits["note"], gt["note"], keep_note)
        self._add_binary("onset", logits["onset"], gt["onset"], keep_onset)
        self._add_binary("pedal", logits["pedal"], gt["pedal"],
                         masks["pedal"] & r3)

        keep_v = masks["vel"] & (gt["onset"] > 0.5) & r3
        if bool(keep_v.any()):
            pred = logits["velocity"].argmax(-1)[keep_v].double()
            tgt = gt["velocity"].long()[keep_v].double()
            d = (pred - tgt).abs()
            self.vel["n"] += int(d.numel())
            self.vel["abs"] += float(d.sum().item())
            self.vel["sx"] += float(pred.sum().item())
            self.vel["sy"] += float(tgt.sum().item())
            self.vel["sxy"] += float((pred * tgt).sum().item())
            self.vel["sx2"] += float((pred ** 2).sum().item())
            self.vel["sy2"] += float((tgt ** 2).sum().item())

        pr_on = (torch.sigmoid(logits["onset"])
                 > self.thr["onset"]).cpu().numpy()
        self._match_timing(pr_on, gt["onset"].cpu().numpy() > 0.5,
                           real.cpu().numpy(), keep_onset.cpu().numpy())

    def compute(self):
        out = {}
        for name in ("note", "onset", "pedal"):
            b = self.bins[name]
            p, r, f = b.at(self.thr[name])
            bf, bthr, bp, br = b.best()
            out[name + "_p"], out[name + "_r"], out[name + "_f1"] = p, r, f
            out[name + "_best_f1"] = bf
            out[name + "_best_thr"] = bthr
            out[name + "_best_p"] = bp
            out[name + "_best_r"] = br
            out[name + "_ap"] = b.ap()
            if name == "pedal":
                tp_, fp_, fn_ = b.at(self.thr[name])
                out["pedal_iou"] = (tp_ / (tp_ + fp_ + fn_)
                                    if (tp_ + fp_ + fn_) > 0 else 0.0)

        v = self.vel
        n = v["n"]
        if n > 0:
            mae_bucket = v["abs"] / n
            out["vel_mae"] = mae_bucket
            out["vel_mae_127"] = mae_bucket * 127.0 / 31.0
            cov = v["sxy"] / n - (v["sx"] / n) * (v["sy"] / n)
            vx = v["sx2"] / n - (v["sx"] / n) ** 2
            vy = v["sy2"] / n - (v["sy"] / n) ** 2
            out["vel_r"] = (cov / np.sqrt(vx * vy)
                            if vx > 1e-12 and vy > 1e-12 else 0.0)
        else:
            out["vel_mae"] = float("nan")
            out["vel_mae_127"] = float("nan")
            out["vel_r"] = float("nan")
        out["vel_n"] = n

        out["n_gt_onset"] = self.n_gt_onset
        out["n_pred_onset"] = self.n_pred_onset
        out["onset_event_p"] = (self.n_matched / max(1, self.n_pred_onset))
        out["onset_event_r"] = (self.n_matched / max(1, self.n_gt_onset))
        out["onset_event_f1"] = _prf(self.n_matched,
                                     self.n_pred_onset - self.n_matched,
                                     self.n_gt_onset - self.n_matched)[2]
        if self.time_errs:
            e = np.asarray(self.time_errs)
            out["onset_dt_mae_ms"] = float(e.mean())
            out["onset_dt_med_ms"] = float(np.median(e))
            out["onset_dt_n"] = int(len(e))
        else:
            out["onset_dt_mae_ms"] = float("nan")
            out["onset_dt_med_ms"] = float("nan")
            out["onset_dt_n"] = 0
        return out


# ----------------------------------------------------------------------------
# 打印
# ----------------------------------------------------------------------------
def format_metrics(m, tag=""):
    lines = []
    if tag:
        lines.append("[%s]" % tag)
    lines.append("  note  F1@.5=%.3f  best=%.3f@thr%.2f (P=%.3f R=%.3f)  AP=%.3f"
                 % (m["note_f1"], m["note_best_f1"], m["note_best_thr"],
                    m["note_best_p"], m["note_best_r"], m["note_ap"]))
    lines.append("  onset F1@.5=%.3f  best=%.3f@thr%.2f  AP=%.3f   "
                 "事件级 P=%.3f R=%.3f F1=%.3f"
                 % (m["onset_f1"], m["onset_best_f1"], m["onset_best_thr"],
                    m["onset_ap"], m["onset_event_p"], m["onset_event_r"],
                    m["onset_event_f1"]))
    lines.append("  onsetΔt MAE=%.1fms med=%.1fms n=%d  (gt=%d pred=%d)"
                 % (m["onset_dt_mae_ms"], m["onset_dt_med_ms"],
                    m["onset_dt_n"], m["n_gt_onset"], m["n_pred_onset"]))
    lines.append("  vel   MAE=%.2f桶/%.1f(0-127)  r=%.3f  (n=%d)"
                 % (m["vel_mae"], m["vel_mae_127"], m["vel_r"], m["vel_n"]))
    lines.append("  pedal F1=%.3f best=%.3f  IoU=%.3f  AP=%.3f"
                 % (m["pedal_f1"], m["pedal_best_f1"], m["pedal_iou"],
                    m["pedal_ap"]))
    return "\n".join(lines)
