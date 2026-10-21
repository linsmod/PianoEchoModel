# -*- coding: utf-8 -*-
"""
eval_stageA.py -- 阶段 A 的评估基线（PianoSoundLLM.md §9）

对某个 split 在三种掩码口径下算指标，落盘 JSON，供 M3 对比：
  random  随机掩码（与训练同分布，rate 默认 0.5）
  tail    后半段全掩（近似自回归推理）
  blind   全掩（无上下文，零信息基线）

阈值口径：报告 F1@0.5 与 best-F1（分桶扫阈值）+ AP；正负样本极不平衡时以
best-F1/AP 为准。train_stageA 会在 val 上扫阈值，再把阈值套到 test 上评估。

用法：
  python eval_stageA.py --ckpt runs/stageA/chords_baseline/best.pt --split test \
      --modes random,tail,blind --out runs/stageA/chords_baseline/baseline_test.json
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dataset_torch import PianoDataset, collate
from metrics_stageA import MaskSampler, MetricAccumulator, format_metrics
from model import build_model
from stageA_loss import compute_loss


@torch.no_grad()
def evaluate(model, loader, device, sampler, n_vel=32, hop_ms=5.0, thr=0.5,
             max_batches=0, pos_weight=None, use_audio=False, aux_w=0.0):
    """返回 {'loss':..., 'loss_note':..., *metrics}。指标只在被掩&真实帧上算。"""
    model.eval()
    acc = MetricAccumulator(hop_ms=hop_ms, thr=thr)
    sums = {"total": 0.0, "note": 0.0, "onset": 0.0, "vel": 0.0, "pedal": 0.0}
    nb = 0
    for batch in loader:
        note = batch["note"].to(device).float()
        gt = {
            "note": note,
            "onset": batch["onset"].to(device).float(),
            "velocity": batch["velocity"].to(device).float(),
            "pedal": batch["pedal"].to(device).float(),
        }
        pad_mask = batch["pad_mask"].to(device)
        B, T = note.shape[:2]
        masks = sampler(B, T, note.shape[-1], gt["pedal"].shape[-1], device)
        audio = batch["audio"].to(device).float() if use_audio else None
        logits = model(note, gt["onset"], gt["velocity"], gt["pedal"],
                       masks=masks, audio=audio)
        _, parts = compute_loss(logits, gt, masks, pad_mask, n_vel=n_vel,
                                pos_weight=pos_weight)
        for k in sums:
            sums[k] += parts[k]
        acc.update(logits, gt, masks, pad_mask)
        nb += 1
        if max_batches and nb >= max_batches:
            break

    out = acc.compute()
    nb = max(1, nb)
    out["loss"] = sums["total"] / nb
    for k in ("note", "onset", "vel", "pedal"):
        out["loss_" + k] = sums[k] / nb
    out["n_batches"] = nb
    return out


def overall_f1(m):
    """选模型标量：note best-F1、onset 事件级 F1、pedal best-F1 的均值。
    onset 用事件级（帧级正样本 ~0.01%，帧级 F1 噪声太大）。"""
    onset = m.get("onset_event_f1")
    if onset is None or onset != onset:          # nan
        onset = m.get("onset_best_f1", 0.0)
    vals = [m.get("note_best_f1", 0.0), onset, m.get("pedal_best_f1", 0.0)]
    return sum(vals) / len(vals)


def build_loader(root, split, window_sec, hop_sec, batch, hop_ms=5.0):
    ds = PianoDataset(root, split=split, window_sec=window_sec,
                      hop_sec=hop_sec, hop_ms=hop_ms)
    if len(ds) == 0:
        return ds, None
    return ds, torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=False, collate_fn=collate)


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    preset = ck.get("preset", "base")
    extra = ck.get("model_cfg") or {}
    model = build_model(preset, **extra).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="dataset/chords")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--modes", default="random,tail,blind")
    ap.add_argument("--rate", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--window_sec", type=float, default=None,
                    help="默认沿用 checkpoint 里的训练设置（0=整段）")
    ap.add_argument("--hop_sec", type=float, default=None)
    ap.add_argument("--max_batches", type=int, default=0)
    ap.add_argument("--thr_source", default="val",
                    choices=["val", "self", "fixed"],
                    help="阈值来源：val(扫 val 后套用) / self(在该 split 自扫) / fixed(0.5)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="指标 JSON 落盘路径")
    args = ap.parse_args()

    root = os.path.join(HERE, args.root) if not os.path.isabs(args.root) else args.root
    model, ck = load_ckpt(os.path.join(HERE, args.ckpt), args.device)
    tr_args = ck.get("args") or {}
    window_sec = (tr_args.get("window_sec", 0.0)
                  if args.window_sec is None else args.window_sec)
    hop_sec = args.hop_sec if args.hop_sec is not None else tr_args.get("hop_sec", 0.5)
    hop_ms = (ck.get("data") or {}).get("hop_ms", 5.0)
    n_vel = (ck.get("data") or {}).get("n_vel", 32)
    pos_weight = {k: tr_args.get("pw_" + k, 1.0)
                  for k in ("note", "onset", "pedal")}

    ds, loader = build_loader(root, args.split, window_sec, hop_sec,
                              args.batch, hop_ms)
    if loader is None:
        print("split=%s 没有样本" % args.split)
        return
    print("ckpt=%s preset=%s epoch=%s split=%s items=%d window_sec=%s hop_ms=%s"
          % (args.ckpt, ck.get("preset"), ck.get("epoch"), args.split,
             len(ds), window_sec, hop_ms))

    # 阈值：val 上扫一遍（与训练同一 rate 口径），逐流取 best-F1 阈值
    thr = 0.5
    if args.thr_source == "val" and args.split != "val":
        ds_v, loader_v = build_loader(root, "val", window_sec, hop_sec,
                                      args.batch, hop_ms)
        if loader_v is not None:
            mv = evaluate(model, loader_v, args.device,
                          MaskSampler("random", args.rate, seed=1234),
                          n_vel=n_vel, hop_ms=hop_ms, pos_weight=pos_weight)
            thr = {k: mv["%s_best_thr" % k] for k in ("note", "onset", "pedal")}
            print("val 扫出的阈值:", {k: round(v, 2) for k, v in thr.items()})
    elif args.thr_source == "self":
        thr = "self_tmp"   # 占位：各 mode 自扫（下面单独处理）

    results = {"ckpt": args.ckpt, "split": args.split, "items": len(ds),
               "epoch": ck.get("epoch"), "preset": ck.get("preset"),
               "window_sec": window_sec, "hop_ms": hop_ms,
               "thr_source": args.thr_source, "thresholds": None,
               "modes": {}}
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        sampler = MaskSampler(mode, rate=args.rate, seed=20240)
        use_thr = 0.5 if thr == "self_tmp" else thr
        m = evaluate(model, loader, args.device, sampler, n_vel=n_vel,
                     hop_ms=hop_ms, max_batches=args.max_batches,
                     pos_weight=pos_weight, thr=use_thr)
        if thr == "self_tmp":
            use_thr = {k: m["%s_best_thr" % k] for k in ("note", "onset", "pedal")}
            m = evaluate(model, loader, args.device, sampler, n_vel=n_vel,
                         hop_ms=hop_ms, max_batches=args.max_batches,
                         pos_weight=pos_weight, thr=use_thr)
        results["modes"][mode] = m
        print(format_metrics(m, tag="%s mask=%s rate=%.2f"
                             % (args.split, mode, args.rate)))
        print("  loss=%.4f" % m["loss"])

    results["thresholds"] = thr if thr != "self_tmp" else None
    if args.out:
        out = os.path.join(HERE, args.out) if not os.path.isabs(args.out) else args.out
        d = os.path.dirname(out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print("已写出 %s" % out)


if __name__ == "__main__":
    main()
