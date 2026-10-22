# -*- coding: utf-8 -*-
"""
train_stageB.py -- 阶段 B：加音频条件的掩码补全（PianoSoundLLM.md §4.3 + §5B）

和阶段 A 的区别：
  * 帧 embedding 额外加「音频连续向量」（mel128+cqt128 -> Linear -> d）；
  * 训练时随机把整段音频置零（audio_dropout），并加辅助头（音频 -> 该帧哪些键在响）；
  * 掩码率课程偏高压（0.5~1.0，另有 20% 全掩码），对齐 §6 迭代去噪推理的起点；
  * 验证时同时算「有音频 / 无音频」两份 loss —— 两者之差就是 §9 的「条件依赖」，
    差值太小说明模型在忽略音频（防忽略失败的信号）。

用法：
  # 从阶段 A 的 ckpt 起步（音频分支是新参数，其余权重沿用）
  H:\\Python\\Python310\\python.exe train_stageB.py --root runs/probe_prog60 \
      --preset mid --init runs/stageA/probe_prog60_long/best.pt --epochs 60
  # 从头训
  ... --root dataset/ardour8/progressions --preset mid --epochs 100 --batch 8
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ckpt_meta import make_contract
from dataset_torch import PianoDataset, collate
from eval_stageA import evaluate
from metrics_stageA import MaskSampler
from model import build_model
from stageA_loss import compute_loss, make_masks, _wmean
import trainlog                                     # noqa: E402

AUDIO_DIM = 256          # mel(128) + cqt(128)


def sample_rate_b(r_min=0.5, full_p=0.2):
    """阶段 B 的掩码率课程：普遍偏高，20% 全掩码（对齐推理起点）。"""
    if torch.rand(()).item() < full_p:
        return 1.0
    return r_min + (1.0 - r_min) * float(torch.rand(()).item())


def make_loader(root, split, args, shuffle):
    ds = PianoDataset(root, split=split, window_sec=args.window_sec,
                      hop_sec=args.hop_sec, hop_ms=args.hop_ms)
    if len(ds) == 0:
        return ds, None
    return ds, torch.utils.data.DataLoader(
        ds, batch_size=args.batch, shuffle=shuffle, collate_fn=collate,
        drop_last=False)


def lr_lambda_factory(warmup, total, min_ratio=0.05):
    import math

    def fn(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        p = min(1.0, max(0.0, p))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset/ardour8/progressions")
    ap.add_argument("--preset", default="mid", choices=["small", "mid", "base"])
    ap.add_argument("--init", default=None, help="阶段 A 的 ckpt（可选，音频参数随机初始化）")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--window_sec", type=float, default=0.0,
                    help="0=整段；长片段建议 6~8s")
    ap.add_argument("--hop_sec", type=float, default=2.0)
    ap.add_argument("--hop_ms", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--audio_dropout", type=float, default=0.15)
    ap.add_argument("--aux_w", type=float, default=0.2, help="辅助头损失权重")
    ap.add_argument("--aux_pw", type=float, default=20.0,
                    help="辅助头 BCE 的正样本权重（note 正样本 ~3%%，必须加权）")
    ap.add_argument("--pw_note", type=float, default=1.0)
    ap.add_argument("--pw_onset", type=float, default=20.0)
    ap.add_argument("--pw_pedal", type=float, default=1.0)
    ap.add_argument("--val_mask_rate", type=float, default=0.75)
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--ckpt_dir", default="runs/stageB")
    ap.add_argument("--tag", default="prog")
    ap.add_argument("--resume", action="store_true",
                    help="从 last.pt 继续（model/opt/sched/step/history/best 全恢复）")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    root = args.root if os.path.isabs(args.root) else os.path.join(HERE, args.root)
    out_dir = os.path.join(HERE, args.ckpt_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    log_path = trainlog.setup(out_dir)          # 之后所有 print 同时进 train.log
    trainlog.lock_run(out_dir, "train_stageB --tag %s" % args.tag)
    print("=" * 70, flush=True)
    print("run=%s  ckpt_dir=%s" % (args.tag, out_dir), flush=True)
    print("日志（追加）: %s" % log_path, flush=True)
    print("args: %s" % vars(args), flush=True)
    device = args.device
    pos_weight = {"note": args.pw_note, "onset": args.pw_onset,
                  "pedal": args.pw_pedal}

    ds_tr, loader_tr = make_loader(root, "train", args, shuffle=True)
    ds_va, loader_va = make_loader(root, "val", args, shuffle=False)
    print("train=%d val=%d windows  batch=%d  window_sec=%s  audio_dim=%d"
          % (len(ds_tr), len(ds_va) if ds_va is not None else 0, args.batch,
             args.window_sec, AUDIO_DIM), flush=True)
    if loader_tr is None:
        print("无训练窗口", flush=True)
        return 1

    model = build_model(args.preset, dropout=args.dropout, audio_dim=AUDIO_DIM,
                        audio_dropout=args.audio_dropout).to(device)
    if args.init:
        ck = torch.load(os.path.join(HERE, args.init), map_location=device,
                        weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        print("从 %s 初始化：缺失 %d 个（音频分支）/ 多余 %d 个"
              % (args.init, len(missing), len(unexpected)), flush=True)
        print("  缺失参数: %s" % ([n for n in missing][:6]), flush=True)
    print("params=%.2fM  audio_dropout=%.2f  aux_w=%.2f"
          % (model.num_params() / 1e6, args.audio_dropout, args.aux_w), flush=True)

    # 契约：把「架构指纹 + 阶段 + 归一化统计指纹 + 代码指纹」一起写进 ckpt，
    # 这样 infer 侧能在加载前判断这个 pt 还能不能用（见 ckpt_meta.py）
    model_cfg = {"dropout": args.dropout, "audio_dim": AUDIO_DIM,
                 "audio_dropout": args.audio_dropout}
    stats_path = os.path.join(root, "dataset_stats.json")
    ck_contract = make_contract(
        "B", model, args=vars(args),
        stats_path=stats_path if os.path.exists(stats_path) else None,
        preset=args.preset, model_cfg=model_cfg, hop_ms=args.hop_ms)
    print("契约: stage=B  arch=%s  stats=%s  hop=%.1fms"
          % (ck_contract["arch_sig"][:8], (ck_contract["stats_md5"] or "-")[:8],
             ck_contract["hop_ms"]), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(loader_tr))
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(min(50, max(1, total // 10)), total))

    history, best = [], {"score": -1.0, "epoch": -1}
    step, t0 = 0, time.time()
    start_epoch = 1
    last_path = os.path.join(out_dir, "last.pt")
    if args.resume:
        if os.path.exists(last_path):
            rck = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(rck["model"])
            if rck.get("opt") is not None:
                try:
                    opt.load_state_dict(rck["opt"])
                except Exception as e:      # noqa: BLE001
                    print("优化器状态没对上（%s），只恢复权重" % e, flush=True)
            if rck.get("sched") is not None:
                try:
                    sched.load_state_dict(rck["sched"])
                except Exception as e:      # noqa: BLE001
                    print("lr 调度状态没对上（%s），按当前 step 重建" % e, flush=True)
            step = int(rck.get("step", 0))
            history = list(rck.get("history") or [])
            if rck.get("best"):
                best = rck["best"]
            start_epoch = int(rck.get("epoch", 0)) + 1
            print("从 %s 继续：ep %d 起（step=%d  best score=%.3f @ep %d）"
                  % (last_path, start_epoch, step, best["score"], best["epoch"]),
                  flush=True)
        else:
            print("--resume 但 %s 不存在，从头训" % last_path, flush=True)
    if start_epoch > args.epochs:
        print("last.pt 的 epoch 已 >= --epochs，没什么可训；加 --epochs 或去掉 --resume",
              flush=True)
        return 1
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        tr = {"total": 0.0, "note": 0.0, "onset": 0.0, "vel": 0.0,
              "pedal": 0.0, "aux": 0.0}
        nb = 0
        for batch in loader_tr:
            note = batch["note"].to(device).float()
            audio = batch["audio"].to(device).float()
            gt = {"note": note,
                  "onset": batch["onset"].to(device).float(),
                  "velocity": batch["velocity"].to(device).float(),
                  "pedal": batch["pedal"].to(device).float()}
            pad_mask = batch["pad_mask"].to(device)

            rate = sample_rate_b()
            with torch.no_grad():
                masks = make_masks(note, gt["onset"], gt["velocity"],
                                   gt["pedal"], rate)
            logits = model(note, gt["onset"], gt["velocity"], gt["pedal"],
                           masks=masks, audio=audio)
            loss, parts = compute_loss(logits, gt, masks, pad_mask,
                                       n_vel=model.n_vel, pos_weight=pos_weight)
            aux_loss = torch.zeros((), device=device)
            if args.aux_w > 0 and "aux_note" in logits:
                real3 = pad_mask.bool().unsqueeze(-1).expand_as(gt["note"])
                # 正样本只有 ~3%，不加权必定塌成常数（实测 AP 0.035）
                aux_loss = F.binary_cross_entropy_with_logits(
                    logits["aux_note"], gt["note"], reduction="none",
                    pos_weight=torch.tensor(float(args.aux_pw), device=device))
                aux_loss = _wmean(aux_loss, real3)
                loss = loss + args.aux_w * aux_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            step += 1
            nb += 1
            for k in ("total", "note", "onset", "vel", "pedal"):
                tr[k] += parts[k]
            tr["aux"] += float(aux_loss)
            if step % 20 == 0 or step == 1:
                print("  ep %3d step %5d rate=%.2f total=%.4f "
                      "(note=%.4f onset=%.4f vel=%.4f pedal=%.4f aux=%.4f) "
                      "lr=%.1e"
                      % (epoch, step, rate, parts["total"], parts["note"],
                         parts["onset"], parts["vel"], parts["pedal"],
                         float(aux_loss), sched.get_last_lr()[0]), flush=True)

        nb = max(1, nb)
        rec = {"epoch": epoch, "step": step,
               "train_loss": tr["total"] / nb, "train_aux": tr["aux"] / nb,
               "sec": round(time.time() - t0, 1)}

        if loader_va is not None and epoch % max(1, args.eval_every) == 0:
            sampler = MaskSampler("random", rate=args.val_mask_rate, seed=1234)
            vm = evaluate(model, loader_va, device, sampler, n_vel=model.n_vel,
                          hop_ms=args.hop_ms, pos_weight=pos_weight,
                          use_audio=True, aux_w=args.aux_w)
            sampler2 = MaskSampler("random", rate=args.val_mask_rate, seed=1234)
            vm_no = evaluate(model, loader_va, device, sampler2,
                             n_vel=model.n_vel, hop_ms=args.hop_ms,
                             pos_weight=pos_weight, use_audio=False)
            rec.update({"val_loss": vm["loss"], "val_loss_no_audio": vm_no["loss"],
                        "val_note_f1": vm["note_best_f1"],
                        "val_onset_f1": vm["onset_best_f1"],
                        "val_pedal_f1": vm["pedal_best_f1"],
                        "val_vel_mae": vm["vel_mae"],
                        "cond_dep": vm_no["loss"] - vm["loss"]})
            score = vm["note_best_f1"] + vm["onset_best_f1"] + vm["pedal_best_f1"]
            print("  ep %3d train=%.4f val=%.4f (无音频 %.4f, 条件依赖 %+.4f) "
                  "note=%.3f onset=%.3f pedal=%.3f vel_mae=%.2f"
                  % (epoch, rec["train_loss"], vm["loss"], vm_no["loss"],
                     rec["cond_dep"], vm["note_best_f1"], vm["onset_best_f1"],
                     vm["pedal_best_f1"], vm["vel_mae"]), flush=True)
            if score > best["score"] + 1e-4:
                best = {"score": score, "epoch": epoch}
                torch.save({"model": model.state_dict(), "preset": args.preset,
                            "model_cfg": model_cfg,
                            "args": vars(args),
                            "data": {"hop_ms": args.hop_ms,
                                     "n_vel": int(model.n_vel)},
                            "contract": ck_contract,
                            "epoch": epoch, "val": vm,
                            "step": step,
                            "opt": opt.state_dict(),
                            "sched": sched.state_dict(),
                            "history": history + [rec], "best": best},
                           os.path.join(out_dir, "best.pt"))
            torch.save({"model": model.state_dict(), "preset": args.preset,
                        "model_cfg": model_cfg,
                        "args": vars(args),
                        "data": {"hop_ms": args.hop_ms, "n_vel": int(model.n_vel)},
                        "contract": ck_contract,
                        "epoch": epoch, "val": vm,
                        "step": step,
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "history": history + [rec], "best": best},
                       os.path.join(out_dir, "last.pt"))
        else:
            # 非评估 epoch 也要落 last.pt，否则 eval_every>1 时中断后没地方 resume
            torch.save({"model": model.state_dict(), "preset": args.preset,
                        "model_cfg": model_cfg,
                        "args": vars(args),
                        "data": {"hop_ms": args.hop_ms, "n_vel": int(model.n_vel)},
                        "contract": ck_contract,
                        "epoch": epoch, "val": None,
                        "step": step,
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "history": history + [rec], "best": best},
                       os.path.join(out_dir, "last.pt"))

        history.append(rec)
        with open(os.path.join(out_dir, "history.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"args": vars(args), "history": history, "best": best},
                      f, ensure_ascii=False, indent=2)

    print("\nDONE 用时 %.1fs  best ep %d  ckpt=%s"
          % (time.time() - t0, best["epoch"], out_dir), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
