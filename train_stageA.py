# -*- coding: utf-8 -*-
"""
train_stageA.py -- 阶段 A：纯 MIDI 掩码补全预训练（PianoSoundLLM.md §5A）

真训练流程：
  每 epoch 训完 train split -> 在 val 上算 masked loss + §9 指标（best-F1/AP 等）
  -> 按「三流 best-F1 均值」选 best.pt（同分看 val loss）-> 写 history.json
  -> patience 早停 -> 用 best.pt 在 val 上扫阈值、再套到 test 上跑
     random / tail / blind 三种掩码口径，落盘 baseline_test.json。

损失（仅算被掩位置）：
  note/onset/pedal : 逐元素 BCE（sigmoid 头），支持 pos_weight 抗不平衡
  velocity         : 仅 onset 处的 32 类 CE（softmax 头）

用法：
  # 真训练（和弦数据，整段输入）
  python train_stageA.py --root dataset/chords --preset mid --epochs 150 --batch 8

  # 冒烟：合成数据、小模型、固定步数
  python train_stageA.py --smoke --preset small --steps 30
"""
import argparse
import json
import os
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import build_dataset as bd
from ckpt_meta import make_contract
from dataset_torch import PianoDataset, collate
from eval_stageA import evaluate, overall_f1
from metrics_stageA import MaskSampler, format_metrics
from model import build_model
from smoke_serialize import _synth, _make_events, _write_wav, SR, HOP_SAMPLES, HOP_MS
from stageA_loss import make_masks, sample_rate, compute_loss, _wmean  # noqa: F401
import trainlog                                     # noqa: E402


# ----------------------------------------------------------------------------
# 合成数据（冒烟用，复用 smoke_serialize 的生成器）
# ----------------------------------------------------------------------------
def make_synthetic_root(root, n_rec=24):
    if os.path.exists(root):
        shutil.rmtree(root)
    for i in range(n_rec):
        rec = os.path.join(root, "rec_%06d" % (i + 1))
        os.makedirs(rec)
        # 每个录制换一组音高/力度，制造多样性
        base = 48 + (i * 5) % 24
        freqs = [(440.0 * 2 ** ((base - 69) / 12.0), 0.6),
                 (440.0 * 2 ** ((base + 4 - 69) / 12.0), 0.4)]
        env = _synth(freqs, seed=i)
        _write_wav(os.path.join(rec, "out_with_env.wav"), env)
        _write_wav(os.path.join(rec, "out.wav"),
                   _synth(freqs, seed=i + 100))
        with open(os.path.join(rec, "events.jsonl"), "w", encoding="utf-8") as f:
            for e in _make_events():
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    sys.argv = ["build_dataset", root, "--hop-ms", str(HOP_MS)]
    bd.main()
    return root


def make_loader(root, split, args, shuffle):
    ds = PianoDataset(root, split=split, window_sec=args.window_sec,
                      hop_sec=args.hop_sec, hop_ms=args.hop_ms)
    if len(ds) == 0:
        return ds, None
    # 多进程加载：npz 解压/切片在 CPU 上做，否则 GPU 会等数据（实测 0.27s→0.43s/step）
    nw = int(getattr(args, "workers", 0) or 0)
    return ds, torch.utils.data.DataLoader(
        ds, batch_size=args.batch, shuffle=shuffle, collate_fn=collate,
        drop_last=False, num_workers=nw,
        persistent_workers=bool(nw > 0), prefetch_factor=4 if nw > 0 else None)


def _limit(loader, n):
    """只取前 n 个 batch（0=全部），用来把验证控制在固定耗时内。"""
    if not n:
        return loader

    def gen():
        for i, b in enumerate(loader):
            if i >= n:
                break
            yield b

    return gen()


def data_stat(loader, device, max_batches=20):
    """打印正样本率（判断 BCB 是否需要 pos_weight 的直接依据）。"""
    n = {"note": 0.0, "onset": 0.0, "pedal": 0.0, "frames": 0.0, "keys": 0.0}
    for i, b in enumerate(loader):
        real = b["pad_mask"].to(device).bool()
        n["frames"] += float(real.sum().item())
        n["keys"] += float(real.sum().item() * b["note"].shape[-1])
        n["note"] += float((b["note"].to(device) * real.unsqueeze(-1)).sum().item())
        n["onset"] += float((b["onset"].to(device) * real.unsqueeze(-1)).sum().item())
        n["pedal"] += float((b["pedal"].to(device) * real.unsqueeze(-1)).sum().item())
        if i + 1 >= max_batches:
            break
    keys = max(1.0, n["keys"])
    return {"frames": int(n["frames"]),
            "note_pos_rate": n["note"] / keys,
            "onset_pos_rate": n["onset"] / keys,
            "pedal_pos_rate": n["pedal"] / max(1.0, n["frames"] * 3)}


def make_pos_weight(args):
    return {"note": args.pw_note, "onset": args.pw_onset, "pedal": args.pw_pedal}


def lr_lambda_factory(warmup, total, min_ratio=0.05):
    import math

    def fn(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        p = min(1.0, max(0.0, p))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
    return fn


def _resume_state(opt, sched, step, history, best, bad):
    """last.pt 里的续训状态：优化器/调度/步数/历史/best/早停计数。"""
    return {"opt": opt.state_dict(), "sched": sched.state_dict(),
            "step": int(step), "history": list(history),
            "best": best, "bad": int(bad)}


def save_ckpt(path, model, args, cfg_extra, epoch, val, root=None,
              resume=None):
    stats_path = os.path.join(root, "dataset_stats.json") if root else None
    contract = make_contract(
        "A", model, args=vars(args),
        stats_path=stats_path if stats_path and os.path.exists(stats_path) else None,
        preset=args.preset, model_cfg=cfg_extra, hop_ms=args.hop_ms)
    torch.save({
        "model": model.state_dict(),
        "preset": args.preset,
        "model_cfg": cfg_extra,
        "args": {k: v for k, v in vars(args).items()},
        "data": {"hop_ms": args.hop_ms, "n_vel": int(model.n_vel)},
        "contract": contract,
        "epoch": epoch,
        "val": val,
        # resume：last.pt 用（best.pt 只多带几百 KB，无害）
        "resume": resume,
    }, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset/chords", help="已 build_dataset 的录制根目录")
    ap.add_argument("--smoke", action="store_true", help="自动造合成数据后训练")
    ap.add_argument("--preset", default="mid", choices=["small", "mid", "base"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--steps", type=int, default=0, help=">0 时只跑固定步数（冒烟）")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--window_sec", type=float, default=0.0,
                    help="0=整段录制作为一个样本（短片段数据推荐）")
    ap.add_argument("--hop_sec", type=float, default=0.5)
    ap.add_argument("--hop_ms", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--pw_note", type=float, default=1.0,
                    help="note BCE 正样本权重（正样本率~5%%，1.0 即可）")
    ap.add_argument("--pw_onset", type=float, default=20.0,
                    help="onset BCE 正样本权重（帧级正样本极稀疏，必须 >1）")
    ap.add_argument("--pw_pedal", type=float, default=1.0)
    ap.add_argument("--val_mask_rate", type=float, default=0.5)
    ap.add_argument("--eval_every", type=int, default=1)
    ap.add_argument("--steps_per_epoch", type=int, default=0,
                    help="每 epoch 最多走多少 step（0=整遍；大库用它把 epoch 控制在几分钟）")
    ap.add_argument("--val_batches", type=int, default=0, help="验证最多用多少 batch（0=全部）")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader 进程数")
    ap.add_argument("--patience", type=int, default=50, help="0=不早停")
    ap.add_argument("--ckpt_dir", default="runs/stageA")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_test", action="store_true", help="不跑最终 test 基线")
    ap.add_argument("--resume", action="store_true",
                    help="从 last.pt 继续（model/opt/sched/step/history/早停全恢复）")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.smoke:
        args.root = make_synthetic_root(os.path.join(HERE, "tmp_trainA"))
        if args.steps and args.epochs == 150:
            args.epochs = 1

    root = os.path.join(HERE, args.root) if not os.path.isabs(args.root) else args.root
    tag = args.tag or ("%s_w%s" % (os.path.basename(root.rstrip("\\/")),
                                   args.window_sec))
    out_dir = os.path.join(HERE, args.ckpt_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    log_path = trainlog.setup(out_dir)
    trainlog.lock_run(out_dir, "train_stageA --tag %s" % args.tag)          # 之后所有 print 同时进 train.log
    print("=" * 70, flush=True)
    print("run=%s  ckpt_dir=%s" % (tag, out_dir), flush=True)
    print("日志（追加）: %s" % log_path, flush=True)
    print("args: %s" % vars(args), flush=True)
    device = args.device
    pos_weight = make_pos_weight(args)

    ds_tr, loader_tr = make_loader(root, "train", args, shuffle=True)
    ds_va, loader_va = make_loader(root, "val", args, shuffle=False)
    print("train windows=%d  val windows=%d  batch=%d  window_sec=%s"
          % (len(ds_tr), len(ds_va) if ds_va is not None else 0,
             args.batch, args.window_sec))
    if loader_tr is None:
        print("无训练窗口，退出")
        return
    st = data_stat(loader_tr, device)
    print("正样本率: note=%.3f%%  onset=%.4f%%  pedal=%.2f%%  (frames=%d)"
          % (st["note_pos_rate"] * 100, st["onset_pos_rate"] * 100,
             st["pedal_pos_rate"] * 100, st["frames"]))
    print("pos_weight:", pos_weight)

    model = build_model(args.preset, dropout=args.dropout).to(device)
    cfg_extra = {"dropout": args.dropout}
    print("preset=%s  dropout=%.2f  params=%.2fM  device=%s"
          % (args.preset, args.dropout, model.num_params() / 1e6, device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)

    steps_per_epoch = max(1, int(args.steps_per_epoch or len(loader_tr)))
    total = args.epochs * steps_per_epoch
    if args.steps:
        total = min(total, args.steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(min(args.warmup, max(1, total // 10)), total))

    history = []
    best = {"score": -1.0, "val_loss": float("inf"), "epoch": -1}
    bad = 0
    step = 0
    start_epoch = 1
    last_path = os.path.join(out_dir, "last.pt")
    if args.resume:
        if os.path.exists(last_path):
            rck = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(rck["model"])
            rs = rck.get("resume") or {}
            if rs.get("opt") is not None:
                try:
                    opt.load_state_dict(rs["opt"])
                except Exception as e:      # noqa: BLE001
                    print("优化器状态没对上（%s），只恢复权重" % e, flush=True)
            if rs.get("sched") is not None:
                try:
                    sched.load_state_dict(rs["sched"])
                except Exception as e:      # noqa: BLE001
                    print("lr 调度状态没对上（%s），按当前 step 重建" % e, flush=True)
            step = int(rs.get("step", 0))
            history = list(rs.get("history") or [])
            if rs.get("best"):
                best = rs["best"]
            bad = int(rs.get("bad", 0))
            start_epoch = int(rck.get("epoch", 0)) + 1
            print("从 %s 继续：ep %d 起（step=%d  best score=%.3f @ep %d  坏账=%d）"
                  % (last_path, start_epoch, step, best["score"], best["epoch"],
                     bad), flush=True)
        else:
            print("--resume 但 %s 不存在，从头训" % last_path, flush=True)
    if start_epoch > args.epochs:
        print("last.pt 的 epoch 已 >= --epochs，没什么可训；加 --epochs 或去掉 --resume",
              flush=True)
        return
    t_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        tr = {"total": 0.0, "note": 0.0, "onset": 0.0, "vel": 0.0, "pedal": 0.0}
        nb = 0
        for batch in loader_tr:
            note = batch["note"].to(device).float()
            gt = {"note": note,
                  "onset": batch["onset"].to(device).float(),
                  "velocity": batch["velocity"].to(device).float(),
                  "pedal": batch["pedal"].to(device).float()}
            pad_mask = batch["pad_mask"].to(device)

            rate = sample_rate()
            with torch.no_grad():
                masks = make_masks(note, gt["onset"], gt["velocity"],
                                   gt["pedal"], rate)
            logits = model(note, gt["onset"], gt["velocity"], gt["pedal"],
                           masks=masks)
            loss, parts = compute_loss(logits, gt, masks, pad_mask,
                                       n_vel=model.n_vel, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()

            step += 1
            nb += 1
            for k in tr:
                tr[k] += parts[k]
            if step % 10 == 0 or step == 1:
                print("  ep %3d step %4d rate=%.2f total=%.4f "
                      "(note=%.4f onset=%.4f vel=%.4f pedal=%.4f) lr=%.2e"
                      % (epoch, step, rate, parts["total"], parts["note"],
                         parts["onset"], parts["vel"], parts["pedal"],
                         sched.get_last_lr()[0]))
            if args.steps and step >= args.steps:
                break
            if nb >= steps_per_epoch:
                break

        nb = max(1, nb)
        rec = {"epoch": epoch, "step": step,
               "train_loss": tr["total"] / nb,
               "train_note": tr["note"] / nb,
               "train_onset": tr["onset"] / nb,
               "train_vel": tr["vel"] / nb,
               "train_pedal": tr["pedal"] / nb,
               "lr": sched.get_last_lr()[0],
               "sec": round(time.time() - t_start, 1)}

        if loader_va is not None and (epoch % max(1, args.eval_every) == 0):
            sampler = MaskSampler("random", rate=args.val_mask_rate, seed=1234)
            vm = evaluate(model, _limit(loader_va, args.val_batches), device, sampler,
                          n_vel=model.n_vel, hop_ms=args.hop_ms,
                          pos_weight=pos_weight)
            rec["val_loss"] = vm["loss"]
            for k, v in vm.items():
                if k != "loss":
                    rec["val_" + k] = v
            score = overall_f1(vm)
            rec["val_score"] = score
            print("  ep %3d  train=%.4f  val=%.4f  score=%.3f "
                  "(note f1/best=%.3f/%.3f  onset=%.3f/%.3f  pedal=%.3f  "
                  "vel_mae=%.2f)"
                  % (epoch, rec["train_loss"], vm["loss"], score,
                     vm["note_f1"], vm["note_best_f1"],
                     vm["onset_f1"], vm["onset_best_f1"],
                     vm["pedal_f1"], vm["vel_mae"]))
            better = (score > best["score"] + 1e-4 or
                      (abs(score - best["score"]) <= 1e-4
                       and vm["loss"] < best["val_loss"] - 1e-5))
            if better and epoch > 0:
                best = {"score": score, "val_loss": vm["loss"], "epoch": epoch}
                bad = 0
                save_ckpt(os.path.join(out_dir, "best.pt"), model, args,
                          cfg_extra, epoch, vm, root=root,
                          resume=_resume_state(opt, sched, step, history + [rec],
                                               best, bad))
            else:
                bad += 1
            save_ckpt(os.path.join(out_dir, "last.pt"), model, args,
                      cfg_extra, epoch, vm, root=root,
                      resume=_resume_state(opt, sched, step, history + [rec],
                                           best, bad))
        else:
            save_ckpt(os.path.join(out_dir, "last.pt"), model, args,
                      cfg_extra, epoch, None, root=root,
                      resume=_resume_state(opt, sched, step, history + [rec],
                                           best, bad))

        history.append(rec)
        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "history": history, "best": best},
                      f, ensure_ascii=False, indent=2)

        if args.patience and loader_va is not None and bad >= args.patience:
            print("早停：val score 连续 %d 个 epoch 未改善（best ep %d score=%.3f）"
                  % (bad, best["epoch"], best["score"]))
            break
        if args.steps and step >= args.steps:
            break

    print("\nDONE  用时 %.1fs  best epoch=%d score=%.3f val_loss=%.4f  ckpt=%s"
          % (time.time() - t_start, best["epoch"], best["score"],
             best["val_loss"], out_dir))

    # ---- 最终基线：val 扫阈值 -> test 三口径 ------------------------------
    best_path = os.path.join(out_dir, "best.pt")
    if not os.path.exists(best_path):
        best_path = os.path.join(out_dir, "last.pt")
    if args.no_test or not os.path.exists(best_path):
        return
    ds_te, loader_te = make_loader(root, "test", args, shuffle=False)
    if loader_te is None:
        return

    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    thr = 0.5
    if loader_va is not None:
        mv = evaluate(model, loader_va, device,
                      MaskSampler("random", args.val_mask_rate, seed=1234),
                      n_vel=model.n_vel, hop_ms=args.hop_ms,
                      pos_weight=pos_weight)
        thr = {k: mv["%s_best_thr" % k] for k in ("note", "onset", "pedal")}

    print("\n%s" % ("=" * 70))
    print("test 基线（%d 段, ckpt ep %s, 阈值取自 val: %s）"
          % (len(ds_te), ck.get("epoch"),
             {k: round(v, 2) for k, v in thr.items()} if isinstance(thr, dict) else thr))
    baseline = {"ckpt": os.path.relpath(best_path, HERE),
                "epoch": ck.get("epoch"), "items": len(ds_te),
                "window_sec": args.window_sec, "hop_ms": args.hop_ms,
                "preset": args.preset, "dropout": args.dropout,
                "pos_weight": pos_weight,
                "mask_rate": args.val_mask_rate,
                "thresholds": thr, "modes": {}}
    for mode in ("random", "tail", "blind"):
        sampler = MaskSampler(mode, rate=args.val_mask_rate, seed=20240)
        m = evaluate(model, loader_te, device, sampler, n_vel=model.n_vel,
                     hop_ms=args.hop_ms, pos_weight=pos_weight, thr=thr)
        baseline["modes"][mode] = m
        print(format_metrics(m, tag="test mask=%s rate=%.2f"
                             % (mode, args.val_mask_rate)))
        print("  loss=%.4f" % m["loss"])
    with open(os.path.join(out_dir, "baseline_test.json"), "w",
              encoding="utf-8") as f:
        json.dump(baseline, f, ensure_ascii=False, indent=2)
    print("已写出 %s" % os.path.join(out_dir, "baseline_test.json"))

    if args.smoke:
        shutil.rmtree(os.path.join(HERE, "tmp_trainA"), ignore_errors=True)
        print("已清理 tmp_trainA/")


if __name__ == "__main__":
    main()
