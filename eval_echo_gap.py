# -*- coding: utf-8 -*-
"""
eval_echo_gap.py -- 离线量一份「复述 gap」（和页面卡片同一个口径）

页面上的 gap 来自 echo_bridge._gap：预测事件 vs 用户实际按键，
±tol_ms 同键匹配 -> precision/recall/F1 + Δt(ms) + 力度 MAE。
这里把同一段 out.wav 当作"麦克风听到的音频"喂给推理，GT 用 events.jsonl，
所以能在不开设备的情况下比较不同 ckpt 的 gap。

用法：
  H:\\Python\\Python310\\python.exe eval_echo_gap.py \\
      --ckpt runs/stageB/prog_audio2/best.pt --root dataset/ardour8/progressions --limit 10
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from audio_feats import load_wav_mono      # noqa: E402
from echo_bridge import EchoBridge         # noqa: E402
from inference import PianoInference       # noqa: E402


class _Ctx(object):
    """只为了调用 EchoBridge._gap（它只用到 cfg["tol_ms"]）。"""
    cfg = {"tol_ms": 100.0}


def load_gt(events_path):
    user = []
    with open(events_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            st = e.get("status")
            # note_off 也必须收：_gap 的 off 侧指标（off_f1 / dur_mae / no_off）
            # 全靠它，只收 note_on 会让 off 指标恒为 0（看起来像模型不会止音）
            if st in ("note_on", "note_off"):
                user.append({"sample": int(e.get("sample", 0)),
                             "note": int(e["note"]),
                             "velocity": int(e.get("velocity", 0)),
                             "on": st == "note_on"})
    return user


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/stageB/prog_audio2/best.pt")
    ap.add_argument("--stats", default="dataset/ardour8/progressions/dataset_stats.json")
    ap.add_argument("--root", default="dataset/ardour8/progressions")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--tail", type=int, default=1,
                    help="1=取排序末尾的片段（更接近 test）")
    ap.add_argument("--rounds", type=int, default=1,
                    help="去噪轮数（默认 1，与线上 echo_bridge 一致）")
    ap.add_argument("--commit", default="pos", choices=["pos", "all"],
                    help="提交口径（默认 pos：只提交正例）")
    ap.add_argument("--hop-ms", type=float, default=0.0,
                    help="特征/事件换算的 hop（0=按 ckpt 契约自适应）")
    ap.add_argument("--init", default="zero",
                    help="去噪初始化：zero（默认，全掩码）| aux（aux 正例当先验）")
    ap.add_argument("--agg-win", type=int, default=0,
                    help="hybrid 解码滑窗帧数（>0 开启聚合先验重打分；0=关闭）")
    ap.add_argument("--on-rel", type=float, default=0.6,
                    help="onset 回溯吸附：上升沿回溯到 p>=thr*on_rel（0=关闭；"
                         "0.6=2026-10-24 定的复述协议，与 echo_bridge 一致）")
    ap.add_argument("--off-rel", type=float, default=0.0,
                    help="off 回溯吸附：下降沿回溯到 p<=thr*off_rel 之后的帧（0=关闭）")
    args = ap.parse_args()

    wavs = sorted(glob.glob(os.path.join(args.root, "**", "out.wav"), recursive=True))
    wavs = [w for w in wavs if os.path.exists(
        os.path.join(os.path.dirname(w), "events.jsonl"))]
    if args.tail:
        wavs = wavs[-args.limit:]
    else:
        wavs = wavs[:args.limit]

    eng = PianoInference(args.ckpt, args.stats, rounds=args.rounds,
                         hop_ms=(args.hop_ms or None),
                         init=(args.init or "zero"), commit=args.commit,
                         agg_win=args.agg_win, on_rel=args.on_rel,
                         off_rel=args.off_rel)
    eng.load()
    print("ckpt=%s  epoch=%s  ready=%s" % (os.path.basename(os.path.dirname(args.ckpt)),
                                           getattr(eng, "epoch", "?"), eng.ready),
          flush=True)

    rows = []
    for i, w in enumerate(wavs, 1):
        pcm, sr = load_wav_mono(w)
        r = eng.infer(pcm, sr)
        if not r.get("ok"):
            print("  %s 推理失败: %s" % (w, r.get("error")), flush=True)
            continue
        gt = load_gt(os.path.join(os.path.dirname(w), "events.jsonl"))
        g = EchoBridge._gap(_Ctx(), r["events"], gt, sr)     # noqa: SLF001
        g["clip"] = os.path.basename(os.path.dirname(w))
        g["frames"] = r.get("frames")
        g["ms"] = r.get("latency_ms")
        rows.append(g)
        print("  [%d/%d] %-26s pred=%3d gt=%3d F1=%.3f Δt=%s vel=%s (%.0fms)" %
              (i, len(wavs), g["clip"][:26], g["pred_notes"], g["gt_notes"],
               g["f1"], g["dt_ms"], g["vel_mae"], g["ms"] or 0), flush=True)

    if not rows:
        print("没有可用结果", flush=True)
        return 1
    def m(k):
        v = [r[k] for r in rows if r[k] is not None]
        return float(np.mean(v)) if v else float("nan")
    print("\n=== 汇总（%d 段）===" % len(rows), flush=True)
    print("on  : F1=%.3f  precision=%.3f  recall=%.3f  Δt=%.1fms  力度MAE=%.1f"
          % (m("f1"), m("precision"), m("recall"), m("dt_ms"), m("vel_mae")),
          flush=True)
    print("off : F1=%.3f  recall=%.3f  时长MAE=%.1fms  no_off=%d/%d"
          % (m("off_f1"), m("off_recall"), m("dur_mae_ms"),
             sum(r.get("no_off", 0) for r in rows),
             sum(r.get("pred_notes", 0) for r in rows)), flush=True)
    print("平均推理 %.0fms/段" % m("ms"), flush=True)
    out = os.path.join(os.path.dirname(args.ckpt), "echo_gap.json")
    keys = ("f1", "precision", "recall", "dt_ms", "vel_mae", "ms",
            "off_f1", "off_recall", "dur_mae_ms", "off_dt_ms")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"ckpt": args.ckpt, "rounds": args.rounds,
                   "commit": args.commit, "init": args.init,
                   "rows": rows, "mean": {k: m(k) for k in keys}},
                  f, ensure_ascii=False, indent=2)
    print("写入 %s" % out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
