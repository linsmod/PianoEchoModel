# -*- coding: utf-8 -*-
"""_diag_real2.py -- 真实模型（music_c2）上的推理协议对照（临时脚本，分块省时间）"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import packio
from infer_stageB import clean_note, denoise, smooth_note
from model import build_model
from _diag_fix import pos_only, single_pass


def f1(p, g):
    p = p > 0.5
    g = g > 0.5
    tp = float((p & g).sum())
    fp = float((p & ~g).sum())
    fn = float((~p & g).sum())
    return 2 * tp / max(1e-9, 2 * tp + fp + fn), tp, fp, fn


def load_seg(rd, name, stats):
    a = rd.arrays(name)
    mel = a["mel_in"].astype(np.float32)
    cqt_raw = a["cqt_in"].astype(np.float32)
    mel = (mel - np.asarray(stats["mel_in_mean"], np.float32)) / \
          (np.asarray(stats["mel_in_std"], np.float32) + 1e-6)
    cqt = (cqt_raw - np.asarray(stats["cqt_in_mean"], np.float32)) / \
          (np.asarray(stats["cqt_in_std"], np.float32) + 1e-6)
    flux = np.maximum(np.diff(cqt_raw, axis=0, prepend=cqt_raw[:1]), 0.0) / 20.0
    return {"audio": np.concatenate([mel, cqt, flux], 1).astype(np.float32),
            "note": a["note"]}


def seq_of(nb):
    evs = []
    for k in range(88):
        col = nb.astype(np.int8)[:, k]
        d = np.diff(np.concatenate([[0], col, [0]]))
        for s in np.where(d == 1)[0]:
            evs.append((int(s), k + 21))
    evs.sort()
    return [p for _t, p in evs]


def run(model, audio, T, fn, chunk, dev):
    outs = []
    for t0 in range(0, T, chunk):
        outs.append(fn(audio[:, t0:t0 + chunk], audio[:, t0:t0 + chunk].shape[1]))
    return np.concatenate(outs, axis=0) if outs[0].ndim == 2 else np.concatenate(outs)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/bridge/music_c2/best.pt"
    nseg = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(ck.get("preset", "mid"), **(ck.get("model_cfg") or {})).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    rd = packio.PackReader(r"F:\packs\music_composed.pack")
    names = sorted(rd.segs.keys())
    picks = names[int(round(len(names) * 0.95)):][:nseg]
    stp = os.path.join(os.path.dirname(ckpt), "dataset_stats.json")
    with open(stp, encoding="utf-8") as f:
        stats = json.load(f)
    chunk, lim = 512, 512 * 12
    print("ckpt=%s 段=%s 每段前 %d 帧" % (ckpt, picks, lim), flush=True)
    def _dn(a, T, rounds, commit, init="zero"):
        return (denoise(model, a, T, rounds=rounds, commit=commit, init=init,
                        B=1)[0][0].cpu().numpy() > 0.5).astype(np.float32)

    protos = {
        "P0 单次前向(参考)": lambda a, T: single_pass(model, a, T, dev),
        "P1 旧: all x6": lambda a, T: _dn(a, T, 6, "all"),
        "P2 新默认: pos x1": lambda a, T: _dn(a, T, 1, "pos"),
        "P3 pos x6": lambda a, T: _dn(a, T, 6, "pos"),
        "P4 aux + pos x1": lambda a, T: _dn(a, T, 1, "pos", init="aux"),
    }
    for pname, fn in protos.items():
        agg = [0.0, 0.0, 0.0]
        msgs = []
        for nm in picks:
            d = load_seg(rd, nm, stats)
            audio = torch.from_numpy(d["audio"])[:, :lim][None].to(dev)
            T = audio.shape[1]
            nb = run(model, audio, T, fn, chunk, dev)
            nb = clean_note(smooth_note(nb > 0.5, 3), 6, 3)
            _, tp, fp, fn0 = f1(nb.astype(np.float32), d["note"][:T].astype(np.float32))
            agg[0] += tp
            agg[1] += fp
            agg[2] += fn0
            msgs.append("pred %3d 事件 前6=%s" % (len(seq_of(nb)), seq_of(nb)[:6]))
        print("  %-14s 帧F1=%.3f | %s"
              % (pname, 2 * agg[0] / max(1e-9, 2 * agg[0] + agg[1] + agg[2]),
                 "  |  ".join(msgs)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
