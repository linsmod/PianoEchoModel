# -*- coding: utf-8 -*-
"""_diag_fix.py -- 推理协议对照：哪个环节把输出吃掉（临时脚本）

协议：
  P0 单次前向（全掩，一次判完）
  P1 现行 denoise（6 轮，按 |p-0.5| 逐个提交 0/1）
  P2 只提交正例（每轮只把 p>0.5 的格子定下来，0 一律留在掩码里，最后补 0）
  P3 init=aux + 6 轮（页面默认）

输出：帧级 F1、事件数、11 个探针的输出序列去重数（=1 表示完全不看输入）

用法：
  H:\\Python\\Python310\\python.exe _diag_fix.py runs/bridge/scale7_b1/best.pt
"""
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

NOTE_MIN = 21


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


def single_pass(model, audio, T, dev):
    ones = torch.ones(1, T, 88, dtype=torch.bool, device=dev)
    onep = torch.ones(1, T, 3, dtype=torch.bool, device=dev)
    z = torch.zeros(1, T, 88, device=dev)
    with torch.no_grad():
        lg = model(z, z, z, torch.zeros(1, T, 3, device=dev),
                   masks={"note": ones, "onset": ones, "vel": ones,
                          "pedal": onep}, audio=audio)
    return (torch.sigmoid(lg["note"])[0].cpu().numpy() > 0.5).astype(np.float32)


@torch.no_grad()
def pos_only(model, audio, T, rounds, dev, thr=0.5):
    """只提交正例：负例永远留在掩码里（避免「可见的 0」把后续格子闷死）。"""
    N = 88
    note = torch.zeros(1, T, N, device=dev)
    onset = torch.zeros(1, T, N, device=dev)
    vel = torch.zeros(1, T, N, device=dev)
    pedal = torch.zeros(1, T, 3, device=dev)
    m = torch.ones(1, T, N, dtype=torch.bool, device=dev)
    mp = torch.ones(1, T, 3, dtype=torch.bool, device=dev)
    for r in range(rounds):
        lg = model(note, onset, vel, pedal,
                   masks={"note": m, "onset": m, "vel": m, "pedal": mp},
                   audio=audio)
        p = torch.sigmoid(lg["note"])
        hit = (p > thr) & m
        if not bool(hit.any()):
            break
        # 置信度高于阈值、且相对确定的优先（topk 一半，避免一轮灌满错音）
        conf = (p - thr).masked_fill(~hit, -1.0).view(-1)
        k = int(hit.sum().item())
        if r < rounds - 1:
            k = max(1, k // 2)
        idx = conf.topk(k).indices
        note.view(-1)[idx] = 1.0
        onset.view(-1)[idx] = (torch.sigmoid(lg["onset"]).view(-1)[idx] > thr).to(note.dtype)
        vel.view(-1)[idx] = lg["velocity"].reshape(-1, model.n_vel)[idx].argmax(-1).to(vel.dtype)
        m.view(-1)[idx] = False
        lp = int(mp.sum())
        if lp:
            pp = torch.sigmoid(lg["pedal"]).masked_fill(~mp, 0.5).view(-1)
            kp = max(1, lp // (rounds - r))
            ip = pp.topk(kp).indices
            pedal.view(-1)[ip] = (torch.sigmoid(lg["pedal"]).view(-1)[ip] > thr).to(pedal.dtype)
            mp.view(-1)[ip] = False
    return note[0].cpu().numpy()


def seq_of(nb):
    evs = []
    for k in range(88):
        col = nb.astype(np.int8)[:, k]
        d = np.diff(np.concatenate([[0], col, [0]]))
        for s in np.where(d == 1)[0]:
            evs.append((int(s), k + NOTE_MIN))
    evs.sort()
    return [p for _t, p in evs]


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/bridge/scale7_b1/best.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(ck.get("preset", "mid"), **(ck.get("model_cfg") or {})).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    stp = os.path.join(os.path.dirname(ckpt), "dataset_stats.json")
    with open(stp if os.path.exists(stp) else
              os.path.join("dataset/scale7", "dataset_stats.json"),
              encoding="utf-8") as f:
        stats = json.load(f)
    rd = packio.PackReader(r"F:\packs\scale7.pack")
    probes = [n for n in sorted(rd.segs.keys()) if n.startswith("p")]
    print("ckpt=%s ep=%s  probes=%d" % (ckpt, ck.get("epoch"), len(probes)),
          flush=True)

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
        seqs = []
        for n in probes:
            d = load_seg(rd, n, stats)
            audio = torch.from_numpy(d["audio"])[None].to(dev)
            T = audio.shape[1]
            nb = fn(audio, T)
            nb = clean_note(smooth_note(nb > 0.5, 3), 6, 3)
            _, tp, fp, fn0 = f1(nb.astype(np.float32), d["note"].astype(np.float32))
            agg[0] += tp
            agg[1] += fp
            agg[2] += fn0
            seqs.append(tuple(seq_of(nb)))
        f = 2 * agg[0] / max(1e-9, 2 * agg[0] + agg[1] + agg[2])
        uniq = len(set(seqs))
        nev = [len(s) for s in seqs]
        print("  %-14s F1=%.3f  输出序列去重=%d/%d  事件数 min/med/max=%d/%d/%d"
              % (pname, f, uniq, len(probes), min(nev), int(np.median(nev)),
                 max(nev)), flush=True)
        if uniq == 1:
            print("    !! 全部输入输出完全相同：%s" % (list(seqs[0])[:12],),
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
