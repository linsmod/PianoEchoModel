# -*- coding: utf-8 -*-
"""_dbg_two_path.py -- 同一段，pack 特征 vs 真音频(PianoInference) 两条路径对比（临时）"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import packio
from infer_stageB import clean_note, denoise, frames_to_events, smooth_note
from inference import PianoInference

NAME = sys.argv[1] if len(sys.argv) > 1 else "p00_asc"
CKPT = sys.argv[2] if len(sys.argv) > 2 else "runs/bridge/scale7b_b1/best.pt"
PACK = r"F:\packs\scale7b.pack"
ROOT = "dataset/scale7b"


def load_pack_seg(rd, name, stats):
    a = rd.arrays(name)
    mel = a["mel_in"].astype(np.float32)
    cqt_raw = a["cqt_in"].astype(np.float32)
    mel = (mel - np.asarray(stats["mel_in_mean"], np.float32)) / \
          (np.asarray(stats["mel_in_std"], np.float32) + 1e-6)
    cqt = (cqt_raw - np.asarray(stats["cqt_in_mean"], np.float32)) / \
          (np.asarray(stats["cqt_in_std"], np.float32) + 1e-6)
    flux = np.maximum(np.diff(cqt_raw, axis=0, prepend=cqt_raw[:1]), 0.0) / 20.0
    return np.concatenate([mel, cqt, flux], 1).astype(np.float32), a["note"]


def evbrief(evs, hop=6.0):
    return ["%s@%.0fms:%d" % ("on" if e["status"] == "note_on" else "off",
                              e["t_sec"] * 1000, e["note"])
            for e in evs if e["status"] in ("note_on", "note_off")]


def main():
    eng = PianoInference(CKPT, os.path.join(ROOT, "dataset_stats.json"),
                         rounds=1, commit="pos")
    eng.load()
    with open(os.path.join(os.path.dirname(CKPT), "dataset_stats.json"),
              encoding="utf-8") as f:
        stats = json.load(f)
    rd = packio.PackReader(PACK)

    # A) pack 特征 + denoise（训练同口径）
    audio_np, gt_note = load_pack_seg(rd, NAME, stats)
    audio = torch.from_numpy(audio_np)[None].to(eng.device)
    note_a, onset_a, dur_a, vel_a, pedal_a = denoise(
        eng.model, audio, audio.shape[1], rounds=1, init="zero", commit="pos", B=1)
    nb_a = clean_note(smooth_note(note_a[0].cpu().numpy() > 0.5, 3), 6, 3)
    ev_a = frames_to_events(nb_a, onset_a[0].cpu().numpy() > 0.5,
                            vel_a[0].cpu().numpy(), pedal_a[0].cpu().numpy(),
                            hop_ms=6.0, smooth=0, min_on=1, min_off=1,
                            dur=dur_a[0].cpu().numpy())
    # B) 真音频链路
    from audio_feats import load_wav_mono
    pcm, sr = load_wav_mono(os.path.join(ROOT, NAME, "out.wav"))
    r = eng.infer(pcm, sr)
    ev_b = [{"status": e["status"], "t_sec": e["t_sec"], "note": e.get("note")}
            for e in r["events"] if e["status"] in ("note_on", "note_off")]

    print("段=%s  frames: pack路径=%d  推理路径=%d" % (
        NAME, audio.shape[1], r.get("frames")))
    print("GT  :", evbrief(_gt_events(NAME)))
    print("A(pack):", evbrief(ev_a))
    print("B(infer):", evbrief(ev_b))
    # 帧级对比：B 的 note 张量 vs A
    nb_b = None
    print("npreds: A=%d B=%d" % (len(ev_a), len(ev_b)))
    return 0


def _gt_events(name):
    evs = []
    with open(os.path.join(ROOT, name, "events.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                evs.append(json.loads(line))
    return evs


if __name__ == "__main__":
    sys.exit(main())
