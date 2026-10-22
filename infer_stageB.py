# -*- coding: utf-8 -*-
"""
infer_stageB.py -- 阶段 B 的推理：音频 -> 迭代去噪 -> MIDI（PianoSoundLLM.md §6）

链路（和训练分布对齐）：
  音频特征(mel+cqt) -> 初始 MIDI 全 [MASK] -> N 轮：
      模型预测所有被掩位置 -> 保留置信度最高的若干位置（写回数值，解除掩码）
      -> 其余继续 [MASK] -> 直到全部解除
  -> 从帧张量还原 MIDI 事件（上升沿=note_on，下降沿=note_off，踏板 CC64）
  -> 写 .mid + 与 ground truth 比对出指标

指标口径与训练 eval 一致（note F1 / onset 事件 F1 / velocity MAE / pedal F1），
另外跑一遍「不给音频」的同流程，两者差 = 推理侧的条件依赖（防忽略的直接检验）。

用法：
  H:\\Python\\Python310\\python.exe infer_stageB.py \
      --ckpt runs/stageB/prog/best.pt --root runs/probe_prog60 --split test \
      --rounds 6 --save-midi out_midi
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dataset_torch import PianoDataset, collate
from metrics_stageA import MetricAccumulator, format_metrics
from model import build_model

VEL_BUCKETS = 32
NOTE_MIN = 21


# ----------------------------------------------------------------------------
# 迭代去噪
# ----------------------------------------------------------------------------
@torch.no_grad()
def denoise(model, audio, T, rounds=6, thr_note=0.5, thr_onset=0.5,
            thr_pedal=0.5, temperature=1.0, B=1, init="zero", thr_init=0.5):
    """返回 (note, onset, dur, velocity, pedal) 帧张量 [B,T,*]（全部已解除掩码）。

    dur 是 log1p 域的时长预测（连续值，不阈值化）：note_off 时刻由
    frames_to_events 按 onset + exp(dur) 派生。下降沿正样本率 ~0.02%，
    逐帧 BCE 永远不开火（实测概率 max 0.23），必须走时长回归。
    """
    model.eval()
    device = next(model.parameters()).device
    if audio is not None:
        B, T = audio.shape[:2]
    N, P = model.n_notes, model.n_pedal
    nv = model.n_vel
    has_dur = hasattr(model, "dur_head")     # 旧 ckpt 没有 dur 头：dur 走 None

    note = torch.zeros(B, T, N, device=device)
    onset = torch.zeros(B, T, N, device=device)
    dur = torch.zeros(B, T, N, device=device) if has_dur else None
    vel = torch.zeros(B, T, N, device=device)
    pedal = torch.zeros(B, T, P, device=device)
    m_note = torch.ones(B, T, N, dtype=torch.bool, device=device)
    m_pedal = torch.ones(B, T, P, dtype=torch.bool, device=device)
    seeded = None                       # aux 初始填充的格子（收尾要复议）

    if init == "aux" and audio is not None:
        ones = torch.ones(B, T, N, dtype=torch.bool, device=device)
        op = torch.ones(B, T, P, dtype=torch.bool, device=device)
        lg = model(note, onset, vel, pedal,
                   masks={"note": ones, "onset": ones,
                          "vel": ones, "pedal": op}, audio=audio)
        if "aux_note" in lg:
            p = torch.sigmoid(lg["aux_note"])
            fill = p > thr_init
            note = fill.to(note.dtype)
            onset = fill.to(onset.dtype)      # 粗预测当作"帧内起音"
            seeded = fill                     # 收尾复议用
            m_note = ~fill

    total = T * N
    for r in range(rounds):
        masks = {"note": m_note, "onset": m_note, "vel": m_note,
                 "pedal": m_pedal}
        logits = model(note, onset, vel, pedal, masks=masks, audio=audio)

        p_note = torch.sigmoid(logits["note"] / temperature)
        p_on = torch.sigmoid(logits["onset"] / temperature)
        p_ped = torch.sigmoid(logits["pedal"] / temperature)

        # 本轮解锁多少：平均分摊，最后一轮把剩余的解锁光
        left = int(m_note.sum().item())
        k = left if r == rounds - 1 else min(left, max(1, int(round(total / rounds))))
        conf = (p_note - 0.5).abs().masked_fill(~m_note, -1.0).view(-1)
        idx = conf.topk(k).indices

        note.view(-1)[idx] = (p_note.view(-1)[idx] > thr_note).to(note.dtype)
        onset.view(-1)[idx] = (p_on.view(-1)[idx] > thr_onset).to(onset.dtype)
        if has_dur:
            dur.view(-1)[idx] = logits["dur"].view(-1)[idx]
        vel_bucket = logits["velocity"].reshape(-1, nv)[idx].argmax(-1)
        vel.view(-1)[idx] = vel_bucket.to(vel.dtype)
        m_note.view(-1)[idx] = False

        # 踏板：按同样的节奏解锁（按置信度）
        left_p = int(m_pedal.sum().item())
        if left_p > 0:
            kp = left_p if r == rounds - 1 else min(
                left_p, max(1, int(round(T * P / rounds))))
            conf_p = (p_ped - 0.5).abs().masked_fill(~m_pedal, -1.0).view(-1)
            ip = conf_p.topk(kp).indices
            pedal.view(-1)[ip] = (p_ped.view(-1)[ip] > thr_pedal).to(pedal.dtype)
            m_pedal.view(-1)[ip] = False

    # 一致性后处理：onset 必须落在 note=1 的位置
    onset = onset * note

    # aux 种子复议：把 aux 初始填充的格子重新 mask 掉再前向一次，模型有权
    # 把它推翻（旧协议种子锁死，aux 过触发的错误一路直达输出）。条件
    # 「这些格子遮蔽、其余可见」与训练分布一致（mask 课程覆盖）。
    if seeded is not None and bool(seeded.any()):
        lg = model(note, onset, vel, pedal,
                   masks={"note": seeded, "onset": seeded,
                          "vel": seeded, "pedal": m_pedal}, audio=audio)
        rev = (torch.sigmoid(lg["note"]) > thr_note).to(note.dtype)
        note = torch.where(seeded, rev, note)
        onset = onset * note

    # 收尾精修：MIDI 已全部确定，再前向一次取力度与时长（此时模型看到的是
    # 完整上下文，否则初始 MIDI 填进来的格子力度会停在 0）
    none_note = torch.zeros(B, T, N, dtype=torch.bool, device=device)
    none_ped = torch.zeros(B, T, P, dtype=torch.bool, device=device)
    lg = model(note, onset, vel, pedal,
               masks={"note": none_note, "onset": none_note,
                      "vel": none_note, "pedal": none_ped}, audio=audio)
    vel = lg["velocity"].argmax(-1).to(vel.dtype)
    if has_dur and "dur" in lg:
        dur = lg["dur"]
    return note, onset, dur, vel, pedal


# ----------------------------------------------------------------------------
# 帧张量 -> MIDI 事件
# ----------------------------------------------------------------------------
def smooth_note(note, k=3):
    """沿时间做多数表决，去掉单帧抖动（note: [T,88] bool）。"""
    if k <= 1 or note.shape[0] < k:
        return note
    pad = k // 2
    x = np.pad(note.astype(np.float32), ((pad, pad), (0, 0)))
    acc = np.zeros_like(note, dtype=np.float32)
    for i in range(k):
        acc += x[i:i + note.shape[0]]
    return acc > (k / 2.0)


def clean_note(note, min_on=6, min_off=3):
    """去掉过短的按键（<min_on 帧=30ms）和过短的断音（<min_off 帧），
    否则单帧抖动会被当成大量假起音（实测 2.3 万事件 vs 真值 340）。"""
    T, N = note.shape
    out = note.copy()
    for k in range(N):
        col = out[:, k].astype(np.int8)
        # 补短空隙
        if min_off > 1:
            d = np.diff(np.concatenate([[0], col, [0]]))
            starts = np.where(d == 1)[0]
            ends = np.where(d == -1)[0]
            for i in range(len(starts) - 1):
                if starts[i + 1] - ends[i] < min_off:
                    col[ends[i]:starts[i + 1]] = 1
        # 去短音符
        d = np.diff(np.concatenate([[0], col, [0]]))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        for s, e in zip(starts, ends):
            if e - s < min_on:
                col[s:e] = 0
        out[:, k] = col > 0
    return out


def frames_to_events(note, onset, vel, pedal, hop_ms=5.0, vel_buckets=VEL_BUCKETS,
                     use_onset=False, smooth=3, min_on=6, min_off=3, dur=None):
    """note[T,88] onset[T,88] vel[T,88](桶) pedal[T,3] dur[T,88](log1p) -> events

    onset 头目前学不出 per-key 判别（见 README 的 M2 结论），所以默认
    use_onset=False：起音一律由 note 的上升沿决定（这才是可靠的信号）。
    dur 给了就按「onset + exp(dur)」派生出 note_off 时刻（显式时长建模，
    绕开下降沿稀疏陷阱）；没有 dur 的旧 ckpt 退回 note 下降沿。
    先做多数表决去抖 + 最短音符/最短空格清理，否则假起音会爆量。
    """
    if smooth and smooth > 1:
        note = smooth_note(note, smooth)
    note = clean_note(note, min_on=min_on, min_off=min_off)
    T, N = note.shape
    evs = []

    def add(t, status, **kw):
        sample = int(round(t * hop_ms / 1000.0 * 48000))
        rec = {"sample": sample, "t_sec": round(t * hop_ms / 1000.0, 4),
               "b0": 0, "b1": 0, "b2": 0, "status": status, "channel": 0}
        rec.update(kw)
        evs.append(rec)

    for k in range(N):
        col = note[:, k]
        on = onset[:, k]
        du = dur[:, k] if dur is not None else None
        for t in range(T):
            prev = col[t - 1] if t > 0 else 0
            if col[t] > 0.5 and (prev < 0.5 or (use_onset and on[t] > 0.5)):
                b = int(round(float(vel[t, k])))
                b = max(0, min(vel_buckets - 1, b))
                v = int(round(b * 127.0 / (vel_buckets - 1)))
                add(t, "note_on", note=k + NOTE_MIN, velocity=max(1, v))
                if du is not None:
                    # 显式时长：off 时刻 = 起音 + exp(dur)，不依赖 note 下降沿。
                    # clamp 防早期 epoch/异常 logit 的 expm1 溢出
                    d = float(np.expm1(np.clip(du[t], -10.0, 12.0)))
                    off_t = t + max(1, int(round(d)))
                    if off_t < T:
                        add(off_t, "note_off", note=k + NOTE_MIN)
            elif du is None and col[t] < 0.5 and prev > 0.5:
                # 没有 dur（旧 ckpt）：退回 note 下降沿
                add(t, "note_off", note=k + NOTE_MIN)
    # 踏板（延音）上升/下降沿
    sus = pedal[:, 0]
    for t in range(T):
        prev = sus[t - 1] if t > 0 else 0
        if sus[t] > 0.5 and prev <= 0.5:
            add(t, "cc", controller=64, value=127)
        elif sus[t] <= 0.5 and prev > 0.5:
            add(t, "cc", controller=64, value=0)
    evs.sort(key=lambda e: e["sample"])
    return evs


def write_midi(events, path, tempo=120.0, end_sec=None):
    """events -> .mid（pretty_midi）。时间按 5ms 网格换算成秒。

    收尾仍按住的音会补一个 end（用最后事件时间或 end_sec）。
    """
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=0, is_drum=False, name="piano")
    pedal = []
    open_notes = {}
    last_t = 0.0
    for e in events:
        t = e["t_sec"]
        last_t = max(last_t, t)
        if e["status"] == "note_on":
            open_notes[e["note"]] = (t, e.get("velocity", 100))
        elif e["status"] == "note_off":
            on = open_notes.pop(e["note"], None)
            if on is not None:
                start, v = on
                if t > start:
                    inst.notes.append(pretty_midi.Note(
                        velocity=int(max(1, min(127, v))), pitch=int(e["note"]),
                        start=float(start), end=float(t)))
        elif e["status"] == "cc" and e.get("controller") == 64:
            pedal.append((t, e.get("value", 0)))
    tail = float(end_sec if end_sec is not None else last_t + 0.05)
    for pitch, (start, v) in open_notes.items():
        if tail > start:
            inst.notes.append(pretty_midi.Note(
                velocity=int(max(1, min(127, v))), pitch=int(pitch),
                start=float(start), end=float(tail)))
    for t, v in pedal:
        inst.control_changes.append(pretty_midi.ControlChange(
            number=64, value=int(v), time=float(t)))
    pm.instruments.append(inst)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pm.write(path)
    return path


# ----------------------------------------------------------------------------
# 评估
# ----------------------------------------------------------------------------
@torch.no_grad()
def run(model, loader, device, rounds, use_audio=True, thr_note=0.5,
        hop_ms=5.0, save_midi=None, max_items=0, chunk=2000,
        init="zero", thr_init=0.5, onset_from_note=True, min_on=6, min_off=3):
    """逐条推理（长片段按 chunk 切块分别去噪再拼接，避免注意力爆显存）。"""
    acc = MetricAccumulator(hop_ms=hop_ms, thr=0.5)
    n = 0
    names = []
    for batch in loader:
        B = int(batch["note"].shape[0])
        for b in range(B):
            real = int(batch["pad_mask"][b].sum().item())
            if real <= 0:
                continue
            dev_gt = {
                "note": batch["note"][b:b + 1, :real].to(device).float(),
                "onset": batch["onset"][b:b + 1, :real].to(device).float(),
                "velocity": batch["velocity"][b:b + 1, :real].to(device).float(),
                "pedal": batch["pedal"][b:b + 1, :real].to(device).float(),
            }
            audio_full = (batch["audio"][b:b + 1, :real].to(device).float()
                          if use_audio else None)
            parts = []
            t0 = 0
            while t0 < real:
                t1 = min(real, t0 + chunk)
                a = audio_full[:, t0:t1] if audio_full is not None else None
                parts.append(denoise(model, a, t1 - t0, rounds=rounds,
                                     thr_note=thr_note, B=1,
                                     init=init, thr_init=thr_init))
                t0 = t1
            note = torch.cat([p[0] for p in parts], dim=1)
            onset = torch.cat([p[1] for p in parts], dim=1)
            dur = (torch.cat([p[2] for p in parts], dim=1)
                   if parts[0][2] is not None else None)
            vel = torch.cat([p[3] for p in parts], dim=1)
            pedal = torch.cat([p[4] for p in parts], dim=1)

            # 指标与 .mid 用同一份「清理后」的 note：多数表决去抖 + 最短音符过滤
            ns = clean_note(smooth_note(note[0].cpu().numpy() > 0.5, 3),
                            min_on, min_off)
            note_eval = torch.from_numpy(ns.astype(np.float32)).to(device)[None]
            if onset_from_note:
                # 起音按「实际写进 MIDI 的」note 上升沿算
                on = np.zeros_like(ns)
                on[1:] = ns[1:] & ~ns[:-1]
                onset_eval = torch.from_numpy(on.astype(np.float32)).to(device)[None]
            else:
                onset_eval = onset
            logits = {"note": torch.logit(note_eval.clamp(1e-4, 1 - 1e-4)),
                      "onset": torch.logit(onset_eval.clamp(1e-4, 1 - 1e-4)),
                      "velocity": torch.nn.functional.one_hot(
                          vel.long().clamp(0, model.n_vel - 1),
                          model.n_vel).float(),
                      "pedal": torch.logit(pedal.clamp(1e-4, 1 - 1e-4))}
            # 推理没有"被掩位置"，就是整段转写 -> 全部位置都算
            allm = {"note": torch.ones_like(note, dtype=torch.bool),
                    "onset": torch.ones_like(onset, dtype=torch.bool),
                    "vel": torch.ones_like(onset, dtype=torch.bool),
                    "pedal": torch.ones_like(pedal, dtype=torch.bool)}
            acc.update(logits, dev_gt, allm,
                       torch.ones(1, real, device=device))

            if save_midi:
                evs = frames_to_events(ns, onset[0].cpu().numpy() > 0.5,
                                       vel[0].cpu().numpy(),
                                       pedal[0].cpu().numpy(), hop_ms=hop_ms,
                                       smooth=0, min_on=1, min_off=1,
                                       dur=dur[0].cpu().numpy() if dur is not None else None)
                name = "item_%03d" % n
                write_midi(evs, os.path.join(save_midi, name + ".mid"),
                           end_sec=real * hop_ms / 1000.0)
                names.append(name)
            n += 1
            if max_items and n >= max_items:
                return acc.compute(), names
    return acc.compute(), names


def load_ckpt(path, device, stats_path=None, strict=True):
    """读 ckpt + 校验契约（架构/阶段/统计口径）+ 建模型。

    校验不通过默认直接报错（离线评估也走同一道闸）；
    只是想看看结构时可以 strict=False。
    """
    from ckpt_meta import verify
    ck = torch.load(path, map_location="cpu", weights_only=False)
    compat = verify(ck, stats_path=stats_path, expect_stage="B")
    if strict and not compat["ok"]:
        raise ValueError("ckpt 与当前代码/数据不兼容：\n  - "
                         + "\n  - ".join(compat["errors"]))
    for w in compat["warnings"]:
        print("[ckpt] 注意: %s" % w, flush=True)
    cfg = ck.get("model_cfg") or {}
    model = build_model(ck.get("preset", "mid"), **cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ck["_compat"] = compat
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="runs/probe_prog60")
    ap.add_argument("--split", default="test")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--thr_note", type=float, default=0.5)
    ap.add_argument("--init", default="aux", choices=["zero", "aux"],
                    help="初始 MIDI：zero=全掩码；aux=用音频辅助头粗预测（§6）")
    ap.add_argument("--thr_init", type=float, default=0.5)
    ap.add_argument("--min_on", type=int, default=6,
                    help="最短音符帧数（5ms/帧，6=30ms），用于去抖")
    ap.add_argument("--min_off", type=int, default=3, help="最短断音帧数")
    ap.add_argument("--no-onset-from-note", dest="onset_from_note",
                    action="store_false", default=True,
                    help="指标用 onset 头原值（默认按 note 上升沿算，与写的 .mid 一致）")
    ap.add_argument("--window_sec", type=float, default=0.0)
    ap.add_argument("--hop_sec", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--save-midi", default=None, help="把生成的 .mid 写到这个目录")
    ap.add_argument("--no-audio", action="store_true", help="只跑无音频对照")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root = args.root if os.path.isabs(args.root) else os.path.join(HERE, args.root)
    model, ck = load_ckpt(args.ckpt if os.path.isabs(args.ckpt)
                          else os.path.join(HERE, args.ckpt), args.device)
    tr = ck.get("args") or {}
    hop_ms = (ck.get("data") or {}).get("hop_ms", 5.0)
    ds = PianoDataset(root, split=args.split, window_sec=args.window_sec,
                      hop_sec=args.hop_sec, hop_ms=hop_ms)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch,
                                         shuffle=False, collate_fn=collate)
    print("ckpt=%s ep=%s  preset=%s  split=%s items=%d rounds=%d"
          % (args.ckpt, ck.get("epoch"), ck.get("preset"), args.split,
             len(ds), args.rounds), flush=True)
    if len(ds) == 0:
        return 1

    save = None
    if args.save_midi:
        save = args.save_midi if os.path.isabs(args.save_midi) \
            else os.path.join(HERE, args.save_midi)
        os.makedirs(save, exist_ok=True)

    if not args.no_audio:
        m, names = run(model, loader, args.device, args.rounds, use_audio=True,
                       thr_note=args.thr_note, hop_ms=hop_ms, save_midi=save,
                       init=args.init, thr_init=args.thr_init,
                       onset_from_note=args.onset_from_note,
                       min_on=args.min_on, min_off=args.min_off)
        print(format_metrics(m, tag="音频条件 + 迭代去噪（%d 轮）" % args.rounds),
              flush=True)
        if names:
            print("已写 %d 个 .mid 到 %s" % (len(names), save), flush=True)

    m2, _ = run(model, loader, args.device, args.rounds, use_audio=False,
                thr_note=args.thr_note, hop_ms=hop_ms, save_midi=None)
    print(format_metrics(m2, tag="不给音频（对照，应明显更差）"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
