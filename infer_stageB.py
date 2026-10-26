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
from echo_metrics import MetricAccumulator, format_metrics
from model import build_model

VEL_BUCKETS = 32
NOTE_MIN = 21


# ----------------------------------------------------------------------------
# 迭代去噪
# ----------------------------------------------------------------------------
def window_aggregate(prob, win):
    """滑窗时间聚合先验（移植自 py-asio-sse 的同名实现，2026-10-24 对照实验）。

    prob: [T,N] 概率；返回 [T,N]，每帧用其附近 win 帧内的键级平均概率做
    归一化先验（窗口内最强的键=1）。note 头逐帧判断对弱音/衰减帧不可靠，
    但「这个键在窗口内是否真的在响」的聚合信息极可靠——把它乘回逐帧概率，
    边界会被吸附向能量集中处（对方 Δt 6.1ms 的来源）。cumsum 实现 O(T)。
    """
    T, N = prob.shape
    if win <= 0 or win >= T:
        agg = prob.mean(axis=0, keepdims=True)
        return agg / np.maximum(agg.max(), 1e-9)
    half = max(1, win // 2)
    cs = np.cumsum(np.vstack([np.zeros((1, N), np.float64),
                              prob.astype(np.float64)]), axis=0)
    lo = np.clip(np.arange(T) - half, 0, T)
    hi = np.clip(np.arange(T) + half + 1, 0, T)
    agg = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
    return agg / np.maximum(agg.max(axis=1, keepdims=True), 1e-9)


@torch.no_grad()
def denoise(model, audio, T, rounds=1, thr_note=0.5, thr_onset=0.5,
            thr_pedal=0.5, temperature=1.0, B=1, init="zero", thr_init=0.5,
            commit="pos", aux_boost=2.0, agg_win=0, return_prob=False,
            return_close=False):
    """返回 (note, onset, dur, velocity, pedal) 帧张量 [B,T,*]（全部已解除掩码）。

    dur 是 log1p 域的时长预测（连续值，不阈值化）：note_off 时刻由
    frames_to_events 按 onset + exp(dur) 派生。下降沿正样本率 ~0.02%，
    逐帧 BCE 永远不开火（实测概率 max 0.23），必须走时长回归。

    commit（提交口径）——2026-10-24 实测，这是复述「不管输入都吐同一串音」
    的根因所在：
      "pos"（默认）每轮只把 p>thr 的**正例**定下来，负例永远留在掩码里，
             最后才按 0 补。训练课程里被掩格的习惯是「看可见邻居」，一旦
             把阈值化的 0 写进可见上下文，模型立刻以"这里静音"为准、把
             后面的音符也判成静音，形成死亡螺旋。
      "all" 旧口径：按 |p-0.5| 排序提交 0/1。负例天然更"自信"
             （p≈0.02 → |p-0.5|≈0.48，音符 p 常在 0.6~0.8），所以几千个
             0 永远排在前面先被写死。
    实测（最小 7 音集 11 段探针 / music_c2 三段 test）：
      单次前向 pos rounds=1  帧F1 0.985 / 0.746   ← 现默认
      pos 迭代 rounds=6      帧F1 0.986 / 0.303
      all 迭代 rounds=6      帧F1 0.217 / 0.037（且各段输出收敛到同一串音）

    rounds 默认 1：rounds>1 会在"已确定的音符"上继续前向、继续加正例，
    真实数据上反而过触发（0.303 < 0.746）。需要多轮时显式给 rounds。

    init="aux"：用 aux 头（音频 -> 哪些键在响）的**正例**给 note logit 加
    aux_boost 的先验，不再把 aux 的 0/1 灌成可见 MIDI。旧实现把 aux 结果
    写进 note/onset/vel 并解掩，可见区变成"全 0 + 掩码恰好落在音符位置"
    ——训练分布里不存在的条件，最小集实测 11 段探针输出全空（去重=1）。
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
    prior = None                        # aux 正例的 logit 先验（不占可见上下文）

    if init == "aux" and audio is not None:
        ones = torch.ones(B, T, N, dtype=torch.bool, device=device)
        op = torch.ones(B, T, P, dtype=torch.bool, device=device)
        lg = model(note, onset, vel, pedal,
                   masks={"note": ones, "onset": ones,
                          "vel": ones, "pedal": op}, audio=audio)
        if "aux_note" in lg:
            # 只取 aux 的**正例**当先验：解掩/写负例都会造出训练分布外的
            # 「可见全 0」条件（旧实现就是这么把输出变成空/恒定的）
            prior = (torch.sigmoid(lg["aux_note"]) > thr_init
                     ).to(note.dtype) * float(aux_boost)

    total = T * N
    for r in range(rounds):
        masks = {"note": m_note, "onset": m_note, "vel": m_note,
                 "pedal": m_pedal}
        logits = model(note, onset, vel, pedal, masks=masks, audio=audio)

        lg_note = logits["note"] / temperature
        if prior is not None:
            lg_note = lg_note + prior
        p_note = torch.sigmoid(lg_note)
        p_on = torch.sigmoid(logits["onset"] / temperature)
        p_ped = torch.sigmoid(logits["pedal"] / temperature)

        # hybrid 解码（2026-10-24 对照实验后引入）：note 概率 × 滑窗聚合先验
        # 再过阈值。thr_note 校准语义不变（thr 仍作用于重打分后的概率）。
        # 只影响判决，不占可见上下文、不加前向轮数。
        pe = p_note
        if agg_win and agg_win > 0:
            agg = window_aggregate(
                p_note[0].detach().cpu().numpy().astype(np.float64),
                int(agg_win))
            pe = p_note * torch.from_numpy(
                agg.astype(np.float32)).to(p_note.device)[None]

        left = int(m_note.sum().item())
        if commit == "pos":
            # 只提交正例：负例永远留在掩码里（可见的 0 会把后续格子闷死）
            cand = (pe > thr_note) & m_note
            n_pos = int(cand.sum().item())
            if n_pos == 0:
                break
            # 每轮提交一部分正例（最后一轮提交干净），别一轮灌满错音
            k = n_pos if r == rounds - 1 else max(
                1, int(np.ceil(n_pos / float(max(1, rounds - r)))))
            conf = pe.masked_fill(~cand, -1.0).view(-1)
            idx = conf.topk(k).indices
        else:
            # 旧口径（对照用）：按 |p-0.5| 提交 0/1，负例会先被写死
            k = left if r == rounds - 1 else min(
                left, max(1, int(round(total / rounds))))
            conf = (p_note - 0.5).abs().masked_fill(~m_note, -1.0).view(-1)
            idx = conf.topk(k).indices

        note.view(-1)[idx] = (pe.view(-1)[idx] > thr_note).to(note.dtype)
        onset.view(-1)[idx] = (p_on.view(-1)[idx] > thr_onset).to(onset.dtype)
        if has_dur:
            dur.view(-1)[idx] = logits["dur"].view(-1)[idx]
        vel_bucket = logits["velocity"].reshape(-1, nv)[idx].argmax(-1)
        vel.view(-1)[idx] = vel_bucket.to(vel.dtype)
        m_note.view(-1)[idx] = False

        # 踏板：未提交的格子保持掩码，按同样的节奏解锁（按置信度）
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
    if return_close:
        # S1 off_from="close" 通道：close 概率取收尾精修前向（完整上下文，
        # 与 dur/vel 同一取法）；模型无 close 头（旧 ckpt）时为 None，
        # 上层据此回退 edge 解码。
        p_close = torch.sigmoid(lg["close"]) if "close" in lg else None
        return note, onset, dur, vel, pedal, p_note, p_close
    if return_prob:
        return note, onset, dur, vel, pedal, p_note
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
                     use_onset=False, smooth=3, min_on=6, min_off=3, dur=None,
                     off_from="edge", p_note=None, on_rel=0.0, max_back=6,
                     off_rel=0.0, p_close=None, thr_close=0.5):
    """note[T,88] onset[T,88] vel[T,88](桶) pedal[T,3] dur[T,88](log1p) -> events

    onset 头目前学不出 per-key 判别（见 README 的 M2 结论），所以默认
    use_onset=False：起音一律由 note 的上升沿决定（这才是可靠的信号）。
    off_from 决定 note_off 从哪来：
      "edge"（默认）note 的下降沿——note 列已过平滑+最短音清理，边界可靠；
             实测 off F1 0.887 vs dur 派生 0.524（最小集 12 探针，thr=0.9）
      "dur"       旧口径：onset + exp(dur)（显式时长头，绕开下降沿稀疏陷阱）
      "close"     S1 off 专用监督头：p_close>thr_close 的首帧 = off（每键
                  每发声段一帧正样本直接监督）。p_close 为 None（旧 ckpt
                  无 close 头）时按 "edge" 处理——调用方负责告警。
                  close 模式下找不到过阈帧的音符不发 off（显式 no_off）。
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

    def add_on(t, k):
        b = int(round(float(vel[t, k])))
        b = max(0, min(vel_buckets - 1, b))
        v = int(round(b * 127.0 / (vel_buckets - 1)))
        add(t, "note_on", note=k + NOTE_MIN, velocity=max(1, v))

    nb = note > 0.5
    if use_onset:
        # 旧路径（onset 头驱动重触发）：逐帧判断，慢但语义完整
        for k in range(N):
            col = nb[:, k].astype(np.int8)
            on = onset[:, k]
            du = dur[:, k] if dur is not None else None
            for t in range(T):
                prev = col[t - 1] if t > 0 else 0
                if col[t] > 0 and (prev < 1 or on[t] > 0.5):
                    add_on(t, k)
                    if du is not None and off_from == "dur":
                        d = float(np.expm1(np.clip(du[t], -10.0, 12.0)))
                        off_t = t + max(1, int(round(d)))
                        if off_t < T:
                            add(off_t, "note_off", note=k + NOTE_MIN)
                elif col[t] == 0 and prev > 0:
                    add(t, "note_off", note=k + NOTE_MIN)
    else:
        # 向量化路径（默认）：所有键的升降沿一次求出来（每段 88×T 的 python
        # 逐帧循环是推理 137ms/段的主要开销，换成 numpy 边沿后 ~1ms）
        z = np.zeros((1, N), dtype=np.int8)
        d = np.diff(np.vstack([z, nb.astype(np.int8), z]), axis=0)
        st = np.nonzero(d == 1)                   # (t 数组, 键数组)
        en = np.nonzero(d == -1)
        os_ = np.lexsort((st[0], st[1]))          # 按键再按时间分组
        oe_ = np.lexsort((en[0], en[1]))
        ts, ks = st[0][os_], st[1][os_]
        te, ke = en[0][oe_], en[1][oe_]
        if len(ts) != len(te) or not np.array_equal(ks, ke):
            # 清理后每列应 start/end 交替且配平；万一不配平（异常输入）就退快照
            n = min(len(ts), len(te))
            ts, ks, te = ts[:n], ks[:n], te[:n]
        # onset 回溯吸附（迟滞双阈值，2026-10-24 hybrid 解码）：note 判决阈值
        # 很高（如 0.95）时，概率爬坡段被吃掉，上升沿系统性偏晚（Δt ~12ms）。
        # 每个上升沿向前找第一个 p>=thr*on_rel 的帧作为起音；off 与 note 判决
        # 都不动。on_rel<=0 或没给 p_note 时关闭（口径与旧版一致）。
        if (on_rel and on_rel > 0 or off_rel and off_rel > 0) \
                and p_note is not None:
            pn = np.asarray(p_note, np.float64)
            orig_ts = ts.copy()
            back = np.empty(len(ts), np.int64)
            for i in range(len(ts)):
                t, k = int(ts[i]), int(ks[i])
                # on 侧回溯：找第一个 p>=on_rel 的帧（抵消高判决阈值的滞后）
                if on_rel and on_rel > 0:
                    s, lo = t, max(0, t - int(max_back))
                    while s - 1 >= lo and pn[s - 1, k] >= on_rel:
                        s -= 1
                    t = s
                back[i] = t
            ts = back
            # off 侧：实测概率跌落很陡、下降沿本身不滞后；但 note 的 on/off
            # 之前是「同时偏晚」（时长误差互相抵消）。on 提前后把 off 平移
            # 同样的差值（时长守恒），off 的绝对时刻才真正对齐。
            if on_rel and on_rel > 0:
                te = np.maximum(te - (orig_ts - back), ts + 1)
            elif off_rel and off_rel > 0:
                # 显式 off 回溯（备用口径）：下降沿向前找 p<=off_rel 的帧
                back2 = np.empty(len(te), np.int64)
                for i in range(len(te)):
                    t, k = int(te[i]), int(ke[i])
                    lo = int(back[i]) + 1 if i < len(back) else 1
                    s = t
                    while s - 1 >= lo and pn[s - 1, k] <= off_rel:
                        s -= 1
                    back2[i] = s
                te = back2
        durs = None
        if dur is not None and off_from == "dur":
            # 时长头口径：off = 起音 + exp(dur)（clamp 防异常 logit 的 expm1 溢出）
            durs = np.expm1(np.clip(np.asarray(dur)[ts, ks].astype(np.float64),
                                    -10.0, 12.0))
        off_close = None
        if off_from == "close" and p_close is not None:
            # S1 close 口径：每键每个发声段（note 清理后的连续段 [s,e)）
            # 取 p_close **argmax 一帧**为 off（段内 max < thr_close 则该音
            # 符显式 no_off）。argmax 而非首个过阈帧：close 头对「正在衰减」
            # 整段响应（E18 诊断：过阈帧连片 840 处 vs GT off 7 个，取首帧
            # 会系统性提前 ~120 帧），段内 argmax 定位概率峰 = 结束倒数最
            # 强帧。ts/ks 已按键再按时间排序，逐键段内向量化。
            pcb = np.asarray(p_close)
            nbv = nb.astype(np.int8)
            off_close = np.full(len(ts), -1, np.int64)
            uk, first = np.unique(ks, return_index=True)
            bounds = np.append(first, len(ts))
            for ui_i, ui in enumerate(uk):
                a, b = int(bounds[ui_i]), int(bounds[ui_i + 1])
                col = nbv[:, int(ui)]
                dd = np.diff(np.concatenate([[0], col, [0]]))
                segs = list(zip(np.nonzero(dd == 1)[0],
                                np.nonzero(dd == -1)[0]))
                if not segs:
                    continue
                seg_idx = np.searchsorted(
                    np.array([s for s, _ in segs]), ts[a:b], side="right") - 1
                for i in range(a, b):
                    si = seg_idx[i - a]
                    if si < 0:
                        continue
                    s, e = segs[si]
                    seg_p = pcb[s:e, int(ui)]
                    t_best = s + int(np.argmax(seg_p))
                    if seg_p.max() >= thr_close:
                        off_close[i] = t_best
        for i in range(len(ts)):
            k, t_on = int(ks[i]), int(ts[i])
            add_on(t_on, k)
            if off_close is not None:
                # close 口径：无过阈帧 = 该音符显式 no_off（验收信号直接反映
                # close 头开没开火），不回退下降沿
                if off_close[i] >= 0:
                    add(int(off_close[i]), "note_off", note=k + NOTE_MIN)
            elif durs is not None:
                off_t = t_on + max(1, int(round(float(durs[i]))))
                if off_t < T:
                    add(off_t, "note_off", note=k + NOTE_MIN)
            else:
                # 下降沿口径（默认）：note 列已过平滑 + 最短音清理，边界可直接用。
                # 实测 off F1：下降沿 0.887 / dur 派生 0.524（最小集 12 探针，thr=0.9）
                add(int(te[i]), "note_off", note=k + NOTE_MIN)
    # 踏板（延音）上升/下降沿（向量化）
    sus = (pedal[:, 0] > 0.5).astype(np.int8)
    dsus = np.diff(np.concatenate([[0], sus, [0]]))
    for t in np.nonzero(dsus == 1)[0]:
        add(int(t), "cc", controller=64, value=127)
    for t in np.nonzero(dsus == -1)[0]:
        add(int(t), "cc", controller=64, value=0)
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
        init="zero", thr_init=0.5, onset_from_note=True, min_on=6, min_off=3,
        commit="pos"):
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
                                     init=init, thr_init=thr_init,
                                     commit=commit))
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
    ap.add_argument("--rounds", type=int, default=1,
                    help="去噪轮数（默认 1=单次全掩前向；>1 会在已定音符上继续"
                         "加正例，真实数据实测反而过触发）")
    ap.add_argument("--commit", default="pos", choices=["pos", "all"],
                    help="提交口径：pos=只提交正例（默认）；all=旧口径按 |p-0.5| "
                         "提交 0/1（负例先被写死，实测把输出吃掉）")
    ap.add_argument("--thr_note", type=float, default=None,
                    help="note 判决阈值（R16：默认跟随 ckpt['thr_note']——"
                         "train_bridge 在 calib split 上扫出的最优；显式给数字"
                         "才覆盖。旧默认 0.5 是离线旁路，会系统性偏差，已废除）")
    ap.add_argument("--init", default="zero", choices=["zero", "aux"],
                    help="初始 MIDI：zero=全掩码（默认）；aux=用音频辅助头"
                         "正例给 note logit 加先验（不再写死可见 MIDI）")
    ap.add_argument("--thr_init", type=float, default=0.5,
                    help="init=aux 时 aux 头的正例阈值")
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
    # R16 阈值旁路封堵：CLI 默认跟随 ckpt["thr_note"]（与 PianoInference/
    # echo_bridge 同口径），显式 --thr_note 才覆盖——离线自评不再绕过校准
    thr_note = args.thr_note
    if thr_note is None:
        thr_note = float(ck.get("thr_note") or 0.5)
        print("[thr] 未显式给 --thr_note：跟随 ckpt['thr_note']=%.3f%s"
              % (thr_note, "" if ck.get("thr_note")
                 else "（ckpt 没记录，回退 0.5——建议用新链路重训）"), flush=True)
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
                       thr_note=thr_note, hop_ms=hop_ms, save_midi=save,
                       init=args.init, thr_init=args.thr_init,
                       onset_from_note=args.onset_from_note,
                       min_on=args.min_on, min_off=args.min_off,
                       commit=args.commit)
        print(format_metrics(m, tag="音频条件 + 去噪（%d 轮, commit=%s）"
                             % (args.rounds, args.commit)), flush=True)
        if names:
            print("已写 %d 个 .mid 到 %s" % (len(names), save), flush=True)

    m2, _ = run(model, loader, args.device, args.rounds, use_audio=False,
                thr_note=thr_note, hop_ms=hop_ms, save_midi=None)
    print(format_metrics(m2, tag="不给音频（对照，应明显更差）"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
