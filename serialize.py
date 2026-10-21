# -*- coding: utf-8 -*-
"""
serialize.py -- 把一段录制序列化成训练张量（PianoSoundLLM.md §3 多流 token + §4 音频）

输入（recorder.py 的产物，rec_NNNNNN/ 下）：
  out_with_env.wav   真实环境声（模型「听」的音频输入）
  out.wav            MIDI -> VST 渲染（阶段 C 代理 ground truth，附赠渲染音频特征）
  events.jsonl       与音频对齐的 MIDI 事件（含 sample / status / note / velocity ...）
  meta.json          元信息（sample_rate / block_size / duration_sec ...）

输出 rec_NNNNNN/features.npz：
  note      [T,88] uint8    每键是否按下
  onset     [T,88] uint8    该帧是否新按下（上升沿）
  velocity  [T,88] uint8    力度分桶 {0..31}，仅 onset 帧有效，其余为 0（损失 mask）
  pedal     [T,3]  float32  连续值 [sustain, sostenuto, soft]（CC64/66/67 的 value/127）
  mel_in    [T,128] float32 log-mel（env 音频，模型输入）
  cqt_in    [T,128] float32 log-cqt（env 音频，模型输入）
  mel_out   [T,128] float32 log-mel（render 音频，阶段 C 用）
  cqt_out   [T,128] float32 log-cqt（render 音频，阶段 C 用）
  meta      dict              帧数/采样率/hop_ms/时长

时间网格：默认 5ms/帧（200Hz），T = 音频帧数，MIDI 事件按 sample 落到对应帧。
"""
import json
import os

import numpy as np

from audio_feats import audio_features, load_wav_mono

# MIDI 音域：A0(21) .. C8(108) = 88 键
NOTE_MIN = 21
NOTE_MAX = 108
N_NOTES = NOTE_MAX - NOTE_MIN + 1          # 88
VEL_BUCKETS = 32                           # {0..31}
HOP_MS = 5.0
# 踏板 CC 号：延音 / 选择延音 / 柔音
PED_CC = {64: 0, 66: 1, 67: 2}


def _vel_bucket(v):
    return int(round(min(127, max(0, v)) / 127.0 * (VEL_BUCKETS - 1)))


def midi_to_frames(events, T, hop_samples):
    """把对齐的 MIDI 事件转成 §3 的多流帧张量。"""
    note = np.zeros((T, N_NOTES), dtype=np.uint8)
    onset = np.zeros((T, N_NOTES), dtype=np.uint8)
    velocity = np.zeros((T, N_NOTES), dtype=np.uint8)
    pedal = np.zeros((T, 3), dtype=np.float32)

    # 踏板时间线：每个 (cc) 在出现帧及其之后保持该值（前向填充）
    pedal_ev = []   # (frame, slot, value01)
    held = {}       # note -> (on_frame, bucket)  当前按下的音

    # 事件已按 t_sec 升序（recorder 写入顺序即时间序）；保险起见按 sample 排序
    ev_sorted = sorted(events, key=lambda e: e.get("sample", 0))
    for e in ev_sorted:
        f = int(e.get("sample", 0)) // int(hop_samples)
        if f < 0:
            f = 0
        if f >= T:
            continue
        st = e.get("status")
        if st == "note_on":
            n = e.get("note")
            if n is None or not (NOTE_MIN <= n <= NOTE_MAX):
                continue
            idx = n - NOTE_MIN
            onset[f, idx] = 1
            velocity[f, idx] = _vel_bucket(e.get("velocity", 100))
            held[n] = f            # 记录按下起始帧，抬键/收尾时填区间
        elif st == "note_off":
            n = e.get("note")
            if n is None or not (NOTE_MIN <= n <= NOTE_MAX):
                continue
            idx = n - NOTE_MIN
            on_f = held.pop(n, None)
            if on_f is not None:
                # 从按下帧到抬键帧（不含 f）都标记为按下
                note[on_f:f, idx] = 1
        elif st == "cc":
            cc = e.get("controller")
            slot = PED_CC.get(cc)
            if slot is not None:
                val = e.get("value", 0)
                pedal_ev.append((f, slot, min(1.0, max(0.0, val / 127.0))))

    # 收尾：序列结束时仍按下的音，一直保持到末尾
    for n, on_f in held.items():
        idx = n - NOTE_MIN
        note[on_f:T, idx] = 1

    # 踏板前向填充：按帧顺序应用（同一帧多个事件后者覆盖前者）
    if pedal_ev:
        # 对每个 slot 单独处理
        for slot in range(3):
            cur = 0.0
            # 该 slot 的事件按帧排好
            pe = sorted([(f, v) for (f, s, v) in pedal_ev if s == slot])
            if not pe:
                continue
            # 构造「帧 -> 值」阶梯：遍历所有帧
            pi = 0
            for t in range(T):
                while pi < len(pe) and pe[pi][0] <= t:
                    cur = pe[pi][1]
                    pi += 1
                pedal[t, slot] = cur

    return note, onset, velocity, pedal


def serialize_recording(rec_dir, hop_ms=HOP_MS, n_mels=128, n_cqt=128,
                        force=False):
    """处理单个录制目录，写出 features.npz。已存在且非 force 则跳过。"""
    out_path = os.path.join(rec_dir, "features.npz")
    if os.path.exists(out_path) and not force:
        return out_path

    env_wav = os.path.join(rec_dir, "out_with_env.wav")
    render_wav = os.path.join(rec_dir, "out.wav")
    events_path = os.path.join(rec_dir, "events.jsonl")
    if not os.path.exists(events_path):
        raise FileNotFoundError("缺少 %s" % events_path)
    # 环境音缺失时（如测试集只渲染了 out.wav）退化为用渲染音频作输入
    has_env = os.path.exists(env_wav)
    if has_env:
        env, sr = load_wav_mono(env_wav)
    elif os.path.exists(render_wav):
        env, sr = load_wav_mono(render_wav)
    else:
        raise FileNotFoundError("缺少 %s 与 %s" % (env_wav, render_wav))
    hop_samples = max(1, int(round(sr * hop_ms / 1000.0)))

    # 音频特征（决定帧数 T）。log 幅值存 float16 足够（相对精度 ~1e-3），
    # 体积只有 float32 的一半；这个量级对训练没有可测影响。
    mel_in, cqt_in = audio_features(env, sr, hop_ms=hop_ms,
                                    n_mels=n_mels, n_cqt=n_cqt)
    T = mel_in.shape[0]

    # MIDI 事件
    events = []
    with open(events_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))

    note, onset, velocity, pedal = midi_to_frames(events, T, hop_samples)

    meta = {
        "n_frames": T,
        "sample_rate": int(sr),
        "hop_ms": hop_ms,
        "hop_samples": hop_samples,
        "duration_sec": round(T * hop_ms / 1000.0, 3),
        "n_notes": N_NOTES,
        "vel_buckets": VEL_BUCKETS,
        "n_midi_events": len(events),
        "audio_dtype": "float16",
        # 没有 out_with_env.wav 时，输入音频就是渲染音频 -> mel_out/cqt_out
        # 与 *_in 完全相同，不再重复存（读侧按此标志回退）。
        "audio_out_dup": (not has_env),
    }
    arrays = {
        "note": note, "onset": onset, "velocity": velocity, "pedal": pedal,
        "mel_in": mel_in.astype(np.float16),
        "cqt_in": cqt_in.astype(np.float16),
        "meta": np.array([json.dumps(meta, ensure_ascii=False)]),
    }
    # 只有「环境音与渲染音不同」时才另存渲染侧特征（阶段 C 代理训练用）
    if has_env and os.path.exists(render_wav):
        try:
            render, sr2 = load_wav_mono(render_wav)
            m2, c2 = audio_features(render, sr2, hop_ms=hop_ms,
                                    n_mels=n_mels, n_cqt=n_cqt)
            n = min(T, m2.shape[0])
            mo = np.zeros((T, n_mels), dtype=np.float16)
            co = np.zeros((T, n_cqt), dtype=np.float16)
            mo[:n] = m2[:n].astype(np.float16)
            co[:n] = c2[:n].astype(np.float16)
            arrays["mel_out"] = mo
            arrays["cqt_out"] = co
        except Exception:  # noqa: BLE001
            pass

    # 先写临时文件再原子替换：中途失败不会留下半截 npz
    # 注意：必须传文件对象，否则 np.savez 会按后缀自动补 .npz，os.replace 找不到文件
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, out_path)
    return out_path


def features_of(rec_dir):
    """读回 features.npz，返回 dict（含 meta 解析）。

    mel_out/cqt_out 在 audio_out_dup（没有环境音）时不存在，这里回退为 *_in。
    """
    d = np.load(os.path.join(rec_dir, "features.npz"), allow_pickle=False)
    meta = json.loads(str(d["meta"][0]))
    has_out = "mel_out" in d.files
    return {
        "note": d["note"], "onset": d["onset"], "velocity": d["velocity"],
        "pedal": d["pedal"], "mel_in": d["mel_in"], "cqt_in": d["cqt_in"],
        "mel_out": d["mel_out"] if has_out else d["mel_in"],
        "cqt_out": d["cqt_out"] if has_out else d["cqt_in"],
        "meta": meta,
    }


if __name__ == "__main__":
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else "recordings"
    for name in sorted(os.listdir(base)):
        if name.startswith("rec_"):
            p = serialize_recording(os.path.join(base, name))
            print("serialized", p)
