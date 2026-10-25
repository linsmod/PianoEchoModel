# -*- coding: utf-8 -*-
"""gen_chroma12_dataset.py -- chroma12 轮场景族数据集（CR3 内容定义）

八族段生成（族定义=内容定义 §1.2；计分 F1–F7，F8 踏板只诊断不计分）：
  F1 mono   单音旋律（全音域随机两档：常规时值 + 长音档，含 0.15–1.0s 时值谱）
  F2 chord  2–10 键块状和弦，0–40ms 滚奏偏移；每和弦最低键 2–4s 长持续
            （满足「100% 段含 ≥1 个 ≥2s 音」并拉高全局长音占比）
  F3 sweep  相邻/近邻键 30–80ms 串行扫奏（glissando，跨音区）
  F4 repress 同键二次起音 40–100ms 间隙（颤音/连击）+ 异键 legato 负间隙交叠
  F5 mix    旋律 + 和弦伴奏同时；和弦与旋律力度分层 ≥15
  F6 chaos  多音区随机复音，时值 log 均衡 0.08–4s，间隙含 0/负
  F7 silence 纯静音 + 低电平噪声底段（无 GT 音符；不占事件量下限）
  F8 pedal  sustain（CC64）下演奏（诊断不计分；events 含 CC 但 eval 只读
            note_on/off）

段名 `f<N>m<idx>`（族前缀，split_manifest --by-family 分层切分的依据）；
探针 `p<idx><fam>*` 沿用 p* 恒归 dev_test。段 meta.json 带 `scenario` 族
标签（eval v3 的 rows[*].scenario / per_scenario 消费）。

覆盖下限（CR3 §2.2，验收线=pk_contract.DATASET_MIN 单一来源）：每族
train ≥2000 on 事件、dev_test ≥150 事件且 ≥40 段；音域 36 组合（pitch
class×音区桶）各 ≥150；力度 8 档各 ≥5%；≥2s 长音全局 ≥8%。生成后跑
`--audit` 自检并落 coverage_report.json（审计脚本读契约常量=同源纪律）。

产出（features=False 口径，与 scale 系一致）：dataset/chroma12/<段>/out.wav
events.jsonl meta.json；收尾写 gen_meta.json 溯源（R1）。

用法：
  # 造数（VST 渲染；--dry-run 只落 events/meta 不渲染，快速结构自检）
  H:\\Python\\Python310\\python.exe gen_chroma12_dataset.py --out dataset/chroma12 --workers 20
  # 切分（按族分层：每族 dev_test ≥40 段）
  H:\\Python\\Python310\\python.exe split_manifest.py --root dataset/chroma12 --by-family
  # 覆盖审计（DATASET_MIN 验收线；过线才允许 pack/登记）
  H:\\Python\\Python310\\python.exe gen_chroma12_dataset.py --audit --root dataset/chroma12
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time
import wave
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gain_config import GAIN as DEFAULT_GAIN, REF_PEAK, TARGET_PEAK  # noqa: E402
from pk_contract import DATASET_MIN, PITCH_BUCKETS, SCENARIOS         # noqa: E402
from vst_render import (_default_piano_vst, close_renderer,          # noqa: E402
                        get_renderer)

SR = 48000
NOTE_MIN, NOTE_MAX = 21, 108
VEL_LEVELS = (16, 32, 48, 64, 80, 96, 112, 127)   # 8 档（分层 F1–F7 全用）
PRE_SIL = (0.15, 0.40)
TAIL_S = 0.30
LONG_S = 2.0                        # 长音符义（CR3：≥2s）

# 每族段数（普通段；dev_test 由 split --by-family 保底 40/族，见 docstring
# 的量级测算：各计分族 train 事件均 ≥2000 且留 ~20% 余量）
SEG_COUNTS = {"F1": 700, "F2": 420, "F3": 240, "F4": 500, "F5": 350,
              "F6": 380, "F7": 90, "F8": 60}
DEV_TEST_MIN_PER_FAMILY = 40        # 与 split_manifest --by-family 联动


def _region(pitch):
    for lab, lo, hi in PITCH_BUCKETS:
        if lo <= pitch <= hi:
            return lab
    return "high"


def _vel(rng, exclude=None):
    """8 档均匀取一（±2 抖动不出档，保住 strata 力度分层的档位均衡）。"""
    while True:
        v = rng.choice(VEL_LEVELS)
        if exclude is None or abs(v - exclude) >= 15:
            return int(max(1, min(127, v + rng.randint(-2, 2))))


def _push(seq, sounding, pitch, t_on, dur, vel):
    """落一个音；同键交叠时顺移到上一个 off 之后（MIDI 同键不可交叠）。"""
    off = sounding.get(pitch)
    if off is not None and t_on < off + 0.01:
        t_on = off + 0.01
    seq.append((int(pitch), round(t_on, 4), round(t_on + dur, 4), int(vel)))
    sounding[pitch] = t_on + dur
    return t_on + dur


# ---------------------------------------------------------------- 族规划器
def plan_f1(rng):
    """单音旋律两档：80% 常规（dur 0.15–1.0s）；20% 长音档（2–4s）。"""
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    if rng.random() < 0.20:
        for _ in range(rng.randint(3, 5)):
            t = _push(seq, sounding, rng.randint(NOTE_MIN, NOTE_MAX), t,
                      rng.uniform(2.0, 4.0), _vel(rng)) + rng.uniform(0.1, 0.3)
    else:
        for _ in range(rng.randint(4, 8)):
            t = _push(seq, sounding, rng.randint(NOTE_MIN, NOTE_MAX), t,
                      rng.uniform(0.15, 1.0), _vel(rng)) \
                + rng.uniform(0.06, 0.12)
    return seq, []


def plan_f2(rng):
    """块状和弦 2–4 个：每和弦 2–10 键、0–40ms 滚奏；最低键 2–4s 长持续。"""
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    for _ in range(rng.randint(2, 4)):
        n = rng.randint(2, 10)
        root = rng.randint(24, 96 - n)          # 和弦整体落音域内
        keys = sorted(set(root + rng.randint(0, 12) for _ in range(n)))
        chord_vel = _vel(rng)
        for i, k in enumerate(keys):
            dur = rng.uniform(2.0, 4.0) if i == 0 else rng.uniform(0.3, 2.0)
            _push(seq, sounding, k, t + rng.uniform(0.0, 0.04), dur,
                  int(max(1, min(127, chord_vel + rng.randint(-3, 3)))))
        t = max(sounding[k] for k in keys) + rng.uniform(0.15, 0.4) \
            if keys else t + 1.0
    return seq, []


def plan_f3(rng):
    """扫奏：近邻键 **onset 步进** 30–80ms 的交叠式 glissando（CR3 口径是
    起音步进，不是音后间隙——音持续鸣响越过后续起音；对照 F4 的"间隙"
    措辞）；边界反弹，永不粘键（粘键会让 _push 顺移破坏步进口径）。"""
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    p = rng.randint(24, 80)
    step = rng.choice((1, 1, 2, 2, -1, -2))
    vel = _vel(rng)
    for _ in range(rng.randint(12, 28)):
        p2 = p + step
        if p2 < NOTE_MIN or p2 > NOTE_MAX:
            step = -step
            p2 = p + step
        p = p2
        _push(seq, sounding, p, t, rng.uniform(0.12, 0.35),
              int(max(1, min(127, vel + rng.randint(-4, 4)))))
        t += rng.uniform(0.03, 0.08)          # 下一音 onset = 本音 onset + 步进
    return seq, []


def plan_f4(rng):
    """快连击/颤音：同键再触发 40–100ms 间隙 + 异键 legato 负间隙交叠。"""
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    mode = rng.random()
    if mode < 0.4:                              # 颤音：两键快速交替
        a, b = sorted(rng.sample(range(40, 100), 2))
        for i in range(rng.randint(6, 12)):
            t = _push(seq, sounding, a if i % 2 == 0 else b, t,
                      rng.uniform(0.12, 0.25), _vel(rng)) \
                + rng.uniform(0.04, 0.10)
    else:                                       # 连击组 + legato 串
        for _ in range(rng.randint(3, 6)):
            key = rng.randint(NOTE_MIN, NOTE_MAX)
            vel = _vel(rng)
            for _ in range(rng.randint(2, 3)):
                t = _push(seq, sounding, key, t, rng.uniform(0.15, 0.5),
                          vel) + rng.uniform(0.04, 0.10)
        for _ in range(rng.randint(2, 4)):      # 异键交叠（负间隙）
            dur = rng.uniform(0.2, 0.6)
            _push(seq, sounding, rng.randint(NOTE_MIN, NOTE_MAX), t, dur,
                  _vel(rng))
            t += dur - rng.uniform(0.0, 0.08)   # 下一音在上一音 off 前起
    return seq, []


def plan_f5(rng):
    """混声：旋律声部 + 异音区和弦伴奏同时，力度分层 ≥15。"""
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    mel_vel = _vel(rng)
    acc_vel = _vel(rng, exclude=mel_vel)        # 与旋律力度差 ≥15
    mel_low = rng.random() < 0.5
    mel_lo, mel_hi = (36, 83) if mel_low else (48, 96)
    acc_lo, acc_hi = (48, 96) if mel_low else (24, 72)
    # 旋律
    for _ in range(rng.randint(4, 8)):
        t = _push(seq, sounding, rng.randint(mel_lo, mel_hi), t,
                  rng.uniform(0.2, 0.8), mel_vel) + rng.uniform(0.05, 0.15)
    # 伴奏和弦（与旋律时间上重叠）
    tc = rng.uniform(*PRE_SIL)
    for _ in range(rng.randint(2, 3)):
        root = rng.randint(acc_lo, acc_hi - 4)
        keys = sorted(set(root + rng.randint(0, 8) for _ in range(
            rng.randint(2, 5))))
        for i, k in enumerate(keys):
            _push(seq, sounding, k, tc + rng.uniform(0.0, 0.03),
                  rng.uniform(0.5, 2.0) if i == 0 else rng.uniform(0.3, 1.2),
                  acc_vel)
        tc = max(sounding[k] for k in keys) + rng.uniform(0.1, 0.3)
    seq.sort(key=lambda n: n[1])
    return seq, []


def plan_f6(rng):
    """乱按：多音区随机复音；时值 log 均衡 0.08–4s；间隙含 0/负（交叠）。"""
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    for _ in range(rng.randint(8, 16)):
        dur = math.exp(rng.uniform(math.log(0.08), math.log(4.0)))
        # 双手多音区：一半概率在另一音区取键（低/高同刻）
        lo, hi = (21, 59) if rng.random() < 0.5 else (60, 108)
        if rng.random() < 0.5:
            lo, hi = 21, 108
        off = _push(seq, sounding, rng.randint(lo, hi), t, dur, _vel(rng))
        t = off - dur + rng.uniform(-0.05, 0.30)      # 间隙 U(-50ms, 300ms)
        t = max(t, rng.uniform(0.1, PRE_SIL[1]))
    seq.sort(key=lambda n: n[1])
    return seq, []


def plan_f7(rng):
    """静音：纯静音 / 低电平噪声底（无 GT 音符；渲染不走 VST）。"""
    return [], []


def plan_f8(rng):
    """踏板诊断：CC64 全程踩下 + 短旋律（events 含 CC；eval 只读 note 事件）。"""
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    for _ in range(rng.randint(4, 8)):
        t = _push(seq, sounding, rng.randint(36, 96), t,
                  rng.uniform(0.2, 0.6), _vel(rng)) + rng.uniform(0.05, 0.2)
    end = max((off for _p, _a, off, _v in seq), default=1.0)
    cc = [(round(rng.uniform(*PRE_SIL) - 0.05, 4), 64, 127),
          (round(end + 0.5, 4), 64, 0)]
    return seq, cc


PLANNERS = {"F1": plan_f1, "F2": plan_f2, "F3": plan_f3, "F4": plan_f4,
            "F5": plan_f5, "F6": plan_f6, "F7": plan_f7, "F8": plan_f8}
SCORING = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")   # F8 不计分（CR3）

# 探针（p* 恒归 dev_test；每族 2 段，固定内容可复现）
def plan_probes():
    return [
        ("p01f1_asc", "F1", [(p, 0.2 + i * 0.35, 0.5 + i * 0.35, 80)
                             for i, p in enumerate(range(48, 60))]),
        ("p02f1_rep", "F1", [(55, 0.2 + i * 0.3, 0.42 + i * 0.3, 96)
                             for i in range(6)]),
        ("p03f2_block", "F2", [(p, 0.2 + 0.01 * i, 2.5 + 0.01 * i, 88)
                               for i, p in enumerate((48, 52, 55, 60))]),
        ("p04f2_roll", "F2", [(p, 0.2 + 0.036 * i, 1.8 + 0.036 * i, 72)
                              for i, p in enumerate((36, 43, 50, 57, 64))]),
        ("p05f3_glis", "F3", [(21 + i, 0.2 + i * 0.06, 0.38 + i * 0.06, 90)
                              for i in range(20)]),
        ("p06f3_back", "F3", [(108 - i, 0.2 + i * 0.07, 0.4 + i * 0.07, 70)
                              for i in range(16)]),
        ("p07f4_trill", "F4", [((64 if i % 2 == 0 else 67),
                                0.2 + i * 0.1, 0.32 + i * 0.1, 100)
                               for i in range(12)]),
        ("p08f4_rehit", "F4", [(72, 0.2 + i * 0.22, 0.36 + i * 0.22, 90)
                               for i in range(8)]),
        ("p09f5_mix", "F5", [(64 + 12 * 0, 0.2, 0.8, 96), (67, 0.45, 1.0, 96),
                             (72, 0.7, 1.3, 96), (40, 0.2, 1.6, 64),
                             (47, 0.2, 1.6, 64), (52, 0.2, 1.6, 64)]),
        ("p10f6_chaos", "F6", [(24 + 8 * i % 84, 0.2 + 0.15 * i,
                                0.5 + 0.2 * i, 60 + 8 * (i % 8))
                               for i in range(10)]),
        ("p11f7_quiet", "F7", []),
        ("p12f8_pedal", "F8", [(60, 0.25, 0.7, 80), (64, 0.5, 0.9, 80),
                               (67, 0.75, 1.2, 80), (72, 1.0, 1.5, 80)]),
    ]


# ---------------------------------------------------------------- 渲染 worker
def write_wav(path, x, sr=SR):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1.0, 1.0)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((x * 32767.0).astype(np.int16).tobytes())


def worker_init(vst_path, sr, block, tail_s, flush_s):
    try:
        import signal
        signal.signal(signal.SIGINT, signal.SIGINT)
    except Exception:                                   # noqa: BLE001
        pass
    import atexit
    get_renderer(vst_path=vst_path, sr=sr, block=block, tail_s=tail_s,
                 flush_s=flush_s, gain=None)
    atexit.register(close_renderer)


def worker(arg):
    (name, scenario, seq, cc, out_dir, sr, hop_ms, force, seed,
     dry_run) = arg
    rec = os.path.join(out_dir, name)
    wav = os.path.join(rec, "out.wav")
    evp = os.path.join(rec, "events.jsonl")
    if not force and os.path.exists(wav) and os.path.exists(evp):
        return (name, "skip", 0.0)
    try:
        os.makedirs(rec, exist_ok=True)
        evs, midi = [], []
        for p, a, b, v in seq:
            s, e = int(round(a * sr)), int(round(b * sr))
            midi.append((s, 0x90, p, v))
            midi.append((e, 0x80, p, 0))
            evs.append({"sample": s, "t_sec": a, "status": "note_on",
                        "channel": 0, "note": p, "velocity": v})
            evs.append({"sample": e, "t_sec": b, "status": "note_off",
                        "channel": 0, "note": p, "velocity": 0})
        for t, ctrl, val in cc:
            midi.append((int(round(t * sr)), 0xB0, ctrl, val))
            evs.append({"sample": int(round(t * sr)), "t_sec": t,
                        "status": "control_change", "channel": 0,
                        "controller": ctrl, "value": val})
        evs.sort(key=lambda e: e["sample"])
        with open(evp, "w", encoding="utf-8") as f:
            for e in evs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        if dry_run:
            return (name, "ok", 0.0)
        if scenario == "F7":
            import zlib
            rng = np.random.RandomState(zlib.crc32(name.encode()) % (2 ** 31))
            dur = round(max(1.2, max((b for _p, _a, b, _v in seq), default=0)
                            + 0.6), 3)
            n = int(dur * sr)
            if name.endswith("quiet") or rng.random() < 0.5:
                audio = np.zeros(n, dtype=np.float32)      # 纯静音
            else:
                db = -rng.uniform(58.0, 48.0)              # 低电平噪声底
                audio = (rng.randn(n) * (10.0 ** (db / 20.0))).astype(np.float32)
        else:
            audio = get_renderer().render(midi, tail_s=TAIL_S)
        write_wav(wav, audio, sr)
        meta = {"name": name, "scenario": scenario,
                "seq": [{"pitch": p, "t_on": a, "t_off": b, "velocity": v}
                        for p, a, b, v in seq],
                "cc64": [{"t": t, "value": v} for t, _c, v in cc],
                "n_notes": len(seq), "sample_rate": sr, "hop_ms": hop_ms,
                "gain": DEFAULT_GAIN, "ref_peak": REF_PEAK,
                "target_peak": TARGET_PEAK,
                "total_sec": round(len(audio) / float(sr), 3)}
        with open(os.path.join(rec, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return (name, "ok", round(len(audio) / float(sr), 2))
    except Exception as e:                                # noqa: BLE001
        import traceback
        return (name, "err:%s: %s" % (type(e).__name__, e),
                traceback.format_exc())


def plan_jobs(n_per_family, seed, probes=True):
    """-> [(name, scenario, seq, cc)]（确定性：段名+seed 驱动）。"""
    jobs = []
    for fid in sorted(SEG_COUNTS):
        n = n_per_family.get(fid, SEG_COUNTS[fid])
        for i in range(n):
            name = "%sm%04d" % (fid.lower(), i)
            rng = random.Random("%s|%d" % (name, seed))
            seq, cc = PLANNERS[fid](rng)
            jobs.append((name, fid, seq, cc))
    if probes:
        for name, fid, seq in plan_probes():
            jobs.append((name, fid, [(p, a, b, v) for p, a, b, v in seq],
                         [(0.15, 64, 127), (2.5, 64, 0)] if fid == "F8" else []))
    return jobs


# ---------------------------------------------------------------- 覆盖审计
def audit(root):
    """CR3 §2.2 覆盖下限自检（读 split_manifest + events/meta；DATASET_MIN
    单一来源）。F7 无事件/F8 不计分：事件量下限豁免，段数照查。"""
    import split_manifest as sm
    man = sm.load(root)
    splits = man["splits"]
    ev_by = {}                     # (fid, split) -> n_on_events
    seg_by = {}                    # fid -> {split: n}
    vel_bins = np.zeros(8, dtype=int)
    long_n = total_n = 0
    region_pc = {}                 # (pc, region) -> n（train）
    f5_seg = f5_layered = 0
    for split in ("train", "val", "calib", "dev_test"):
        for name in splits[split]:
            d = os.path.join(root, name.replace("__", os.sep))
            mp = os.path.join(d, "meta.json")
            ep = os.path.join(d, "events.jsonl")
            if not os.path.exists(mp):
                continue
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
            fid = meta.get("scenario")
            if not fid:
                continue
            ev_by[(fid, split)] = ev_by.get((fid, split), 0)
            seg_by.setdefault(fid, {}).setdefault(split, 0)
            seg_by[fid][split] += 1
            if not os.path.exists(ep):
                continue
            with open(ep, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    e = json.loads(line)
                    if e.get("status") != "note_on":
                        continue
                    if split in ("train", "dev_test"):
                        ev_by[(fid, split)] += 1
                    if split == "train":
                        key = (e["note"] % 12, _region(e["note"]))
                        region_pc[key] = region_pc.get(key, 0) + 1
                        vel_bins[min(7, (int(e["velocity"]) - 1) // 16)] += 1
                        total_n += 1
            # 长音 / F5 分层从 meta.seq 读（events 无时长）
            seq = meta.get("seq") or []
            if split == "train":
                for s in seq:
                    if s["t_off"] - s["t_on"] >= LONG_S:
                        long_n += 1
                if fid == "F5" and seq:
                    # 旋律/伴奏各用统一力度（生成器保证差 ≥15）：
                    # 段内力度极差 ≥15 即分层段
                    f5_seg += 1
                    vs = [s["velocity"] for s in seq]
                    if max(vs) - min(vs) >= 15:
                        f5_layered += 1
    checks = []

    def add(ok, msg):
        checks.append({"check": msg, "level": "pass" if ok else "fail"})

    for fid in SCORING:
        if fid == "F7":
            add(seg_by.get("F7", {}).get("dev_test", 0)
                >= DATASET_MIN["dev_test_segments_per_family"],
                "F7 dev_test 段数 %d ≥ %d"
                % (seg_by.get("F7", {}).get("dev_test", 0),
                   DATASET_MIN["dev_test_segments_per_family"]))
            continue
        add(ev_by.get((fid, "train"), 0)
            >= DATASET_MIN["train_events_per_family"],
            "%s train on 事件 %d ≥ %d" % (fid, ev_by.get((fid, "train"), 0),
                                          DATASET_MIN[
                                              "train_events_per_family"]))
        add(ev_by.get((fid, "dev_test"), 0)
            >= DATASET_MIN["dev_test_events_per_family"],
            "%s dev_test on 事件 %d ≥ %d"
            % (fid, ev_by.get((fid, "dev_test"), 0),
               DATASET_MIN["dev_test_events_per_family"]))
        add(seg_by.get(fid, {}).get("dev_test", 0)
            >= DATASET_MIN["dev_test_segments_per_family"],
            "%s dev_test 段数 %d ≥ %d"
            % (fid, seg_by.get(fid, {}).get("dev_test", 0),
               DATASET_MIN["dev_test_segments_per_family"]))
    # CR8：F8 诊断族不进 train/val/calib（内容定义 §2.2「不进 train，不计分」）
    bad_f8 = [n for k in ("train", "val", "calib") for n in splits[k]
              if n.startswith("f8")]
    add(not bad_f8, "F8 诊断族不进 train/val/calib（CR8；违例 %d 段）"
        % len(bad_f8))
    # CR3 F3 口径：扫奏 = onset 步进 30–80ms 的交叠串行（不是音后间隙；
    # 2026-10-25 审计发现曾实现成 off 后间隙导致 train 无真扫奏，此处固化）
    f3_ivs = []
    for name in splits["train"]:
        if not name.startswith("f3"):
            continue
        ep = os.path.join(root, name.replace("__", os.sep), "events.jsonl")
        if not os.path.exists(ep):
            continue
        ts = []
        with open(ep, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    e = json.loads(line)
                    if e.get("status") == "note_on":
                        ts.append(e["t_sec"])
        ts.sort()
        f3_ivs.extend(float(x) for x in np.diff(ts))
    if f3_ivs:
        a3 = np.asarray(f3_ivs)
        add(np.percentile(a3, 50) <= 0.10 and (a3 < 0.10).mean() >= 0.9,
            "F3 扫奏 onset 步进口径：p50=%.3fs、<100ms 占比 %.0f%%"
            "（CR3 交叠步进 30–80ms）"
            % (np.percentile(a3, 50), 100.0 * (a3 < 0.10).mean()))
    else:
        add(False, "F3 无 train 段，速度口径不可查")
    short = {("%d/%s" % (pc, reg)): n for (pc, reg), n in region_pc.items()
             if n < DATASET_MIN["pitch_class_x_region"]}
    add(not short, "音域 36 组合（pitch class×音区）各 ≥%d（缺 %s）"
        % (DATASET_MIN["pitch_class_x_region"], short or "无"))
    if total_n:
        share = vel_bins / float(total_n)
        bad = int((share < DATASET_MIN["vel_min_share"]).sum())
        add(bad == 0, "力度 8 档各 ≥%.0f%%（不足 %d 档）"
            % (DATASET_MIN["vel_min_share"] * 100, bad))
        add(long_n / float(total_n) >= DATASET_MIN["long_note_share"],
            "≥2s 长音占比 %.1f%% ≥ %.0f%%"
            % (100.0 * long_n / total_n,
               DATASET_MIN["long_note_share"] * 100))
    if f5_seg:
        add(f5_layered / float(f5_seg) >= DATASET_MIN["f5_layered_share"],
            "F5 力度分层段占比 %.0f%% ≥ %.0f%%"
            % (100.0 * f5_layered / f5_seg,
               DATASET_MIN["f5_layered_share"] * 100))
    ok = all(c["level"] == "pass" for c in checks)
    report = {"schema": "coverage_report/v1",
              "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "root": root, "dataset_min": DATASET_MIN,
              "events_by_family_split": {"%s/%s" % k: v
                                         for k, v in sorted(ev_by.items())},
              "segments_by_family": seg_by,
              "vel_bins": vel_bins.tolist(),
              "long_note_share": round(long_n / float(total_n or 1), 4),
              "region_pc_min": min(region_pc.values()) if region_pc else 0,
              "checks": checks, "result": "pass" if ok else "fail"}
    return ok, report


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="chroma12 场景族数据集（CR3）")
    ap.add_argument("--out", default="dataset/chroma12")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--hop-ms", type=float, default=6.0)
    ap.add_argument("--sr", type=int, default=SR)
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--vst-path", default=None)
    ap.add_argument("--vst-flush-sec", type=float, default=2.0)
    ap.add_argument("--scale", type=str, default="",
                    help="调试缩放：如 0.05=每族段数×5%（审计不过线属预期）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只落 events.jsonl 不渲染（结构自检；meta 不写）")
    ap.add_argument("--audit", action="store_true",
                    help="只跑覆盖审计（读 --root，写 coverage_report.json）")
    ap.add_argument("--root", default="", help="--audit 用数据根")
    args = ap.parse_args()

    if args.audit:
        root = args.root or args.out
        root = root if os.path.isabs(root) else os.path.join(HERE, root)
        ok, report = audit(root)
        with open(os.path.join(root, "coverage_report.json"), "w",
                  encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        for c in report["checks"]:
            print("[%s] %s" % (c["level"].upper(), c["check"]))
        print("== 覆盖审计 %s（长音 %.1f%%，音域最小桶 %d）"
              % (report["result"], report["long_note_share"] * 100,
                 report["region_pc_min"]))
        return 0 if ok else 1

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    n_per = dict(SEG_COUNTS)
    if args.scale:
        k = float(args.scale)
        n_per = {f: max(2, int(round(v * k))) for f, v in n_per.items()}
    jobs = plan_jobs(n_per, args.seed)
    print("chroma12：%d 段（%s）-> %s%s"
          % (len(jobs), {f: n_per[f] for f in sorted(n_per)}, out_dir,
             "  DRY-RUN" if args.dry_run else ""), flush=True)
    vst_path = args.vst_path or _default_piano_vst()
    print("  VST: %s  workers=%d  seed=%d" % (vst_path, args.workers,
                                              args.seed), flush=True)
    tasks = [(name, fid, seq, cc, out_dir, args.sr, args.hop_ms, args.force,
              args.seed, args.dry_run) for name, fid, seq, cc in jobs]

    t0 = last = time.time()
    done = ok = skip = err = 0
    if args.dry_run:
        for t in tasks:
            res = worker(t)
            done += 1
            ok += res[1] == "ok"
        print("dry-run 完成：%d/%d" % (ok, done), flush=True)
    else:
        pool = Pool(processes=args.workers, initializer=worker_init,
                    initargs=(vst_path, args.sr, 512, TAIL_S,
                              args.vst_flush_sec))
        try:
            for res in pool.imap_unordered(worker, tasks, chunksize=1):
                done += 1
                st = res[1]
                if st == "ok":
                    ok += 1
                elif st == "skip":
                    skip += 1
                else:
                    err += 1
                    print("\n!!! 渲染失败，立即停止：%s\n    %s\n%s"
                          % (res[0], res[1], res[2]), flush=True)
                    pool.terminate()
                    break
                now = time.time()
                if done == len(tasks) or done % 50 == 0 or now - last >= 10.0:
                    last = now
                    el = now - t0
                    print("  [%d/%d %.0f%%] ok=%d skip=%d 错=%d | %.2f 段/s "
                          "已用 %.1fmin"
                          % (done, len(tasks), 100.0 * done / len(tasks),
                             ok, skip, err, done / max(1e-9, el), el / 60.0),
                          flush=True)
        finally:
            try:
                pool.close()
                pool.join()
            except Exception:                            # noqa: BLE001
                pass
        print("完成：ok=%d skip=%d 错=%d 用时 %.1fmin"
              % (ok, skip, err, (time.time() - t0) / 60.0), flush=True)
        if err:
            return 1
        import pk_contract
        _gm = {"generator": "gen_chroma12_dataset.py",
               "generator_md5": pk_contract.file_md5(
                   os.path.join(HERE, "gen_chroma12_dataset.py")),
               "command": " ".join(sys.argv),
               "args": {k: v for k, v in vars(args).items()},
               "git": pk_contract.git_info(),
               "n_segments": len(tasks),
               "seg_counts": n_per,
               "scenario_table": SCENARIOS,
               "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with open(os.path.join(out_dir, "gen_meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump(_gm, f, ensure_ascii=False, indent=2)
        print("gen_meta 已写；下一步：split_manifest --by-family -> "
              "--audit -> audio_grid --pack", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
