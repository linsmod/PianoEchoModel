# -*- coding: utf-8 -*-
"""gen_scale_dataset.py -- 最小可判定数据集：7 音（do re mi fa so la xi）旋律

目的：给「复述/续写」一个能判死的标尺，并且**能验收「一般水平」**。
真实数据（music_composed / seoul_aug）里输出恒定可能是多种原因；7 音旋律把
变量压到最小：音高只有 C 大调一个八度（60 62 64 65 67 69 71），每段 3~8 个音、
随机排列 —— 输入不同 = 正确答案不同，可测「输入敏感性」。

profile=v2（默认，2026-10-24 起）为什么要这些随机量：
  * **音间留 60~120ms 空隙**：v1 是紧贴的（legato），同音连击在 note 通道上
    连成一片、GT 只剩 1 个事件 —— 事件级 P/R/F1 与 off 时刻就无从度量；
  * **力度 4 档 + 抖动**：v1 固定 84，vel 头拿不到任何监督（力度 MAE 不可测）；
  * **每音时值 0.18~0.42s 随机**：dur 头才有可学的分布（off 时刻可度量）。
profile=v1 保留旧口径（0.30s、无间隙、力度 84）用于复现历史实验。

划分：段名排序切 90/5/5（BridgeDataset 自己切，不看 manifest）。末尾 12 段是
**探针**（p*）：全 do 连击 / 全 so / 全 xi / 上行 / 下行 / 交替 / 快音 / 长音 …
段名以 p 开头必定排在最后 → 落在 test 划分，供端到端验收（同音连击、off 时刻）。

产出（features=False 口径，与 render_to_pack 一致；pack 时由 events.jsonl
就地派生 mel/cqt）：
  dataset/scale7b/<段名>/out.wav  events.jsonl  meta.json

后续：
  H:\\Python\\Python310\\python.exe audio_grid.py --build-cache \\
      --root dataset/scale7b --cache cache/grid_scale7b \\
      --pack F:\\packs\\scale7b.pack --hop_ms 6 --workers 12
  H:\\Python\\Python310\\python.exe pack_stats.py \\
      --pack F:\\packs\\scale7b.pack --root dataset/scale7b
  H:\\Python\\Python310\\python.exe train_acoustic.py --cache cache/grid_scale7b \\
      --root dataset/scale7b --pack F:\\packs\\scale7b.pack --tag scale7b_a1
  H:\\Python\\Python310\\python.exe train_bridge.py --cache cache/grid_scale7b \\
      --root dataset/scale7b --pack F:\\packs\\scale7b.pack \\
      --proxy runs/acoustic/scale7b_a1/best.pt --tag scale7b_b1 \\
      --mask_min 1.0 --dur_over_w 1.0
  H:\\Python\\Python310\\python.exe eval_echo_gap.py \\
      --ckpt runs/bridge/scale7b_b1/best.pt --root dataset/scale7b --tail 1 --limit 12

用法：
  H:\\Python\\Python310\\python.exe gen_scale_dataset.py --out dataset/scale7b --workers 24
"""
import argparse
import json
import os
import random
import sys
import time
import wave
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gain_config import GAIN as DEFAULT_GAIN                   # noqa: E402
from gain_config import REF_PEAK, TARGET_PEAK                  # noqa: E402
from vst_render import (close_renderer, get_renderer,          # noqa: E402
                        _default_piano_vst)

SR = 48000
NOTE_MIN, NOTE_MAX = 21, 108
# 7 音：do re mi fa so la xi（C 大调一个八度）
SCALE7 = [60, 62, 64, 65, 67, 69, 71]
# 12 音：一个八度半音阶（C4..B4，含黑键）——声学模型扩分布用
SCALE12 = list(range(60, 72))
SCALE = SCALE7  # 由 --scale 选择（main 里覆盖）

# v2（默认）：可度量事件/力度/时长
V2_DUR = (0.18, 0.42)      # 每音按键时长
V2_GAP = (0.06, 0.12)      # 音间空隙（必须 > 0：同音连击要断开）
V2_VEL = (40, 70, 100, 127)
V2_LEN = (3, 8)            # 段内音数范围
# v1（复现历史实验）：紧贴 + 固定力度
V1_DUR = 0.30
V1_VEL = 84

PRE_SIL = (0.15, 0.50)     # 前置静音（防位置捷径）
POST_SIL = 0.60            # 后置静音（释音尾巴落在段内）
TAIL_S = 0.30


def plan_melodies(n, seed, profile="v2"):
    """n 段随机旋律：音高从 7 个里随机取（允许重复 = 同音连击）。"""
    rng = random.Random(seed)
    lo, hi = V2_LEN
    out = []
    for _ in range(n):
        L = rng.randint(lo, hi)
        out.append([rng.choice(SCALE) for _ in range(L)])
    return out


def plan_probes(scale=7):
    """探针：输入各不相同、正确答案截然不同，用来测「听不听输入」。

    覆盖：上行/下行（音高序关系）、同音连击（off + 再起音）、交替（大跳）、
    乱序（无音阶先验）、快音（短时值）、长音（长时值）。
    12 音版把黑键纳入：上行=半音阶、连击/交替含 #F/#C、琶音=大三和弦+八度。
    """
    if scale == 12:
        c, cs, d, ds, e, f, fs, g, gs, a, bb, b = SCALE12
        return [
            ("p00_asc", list(SCALE12)),          # 半音阶上行
            ("p01_desc", list(reversed(SCALE12))),
            ("p02_c_x4", [c, c, c, c]),
            ("p03_fs_x4", [fs, fs, fs, fs]),     # 黑键连击
            ("p04_b_x4", [b, b, b, b]),
            ("p05_cs_x4", [cs, cs, cs, cs]),
            ("p06_c_g_alt", [c, g, c, g, c, g, c, g]),
            ("p07_lo_hi_alt", [c, b, c, b, c, b, c, b]),
            ("p08_arpeggio", [c, e, g, e, g, e, c]),
            ("p09_scatter", [b, c, bb, cs, g, ds, f]),
            ("p10_fast", list(SCALE12)),         # 用最小时值/最小间隔
            ("p11_slow", [c, e, g, b, g]),
        ]
    d, r, m, f, s, l, x = SCALE7          # do re mi fa so la xi
    return [
        ("p00_asc", [d, r, m, f, s, l, x]),
        ("p01_desc", [x, l, s, f, m, r, d]),
        ("p02_do_x4", [d, d, d, d]),      # 同音连击（靠间隙断开）
        ("p03_so_x4", [s, s, s, s]),
        ("p04_xi_x4", [x, x, x, x]),
        ("p05_fa_x4", [f, f, f, f]),
        ("p06_do_so_alt", [d, s, d, s, d, s, d, s]),
        ("p07_lo_hi_alt", [d, x, d, x, d, x, d, x]),
        ("p08_arpeggio", [d, m, s, x, s, m, d]),
        ("p09_scatter", [x, d, l, r, s, m, f]),
        ("p10_fast", [d, r, m, f, s, l, x]),   # 用最小时值/最小间隔
        ("p11_slow", [d, m, s, x, s]),         # 用最大时值/最大间隔
    ]


def seg_params(name, profile, seed):
    """段内随机化（按段名做种子：确定性、可复现）。"""
    rng = random.Random("%s|%d|%s" % (name, seed, profile))
    pre = rng.uniform(*PRE_SIL)
    if profile == "v1":
        return {"pre": pre, "dur": V1_DUR, "gap": 0.0,
                "vel": V1_VEL, "durs": None, "vels": None}
    dur_lo, dur_hi = V2_DUR
    gap_lo, gap_hi = V2_GAP
    if name.startswith("p10_fast"):
        dur_lo = dur_hi = 0.16
        gap_lo = gap_hi = 0.06
    elif name.startswith("p11_slow"):
        dur_lo = dur_hi = 0.50
        gap_lo = gap_hi = 0.12
    return {"pre": pre, "dur": None, "gap": None,
            "vel": None,
            "durs": None, "vels": None,
            "_rng_bounds": (dur_lo, dur_hi, gap_lo, gap_hi)}


def write_wav(path, x, sr=SR):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def worker_init(vst_path, sr, block, tail_s, flush_s):
    try:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:                                   # noqa: BLE001
        pass
    import atexit
    get_renderer(vst_path=vst_path, sr=sr, block=block, tail_s=tail_s,
                 flush_s=flush_s, gain=None)
    atexit.register(close_renderer)


def _timeline(name, notes, profile, seed):
    """-> [(pitch, t_on, t_off, vel)]；v2 每音时值/力度独立随机、音间留空隙。"""
    rng = random.Random("%s|timeline|%d|%s" % (name, seed, profile))
    pre = rng.uniform(*PRE_SIL)
    bounds = seg_params(name, profile, seed).get("_rng_bounds")
    seq, t = [], pre
    for p in notes:
        if profile == "v1":
            dur, gap, vel = V1_DUR, 0.0, V1_VEL
        else:
            dur_lo, dur_hi, gap_lo, gap_hi = bounds
            dur = rng.uniform(dur_lo, dur_hi)
            gap = rng.uniform(gap_lo, gap_hi)
            vel = int(max(1, min(127, rng.choice(V2_VEL) + rng.randint(-4, 4))))
        seq.append((p, round(t, 4), round(t + dur, 4), vel))
        t += dur + (gap if profile != "v1" else 0.0)
    return seq


def worker(arg):
    (name, notes, out_dir, sr, hop_ms, force, profile, seed) = arg
    rec = os.path.join(out_dir, name)
    wav = os.path.join(rec, "out.wav")
    evp = os.path.join(rec, "events.jsonl")
    if not force and os.path.exists(wav) and os.path.exists(evp):
        return (name, "skip", 0)
    try:
        os.makedirs(rec, exist_ok=True)
        seq = _timeline(name, notes, profile, seed)
        midi, evs = [], []
        for p, t_on, t_off, vel in seq:
            s = int(round(t_on * sr))
            e = int(round(t_off * sr))
            midi.append((s, 0x90, p, vel))
            midi.append((e, 0x80, p, 0))
            evs.append({"sample": s, "t_sec": t_on, "b0": 0, "b1": 0, "b2": 0,
                        "status": "note_on", "channel": 0, "note": p,
                        "velocity": vel})
            evs.append({"sample": e, "t_sec": t_off, "b0": 0, "b1": 0, "b2": 0,
                        "status": "note_off", "channel": 0, "note": p})
        evs.sort(key=lambda e: e["sample"])
        with open(evp, "w", encoding="utf-8") as f:
            for e in evs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        audio = get_renderer().render(midi, tail_s=TAIL_S)
        write_wav(wav, audio, sr)
        meta = {"name": name, "profile": profile, "notes": notes,
                "seq": [{"pitch": p, "t_on": a, "t_off": b, "velocity": v}
                        for p, a, b, v in seq],
                "n_notes": len(seq), "n_events": len(evs),
                "sample_rate": sr, "hop_ms": hop_ms,
                "gain": DEFAULT_GAIN, "ref_peak": REF_PEAK,
                "target_peak": TARGET_PEAK,
                "total_sec": round(len(audio) / float(sr), 3)}
        with open(os.path.join(rec, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return (name, "ok", round(len(audio) / float(sr), 2))
    except Exception as e:      # noqa: BLE001
        import traceback
        return (name, "err:%s: %s" % (type(e).__name__, e), traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(description="最小可判定数据集（7 音 / 12 音半音阶）")
    ap.add_argument("--out", default="dataset/scale7b")
    ap.add_argument("--scale", type=int, default=7, choices=[7, 12],
                    help="7=do..xi（C 大调一个八度）；12=C4..B4 半音阶（含黑键）")
    ap.add_argument("--melodies", type=int, default=600, help="随机旋律段数")
    ap.add_argument("--profile", default="v2", choices=["v1", "v2"],
                    help="v2=有间隙/力度/时值随机（默认，可度量事件与力度）；"
                         "v1=旧口径（紧贴、固定力度）")
    ap.add_argument("--hop-ms", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sr", type=int, default=SR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--vst-path", default=None)
    ap.add_argument("--vst-flush-sec", type=float, default=2.0)
    args = ap.parse_args()

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    global SCALE
    SCALE = SCALE12 if args.scale == 12 else SCALE7
    tasks = []
    # 段名 = 排序后的划分依据：m* 是随机旋律（train/val），p* 是探针（落 test）
    for i, notes in enumerate(plan_melodies(args.melodies, args.seed,
                                            args.profile)):
        tasks.append(("m%03d" % i, notes))
    for name, notes in plan_probes(scale=args.scale):
        tasks.append((name, notes))
    jobs = [(name, notes, out_dir, args.sr, args.hop_ms, args.force,
             args.profile, args.seed) for name, notes in tasks]
    print("scale7：%d 段（%d 旋律 + %d 探针）-> %s  profile=%s"
          % (len(jobs), args.melodies, len(tasks) - args.melodies, out_dir,
             args.profile), flush=True)
    if args.profile == "v2":
        print("  音高 %s  时值 %.2f~%.2fs  空隙 %.2f~%.2fs  力度 %s  hop=%.1fms"
              % (SCALE, V2_DUR[0], V2_DUR[1], V2_GAP[0], V2_GAP[1],
                 list(V2_VEL), args.hop_ms), flush=True)
    else:
        print("  音高 %s  时值 %.2fs  无空隙  力度 %d  hop=%.1fms"
              % (SCALE, V1_DUR, V1_VEL, args.hop_ms), flush=True)
    vst_path = args.vst_path or _default_piano_vst()
    print("  VST: %s  workers=%d" % (vst_path, args.workers), flush=True)

    t0 = last = time.time()
    done = ok = skip = err = 0
    pool = Pool(processes=args.workers, initializer=worker_init,
                initargs=(vst_path, args.sr, 512, TAIL_S, args.vst_flush_sec))
    try:
        for res in pool.imap_unordered(worker, jobs, chunksize=1):
            done += 1
            st = res[1]
            if st == "ok":
                ok += 1
            elif st == "skip":
                skip += 1
            else:
                err += 1
                print("\n!!! 渲染失败，立即停止：%s\n    %s" % (res[0], st),
                      flush=True)
                pool.terminate()
                break
            now = time.time()
            if done == len(jobs) or done % 20 == 0 or (now - last) >= 5.0:
                last = now
                el = now - t0
                print("  [%d/%d %.0f%%] ok=%d skip=%d 错=%d | %.2f 段/s 已用 %.1fmin"
                      % (done, len(jobs), 100.0 * done / len(jobs), ok, skip, err,
                         done / max(1e-9, el), el / 60.0), flush=True)
    finally:
        try:
            pool.close()
            pool.join()
        except Exception:                            # noqa: BLE001
            pass
    print("完成：ok=%d skip=%d 错=%d 用时 %.1fmin"
          % (ok, skip, err, (time.time() - t0) / 60.0), flush=True)
    # R1 数据契约溯源：生成命令/种子/参数/生成器指纹落 <root>/gen_meta.json，
    # audio_grid --build-cache 自动并入 pack trailer 的 norm.gen_meta
    import pk_contract
    _gm = {"generator": "gen_scale_dataset.py",
           "generator_md5": pk_contract.file_md5(
               os.path.join(HERE, "gen_scale_dataset.py")),
           "command": " ".join(sys.argv),
           "args": {k: v for k, v in vars(args).items()},
           "git": pk_contract.git_info(),
           "n_segments": len(tasks), "n_probes": len(tasks) - args.melodies,
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out_dir, "gen_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(_gm, f, ensure_ascii=False, indent=2)
    print("gen_meta 已写 %s" % os.path.join(out_dir, "gen_meta.json"),
          flush=True)
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
