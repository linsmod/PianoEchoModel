# -*- coding: utf-8 -*-
"""gen_scale_dataset.py -- 最小可判定数据集：7 音（do re mi fa so la xi）短旋律

目的：给「复述/续写无论输入什么都吐同样的东西」提供一个**能判死**的标尺。
为什么需要它：真实数据（music_composed / seoul_aug）里输出恒定可能是
「数据太难」「音频分支没学」「掩码泄露」多种原因；7 音旋律集把变量压到最小：
  * 音高只有 7 个（C 大调一个八度：60 62 64 65 67 69 71），音色/力度/时长固定；
  * 每段 4~7 个音，随机排列 —— 输入不同 = 正确答案不同，可测「输入敏感性」；
  * 末尾 11 段是**探针**（全 do / 全 so / 全 xi / 上行音阶 / 下行音阶 ...）：
    段名以 p 开头，按名字排序必定落在 test 划分里，专供诊断脚本对比输出。

如果模型在这批数据上都「不管听什么都输出同一串音」，问题就在链路而不是数据量。

产出（features=False 口径，与 render_to_pack 一致；pack 时由 events.jsonl
就地派生 mel/cqt）：
  dataset/scale7/<段名>/out.wav  events.jsonl  meta.json

后续：
  H:\\Python\\Python310\\python.exe audio_grid.py --build-cache \\
      --root dataset/scale7 --cache cache/grid_scale7 \\
      --pack F:\\packs\\scale7.pack --hop_ms 6 --workers 12
  H:\\Python\\Python310\\python.exe pack_stats.py \\
      --pack F:\\packs\\scale7.pack --root dataset/scale7
  H:\\Python\\Python310\\python.exe train_acoustic.py --cache cache/grid_scale7 \\
      --root dataset/scale7 --pack F:\\packs\\scale7.pack --tag scale7_a1 --epochs 40
  H:\\Python\\Python310\\python.exe train_bridge.py --cache cache/grid_scale7 \\
      --root dataset/scale7 --pack F:\\packs\\scale7.pack \\
      --proxy runs/acoustic/scale7_a1/best.pt --tag scale7_b1 --epochs 30

用法：
  H:\\Python\\Python310\\python.exe gen_scale_dataset.py --out dataset/scale7 --workers 24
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
# do re mi fa so la xi（C 大调一个八度，避开黑键让音高集合最小）
SCALE = [60, 62, 64, 65, 67, 69, 71]
NOTE_DUR = 0.30          # 每个音按住的时长（秒）
VEL = 84                 # 固定力度（先排除力度变量）
PRE_SIL = (0.15, 0.35)   # 前置静音（防位置捷径）
POST_SIL = 0.60          # 后置静音（释音尾巴落在段内）
TAIL_S = 0.30


def plan_melodies(n, seed):
    """n 段随机旋律：4~7 个音，从 7 个音高里随机取（不重复取满段长）。"""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        L = rng.randint(4, 7)
        out.append(rng.sample(SCALE, L))
    return out


def plan_probes():
    """探针：输入各不相同、正确答案截然不同，用来测「模型听不听」。"""
    n = lambda *xs: list(xs)                                      # noqa: E731
    return [
        ("p00_asc", n(60, 62, 64, 65, 67, 69, 71)),               # 上行音阶
        ("p01_desc", n(71, 69, 67, 65, 64, 62, 60)),              # 下行音阶
        ("p02_do_x7", [60] * 7),                                  # 全 do
        ("p03_so_x7", [67] * 7),                                  # 全 so
        ("p04_xi_x7", [71] * 7),                                  # 全 xi（最高）
        ("p05_fa_x7", [65] * 7),                                  # 全 fa
        ("p06_la_x7", [69] * 7),                                  # 全 la
        ("p07_re_x7", [62] * 7),                                  # 全 re
        ("p08_mi_x7", [64] * 7),                                  # 全 mi
        ("p09_do_so", [60, 67] * 4),                              # do/so 交替
        ("p10_lo_hi", [60, 71] * 4),                              # 低/高交替
    ]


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


def worker(arg):
    (name, notes, out_dir, sr, hop_ms, force) = arg
    rec = os.path.join(out_dir, name)
    wav = os.path.join(rec, "out.wav")
    evp = os.path.join(rec, "events.jsonl")
    if not force and os.path.exists(wav) and os.path.exists(evp):
        return (name, "skip", 0)
    try:
        rng = random.Random("%s|scale7" % name)
        pre = rng.uniform(*PRE_SIL)
        os.makedirs(rec, exist_ok=True)
        midi, evs = [], []
        t = pre
        for p in notes:
            s = int(round(t * sr))
            e = int(round((t + NOTE_DUR) * sr))
            midi.append((s, 0x90, p, VEL))
            midi.append((e, 0x80, p, 0))
            evs.append({"sample": s, "t_sec": round(t, 4), "b0": 0, "b1": 0,
                        "b2": 0, "status": "note_on", "channel": 0,
                        "note": p, "velocity": VEL})
            evs.append({"sample": e, "t_sec": round(t + NOTE_DUR, 4),
                        "b0": 0, "b1": 0, "b2": 0, "status": "note_off",
                        "channel": 0, "note": p})
            t += NOTE_DUR
        with open(evp, "w", encoding="utf-8") as f:
            for e in evs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        audio = get_renderer().render(midi, tail_s=TAIL_S)
        write_wav(wav, audio, sr)
        meta = {"name": name, "notes": notes, "velocity": VEL,
                "note_dur_sec": NOTE_DUR, "pre_silence_sec": round(pre, 4),
                "n_notes": len(notes), "n_events": len(evs),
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
    ap = argparse.ArgumentParser(description="do re mi fa so la xi 最小数据集")
    ap.add_argument("--out", default="dataset/scale7")
    ap.add_argument("--melodies", type=int, default=220, help="随机旋律段数")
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
    tasks = []
    # 段名 = 排序后的划分依据：m* 是随机旋律（train/val），p* 是探针（落 test）
    for i, notes in enumerate(plan_melodies(args.melodies, args.seed)):
        tasks.append(("m%03d" % i, notes))
    for name, notes in plan_probes():
        tasks.append((name, notes))
    jobs = [(name, notes, out_dir, args.sr, args.hop_ms, args.force)
            for name, notes in tasks]
    print("scale7：%d 段（%d 旋律 + %d 探针）-> %s"
          % (len(jobs), args.melodies, len(tasks) - args.melodies, out_dir),
          flush=True)
    print("  音高 %s  每音 %.2fs  力度 %d  hop=%.1fms  workers=%d"
          % (SCALE, NOTE_DUR, VEL, args.hop_ms, args.workers), flush=True)
    vst_path = args.vst_path or _default_piano_vst()
    print("  VST: %s" % vst_path, flush=True)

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
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
