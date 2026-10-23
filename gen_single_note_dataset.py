# -*- coding: utf-8 -*-
"""
gen_single_note_dataset.py -- 生成「单音」训练集（让模型学单音复述）

一段 = 一个音 + 前后静音。音高 21..108 全覆盖，力度/时长多档，段内绝不多音。

三个必须踩准的点（否则这批数据白造）：

1) **固定增益，不做逐段归一化**：渲染统一乘全局标定的 g（vst_render 的
   DEFAULT_GAIN = TARGET_PEAK/REF_PEAK，由一次 raw 渲染实测定标）。单音段里
   就只有一个音——按峰值归一化等于把「力度」这个标签从音量上抹掉；固定增益
   既保住力度，又让单音数据与多音数据**同一把绝对尺**（可混训）。

2) **前置静音随机**（0.12~0.55s）：如果每个音都在固定位置起，帧级模型会走
   「位置捷径」（不看音频，只按帧号猜 onset）——单音数据每段才 1 个 onset，
   位置捷径的诱惑比多音数据大得多。

3) **段名与内容无关**：train/val 是按段名排序切 90/5/5（BridgeDataset 自己
   切，不看 manifest 的 split），段名按音高排会让 val/test 全是最高音。
   这里生成顺序先打散再编号。

产出（照搬现行数据集口径，pack 直出能认）：
  dataset/single/<段名>/out.wav  events.jsonl  meta.json  features.npz
  dataset/single/manifest.json  dataset_stats.json

后续（网格缓存 + 训练都走 pack，不再落中间 npz/npy）：
  H:\\Python\\Python310\\python.exe audio_grid.py --build-cache \\
      --root dataset/single --cache cache/grid_single \\
      --pack F:\\packs\\single.pack --hop_ms 6
  H:\\Python\\Python310\\python.exe train_bridge.py \\
      --cache cache/grid_single --root dataset/single \\
      --pack F:\\packs\\single.pack --proxy runs/acoustic/<tag>/best.pt \\
      --tag single_b1

用法：
  H:\\Python\\Python310\\python.exe gen_single_note_dataset.py \\
      --out dataset/single --workers 48 --build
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

from serialize import serialize_recording                     # noqa: E402
from gain_config import GAIN as DEFAULT_GAIN                   # noqa: E402
from gain_config import REF_PEAK, TARGET_PEAK                 # noqa: E402
from vst_render import (close_renderer, get_renderer,        # noqa: E402
                        _default_piano_vst)

SR = 48000
NOTE_MIN, NOTE_MAX = 21, 108          # A0..C8（与 serialize.py 一致）
VEL_STEPS = (10, 40, 70, 100, 127)     # 力度档（弱到强）
DUR_STEPS = (0.12, 0.35, 0.90, 2.20)   # 时长档（秒）
PRE_SIL = (0.12, 0.55)                # 前置静音范围（随机，防位置捷径）
POST_SIL = 0.60                       # 后置静音：释音尾巴落在段内
TAIL_S = 0.35                         # 渲染尾巴（VST 释音）


def plan_segments(n_variants, seed):
    """列出所有要造的段（顺序已打散：段名顺序与内容无关）。"""
    items = []
    for pitch in range(NOTE_MIN, NOTE_MAX + 1):
        for vel in VEL_STEPS:
            for dur in DUR_STEPS:
                for v in range(n_variants):
                    items.append((pitch, vel, dur, v))
    random.Random(seed).shuffle(items)
    return items


def seg_params(name, pitch, vel, dur, seed):
    """段内随机化（按段名做种子：确定性、可复现）。"""
    rng = random.Random("%s|%d" % (name, seed))
    pre = rng.uniform(*PRE_SIL)
    d = max(0.06, dur * rng.uniform(0.88, 1.12))
    v = int(max(1, min(127, round(vel * rng.uniform(0.94, 1.06)))))
    return pre, d, v


def write_wav(path, x, sr=SR):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():        # 插件偶发 NaN/Inf：清零
        x = np.nan_to_num(x, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def worker_init(vst_path, sr, block, tail_s, flush_s):
    """每个 worker 一个常驻 VST 实例：load 一次，之后逐段领任务。"""
    try:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C 由主进程收尾
    except Exception:                                   # noqa: BLE001
        pass
    import atexit
    get_renderer(vst_path=vst_path, sr=sr, block=block, tail_s=tail_s,
                 flush_s=flush_s, gain=None)    # None = 全局标定的固定增益
    atexit.register(close_renderer)


def worker(arg):
    (name, pitch, vel, dur, out_dir, sr, hop_ms, seed, force) = arg
    rec = os.path.join(out_dir, name)
    wav = os.path.join(rec, "out.wav")
    evp = os.path.join(rec, "events.jsonl")
    ftp = os.path.join(rec, "features.npz")
    if not force and os.path.exists(wav) and os.path.exists(evp) \
            and os.path.exists(ftp):
        return (name, "skip", 0)
    try:
        pre, d, v = seg_params(name, pitch, vel, dur, seed)
        t_on = pre
        t_off = pre + d
        s_on = int(round(t_on * sr))
        s_off = int(round(t_off * sr))
        os.makedirs(rec, exist_ok=True)
        # events.jsonl：与音频同源（同一份 MIDI 事件喂渲染器）
        evs = [
            {"sample": s_on, "t_sec": round(t_on, 4), "b0": 0, "b1": 0, "b2": 0,
             "status": "note_on", "channel": 0, "note": pitch, "velocity": v},
            {"sample": s_off, "t_sec": round(t_off, 4), "b0": 0, "b1": 0, "b2": 0,
             "status": "note_off", "channel": 0, "note": pitch},
        ]
        with open(evp, "w", encoding="utf-8") as f:
            for e in evs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        midi = [(s_on, 0x90, pitch, v), (s_off, 0x80, pitch, 0)]
        audio = get_renderer().render(midi, tail_s=TAIL_S)
        write_wav(wav, audio, sr)
        meta = {"name": name, "pitch": pitch, "velocity": v,
                "duration_sec": round(d, 4), "pre_silence_sec": round(pre, 4),
                "n_notes": 1, "n_events": len(evs), "sample_rate": sr,
                "hop_ms": hop_ms,
                "gain": DEFAULT_GAIN, "ref_peak": REF_PEAK,
                "target_peak": TARGET_PEAK,
                "total_sec": round(len(audio) / float(sr), 3)}
        with open(os.path.join(rec, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        serialize_recording(rec, hop_ms=hop_ms)
        return (name, "ok", round(len(audio) / float(sr), 2))
    except Exception as e:      # noqa: BLE001
        import traceback
        return (name, "err:%s: %s" % (type(e).__name__, e), traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(description="生成单音训练集")
    ap.add_argument("--out", default="dataset/single", help="输出数据根")
    ap.add_argument("--variants", type=int, default=3, help="每组(音高×力度×时长)的变体数")
    ap.add_argument("--hop-ms", type=float, default=6.0,
                    help="帧网格（6ms = seoul_aug 口径，可混训；5ms = ardour8 口径）")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sr", type=int, default=SR)
    ap.add_argument("--limit", type=int, default=0, help="只造前 N 段（0=全量）")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--build", action="store_true",
                    help="造完后跑 build_dataset 出 manifest.json/dataset_stats.json")
    ap.add_argument("--vst-path", default=None)
    ap.add_argument("--vst-flush-sec", type=float, default=3.0,
                    help="两段之间跑掉的静音（清混响尾巴）")
    args = ap.parse_args()

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    items = plan_segments(args.variants, args.seed)
    if args.limit > 0:
        items = items[:args.limit]
    tasks = []
    for i, (pitch, vel, dur, _v) in enumerate(items):
        name = "s%05d" % i
        tasks.append((name, pitch, vel, dur, out_dir, args.sr, args.hop_ms,
                      args.seed, args.force))
    print("单音数据集：%d 段 -> %s" % (len(tasks), out_dir), flush=True)
    print("  音高 %d..%d 全覆盖 × 力度 %s × 时长 %s × 变体 %d"
          % (NOTE_MIN, NOTE_MAX, list(VEL_STEPS), list(DUR_STEPS), args.variants),
          flush=True)
    print("  hop=%.1fms  workers=%d  不归一化（保力度）" % (args.hop_ms, args.workers),
          flush=True)

    vst_path = args.vst_path or _default_piano_vst()
    print("  VST: %s" % vst_path, flush=True)
    t0 = last = time.time()
    done = ok = skip = err = 0
    abort = None
    pool = Pool(processes=args.workers, initializer=worker_init,
                initargs=(vst_path, args.sr, 512, TAIL_S, args.vst_flush_sec))
    try:
        for res in pool.imap_unordered(worker, tasks, chunksize=1):
            st = res[1]
            done += 1
            if st == "ok":
                ok += 1
            elif st == "skip":
                skip += 1
            else:
                err += 1
                abort = res
                print("\n!!! 渲染失败，立即停止：%s\n    %s" % (res[0], st), flush=True)
                pool.terminate()
                break
            now = time.time()
            if done == len(tasks) or done % 25 == 0 or (now - last) >= 5.0:
                last = now
                el = now - t0
                rate = ok / max(1e-9, el)
                left = max(0, len(tasks) - done)
                print("  [%d/%d %.1f%%] ok=%d skip=%d 错=%d | %.2f 段/s "
                      "剩 %d 段 | 已用 %.1fmin"
                      % (done, len(tasks), 100.0 * done / len(tasks), ok, skip,
                         err, rate, left, el / 60.0), flush=True)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在终止渲染进程...", flush=True)
        pool.terminate()
        pool.join()
        print("已终止。已完成的段都在盘上，重跑同一命令会 skip 它们。", flush=True)
        return 130
    finally:
        if pool._state != "TERMINATE":        # noqa: SLF001
            try:
                pool.close()
                pool.join()
            except Exception:                 # noqa: BLE001
                pass
    if abort is not None:
        print("已中止：完成 %d/%d。修好后重跑同一条命令会从断点继续。"
              % (done, len(tasks)), flush=True)
        return 1
    print("完成：ok=%d skip=%d 错=%d 共 %d，用时 %.1fmin"
          % (ok, skip, err, len(tasks), (time.time() - t0) / 60.0), flush=True)

    if args.build:
        import build_dataset
        print("\n== build_dataset %s" % out_dir, flush=True)
        sys.argv = ["build_dataset", out_dir, "--hop-ms", str(args.hop_ms)]
        build_dataset.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
