# -*- coding: utf-8 -*-
"""
gen_chord_dataset.py -- 从 Ardour8 的 MIDI 素材生成训练数据（1 源 .mid -> 1 个目录）

目录结构（一对一，每个源目录对应一个独立数据集根）：
  <src>/.../x.mid  ->  dataset/ardour8/<name>/<按MIDI相对路径命名的目录>/
                        out.wav  events.jsonl  meta.json  features.npz

目录名 = 相对路径去掉 .mid、分隔符换成 "__"、非法字符清理、截断到 40 字，
         再接 8 位路径哈希（同名不同子目录不会撞，且可断点续跑）：
   MIDI Progressions\Major\A - I bIIM IV.mid
     -> progressions/Major__A - I bIIM IV_3f9a1c2d/
   MIDI Chords\01 - C Major - A minor\1 Triad\Major\I - C.mid
     -> chords/01 - C Major - A minor__1 Triad__Ma_a71b90ee/

两阶段：
  阶段 1  收集 .mid -> 排序 -> 写 <out>/sources.txt（name<TAB>path 清单）。
  阶段 2  逐 mid：读 MIDI -> 确定性扰动（按路径哈希播种）-> 真实 VST 离线渲染
          -> 写 wav/events/meta ->（可选）直接算 mel/cqt 写 features.npz。多进程并行。

用法：
  # 两对目录一起生成（默认 preset=ardour8，先 Progressions 后 Chords）
  H:\\Python\\Python310\\python.exe gen_chord_dataset.py --preset ardour8 \
      --workers 10 --features --build

  # 自定义一对一映射（可重复 --pair，格式 SRC::OUT）
  ... --pair "D:\\midi\\a::dataset/a"

  # 只建映射表 / 只处理前 N 个 / 只重算特征
  ... --build-only
  ... --limit 20
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from multiprocessing import Pool

import warnings

import numpy as np

# pretty_midi 会 import pkg_resources 并在导入期抛 UserWarning（setuptools 弃用提示）；
# 必须在 import pretty_midi 之前屏蔽，否则主进程和每个 worker 都会刷一遍。
warnings.filterwarnings("ignore", category=UserWarning,
                        message=r".*pkg_resources is deprecated.*")

import pretty_midi  # noqa: E402  (必须在 warnings 过滤之后)

from vst_render import (  # noqa: E402
    close_renderer, get_renderer, render_midi, _default_piano_vst)

# 渲染标定（写进每段 meta：这批 wav 是哪套 gain 渲的，便于溯源/兼容校验）
try:
    import gain_config
    _gsig = gain_config.sig()
    _gain = gain_config.GAIN
except Exception:                                         # noqa: BLE001
    _gsig, _gain = "", None


SR = 48000
HOP_MS = 5.0
NOTE_MIN, NOTE_MAX = 21, 108          # A0..C8，与 serialize.py 一致
HERE = os.path.dirname(os.path.abspath(__file__))
ARDOUR = r"H:\Program Files\Ardour8\share\ardour8\media"

# 一对一映射：每个源目录 -> 一个独立数据集根
PAIR_PRESETS = {
    "ardour8": [
        (os.path.join(ARDOUR, "MIDI Progressions"), "dataset/ardour8/progressions"),
        (os.path.join(ARDOUR, "MIDI Chords"), "dataset/ardour8/chords"),
    ],
}

_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


# ----------------------------------------------------------------------------
# Ctrl+C 友好：非主线程（Pool 的 4 个管理线程、队列 feeder 线程）被 Ctrl+C 波及时
# 会抛 KeyboardInterrupt/InterruptedError 并打出 "Exception in thread ..."；
# 这些是收尾噪声，直接吞掉；真正的异常仍走默认打印。
# ----------------------------------------------------------------------------
def install_quiet_excepthook():
    import threading

    if getattr(threading, "_quiet_hook_installed", False):
        return
    orig = threading.__excepthook__

    def hook(args):
        if isinstance(args.exc_value,
                      (KeyboardInterrupt, InterruptedError, SystemExit,
                       BrokenPipeError)):
            return
        orig(args)

    threading.excepthook = hook
    threading._quiet_hook_installed = True


# ----------------------------------------------------------------------------
# 命名：MIDI 相对路径 -> 输出目录（深度照搬源目录，文件名去掉 .mid 变目录名）
# ----------------------------------------------------------------------------
def name_of(rel_path, out_dir=None, max_total=240):
    """<子目录>/<文件名>.mid -> <子目录>/<文件名>（逐层照搬源目录深度）。

    只在拼出的绝对路径超过 max_total（Windows 260 限制）时，才**逐层等长缩写**
    目录/文件名（深度不变），末层加 8 位哈希保证唯一；极端情况才退化为根下扁平。
    """
    rel = os.path.normpath(rel_path)
    if rel.lower().endswith(".mid"):
        rel = rel[:-4]
    rel = os.sep.join(_BAD.sub("_", part) for part in rel.split(os.sep))
    if out_dir is None:
        return rel
    if len(os.path.join(out_dir, rel, "features.npz")) <= max_total:
        return rel

    h = hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:8]
    parts = rel.split(os.sep)
    for lim in (24, 18, 14, 10, 8, 6):
        cand = [(p[:lim].rstrip(" ._") or "m") for p in parts]
        cand[-1] = "%s_%s" % (cand[-1], h)
        name = os.sep.join(cand)
        if len(os.path.join(out_dir, name, "features.npz")) <= max_total:
            return name
    return "_" + h


def seed_of(name, seed_base=0):
    return seed_base + (int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8],
                             16) % 900000)


# ----------------------------------------------------------------------------
# 解析
# ----------------------------------------------------------------------------
def load_notes(path):
    pm = pretty_midi.PrettyMIDI(path)
    notes = []
    for inst in pm.instruments:
        for n in inst.notes:
            notes.append((n.pitch, float(n.start), float(n.end), int(n.velocity)))
    notes.sort(key=lambda x: (x[1], x[0]))
    return notes


# ----------------------------------------------------------------------------
# 扰动（确定性，由 seed 决定）
# ----------------------------------------------------------------------------
EXTREME = [
    dict(shift=-12, vscale=1.0, sigma_ms=8, dscale=1.0, drop_p=0.0, octave_p=0.0),
    dict(shift=+12, vscale=1.0, sigma_ms=8, dscale=1.0, drop_p=0.0, octave_p=0.0),
    dict(shift=0, vscale=0.4, sigma_ms=15, dscale=0.8, drop_p=0.15, octave_p=0.0),
    dict(shift=0, vscale=1.4, sigma_ms=4, dscale=1.3, drop_p=0.0, octave_p=0.2),
]


def variant_params(i, seed_base=0):
    """由 rec 号 i（+ 数据集 seed_base）决定扰动（确定性 -> 重跑一致）。rec 0 = 干净原始。"""
    if i == 0:
        return dict(shift=0, vscale=1.0, sigma_ms=0.0, dscale=1.0,
                    drop_p=0.0, octave_p=0.0)
    rng = random.Random(seed_base + 1000 + i)
    if rng.random() < 0.15:                       # 15% 概率注入极端档
        return dict(EXTREME[rng.randrange(len(EXTREME))])
    return dict(
        shift=rng.randint(-12, 12),
        vscale=rng.uniform(0.4, 1.4),
        sigma_ms=rng.uniform(3.0, 15.0),
        dscale=rng.uniform(0.7, 1.3),
        drop_p=rng.choice([0.0, 0.0, 0.1]),
        octave_p=rng.choice([0.0, 0.1]),
    )


def perturb(notes, rng, shift, vscale, sigma_ms, dscale, drop_p=0.0, octave_p=0.0):
    out = []
    for pitch, start, end, vel in notes:
        s = max(0.0, start + rng.gauss(0.0, sigma_ms / 1000.0))
        dur = max(0.05, (end - start) * dscale)
        p = pitch + shift
        if not (NOTE_MIN <= p <= NOTE_MAX):
            continue
        v = int(round(min(127, max(1, vel * vscale))))
        if drop_p > 0 and rng.random() < drop_p:
            continue
        out.append((p, s, s + dur, v))
        if octave_p > 0 and rng.random() < octave_p:
            po = p + 12
            if NOTE_MIN <= po <= NOTE_MAX:
                out.append((po, s, s + dur, max(1, int(v * 0.8))))
    out.sort(key=lambda x: (x[1], x[0]))
    return out


# ----------------------------------------------------------------------------
# 渲染 / 事件
# ----------------------------------------------------------------------------
def write_wav(path, x, sr=SR):
    import wave
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():          # 插件偶发 NaN/Inf：清零，别写进训练数据
        x = np.nan_to_num(x, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def notes_to_events(notes, sr, hop_samples, rng):
    evs = []

    def add(sample, status, **kw):
        rec = {"sample": int(round(sample)),
               "t_sec": round(sample / float(sr), 4),
               "b0": 0, "b1": 0, "b2": 0,
               "status": status, "channel": 0}
        rec.update(kw)
        evs.append(rec)

    for pitch, start, end, vel in notes:
        add(int(round(start * sr)), "note_on", note=pitch, velocity=vel)
        add(int(round(end * sr)), "note_off", note=pitch)
    if notes:
        total = max(end for _, _, end, _ in notes)
        for k in range(max(1, int(total // 1.5))):
            tt = rng.uniform(0, total)
            add(int(round(tt * sr)), "cc", controller=64,
                value=127 if (k % 2 == 0) else 0)
    evs.sort(key=lambda e: e["sample"])
    return evs


def evs_to_midi(evs):
    """events.jsonl 的 dict 列表 -> [(sample, b0, b1, b2), ...]，供 VST 渲染。"""
    out = []
    for e in evs:
        st = e["status"]
        if st == "note_on":
            b0, b1, b2 = 0x90, e["note"], e["velocity"]
        elif st == "note_off":
            b0, b1, b2 = 0x80, e["note"], 0
        elif st == "cc":
            b0, b1, b2 = 0xB0, e["controller"], e["value"]
        else:
            continue
        out.append((e["sample"], b0, b1, b2))
    return out


# ----------------------------------------------------------------------------
# 阶段 1：建 sources.txt（name<TAB>path，行号仅用于排序参考）
# ----------------------------------------------------------------------------
def collect_midis(src):
    paths = []
    for dp, _, fnames in os.walk(src):
        for fn in fnames:
            if fn.lower().endswith(".mid"):
                paths.append(os.path.join(dp, fn))
    paths.sort()
    return paths


def build_index(src, out_dir=None):
    """[(name, rel_path, abs_path)]，按 abs_path 排序（稳定）。name 是相对输出路径。"""
    items = []
    seen = {}
    for p in collect_midis(src):
        rel = os.path.relpath(p, src)
        name = name_of(rel, out_dir)
        key = name.lower()                     # Windows 大小写不敏感
        if key in seen:                        # 撞名（仅超长压缩时才可能）加后缀
            k = 1
            while ("%s_%d" % (key, k)) in seen:
                k += 1
            name = "%s_%d" % (name, k)
            key = name.lower()
        seen[key] = p
        items.append((name, rel, p))
    return items


def write_index(items, out_dir, rebuild=False):
    os.makedirs(out_dir, exist_ok=True)
    stxt = os.path.join(out_dir, "sources.txt")
    if rebuild or not os.path.exists(stxt):
        with open(stxt, "w", encoding="utf-8") as f:
            for name, rel, p in items:
                f.write("%s\t%s\n" % (name, p))
        print("写入 %s ：%d 个源 MIDI（目录名由 MIDI 相对路径生成）"
              % (stxt, len(items)))
        return items
    with open(stxt, encoding="utf-8") as f:
        cached = [l.rstrip("\n") for l in f if l.strip()]
    if len(cached) != len(items) or any("\t" not in l for l in cached):
        with open(stxt, "w", encoding="utf-8") as f:
            for name, rel, p in items:
                f.write("%s\t%s\n" % (name, p))
        print("刷新 %s ：%d 个源 MIDI（旧清单 %d 行/格式不同）"
              % (stxt, len(items), len(cached)))
        return items
    items = []
    for line in cached:
        name, p = line.split("\t", 1)
        items.append((name, os.path.relpath(p, os.path.dirname(stxt)), p))
    print("复用 %s ：%d 个源 MIDI" % (stxt, len(items)))
    return items


# ----------------------------------------------------------------------------
# 阶段 2：worker（每个 mid 独立、确定性）
# ----------------------------------------------------------------------------
# 每个 worker 进程绑一个常驻 VST 实例：init 时 load 一次，之后从队列里
# 一个接一个领任务，收工时（进程退出）才 unload。避免每段付 ~2.5s 插件初始化。
_RENDER_CFG = {"reuse": False, "sr": SR, "block": 512,
               "tail_s": 0.6, "flush_s": 3.0}


def worker_init(vst_path, sr, block, tail_s, flush_s, reuse):
    global _RENDER_CFG
    _RENDER_CFG = {"reuse": bool(reuse), "sr": int(sr), "block": int(block),
                   "tail_s": float(tail_s), "flush_s": float(flush_s)}
    install_quiet_excepthook()
    # Ctrl+C 由主进程统一处理：worker 忽略 SIGINT，否则会在子进程里抛 KeyboardInterrupt
    # 并打一堆 "Exception in thread ..." 噪声
    try:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:                         # noqa: BLE001
        pass
    if reuse:
        import atexit
        get_renderer(vst_path=vst_path, sr=sr, block=block,
                     tail_s=tail_s, flush_s=flush_s)
        atexit.register(close_renderer)     # 正常退出时收工才卸插件


def _render_one(evs):
    """复用常驻实例渲染；--no-reuse-vst 时退回「每次新建实例」。"""
    midi = evs_to_midi(evs)
    if _RENDER_CFG["reuse"]:
        return get_renderer().render(midi)
    return render_midi(midi, _RENDER_CFG["sr"], block=_RENDER_CFG["block"])


def worker(arg):
    (name, path, out_dir, sr, hop_ms, want_feat, seed_base, force,
     clean) = arg
    rec = os.path.join(out_dir, name)
    wav = os.path.join(rec, "out.wav")
    evp = os.path.join(rec, "events.jsonl")
    ftp = os.path.join(rec, "features.npz")
    if not force and os.path.exists(wav) and os.path.exists(evp) \
            and (not want_feat or features_ok(ftp)):
        return (name, "skip")
    try:
        notes = load_notes(path)
        if not notes:
            return (name, "empty")
        seed = seed_of(name, seed_base)
        p = (dict(shift=0, vscale=1.0, sigma_ms=0.0, dscale=1.0,
                  drop_p=0.0, octave_p=0.0) if clean
             else variant_params(seed, 0))
        vnotes = perturb(notes, random.Random(seed + 1), **p)
        if not vnotes:
            return (name, "dropped")
        os.makedirs(rec, exist_ok=True)
        rng = random.Random(seed + 2)
        evs = notes_to_events(vnotes, sr,
                              int(round(sr * hop_ms / 1000.0)), rng)
        with open(evp, "w", encoding="utf-8") as f:
            for e in evs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        # 目标音频 = 真实 VST 离线渲染（与 events.jsonl 同一份事件，确保同源）
        render = _render_one(evs)
        write_wav(wav, render)
        meta = {"name": name, "source": path, "seed": seed, "variant": p,
                "n_notes": len(vnotes), "n_events": len(evs),
                "sample_rate": sr, "hop_ms": hop_ms,
                "duration_sec": round(len(render) / float(sr), 3),
                # 渲染标定（数据侧的溯源：这段 wav 是哪套 gain 渲的）
                "gain_sig": _gsig, "gain": _gain}
        with open(os.path.join(rec, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        if want_feat:
            from serialize import serialize_recording
            serialize_recording(rec, hop_ms=hop_ms)
        return (name, "ok", len(vnotes), round(len(render) / float(sr), 2))
    except Exception as e:  # noqa: BLE001
        import traceback
        return (name, "err:%s: %s" % (type(e).__name__, e),
                traceback.format_exc())


# npz 里的成员名带 .npy 后缀（zip 里每个数组一个 .npy）
_NPZ_KEYS = {"%s.npy" % k for k in
             ("note", "onset", "velocity", "pedal", "mel_in", "cqt_in", "meta")}


def features_ok(path):
    """轻量校验 features.npz：能否打开 zip、必备成员在不在、meta 可读。

    被强杀的渲染会留下截断的 npz（解压时报 invalid block type），
    这种「文件存在但内容坏」必须重新渲染，只看 exists() 会永远跳过。
    """
    if not os.path.exists(path):
        return False
    try:
        import zipfile
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if not _NPZ_KEYS <= names:
                return False
            z.read("meta.npy")                 # 顺手验证一处解压
        return True
    except Exception:                          # noqa: BLE001
        return False


def need_work(name, out_dir, want_feat, force):
    if force:
        return True
    rec = os.path.join(out_dir, name)
    if not (os.path.exists(os.path.join(rec, "out.wav"))
            and os.path.exists(os.path.join(rec, "events.jsonl"))):
        return True
    if not want_feat:
        return False
    return not features_ok(os.path.join(rec, "features.npz"))


# ----------------------------------------------------------------------------
# 单个 (src -> out) 对的完整流程
# ----------------------------------------------------------------------------
def run_pair(src, out_dir, args, seed_base=0):
    print("\n%s\n== %s\n   -> %s" % ("=" * 70, src, out_dir))
    if not os.path.isdir(src):
        print("源目录不存在，跳过")
        return
    items = build_index(src, out_dir)
    if not items:
        print("源目录没有 .mid，跳过")
        return
    items = write_index(items, out_dir, rebuild=args.rebuild)
    if args.build_only:
        return

    lim = args.limit if args.limit > 0 else len(items)
    lim = min(lim, len(items))
    tasks = [(name, p, out_dir, args.sr, args.hop_ms, args.features,
              seed_base, args.force, (k == 0))
             for k, (name, _rel, p) in enumerate(items[:lim])]
    todo = sum(1 for t in tasks if need_work(t[0], out_dir, args.features,
                                            args.force))
    print("共 %d 个 mid，其中 %d 个待渲染/待补（workers=%d features=%s）"
          % (lim, todo, args.workers, args.features), flush=True)
    if todo == 0:
        return

    t0 = last = time.time()
    last_ok = 0
    done = ok = dr = emp = err = skip = 0
    abort = None
    vst_path = args.vst_path or _default_piano_vst()
    print("VST: %s  常驻复用=%s  flush=%.1fs（每 worker 一个实例，收工才卸）"
          % (vst_path, args.reuse_vst, args.vst_flush_sec), flush=True)
    pool = Pool(processes=args.workers, initializer=worker_init,
                initargs=(vst_path, args.sr, 512, 0.6, args.vst_flush_sec,
                          args.reuse_vst))
    try:
        for res in pool.imap_unordered(worker, tasks, chunksize=1):
            status = res[1]
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            elif status in ("dropped", "empty"):
                emp += 1
            else:
                # 任何异常 = 立即停止全部（杀掉池里所有 worker，不再开始新任务）
                err += 1
                abort = res
                print("\n!!! 渲染失败，立即停止全部任务：%s" % res[0], flush=True)
                print("    %s" % status, flush=True)
                if len(res) > 2 and res[2]:
                    print("    --- traceback ---\n%s" % res[2], flush=True)
                pool.terminate()
                break
            done += 1
            now = time.time()
            # 进度：每 5 秒必报一次（被重定向到文件也能看到），不静默
            if (done == len(tasks) or done % 25 == 0
                    or (now - last) >= args.report_sec):
                dt = now - last
                d_ok = ok - last_ok
                last, last_ok = now, ok
                el = now - t0
                # 速率只按「真正渲染完的 ok」算；skip 是瞬间完成的，混进去会虚高到几百/s
                rate_all = ok / max(1e-9, el)
                rate_inst = d_ok / max(1e-9, dt)
                rate = rate_all if ok >= 20 else rate_inst
                left = max(0, todo - ok)
                eta_txt = ("剩余 %.1fmin" % (left / rate / 60.0)
                           if rate > 1e-9 else "剩余 --")
                print("  [%d/%d %.1f%%] ok=%d skip=%d 空=%d 错=%d | "
                      "渲染 %.2f/s(瞬时 %.2f/s) 剩 %d 段 | 已用 %.1fmin %s"
                      % (done, len(tasks), 100.0 * done / len(tasks), ok, skip,
                         emp, err, rate_all, rate_inst, left, el / 60.0,
                         eta_txt), flush=True)
    except (KeyboardInterrupt, InterruptedError):
        # Ctrl+C / EINTR：安静收尾，不打 traceback
        print("\n收到 Ctrl+C，正在终止所有渲染进程...", flush=True)
        pool.terminate()
        pool.join()
        print("已终止。已完成的目录都在盘上，重跑同一命令会 skip 它们。", flush=True)
        return {"aborted": True, "interrupted": True, "ok": ok, "skip": skip,
                "done": done, "total": len(tasks)}
    except BaseException as e:                    # 池崩（如 OOM 子进程被杀）
        print("\n!!! 并行池异常，立即停止全部任务：%s: %s"
              % (type(e).__name__, e), flush=True)
        pool.terminate()
        pool.join()
        raise
    else:
        pool.close()
        pool.join()
    finally:
        if pool._state != "TERMINATE":            # noqa: SLF001
            try:
                pool.terminate()
                pool.join()
            except Exception:                     # noqa: BLE001
                pass

    if abort is not None:
        print("已中止：共完成 %d 个（ok=%d skip=%d），其余任务未执行。"
              "修复后重跑同一条命令会从断点继续。" % (done, ok, skip), flush=True)
        return {"aborted": True, "err": abort, "ok": ok, "skip": skip,
                "done": done, "total": len(tasks)}

    print("完成：ok=%d skip=%d 空/丢弃=%d 错误=%d 共 %d，用时 %.1fmin"
          % (ok, skip, emp, err, lim, (time.time() - t0) / 60.0), flush=True)
    return {"aborted": False, "ok": ok, "skip": skip, "empty": emp,
            "err": 0, "done": done, "total": len(tasks)}


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ardour8", choices=sorted(PAIR_PRESETS),
                    help="预置的 (src -> out) 一对一映射")
    ap.add_argument("--pair", action="append", default=[],
                    metavar="SRC::OUT", help="自定义映射，可重复")
    ap.add_argument("--src", default=None, help="单对模式：源目录")
    ap.add_argument("--out", default=None, help="单对模式：输出根目录")
    ap.add_argument("--build-only", action="store_true",
                    help="只生成 sources.txt，不渲染")
    ap.add_argument("--rebuild", action="store_true", help="强制重建 sources.txt")
    ap.add_argument("--limit", type=int, default=0,
                    help="每对一个源目录只处理前 N 个 .mid（0=全量）")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--features", action="store_true", default=True,
                    help="渲染后直接算 mel/cqt 写 features.npz（默认开）")
    ap.add_argument("--no-features", dest="features", action="store_false")
    ap.add_argument("--build", action="store_true",
                    help="全部渲染完后自动跑 build_dataset 生成 manifest/stats")
    ap.add_argument("--report-sec", type=float, default=5.0,
                    help="进度刷新的最大间隔（秒）；有完成事件也会刷")
    ap.add_argument("--no-reuse-vst", dest="reuse_vst", action="store_false",
                    default=True,
                    help="关闭「每 worker 常驻一个 VST 实例」，退回每段新建实例")
    ap.add_argument("--vst-flush-sec", type=float, default=3.0,
                    help="复用实例时两段之间跑掉的静音时长（清混响尾巴，默认 3s）")
    ap.add_argument("--vst-path", default=None, help="指定插件路径（默认自动找 Pianoteq）")
    ap.add_argument("--force", action="store_true", help="已存在的目录也重渲染")
    ap.add_argument("--sr", type=int, default=SR)
    ap.add_argument("--hop-ms", type=float, default=HOP_MS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    install_quiet_excepthook()
    random.seed(args.seed)

    pairs = []
    if args.src and args.out:
        pairs.append((args.src, args.out))
    for spec in args.pair:
        assert "::" in spec, "--pair 格式为 SRC::OUT"
        s, o = spec.split("::", 1)
        pairs.append((s, o))
    if not pairs:
        pairs = list(PAIR_PRESETS[args.preset])

    outs = []
    for k, (src, out) in enumerate(pairs):
        out_dir = out if os.path.isabs(out) else os.path.join(HERE, out)
        res = run_pair(src, out_dir, args, seed_base=k * 100000)
        outs.append(out_dir)
        if res and res.get("interrupted"):
            raise SystemExit(130)
        if res and res.get("aborted"):
            print("\n!!! 已中止：%s 出现异常，后续目录/manifest 全部跳过。"
                  % out_dir, flush=True)
            raise SystemExit(1)

    if args.build:
        import build_dataset
        for out_dir in outs:
            print("\n%s\n== build_dataset %s" % ("=" * 70, out_dir))
            sys.argv = ["build_dataset", out_dir, "--hop-ms", str(args.hop_ms)]
            build_dataset.main()


if __name__ == "__main__":
    main()
