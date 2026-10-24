# -*- coding: utf-8 -*-
"""_render_ardour8.py -- 按 curation_plan.json 渲染 ardour8 新料（VST 离线）

两路输出：
  plan["ardour8_train"] -> dataset/scale12h/<family>/<name>/   （训练新料）
  plan["ardour8_ood"]   -> dataset/ardour8_ood/<family>/<name>/（OOD 保留集，
                           任何模型不得训练；仅作 dev_test 评测）

与 gen_chord_dataset 的差异（有意为之，见 curation_plan decisions）：
  * 干净变体：不扰动（shift/vscale/jitter 全关）、不注入 CC64 踏板；
  * events.jsonl 与 scale12b 完全同格式（note_on/note_off only）；
  * 同 pitch 重叠音符去重、音高裁剪 21..108、首音前置 ≥0.25s 静音；
  * 渲染走 vst_render（自动乘 gain_config.GAIN，NaN 清零在 write_wav）。

幂等：out.wav+events.jsonl 已存在则 skip，可断点续跑。
"""
import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gen_chord_dataset import (                     # noqa: E402
    install_quiet_excepthook, name_of, write_wav, _default_piano_vst)
import gain_config                                  # noqa: E402

SR = 48000
HOP_MS = 6.0
TAIL_S = 0.5
NOTE_MIN, NOTE_MAX = 21, 108

_CFG = {}


def _init(vst_path):
    install_quiet_excepthook()
    import signal
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:                              # noqa: BLE001
        pass
    from vst_render import get_renderer
    import atexit
    from vst_render import close_renderer
    get_renderer(vst_path=vst_path, sr=SR, block=512, tail_s=TAIL_S,
                 flush_s=3.0)
    atexit.register(close_renderer)


def _parse_clean(path):
    """与 _curate_scale12h._parse_one 完全同逻辑的干净解析（不含过滤）。"""
    import warnings
    warnings.filterwarnings("ignore")
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(path)
    raw = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            raw.append((n.pitch, float(n.start), float(n.end),
                        int(n.velocity)))
    raw.sort(key=lambda x: (x[1], x[0]))
    out, sounding = [], {}
    for p, s, e, v in raw:
        if not (NOTE_MIN <= p <= NOTE_MAX):
            continue
        if p in sounding and sounding[p] > s:
            continue
        sounding[p] = e
        out.append((p, s, e, v))
    first = min(s for _, s, _, _ in out)
    shift = 0.25 - first if first < 0.25 else 0.0
    return [(p, round(s + shift, 4), round(e + shift, 4), v)
            for p, s, e, v in out]


def _worker(arg):
    src, rel, family, out_root = arg
    # 命名与 gen_chord_dataset 同源（含超长路径缩写保护），首层 family 前缀
    name = os.path.join(family, name_of(rel, out_root))
    rec = os.path.join(out_root, name)
    wav = os.path.join(rec, "out.wav")
    evp = os.path.join(rec, "events.jsonl")
    if os.path.exists(wav) and os.path.exists(evp):
        return (name, "skip")
    try:
        notes = _parse_clean(src)
        if not notes:
            return (name, "empty")
        midi, evs = [], []
        for p, t_on, t_off, vel in notes:
            s = int(round(t_on * SR))
            e = int(round(t_off * SR))
            midi.append((s, 0x90, p, vel))
            midi.append((e, 0x80, p, 0))
            evs.append({"sample": s, "t_sec": t_on, "b0": 0, "b1": 0,
                        "b2": 0, "status": "note_on", "channel": 0,
                        "note": p, "velocity": vel})
            evs.append({"sample": e, "t_sec": t_off, "b0": 0, "b1": 0,
                        "b2": 0, "status": "note_off", "channel": 0,
                        "note": p})
        evs.sort(key=lambda x: x["sample"])
        os.makedirs(rec, exist_ok=True)
        with open(evp, "w", encoding="utf-8") as f:
            for x in evs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        from vst_render import get_renderer
        audio = get_renderer().render(midi, tail_s=TAIL_S)
        write_wav(wav, audio)
        meta = {
            "name": name, "source": src, "family": family,
            "n_notes": len(notes), "n_events": len(evs),
            "sample_rate": SR, "hop_ms": HOP_MS,
            "duration_sec": round(len(audio) / float(SR), 3),
            "gain": gain_config.GAIN, "gain_sig": gain_config.sig(),
            "ref_peak": gain_config.REF_PEAK if hasattr(gain_config,
                                                        "REF_PEAK") else None,
            "target_peak": gain_config.TARGET_PEAK if hasattr(
                gain_config, "TARGET_PEAK") else None,
            "clean": True, "pedal": False,
        }
        with open(os.path.join(rec, "meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return (name, "ok", len(notes),
                round(len(audio) / float(SR), 2))
    except Exception as e:                          # noqa: BLE001
        import traceback
        return (name, "err:%s:%s" % (type(e).__name__, e),
                traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="dataset/scale12h/curation_plan.json")
    ap.add_argument("--train-out", default="dataset/scale12h")
    ap.add_argument("--ood-out", default="dataset/ardour8_ood")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["train", "ood", "both"],
                    default="both")
    args = ap.parse_args()
    install_quiet_excepthook()

    plan_path = os.path.join(HERE, args.plan)
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)

    tasks = []
    if args.only in ("train", "both"):
        out_root = os.path.join(HERE, args.train_out)
        for it in plan["ardour8_train"]:
            tasks.append((it["src"], it["rel"], it["family"], out_root))
    if args.only in ("ood", "both"):
        out_root = os.path.join(HERE, args.ood_out)
        for it in plan["ardour8_ood"]:
            tasks.append((it["src"], it["rel"], it["family"], out_root))
    random.Random(0).shuffle(tasks)          # 渲染顺序无关结果（确定性分段）
    print("待渲染 %d 段（workers=%d）" % (len(tasks), args.workers), flush=True)

    vst = _default_piano_vst()
    print("VST: %s" % vst, flush=True)
    t0 = time.time()
    ok = skip = 0
    with Pool(args.workers, initializer=_init, initargs=(vst,)) as pool:
        for i, res in enumerate(pool.imap_unordered(_worker, tasks,
                                                    chunksize=1), 1):
            if res[1] == "ok":
                ok += 1
            elif res[1] == "skip":
                skip += 1
            else:
                pool.terminate()
                print("!! %s -> %s" % (res[0], res[1]), flush=True)
                if len(res) > 2 and res[2]:
                    print(res[2], flush=True)
                return 1
            if i % 10 == 0 or i == len(tasks):
                print("  [%d/%d] ok=%d skip=%d (%.0fs)"
                      % (i, len(tasks), ok, skip, time.time() - t0),
                      flush=True)
    print("完成：ok=%d skip=%d，用时 %.1fs" % (ok, skip, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
