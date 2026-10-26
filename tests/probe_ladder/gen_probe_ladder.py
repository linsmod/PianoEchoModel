# -*- coding: utf-8 -*-
"""gen_probe_ladder.py -- 难度阶梯公开探针集（chroma12 委员会强化任务 P1-3）

委员会持有的**公开**探针（非盲测，可入 git）：按已知难点分层专造，让参赛
者自测「下一个改进目标」的分辨率（现 canary 仅 3 段，只够 intake 冒烟）。
与 OM3 滚动盲测正交：探针集固定公开（sha256 清单 `probe_ladder_manifest.json`
登记，改动走 H7 变更流）；盲测按新种子重造防背题，互不复用。

格设计（难度阶梯，每格 3 段，共 96 段；格 ID 写进 meta.scenario ->
eval_echo_gap 的 per_scenario 逐格出数，即「全格基线成绩」载体）：

  A cs  和弦规模 {s2,s3,s4,s5+} × 音区 {low,mid,high}      12 格 36 段
        同格内键全部落该音区；滚奏 0–24ms（<30ms 和弦组窗）；持续
        0.3–1.2s；2–3 个和弦连排（A.7 和弦完整率 + A.10 复音分层载体）
  B hd  长持续 {d03,d20,d40}（0.3/2/4s）× 音区              9 格 27 段
        单音 2–3 个，格定持续 ±20ms（A.6 长音分母 + 时值分层载体）
  C ra  同键 reattack × 音区                                3 格  9 段
        2–4s 长音中段同键真实重复击发 1–2 次（间隔 150–400ms）——
        考「长衰减中检出真 reattack 且不产幻影」【E1/E13】
  D ch  和弦规模 {c2,c3,c4} × 根音长持续 {h2,h4}            6 格 18 段
        低音根音 2/4s 长持续 + 上方音 0.3–0.8s（和弦保持交互）
  E cr  和弦内 reattack {c2,c4}                             2 格  6 段
        块状和弦中非最低键中段同键再击（reattack_rate 和弦版载体）

音区口径 = pk_contract.PITCH_BUCKETS（low 21–59 / mid 60–83 / high 84–108）。
力度 8 档（分层口径同 chroma12）。段名 pl_ 前缀天然满足探针 p* 恒归
dev_test；manifest 段名带 `probe_ladder__` 命名空间（split_manifest 子
目录机制），`eval_echo_gap --root dataset/probe_ladder` 直接可评。

产出：
  dataset/probe_ladder/<seg>/out.wav + events.jsonl + meta.json
  tests/probe_ladder/gt/<seg>.jsonl           （GT 公开副本，入 git）
  tests/probe_ladder/probe_ladder_manifest.json（sha256 清单，H7 登记）

用法（全链）：
  H:\\Python\\Python310\\python.exe tests/probe_ladder/gen_probe_ladder.py
  H:\\Python\\Python310\\python.exe split_manifest.py --root dataset/probe_ladder --ratios 0 0 0 1
  H:\\Python\\Python310\\python.exe eval_echo_gap.py --ckpt runs/bridge/<ref>/best.pt --root dataset/probe_ladder
"""
import argparse
import json
import os
import sys
import time
import wave
import zlib
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from gain_config import GAIN as DEFAULT_GAIN, REF_PEAK, TARGET_PEAK  # noqa: E402
from pk_contract import PITCH_BUCKETS, file_sha256                   # noqa: E402
from vst_render import close_renderer, get_renderer                  # noqa: E402

SR = 48000
TAIL_S = 0.30
PRE_SIL = (0.15, 0.40)
VEL_LEVELS = (16, 32, 48, 64, 80, 96, 112, 127)
SEED = 20261026
REPS = 3                                    # 每格段数（任务文档：每格 ≥3）
MANIFEST_NAME = "probe_ladder_manifest.json"
REGIONS = {lab: (lo, hi) for lab, lo, hi in PITCH_BUCKETS}
SCALES = ("s2", "s3", "s4", "s5p")          # 和弦规模 {2,3,4,5+}
HOLDS = ("d03", "d20", "d40")               # 长持续 {0.3,2,4}s
HOLD_SEC = {"d03": 0.30, "d20": 2.00, "d40": 4.00}


def _vel(rng):
    return int(rng.choice(VEL_LEVELS))


def _region_keys(rng, region, n):
    """音区内取 n 个不同键。"""
    lo, hi = REGIONS[region]
    return sorted(rng.choice(np.arange(lo, hi + 1), size=n, replace=False))


def _push(seq, sounding, pitch, t_on, dur, vel):
    """同键交叠顺移（MIDI 同键不可交叠，与 chroma12 生成器同规则）。"""
    off = sounding.get(pitch)
    if off is not None and t_on < off + 0.01:
        t_on = off + 0.01
    seq.append((int(pitch), round(t_on, 4), round(t_on + dur, 4), int(vel)))
    sounding[pitch] = t_on + dur
    return t_on + dur


# ---------------------------------------------------------------- 格规划器
def plan_cs(rng, scale, region):
    """A：和弦规模 × 音区。滚奏 0–24ms，持续 0.3–1.2s，2–3 和弦连排。"""
    n = 5 + rng.randint(0, 2) if scale == "s5p" else int(scale[1])
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    for _c in range(rng.randint(2, 4)):
        keys = _region_keys(rng, region, n)
        cv = _vel(rng)
        for i, k in enumerate(keys):
            _push(seq, sounding, k, t + 0.024 * i * rng.random(),
                  rng.uniform(0.3, 1.2),
                  int(max(1, min(127, cv + rng.randint(-3, 3)))))
        t = max(sounding[k] for k in keys) + rng.uniform(0.15, 0.40)
    return seq


def plan_hd(rng, hold, region):
    """B：长持续 × 音区。单音 2–3 个，格定持续 ±20ms。"""
    base = HOLD_SEC[hold]
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    for _n in range(rng.randint(2, 4)):
        p = _region_keys(rng, region, 1)[0]
        t = _push(seq, sounding, p, t, base + rng.uniform(-0.02, 0.02),
                  _vel(rng)) + rng.uniform(0.15, 0.35)
    return seq


def plan_ra(rng, region):
    """C：同键 reattack。长音 2–4s 中段真实重复击发 1–2 次（间隔 150–400ms，
    短音 0.15–0.3s），考长衰减中的真 reattack 检出【E1/E13】。"""
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    for _n in range(2):
        p = _region_keys(rng, region, 1)[0]
        v = _vel(rng)
        t = _push(seq, sounding, p, t, rng.uniform(2.0, 4.0), v)
        for _r in range(rng.randint(1, 3)):     # 1–2 次同键再击
            t = _push(seq, sounding, p, t + rng.uniform(0.15, 0.40),
                      rng.uniform(0.15, 0.30), v)
        t = t + rng.uniform(0.2, 0.5)
    return seq


def plan_ch(rng, scale, hold):
    """D：和弦 × 根音长持续。最低键（根音）2/4s 长持续，上方音 0.3–0.8s。"""
    n = int(scale[1])
    root_hold = {"h2": 2.0, "h4": 4.0}[hold]
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    for _c in range(rng.randint(1, 3)):
        region = "low" if rng.random() < 0.6 else "mid"
        keys = _region_keys(rng, region, n)
        cv = _vel(rng)
        root = keys[0]
        _push(seq, sounding, root, t, root_hold + rng.uniform(-0.05, 0.05),
              cv)
        for k in keys[1:]:
            _push(seq, sounding, k, t + rng.uniform(0.0, 0.024),
                  rng.uniform(0.3, 0.8),
                  int(max(1, min(127, cv + rng.randint(-3, 3)))))
        t = sounding[root] + rng.uniform(0.2, 0.4)
    return seq


def plan_cr(rng, scale):
    """E：和弦内 reattack。块状和弦（全键同起 0–24ms），非最低键在长持续
    中段 off 后同键再击一次（reattack_rate 的和弦版载体）。"""
    n = 4 if scale == "c4" else 2
    seq, sounding = [], {}
    t = rng.uniform(*PRE_SIL)
    for _c in range(rng.randint(1, 3)):
        keys = _region_keys(rng, "mid" if rng.random() < 0.5 else "low", n)
        cv = _vel(rng)
        hold = rng.uniform(1.5, 2.5)
        for i, k in enumerate(keys):
            _push(seq, sounding, k, t + 0.024 * i * rng.random(), hold,
                  int(max(1, min(127, cv + rng.randint(-3, 3)))))
        # 非最低键：长音中段 off 后 150–350ms 同键再击 0.3s
        k = keys[rng.randint(1, len(keys))] if len(keys) > 1 else keys[0]
        _push(seq, sounding, k, sounding[k] + rng.uniform(0.15, 0.35),
              0.30, cv)
        t = max(sounding.values()) + rng.uniform(0.2, 0.4)
    return seq


# ---------------------------------------------------------------- 格表
def build_grid():
    """[(seg_name, grid_id, planner, params)]——确定性顺序，改动=H7 变更流。"""
    out = []
    for s in SCALES:                                   # A：12 格 36 段
        for r in ("low", "mid", "high"):
            gid = "cs_%s_%s" % (s, r)
            for i in range(REPS):
                out.append(("pl_a_%s_%s_%d" % (s, r, i), gid, plan_cs,
                            {"scale": s, "region": r}))
    for h in HOLDS:                                    # B：9 格 27 段
        for r in ("low", "mid", "high"):
            gid = "hd_%s_%s" % (h, r)
            for i in range(REPS):
                out.append(("pl_b_%s_%s_%d" % (h, r, i), gid, plan_hd,
                            {"hold": h, "region": r}))
    for r in ("low", "mid", "high"):                   # C：3 格 9 段
        gid = "ra_%s" % r
        for i in range(REPS):
            out.append(("pl_c_ra_%s_%d" % (r, i), gid, plan_ra,
                        {"region": r}))
    for s in ("c2", "c3", "c4"):                       # D：6 格 18 段
        for h in ("h2", "h4"):
            gid = "ch_%s_%s" % (s, h)
            for i in range(REPS):
                out.append(("pl_d_%s_%s_%d" % (s, h, i), gid, plan_ch,
                            {"scale": s, "hold": h}))
    for s in ("c2", "c4"):                             # E：2 格 6 段
        gid = "cr_%s" % s
        for i in range(REPS):
            out.append(("pl_e_%s_%d" % (s, i), gid, plan_cr, {"scale": s}))
    return out


GRIDS_DEF = {
    "cs": "和弦规模 {s2,s3,s4,s5+} × 音区 {low,mid,high}；滚奏 0-24ms、"
          "持续 0.3-1.2s、2-3 和弦连排",
    "hd": "长持续 {d03,d20,d40}=0.3/2/4s × 音区；单音 2-3 个",
    "ra": "同键 reattack × 音区；长音 2-4s 中段 1-2 次真实再击"
          "（间隔 150-400ms）",
    "ch": "和弦规模 {c2,c3,c4} × 根音长持续 {h2,h4}=2/4s",
    "cr": "和弦内 reattack {c2,c4}；块状和弦非最低键中段同键再击",
}


# ---------------------------------------------------------------- 渲染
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
    get_renderer(vst_path=vst_path, sr=sr, block=block, tail_s=tail_s,
                 flush_s=flush_s, gain=None)
    import atexit
    atexit.register(close_renderer)


def worker(arg):
    (name, grid_id, seq, out_dir, sr, force) = arg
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
        evs.sort(key=lambda e: e["sample"])
        with open(evp, "w", encoding="utf-8") as f:
            for e in evs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        audio = get_renderer().render(midi, tail_s=TAIL_S)
        write_wav(wav, audio, sr)
        meta = {"name": name, "scenario": grid_id,        # 格 ID=逐格评测键
                "seq": [{"pitch": p, "t_on": a, "t_off": b, "velocity": v}
                        for p, a, b, v in seq],
                "gain": DEFAULT_GAIN, "ref_peak": REF_PEAK,
                "target_peak": TARGET_PEAK,
                "total_sec": round(len(audio) / float(sr), 3)}
        with open(os.path.join(rec, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return (name, "ok", round(len(audio) / float(sr), 2))
    except Exception as e:                                # noqa: BLE001
        return (name, "error: %s: %s" % (type(e).__name__, e), 0.0)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "dataset",
                                                  "probe_ladder"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--vst-path", default=None)
    ap.add_argument("--vst-flush-sec", type=float, default=2.0)
    args = ap.parse_args()

    grid = build_grid()
    jobs = []
    for name, gid, planner, params in grid:
        rng = np.random.RandomState(
            (args.seed + zlib.crc32(name.encode())) % (2 ** 31))
        seq = planner(rng, **params)
        if not seq:
            raise RuntimeError("空段规划：%s" % name)
        jobs.append((name, gid, seq, args.out, SR, args.force))
    print("probe_ladder：%d 格 %d 段（每格 %d 段）-> %s"
          % (len({j[1] for j in jobs}), len(jobs), REPS, args.out),
          flush=True)

    errs, durs = [], []
    if args.workers > 1:
        pool = Pool(args.workers, initializer=worker_init,
                    initargs=(args.vst_path, SR, 512, TAIL_S,
                              args.vst_flush_sec))
        try:
            results = pool.map(worker, jobs)
        finally:
            # 兜底：terminate 强清场，不依赖可能卡死的 join。VST 实例释放
            # 偶发挂起会让主进程随 Pool.__exit__ 的 join 永不返回，导致
            # worker 进程驻留、其内 Pianoteq 引擎线程持续空转占满 CPU
            # （本轮 P1-3 第一次跑就因 join 卡死留下 16 个孤儿进程）。
            pool.terminate()
            pool.join()
    else:
        worker_init(args.vst_path, SR, 512, TAIL_S, args.vst_flush_sec)
        results = [worker(j) for j in jobs]
        close_renderer()
    for name, st, dur in results:
        if st.startswith("error"):
            errs.append((name, st))
        else:
            durs.append(dur)
        if not st.startswith("error") and st != "skip":
            print("  %-22s %s %.1fs" % (name, st, dur), flush=True)
    if errs:
        for n, s in errs:
            print("!! %s %s" % (n, s))
        return 1

    # GT 公开副本（入 git）
    gt_dir = os.path.join(HERE, "gt")
    os.makedirs(gt_dir, exist_ok=True)
    # sha256 清单（H7 登记；改动走变更流）
    segs = {}
    for name, gid, _planner, params in grid:
        rec = os.path.join(args.out, name)
        wav, evp = os.path.join(rec, "out.wav"), os.path.join(rec,
                                                              "events.jsonl")
        if not (os.path.exists(wav) and os.path.exists(evp)):
            print("!! 缺产物：%s" % name)
            return 1
        import shutil
        shutil.copyfile(evp, os.path.join(gt_dir, name + ".jsonl"))
        with open(evp, encoding="utf-8") as f:
            n_ev = sum(1 for line in f if line.strip())
        segs[name] = {"grid": gid.split("_")[0],
                      "grid_id": gid,
                      "params": params,
                      "n_events": n_ev,
                      "wav_sha256": file_sha256(wav),
                      "events_sha256": file_sha256(evp)}
    man = {"schema": "probe_ladder/v1",
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "seed": args.seed, "reps_per_grid": REPS,
           "grids": GRIDS_DEF,
           "region_buckets": {lab: [lo, hi] for lab, lo, hi in PITCH_BUCKETS},
           "n_segments": len(segs),
           "generator": "tests/probe_ladder/gen_probe_ladder.py",
           "generator_sha256": file_sha256(os.path.abspath(__file__)),
           "note": "公开探针（非盲测）：清单改动走 H7 变更流；重生成必须"
                   "同 seed 同生成器（wav sha256 应逐段一致）",
           "segments": segs}
    with open(os.path.join(HERE, MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    print("manifest：%s（%d 段）" % (MANIFEST_NAME, len(segs)))
    print("下一步：split_manifest --root %s --ratios 0 0 0 1 && "
          "eval_echo_gap --root %s" % (args.out, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())



"""
脚本resume能力检测和改进建议
## 结论：只支持“粗粒度段级续跑”，且有几个会踩坑的边界

### 有效的部分

`worker()` 里逐段判存跳过：

```python
if not force and os.path.exists(wav) and os.path.exists(evp):
    return (name, "skip", 0.0)
```

- 粒度是**段**（每段 `out.wav` + `events.jsonl`），已完成的段在重跑时跳过，`--force` 可强制重做。
- 生成是**确定性**的：每段随机种子由 `(seed + crc32(name))` 决定，所以“跳过的段”和“重新生成的段”内容一致，这点设计是对的。
- `Pool` 被 Ctrl+C 杀掉后，已落盘的段保留，重跑会 skip 它们。

### 但有三个坑

1. **判存只看存在性，不看完整性，也不看 `meta.json`**
   `worker()` 的写盘顺序是 `events.jsonl → render → out.wav → meta.json`。如果进程在 **wav 写完、meta 未写** 的窗口被杀，重跑时 `wav` 和 `evp` 都在，会被判为“已完成”直接 skip，**`meta.json` 永远不会被补写**。
   而 `meta.json` 里的 `scenario` 正是格 ID（逐格评测的键，`eval_echo_gap` 的 `per_scenario` 载体），缺了它该段在逐格统计里会缺数或错位。

2. **非原子写入**
   `write_wav()` 直接写目标路径，没有 `.tmp + os.replace`。若在 `writeframes` 期间被杀，`out.wav` 可能是半成品；下次因“文件存在”被 skip，残缺文件就被当成成品。
   更糟的是 `main()` 末尾会把它的 `wav_sha256` 登记进 manifest（H7 变更流），**坏文件被固化进清单**——而清单的语义是“改动必须走变更流”，之后想修就得走流程。

3. **manifest 阶段只检查 wav+evp 存在**
   `main()` 里：

   ```python
   if not (os.path.exists(wav) and os.path.exists(evp)):
       print("!! 缺产物：%s" % name); return 1
   ```

   同样不查 `meta.json`，所以上面 1 的缺口不会被这一步拦住，会一路带到下游。

### 最小修复建议

- 判存条件改成 `wav + evp + meta` 三者齐全；或者更稳：在 `worker()` 最后写一个 `rec/.done` 哨兵，判存只看它。
- 写盘用临时文件 + 原子替换：

  ```python
  tmp = wav + ".tmp"
  write_wav(tmp, audio, sr)
  os.replace(tmp, wav)
  ```

  `meta.json`、`events.jsonl` 同理。
- `main()` 的产物校验也把 `meta.json` 加进去，并对 `wav` 做一次 `wave.open` 读取校验（帧数、`getnframes()>0`），避免坏文件进 manifest。
- 若想保持“存在即跳过”的轻量语义，至少在 skip 分支里补一句：`if not os.path.exists(meta): 重新生成 meta`。

一句话：**能续跑，但续跑的正确性依赖“上次是在干净边界被中断”这一假设**；一旦在写 wav / 写 meta 的中间被杀，它会静默地把残缺段当成品，并可能把坏哈希登记进 H7 清单。

---
以上为外部工具评价，改进时请根据项目实际。
"""