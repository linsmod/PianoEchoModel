# -*- coding: utf-8 -*-
"""_curate_scale12h.py -- 训练集减半精选（取精华 / 去糟粕 / 加新料）规划器

目标（2026-10-25）：把十二音模型（scale12b）的训练数据量减半，同时保持
分布内性能与未登录输入（OOD）泛化。只产出「选料计划」curation_plan.json，
不动任何数据；渲染/物化由 _render_ardour8.py 与后续步骤完成。

预算口径（"数据量减半"的度量）：
  * 训练数据量 = train 段音频总时长（与 pack 帧/训练窗数成正比）；
  * 目标 total_train_sec ≈ 50% × baseline（允许 47%~53%）；
  * 其中 scale12b 精选 ≈ 70%（= 35% baseline），ardour8 新料 ≈ 30%（= 15%）；
  * val / calib / dev_test 段原样保留（早停/扫阈值/评测口径与基线完全一致，
    唯一变量 = train 的构成）。

取精华（scale12b train 510 段 -> 覆盖度贪心）：
  bin = (pitch 60..71) × (vel 档 3) × (时值档 3) + 段级「同音连击」标记；
  先把 108 个音符 bin + 连击标记全覆盖（贪心：新增 bin 最多者优先，
  同新增量下取时长短者），再按 bin 稀有度均衡补齐到预算。
去糟粕 = 未被选中的段（其 bin 覆盖已被其它段替代，属冗余）。

加新料（ardour8 Progressions + Chords，全量解析后分层选）：
  干净解析（不做 gen_chord_dataset 的扰动/踏板 CC），音高裁剪到 21..108、
  同 pitch 重叠音符去重、时长 1.2~8.5s、音符数 3~96；
  分层贪心：新 pitch class > 新子树 > 新力度档，确定性 tie-break。
OOD 保留集：与训练料按「源文件」不相交，48 段，子树/pitch class 均衡，
  只进 dataset/ardour8_ood（任何模型都不许拿它训练）。

确定性：随机源仅 random.Random(SEED)，重跑逐位一致。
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

SEED = 20261025
ARDOUR = r"H:\Program Files\Ardour8\share\ardour8\media"
SRC_PAIRS = [  # (family, 源目录)
    ("a_prog", os.path.join(ARDOUR, "MIDI Progressions")),
    ("a_chords", os.path.join(ARDOUR, "MIDI Chords")),
]
NOTE_MIN, NOTE_MAX = 21, 108
VEL_BINS = ((1, 63, 0), (64, 95, 1), (96, 127, 2))
TARGET_RATIO = 0.50          # 训练总量 = 50% baseline
MIX_SCALE12B = 0.70          # 其中 scale12b 精选占 70%，ardour8 新料占 30%
OOD_N = 48                   # OOD 保留集段数（镜像 dev_test 规模）


def vel_bin(v):
    for lo, hi, b in VEL_BINS:
        if lo <= v <= hi:
            return b
    return 2


# ---------------------------------------------------------------- scale12b 侧
def load_scale12b_train(root):
    """读 train 段 meta：返回 [{name, sec, bins:set, repeat:bool}]。"""
    import split_manifest as sm
    man = sm.load(root)
    names = man["splits"]["train"]
    out = []
    all_durs = []
    metas = {}
    for n in names:
        with open(os.path.join(root, n, "meta.json"), encoding="utf-8") as f:
            m = json.load(f)
        metas[n] = m
        for e in m["seq"]:
            all_durs.append(e["t_off"] - e["t_on"])
    all_durs.sort()
    q1 = all_durs[len(all_durs) // 3]
    q2 = all_durs[2 * len(all_durs) // 3]

    def dur_bin(d):
        return 0 if d <= q1 else (1 if d <= q2 else 2)

    for n in names:
        m = metas[n]
        bins = set()
        prev_pitch = None
        repeat = False
        for e in sorted(m["seq"], key=lambda x: x["t_on"]):
            bins.add((e["pitch"], vel_bin(e["velocity"]),
                      dur_bin(e["t_off"] - e["t_on"])))
            if e["pitch"] == prev_pitch:
                repeat = True
            prev_pitch = e["pitch"]
        out.append({"name": n, "sec": float(m["total_sec"]),
                    "bins": bins, "repeat": repeat,
                    "n_notes": int(m.get("n_notes", len(m["seq"])))})
    return out, {"dur_q1": q1, "dur_q2": q2}


def greedy_select_scale12b(segs, target_sec):
    """覆盖度贪心：阶段 A 全覆盖，阶段 B 按 bin 稀有度均衡补齐。"""
    all_bins = set()
    for s in segs:
        all_bins |= s["bins"]
    uncovered = set(all_bins)
    rep_uncovered = any(s["repeat"] for s in segs)
    chosen = []
    chosen_set = set()
    cur = 0.0
    bin_count = {}

    def gain(s):
        return len(s["bins"] & uncovered) + (1 if (rep_uncovered and s["repeat"]) else 0)

    # 阶段 A：覆盖
    while uncovered or rep_uncovered:
        best = None
        for s in segs:
            if s["name"] in chosen_set:
                continue
            g = gain(s)
            if g == 0:
                continue
            key = (-g, s["sec"], s["name"])
            if best is None or key < best[0]:
                best = (key, s)
        if best is None:
            break
        s = best[1]
        chosen.append(s)
        chosen_set.add(s["name"])
        cur += s["sec"]
        uncovered -= s["bins"]
        if s["repeat"]:
            rep_uncovered = False
        for b in s["bins"]:
            bin_count[b] = bin_count.get(b, 0) + 1

    # 阶段 B：均衡补齐（稀有 bin 优先：段得分 = sum 1/(count[b]+1)）
    while cur < target_sec:
        best = None
        for s in segs:
            if s["name"] in chosen_set:
                continue
            score = sum(1.0 / (bin_count.get(b, 0) + 1) for b in s["bins"])
            key = (-score, s["name"])
            if best is None or key < best[0]:
                best = (key, s)
        if best is None:
            break
        s = best[1]
        if cur + s["sec"] > target_sec * 1.06:
            # 会明显超预算：换成不超过预算里得分最高的（尽量贴近 50%）
            alt = None
            for s2 in segs:
                if s2["name"] in chosen_set or cur + s2["sec"] > target_sec:
                    continue
                score = sum(1.0 / (bin_count.get(b, 0) + 1)
                            for b in s2["bins"])
                key = (-score, -s2["sec"], s2["name"])
                if alt is None or key < alt[0]:
                    alt = (key, s2)
            if alt is None:
                break
            s = alt[1]
        chosen.append(s)
        chosen_set.add(s["name"])
        cur += s["sec"]
        for b in s["bins"]:
            bin_count[b] = bin_count.get(b, 0) + 1
    return chosen, cur, bin_count, all_bins


# ---------------------------------------------------------------- ardour8 侧
def _parse_one(arg):
    family, path, rel = arg
    try:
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
        if not raw:
            return None
        raw.sort(key=lambda x: (x[1], x[0]))
        # 音高裁剪 + 同 pitch 重叠去重（后到的同音 on 丢弃，保 GT 干净）
        out = []
        dropped_oob = 0
        sounding = {}
        for p, s, e, v in raw:
            if not (NOTE_MIN <= p <= NOTE_MAX):
                dropped_oob += 1
                continue
            if p in sounding and sounding[p] > s:
                continue                      # 同音重叠：丢后到者
            sounding[p] = e
            out.append((p, s, e, v))
        if len(out) < 3 or len(out) > 96:
            return None
        if dropped_oob > 0.3 * len(raw):
            return None
        first = min(s for _, s, _, _ in out)
        last = max(e for _, _, e, _ in out)
        dur = last - first
        if not (1.2 <= dur <= 8.5):
            return None
        # 前移：首音至少 0.25s 前置静音（与 scale12v2 口径一致）
        shift = 0.25 - first if first < 0.25 else 0.0
        notes = [(p, round(s + shift, 4), round(e + shift, 4), v)
                 for p, s, e, v in out]
        pcs = sorted({p % 12 for p, _, _, _ in notes})
        vels = sorted({v for _, _, _, v in notes})
        # 子树（分层的 strata）：源树第一~二级目录
        parts = rel.replace("/", os.sep).split(os.sep)
        subtree = "/".join(parts[:-1]) if len(parts) > 1 else "(root)"
        return {"family": family, "path": path, "rel": rel,
                "subtree": subtree, "notes": notes,
                "dur": round(dur, 3), "n": len(notes),
                "pcs": pcs, "vels": vels}
    except Exception as e:                     # noqa: BLE001
        return {"family": family, "path": path, "rel": rel,
                "error": "%s: %s" % (type(e).__name__, e)}


def parse_ardour8(workers=12):
    tasks = []
    for family, src in SRC_PAIRS:
        if not os.path.isdir(src):
            print("!! 源目录不存在：%s" % src)
            sys.exit(1)
        for dp, _, fs in os.walk(src):
            for fn in fs:
                if fn.lower().endswith(".mid"):
                    p = os.path.join(dp, fn)
                    tasks.append((family, p, os.path.relpath(p, src)))
    tasks.sort(key=lambda t: t[1])
    print("ardour8 候选 .mid：%d 个（解析中，workers=%d）"
          % (len(tasks), workers), flush=True)
    t0 = time.time()
    ok, bad = [], 0
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_parse_one, tasks,
                                                  chunksize=16), 1):
            if i % 2000 == 0:
                print("  解析 %d/%d (%.0fs)" % (i, len(tasks),
                                                time.time() - t0), flush=True)
            if r is None or "error" in r:
                bad += 1
                continue
            ok.append(r)
    ok.sort(key=lambda r: r["path"])
    print("解析完成：可用 %d / 丢弃 %d（%.0fs）"
          % (len(ok), bad, time.time() - t0), flush=True)
    return ok


def stratified_select(cands, target_sec, rng, want_pcs=True):
    """分层贪心：新 pitch class > 新子树 > 新力度档；确定性 tie-break。"""
    remaining = sorted(cands, key=lambda r: r["path"])
    cov_pcs, cov_sub, cov_vb = set(), set(), set()
    picked, cur = [], 0.0
    while cur < target_sec and remaining:
        best, best_key = None, None
        for r in remaining:
            npcs = len({p for p in r["pcs"] if p not in cov_pcs}) \
                if want_pcs else 0
            nsub = 1 if r["subtree"] not in cov_sub else 0
            nvb = len({vel_bin(v) for v in r["vels"]} - cov_vb)
            # 少量确定性抖动打散完全同分的候选
            jitter = rng.random() * 1e-6
            key = (-(npcs * 4 + nsub * 2 + nvb), -r["dur"], jitter)
            if best_key is None or key < best_key:
                best, best_key = r, key
        picked.append(best)
        remaining.remove(best)
        cur += best["dur"]
        cov_pcs |= set(best["pcs"])
        cov_sub.add(best["subtree"])
        cov_vb |= {vel_bin(v) for v in best["vels"]}
    return picked, cur, cov_pcs, cov_sub


def pick_ood(remaining, n, rng):
    """OOD 保留集：子树轮转 + pitch class 补覆盖，确定性。"""
    by_sub = {}
    for r in remaining:
        by_sub.setdefault(r["subtree"], []).append(r)
    subs = sorted(by_sub)
    for s in subs:
        by_sub[s].sort(key=lambda r: r["path"])
    idx = {s: 0 for s in subs}
    order = list(subs)
    rng.shuffle(order)
    picked, cov_pcs = [], set()
    # 第一轮：优先补 pitch class 覆盖
    while len(picked) < n:
        progressed = False
        for s in order:
            if len(picked) >= n:
                break
            lst = by_sub[s]
            # 在该子树里找新增 pc 最多的
            cand_i, cand_gain = None, -1
            for i in range(idx[s], len(lst)):
                g = len({p for p in lst[i]["pcs"] if p not in cov_pcs})
                if g > cand_gain:
                    cand_i, cand_gain = i, g
            if cand_i is None:
                continue
            r = lst[cand_i]
            picked.append(r)
            cov_pcs |= set(r["pcs"])
            idx[s] = cand_i + 1
            progressed = True
        if not progressed:
            break
    # 第二轮：纯轮转补满
    si = 0
    while len(picked) < n:
        s = order[si % len(order)]
        si += 1
        lst = by_sub[s]
        if idx[s] < len(lst):
            picked.append(lst[idx[s]])
            idx[s] += 1
        if all(idx[s] >= len(by_sub[s]) for s in order):
            break
    return picked[:n], cov_pcs


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset/scale12b")
    ap.add_argument("--out-root", default="dataset/scale12h")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印统计，不写 plan")
    args = ap.parse_args()
    rng = random.Random(SEED)

    root = os.path.join(HERE, args.root)
    segs, dur_info = load_scale12b_train(root)
    base_sec = sum(s["sec"] for s in segs)
    m_target = MIX_SCALE12B * TARGET_RATIO * base_sec
    a_target = (1 - MIX_SCALE12B) * TARGET_RATIO * base_sec
    print("baseline train：%d 段 / %.1fs" % (len(segs), base_sec))
    print("预算：scale12b 精选 ≤ %.1fs（35%%），ardour8 新料 ≈ %.1fs（15%%）"
          % (m_target, a_target))

    chosen_m, m_sec, bin_count, all_bins = greedy_select_scale12b(segs, m_target)
    covered = set().union(*[s["bins"] for s in chosen_m])
    print("取精华：%d 段 / %.1fs（%.1f%% baseline）；bin 覆盖 %d/%d，"
          "连击段 %d" % (len(chosen_m), m_sec, 100 * m_sec / base_sec,
                         len(covered), len(all_bins),
                         sum(1 for s in chosen_m if s["repeat"])))

    cands = parse_ardour8(args.workers)
    # 全局力度分布（诊断是否单一力度）
    from collections import Counter
    vc = Counter(v for r in cands for _, _, _, v in r["notes"])
    print("ardour8 力度分布 top5：%s" % vc.most_common(5))

    picked_a, a_sec, cov_pcs, cov_sub = stratified_select(
        cands, a_target, rng)
    print("加新料：%d 段 / %.1fs；pitch class 覆盖 %d/12；子树 %d 个"
          % (len(picked_a), a_sec, len(cov_pcs), len(cov_sub)))

    used_paths = {r["path"] for r in picked_a}
    ood_cands = [r for r in cands if r["path"] not in used_paths]
    picked_ood, ood_pcs = pick_ood(ood_cands, OOD_N, rng)
    ood_sec = sum(r["dur"] for r in picked_ood)
    print("OOD 保留集：%d 段 / %.1fs；pitch class 覆盖 %d/12"
          % (len(picked_ood), ood_sec, len(ood_pcs)))

    total = m_sec + a_sec
    print("\n== 新 train 总量 %.1fs = %.1f%% baseline（目标 50%%±3pp），"
          "段数 %d（scale12b %d + ardour8 %d）"
          % (total, 100 * total / base_sec, len(chosen_m) + len(picked_a),
             len(chosen_m), len(picked_a)))

    if args.dry_run:
        return 0

    plan = {
        "schema": "scale12h_curation/v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "goal": "训练集数据量（train 音频总时长）减半：50%±3pp；"
                "scale12b 精选 70% + ardour8 新料 30%；val/calib/dev_test 不动",
        "baseline": {"root": args.root, "train_segments": len(segs),
                     "train_sec": round(base_sec, 1)},
        "dur_terciles_s": [round(dur_info["dur_q1"], 4),
                           round(dur_info["dur_q2"], 4)],
        "targets": {"total_ratio": TARGET_RATIO, "mix_scale12b": MIX_SCALE12B,
                    "m_target_sec": round(m_target, 1),
                    "a_target_sec": round(a_target, 1)},
        "selected_scale12b": {
            "names": sorted(s["name"] for s in chosen_m),
            "n": len(chosen_m), "sec": round(m_sec, 1),
            "bins_covered": "%d/%d" % (len(covered), len(all_bins)),
            "with_repeat": sum(1 for s in chosen_m if s["repeat"])},
        "ardour8_train": [{"src": r["path"], "family": r["family"],
                           "rel": r["rel"], "dur": r["dur"], "n": r["n"]}
                          for r in picked_a],
        "ardour8_ood": [{"src": r["path"], "family": r["family"],
                         "rel": r["rel"], "dur": r["dur"], "n": r["n"]}
                        for r in picked_ood],
        "result": {"total_sec": round(total, 1),
                   "ratio_vs_baseline": round(total / base_sec, 4),
                   "train_segments_total":
                       len(chosen_m) + len(picked_a)},
        "decisions": [
            "新料为干净变体：不做 gen_chord_dataset 扰动、不注入 CC64 踏板"
            "（与 scale12b events 格式完全一致，避免 off 标签被延音糊化）",
            "同 pitch 重叠音符去重（保 GT 单义）；音高裁剪 21..108",
            "OOD 保留集按源文件与训练料不相交，仅进 dataset/ardour8_ood",
        ],
    }
    out_root = os.path.join(HERE, args.out_root)
    os.makedirs(out_root, exist_ok=True)
    out = os.path.join(out_root, "curation_plan.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=1)
    print("plan 写入 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
