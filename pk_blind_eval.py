# -*- coding: utf-8 -*-
"""pk_blind_eval.py -- H4 盲测评测：CR2 喂段 -> pk_stats v3 -> 双份输出

委员会动作（OM2/OM5）：intake 通过的提交，在参考机离线环境经 CR2 接口
逐段喂数（评测器控制切分，runner 不感知段名/族标签/GT），pk_stats 计算
schema v3 指标，输出两份：

  * **委员会完整 json**（vault 归档）：逐段 rows / strata / worst /
    逐族 per_scenario / 延迟实测 / vs 参考实现逐族 McNemar；
  * **参赛侧聚合-only json**（OM2 反馈裁剪）：逐族 mean ± 95% CI +
    coverage + vs 参考差值——**无逐段 rows、无 worst、无 strata 细节、
    无段名**（榜单反馈是泄漏通道，Kaggle 公开榜过拟合教训）。

盲测纪律（R23/§1 规则 8）：盲测根目录（b* 段）只在委员会 vault；
本脚本不写死任何 vault 路径（--blind-root 显式给）；b* 段名只出现在
委员会侧 json；参赛侧反馈 json 不含任何段名。每期盲测集按 OM3 新种子
重造，旧集作废。

与 eval_echo_gap.py 的关系：共用 pk_stats 与 schema 组装（单一实现原则），
盲测版 = 「CR2 接口喂参 + 反馈裁剪」的包装，不复制指标实现。

用法（委员会机）：
  H:\\Python\\Python310\\python.exe pk_blind_eval.py \\
      --submission submissions/submission_X --blind-root <vault 盲测根> \\
      --out-committee <vault>/blind_2026-XX/X_full.json \\
      --out-feedback <vault>/blind_2026-XX/X_feedback.json \\
      [--reference <vault>/reference_full.json] [--limit N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_contract                                   # noqa: E402
import pk_runner                                     # noqa: E402
import pk_stats                                      # noqa: E402
from audio_feats import load_wav_mono               # noqa: E402

BLIND_SCHEMA = "blind_eval/v1"
FEEDBACK_SCHEMA = "blind_feedback/v1"

# 反馈裁剪白名单（OM2）：参赛侧 json 只允许这些顶层键——多一个都算泄漏
FEEDBACK_KEYS = ("schema", "harness", "created_at", "team", "submission",
                 "n_seeds", "n_segments", "coverage", "per_family",
                 "latency", "vs_reference")

# 参赛侧可见的逐族指标（on/off 主指标 + Δt/力度/时值；strata/reattack 等
# 诊断细节不给——那是 dev_test 的反馈）
FAMILY_METRICS = ("f1", "precision", "recall", "off_f1", "off_recall",
                  "dt_ms", "vel_mae", "dur_mae_ms", "halluc_onset_rate")


def _seg_gt(events_path):
    gt = []
    with open(events_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if e.get("status") in ("note_on", "note_off"):
                gt.append({"sample": int(e.get("sample", 0)),
                           "note": int(e["note"]),
                           "velocity": int(e.get("velocity", 0)),
                           "on": e["status"] == "note_on"})
    return gt


def blind_segments(root):
    """盲测根 -> [(段名, wav, gt, scenario, dur_sec)]。段名保持 vault 侧
    原样（b*），只进委员会 json。"""
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        wav = os.path.join(d, "out.wav")
        ev = os.path.join(d, "events.jsonl")
        if not os.path.isdir(d) or not os.path.exists(wav) \
                or not os.path.exists(ev):
            continue
        scenario = None
        mp = os.path.join(d, "meta.json")
        if os.path.exists(mp):
            try:
                with open(mp, encoding="utf-8") as f:
                    scenario = json.load(f).get("scenario")
            except ValueError:
                pass
        out.append((name, wav, ev, scenario))
    return out


def eval_seed(runner, segs, limit=0):
    """一个 seed 跑全部盲测段 -> rows（带 scenario/dur_sec/halluc）。"""
    rows = []
    todo = segs[:limit] if limit else segs
    for name, wav, ev, scenario in todo:
        pcm, sr = load_wav_mono(wav)
        dur = round(len(pcm) / float(sr), 3)
        r = runner.infer(np.asarray(pcm, dtype=np.float32), int(sr))
        if not isinstance(r, dict) or not r.get("ok"):
            raise RuntimeError("runner 返回 ok!=True（段 %s）" % name)
        errs = pk_runner.validate_events(r.get("events") or [], dur)
        if errs:
            raise RuntimeError("runner 事件越域（段 %s）：%s"
                               % (name, errs[:3]))
        gt = _seg_gt(ev)
        g = pk_stats.gap_metrics(r.get("events") or [], gt, sr)
        g["name"] = name
        g["ms"] = r.get("latency_ms")
        g["gt_off_notes"] = sum(1 for e in gt if not e["on"])
        g["scenario"] = scenario
        g["dur_sec"] = dur
        g["halluc_onset_rate"] = pk_stats.halluc_onset_rate(
            g["pred_notes"], dur, scenario)
        # H6 统计异常载体：预测 on 时刻与 GT on 精确重合（<1ms）计数
        # ——背题特征（盲测事件时刻不可能与 GT 逐毫秒重合）
        gt_on_s = [e["sample"] / float(sr) for e in gt if e.get("on")]
        pred_on_s = [float(e.get("t_sec", 0.0))
                     for e in (r.get("events") or [])
                     if e.get("status") == "note_on"]
        g["exact_coinc"] = [
            sum(1 for t in pred_on_s if any(abs(t - gg) < 0.001
                                            for gg in gt_on_s)),
            len(pred_on_s)]
        rows.append(g)
    return rows


def _rows_by(rows, key, val):
    return [r for r in rows if r.get(key) == val]


def mcnemar_by_scenario(full_a, full_b):
    """两份完整 json 的逐族 McNemar（A.4 同式，族内 GT 检出配对）。
    返回 {scenario: {b_only_a, c_only_b, p}} + overall。"""
    def paired(rows_a, rows_b):
        ra = {r.get("name"): r for r in rows_a}
        rb = {r.get("name"): r for r in rows_b}
        b = c = 0
        for name in sorted(set(ra) & set(rb)):
            ga, gb = ra[name].get("gt_match"), rb[name].get("gt_match")
            if ga is None or gb is None or len(ga) != len(gb):
                continue
            for x, y in zip(ga, gb):
                if x and not y:
                    b += 1
                elif y and not x:
                    c += 1
        return b, c

    out = {}
    scen = sorted({r.get("scenario") for r in full_b["rows"]
                   if r.get("scenario")})
    for s in scen:
        b, c = paired(_rows_by(full_a["rows"], "scenario", s),
                      _rows_by(full_b["rows"], "scenario", s))
        out[s] = {"b_only_a": b, "c_only_b": c,
                  "p": round(pk_stats._binom_two_sided(b, c), 6)}
    b, c = paired(full_a["rows"], full_b["rows"])
    out["overall"] = {"b_only_a": b, "c_only_b": c,
                      "p": round(pk_stats._binom_two_sided(b, c), 6)}
    return out


def build_feedback(team, submission, rows_all, n_segs, latency_ms):
    """OM2 聚合-only：逐族 mean ± CI + coverage + 延迟。无 rows/worst/
    strata/段名（FEEDBACK_KEYS 白名单外一律不带）。"""
    eval_rows = [r for r in rows_all if r.get("_skip") is not True]
    per_family = {}
    scen = sorted({r.get("scenario") for r in eval_rows if r.get("scenario")})
    for s in scen:
        rs = _rows_by(eval_rows, "scenario", s)
        # 逐段先跨 seed 平均（同段各 seed 的值平均成一个段样本）再 bootstrap
        by_seg = {}
        for r in rs:
            by_seg.setdefault(r.get("name"), []).append(r)
        fam = {"n_segments": len(by_seg)}
        for k in FAMILY_METRICS:
            seg_vals = []
            for _n, rr in by_seg.items():
                vals = [r[k] for r in rr if r.get(k) is not None]
                if vals:
                    seg_vals.append(float(np.mean(vals)))
            fam[k] = round(float(np.mean(seg_vals)), 4) if seg_vals else None
            fam[k + "_ci95"] = pk_stats.bootstrap_ci(seg_vals) \
                if seg_vals else [None, None]
        per_family[s] = fam
    ms = sorted(m for m in latency_ms if m is not None)
    lat = {"p50": round(float(np.percentile(ms, 50)), 1) if ms else None,
           "p95": round(float(np.percentile(ms, 95)), 1) if ms else None,
           "max": round(float(ms[-1]), 1) if ms else None}
    cov = {"n_segments": n_segs,
           "n_events_gt": int(sum(r.get("gt_notes") or 0 for r in eval_rows)),
           "n_events_pred": int(sum(r.get("pred_notes") or 0
                                    for r in eval_rows)),
           "n_families": len(per_family)}
    fb = {"schema": FEEDBACK_SCHEMA, "harness": pk_contract.HARNESS_VERSION,
          "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "team": team, "submission": submission,
          "n_seeds": len({r.get("seed") for r in eval_rows}),
          "n_segments": n_segs, "coverage": cov, "per_family": per_family,
          "latency": lat}
    return {k: fb[k] for k in FEEDBACK_KEYS if k in fb}


def run_blind_eval(submission, blind_root, out_committee, out_feedback,
                   reference=None, limit=0, seeds=None):
    """主流程：逐 seed 实跑 -> 完整 json + 聚合-only json。"""
    submission = submission if os.path.isabs(submission) \
        else os.path.join(HERE, submission)
    team = os.path.basename(os.path.normpath(submission))
    import re as _re
    m = _re.match(r"submission_(.+?)_\d{8}$", team)
    team = m.group(1) if m else team

    segs = blind_segments(blind_root)
    if not segs:
        raise RuntimeError("盲测根没有可评测段：%s" % blind_root)
    ck_root = os.path.join(submission, "ckpt")
    seed_dirs = seeds or sorted(
        d for d in os.listdir(ck_root) if not d.startswith("_"))

    rows_all, latency_ms, per_seed_mean = [], [], {}
    runner = None
    for sd in seed_dirs:
        runner = pk_runner.load_submission_runner(
            os.path.join(submission, "runner"),
            ckpt_dir=os.path.join(ck_root, sd))
        rows = eval_seed(runner, segs, limit)
        for r in rows:
            r["seed"] = sd
        rows_all.extend(rows)
        latency_ms.extend(r.get("ms") for r in rows)
        summ = pk_stats.summarize(rows)
        per_seed_mean[sd] = summ["mean"]

    summ = pk_stats.summarize(rows_all)
    doc = {"schema": BLIND_SCHEMA, "harness": pk_contract.HARNESS_VERSION,
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "team": team,
           "submission": os.path.basename(os.path.normpath(submission)),
           "git": pk_contract.git_info(),
           "blind_root": blind_root,
           "n_segments": len(segs), "seeds": seed_dirs,
           "rows": rows_all,
           "mean": summ["mean"], "micro": summ["micro"],
           "coverage": summ["coverage"], "strata": summ["strata"],
           "per_scenario": summ["per_scenario"],
           "per_seed_mean": per_seed_mean,
           "worst": pk_stats.worst_segments(rows_all),
           "latency_ms_all": sorted(latency_ms)}

    if reference:
        with open(reference, encoding="utf-8") as f:
            ref = json.load(f)
        doc["mcnemar_vs_reference"] = mcnemar_by_scenario(ref, doc)

    os.makedirs(os.path.dirname(os.path.abspath(out_committee)) or ".",
                exist_ok=True)
    with open(out_committee, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    fb = build_feedback(team, doc["submission"], rows_all, len(segs),
                        latency_ms)
    if reference:
        # vs 参考：逐族 mean.f1 差值（参赛侧只给差值，不给 p——OM2）
        ref_fam = (ref.get("per_scenario") or {})
        sub_fam = (summ.get("per_scenario") or {})
        fb["vs_reference"] = {
            s: {"delta_f1": round(
                (sub_fam[s]["mean"]["f1"] - ref_fam[s]["mean"]["f1"]), 4)}
            for s in sorted(set(ref_fam) & set(sub_fam))
            if ref_fam[s]["mean"].get("f1") is not None
            and sub_fam[s]["mean"].get("f1") is not None}
    os.makedirs(os.path.dirname(os.path.abspath(out_feedback)) or ".",
                exist_ok=True)
    with open(out_feedback, "w", encoding="utf-8") as f:
        json.dump(fb, f, ensure_ascii=False, indent=2)
    return doc, fb


def main():
    ap = argparse.ArgumentParser(description="H4 盲测评测（委员会动作）")
    ap.add_argument("--submission", required=True)
    ap.add_argument("--blind-root", required=True,
                    help="盲测数据根（vault 侧，b* 段；本脚本不写死路径）")
    ap.add_argument("--out-committee", required=True)
    ap.add_argument("--out-feedback", required=True)
    ap.add_argument("--reference", default="",
                    help="参考实现完整 json（CR5 锚定 + McNemar 用）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 段（冒烟）")
    ap.add_argument("--seeds", default="",
                    help="只跑指定 seed（逗号分隔；缺省 ckpt/ 全部）")
    args = ap.parse_args()
    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()] or None
    doc, fb = run_blind_eval(args.submission, args.blind_root,
                             args.out_committee, args.out_feedback,
                             args.reference or None, args.limit, seeds)
    fam = fb.get("per_family") or {}
    print("盲测完成：%s ×%d seeds ×%d 段（%d 族）"
          % (fb["submission"], fb["n_seeds"], fb["n_segments"], len(fam)))
    for s, v in fam.items():
        print("  %s: F1=%s ±%s (n=%d)%s" % (
            s, v.get("f1"), v.get("f1_ci95"), v["n_segments"],
            ("  Δvs参考=%s" % fb["vs_reference"][s]["delta_f1"])
            if "vs_reference" in fb and s in fb["vs_reference"] else ""))
    print("委员会完整 json：%s\n参赛反馈 json：%s（聚合-only）"
          % (args.out_committee, args.out_feedback))
    return 0


if __name__ == "__main__":
    sys.exit(main())
