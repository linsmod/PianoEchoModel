# 任务 A 三种子汇总（chroma12_迭代任务_v1）：读各臂 eval latest.json，
# 段级 bootstrap CI（pk_stats.bootstrap_ci）+ 跨种子均值；逐族 + 分层 + 主指标。
# 用法：python _seed_ci.py [tag1 tag2 ...]（缺省 = chroma12_b1 三臂）
import json
import os
import sys

import numpy as np

import pk_stats

HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = ["chroma12_b1", "chroma12_b1_s2345", "chroma12_b1_s3456"]
MAIN_KEYS = [("f1", "on F1"), ("off_f1", "off F1"),
             ("off_recall", "off recall"), ("dur_mae_ms", "dur MAE ms"),
             ("vel_mae", "vel MAE"),
             ("no_off_rate", "no_off率"),
             ("reattack_rate", "reattack"), ("dt_ms", "dt ms")]


def load_arm(tag):
    lat = os.path.join(HERE, "runs", "bridge", tag, "eval", "latest.json")
    if not os.path.exists(lat):
        return None
    rel = json.load(open(lat, encoding="utf-8"))["echo_gap"]
    p = os.path.join(os.path.dirname(lat), rel)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def seg_vals(rows, key):
    """行级取值 -> (mean, ci_lo, ci_hi)；no_off 是计数，按 pred_notes 归一。"""
    if key == "no_off_rate":
        vals = [r["no_off"] / r["pred_notes"]
                for r in rows if r.get("pred_notes")]
    else:
        vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return (None, None, None)
    lo, hi = pk_stats.bootstrap_ci(vals)
    return (float(np.mean(vals)), lo, hi)


def line(name, vals):
    cells = []
    for v in vals:
        if v[0] is None:
            cells.append("n/a")
        elif v[1] is None:
            cells.append("%.3f" % v[0])
        else:
            cells.append("%.3f [%.3f,%.3f]" % v)
    mean = np.mean([v[0] for v in vals if v[0] is not None]) \
        if any(v[0] is not None for v in vals) else None
    return "%-12s %s  | mean=%s" % (
        name, "  ".join(cells), "n/a" if mean is None else "%.3f" % mean)


def main():
    tags = sys.argv[1:] or TAGS
    arms = {}
    for tag in tags:
        d = load_arm(tag)
        if d is None:
            print("!! %s 无 eval latest.json（跳过）" % tag)
            continue
        arms[tag] = {"rows": d["rows"], "summ": pk_stats.summarize(d["rows"]),
                     "n": d["data"]["n_segments_gt"],
                     "scope": d["data"]["test_scope"]}
        print("载入 %s：%d 段（scope=%s）"
              % (tag, arms[tag]["n"], arms[tag]["scope"]))
    if not arms:
        print("无可用臂")
        return 1

    print("\n== 主指标（段级 bootstrap 95% CI）==")
    for key, name in MAIN_KEYS:
        print(line(name, [seg_vals(arms[t]["rows"], key) for t in arms]))

    print("\n== 逐族 on F1（per_scenario，宏平均）==")
    fams = sorted({k for a in arms.values()
                   if a["summ"].get("per_scenario")
                   for k in a["summ"]["per_scenario"]})
    for fam in fams:
        vals = []
        for t in arms:
            ps = arms[t]["summ"].get("per_scenario") or {}
            v = (ps.get(fam) or {}).get("mean", {}).get("f1")
            vals.append((v, None, None))
        print(line("F:" + fam, vals))

    print("\n== 分层 on F1（strata.pitch）==")
    for lab in ["low", "mid", "high"]:
        vals = []
        for t in arms:
            st = ((arms[t]["summ"].get("strata") or {}).get("pitch") or {})
            v = (st.get(lab) or {}).get("f1")
            vals.append((v, None, None))
        print(line("strata." + lab, vals))
    return 0


if __name__ == "__main__":
    sys.exit(main())
