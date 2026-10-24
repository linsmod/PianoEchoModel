# -*- coding: utf-8 -*-
"""pk_stats.py -- 附录 A 指标字典的参考实现（唯一权威口径）

《MODEL PK 下一版测试体系与规范 v1.0》R6/R7/R9/R11：指标定义、汇总口径、
覆盖率与显著性检验都收敛到这一份实现；eval_echo_gap 与线上
echo_bridge._gap 都委托本模块，双方 golden 测试逐位对齐的就是这里的输出。

附录 A 口径要点（与旧实现的差异见 _gap 委托处的注释）：
  * 事件匹配：同键且 |Δt|<=tol 的候选对按 |Δt| 升序贪心配对（一对一，
    配过即占）；匹配只在段内进行；
  * off 侧只在「on 已配对」的键上评估（A.2）；
  * dur MAE 只取 on、off 均匹配的音；
  * no_off = 预测起音但该键整窗无任何预测 off 的音数；
  * 汇总＝逐段算再宏平均（主表）＋事件微平均（附表），两口径并排（A.5）；
  * None 不静默丢（R9）：null_cells 计数 + 段名列表显式；
  * bootstrap 95% CI 以段为重采样单元（A.4）；McNemar 以 GT 音符检出为
    配对单元（b=仅A检出 c=仅B检出，精确二项双侧 p）。

行内新增字段（对附录 B 的实现补充，双库同步）：
  rows[*].gt_match / pred_match —— McNemar（A.4）的数据载体：按 GT/预测
  起音顺序的 0/1 检出向量。R12 的 worst（失败案例 top-10）同为实现补充。
"""
import json
import math

import numpy as np

from pk_contract import SCHEMA_VERSION, TOL_ON_MS, TOL_OFF_MS, \
    BOOTSTRAP_N  # noqa: E402

# 汇总里允许为 None 的指标（零匹配段）：显式计数，不静默丢（R9）
NULLABLE = ("dt_ms", "vel_mae", "off_dt_ms", "dur_mae_ms")
MACRO_KEYS = ("f1", "precision", "recall", "dt_ms", "vel_mae",
              "off_f1", "off_recall", "off_dt_ms", "dur_mae_ms", "ms")


# ---------------------------------------------------------------- 匹配
def match_pairs(pl, ul, tol_samples):
    """附录 A.2 贪心匹配：pl/ul 为 (t_samples, key, ...) 元组列表。

    候选 = 同 key 且 |Δt|<=tol；按 |Δt| 升序（平局按索引稳定序）逐个占用，
    一对一。返回 [(i_pl, i_ul, dt_samples), ...] 按配对顺序。"""
    cands = []
    for i, p in enumerate(pl):
        for j, u in enumerate(ul):
            if p[1] != u[1]:
                continue
            d = abs(u[0] - p[0])
            if d <= tol_samples:
                cands.append((d, i, j))
    cands.sort()                       # (d, i, j) 升序；索引平局稳定
    used_p, used_u = set(), set()
    out = []
    for d, i, j in cands:
        if i in used_p or j in used_u:
            continue
        used_p.add(i)
        used_u.add(j)
        out.append((i, j, d))
    return out


def gap_metrics(pred, gt, sr, tol_on_ms=TOL_ON_MS, tol_off_ms=TOL_OFF_MS):
    """一段的附录 A.3 指标。pred/gt 为事件列表（status/note/velocity，
    pred 用 t_sec 秒、gt 用 sample 采样点——与 eval_echo_gap.load_gt 和
    echo_bridge 的输入口径一致）。返回行 dict（见模块 docstring）。"""
    tol_on = float(tol_on_ms) * sr / 1000.0
    tol_off = float(tol_off_ms) * sr / 1000.0

    p_on = [(float(e.get("t_sec", 0.0)) * sr, int(e["note"]),
             int(e.get("velocity", 100)))
            for e in pred if e.get("status") == "note_on"]
    u_on = [(float(e["sample"]), int(e["note"]),
             int(e.get("velocity", 100)))
            for e in gt if e.get("on")]
    on_pairs = match_pairs(p_on, u_on, tol_on)

    tp = len(on_pairs)
    prec = tp / len(p_on) if p_on else 0.0
    rec = tp / len(u_on) if u_on else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    dts = [d / sr * 1000.0 for _i, _j, d in on_pairs]
    vels = [abs(p_on[i][2] - u_on[j][2]) for i, j, _d in on_pairs]
    # McNemar 载体（A.4）：GT/预测起音顺序的检出 0/1 向量
    p_hit = {i for i, _j, _d in on_pairs}
    u_hit = {j for _i, j, _d in on_pairs}
    gt_match = [1 if j in u_hit else 0 for j in range(len(u_on))]
    pred_match = [1 if i in p_hit else 0 for i in range(len(p_on))]

    # ---- off 侧：只在 on 已配对的键上评估（A.2）----
    on_keys = {p_on[i][1] for i, _j, _d in on_pairs}
    p_off = [(float(e.get("t_sec", 0.0)) * sr, int(e["note"]))
             for e in pred
             if e.get("status") == "note_off" and int(e["note"]) in on_keys]
    u_off = [(float(e["sample"]), int(e["note"]))
             for e in gt if not e.get("on") and int(e["note"]) in on_keys]
    off_pairs = match_pairs(p_off, u_off, tol_off)
    off_tp = len(off_pairs)
    off_prec = off_tp / len(p_off) if p_off else 0.0
    off_rec = off_tp / len(u_off) if u_off else 0.0
    off_f1 = 2 * off_prec * off_rec / (off_prec + off_rec) \
        if (off_prec + off_rec) > 0 else 0.0
    off_dts = [d / sr * 1000.0 for _i, _j, d in off_pairs]

    # dur MAE：on、off 均匹配的音，|（pred_off-pred_on）-(gt_off-gt_on)|
    pon = {}
    for t, n, _v in p_on:
        pon.setdefault(n, []).append(t)
    uon = {}
    for t, n, _v in u_on:
        uon.setdefault(n, []).append(t)
    durs = []
    for i, j, _d in off_pairs:
        p_off_t, pn = p_off[i]
        u_off_t, _un = u_off[j]
        pons = [t for t in pon.get(pn, []) if t <= p_off_t]
        uons = [t for t in uon.get(pn, []) if t <= u_off_t]
        if pons and uons:
            durs.append(abs((p_off_t - max(pons)) - (u_off_t - max(uons))))
    # no_off：预测起音、该键整窗没有任何预测 off 的音数
    off_notes = {n for _t, n in p_off}
    no_off = sum(1 for _t, n, _v in p_on if n not in off_notes)

    def _r1(v):
        return round(float(np.mean(v)), 1) if v else None

    return {"pred_notes": len(p_on), "gt_notes": len(u_on), "matched": tp,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4),
            "dt_ms": _r1(dts), "vel_mae": _r1(vels),
            "off_matched": off_tp,
            "off_f1": round(off_f1, 4),
            "off_recall": round(off_rec, 4),
            "off_dt_ms": _r1(off_dts),
            "dur_mae_ms": _r1([d / sr * 1000.0 for d in durs]),
            "no_off": no_off,
            "gt_match": gt_match, "pred_match": pred_match}


# ---------------------------------------------------------------- 汇总
def bootstrap_ci(values, n=BOOTSTRAP_N, seed=1234, ci=95.0):
    """段级重采样 bootstrap CI（A.4）：有放回抽 n 次，取均值的 2.5/97.5 分位。
    空列表返回 [None, None]。"""
    vals = [v for v in (values or []) if v is not None]
    if not vals:
        return [None, None]
    rng = np.random.RandomState(int(seed))
    a = np.asarray(vals, dtype=np.float64)
    idx = rng.randint(0, len(a), size=(int(n), len(a)))
    means = a[idx].mean(axis=1)
    lo = float(np.percentile(means, (100.0 - ci) / 2.0))
    hi = float(np.percentile(means, 100.0 - (100.0 - ci) / 2.0))
    return [round(lo, 4), round(hi, 4)]


def summarize(rows, seed=1234):
    """行列表 -> 附录 B 的 mean/micro/coverage 块（R9 覆盖率显式，无静默丢）。

    rows 至少含 gap_metrics 的指标键（f1/precision/recall/dt_ms/vel_mae/
    off_f1/off_recall/off_dt_ms/dur_mae_ms/no_off/pred_notes/gt_notes/
    matched/off_matched/ms）。"""
    eval_rows = [r for r in rows if r.get("_skip") is not True]
    skipped = [r for r in rows if r.get("_skip") is True]
    cov = {"n_segments_eval": len(eval_rows),
           "n_segments_skip": len(skipped),
           "skip_segments": [r.get("name") or r.get("clip") or "?"
                             for r in skipped],
           "n_events_gt": int(sum(r.get("gt_notes") or 0 for r in eval_rows)),
           "n_events_pred": int(sum(r.get("pred_notes") or 0
                                    for r in eval_rows)),
           "matched_total": int(sum(r.get("matched") or 0 for r in eval_rows)),
           "off_matched_total": int(sum(r.get("off_matched") or 0
                                        for r in eval_rows)),
           "no_off_total": int(sum(r.get("no_off") or 0 for r in eval_rows))}
    cov["no_off_rate"] = (round(cov["no_off_total"]
                                / max(1, cov["n_events_pred"]), 6)
                          if cov["n_events_pred"] else None)
    # None 显式计数（R9）：null_cells = {指标: 出现 None 的段数}，附段名
    null_cells, null_names = {}, {}
    for k in NULLABLE:
        names = [r.get("name") or r.get("clip") or "?" for r in eval_rows
                 if r.get(k) is None]
        if names:
            null_cells[k] = len(names)
            null_names[k] = names
    cov["null_cells"] = null_cells
    cov["null_segments"] = null_names

    mean = {}
    for k in MACRO_KEYS:
        vals = [r.get(k) for r in eval_rows if r.get(k) is not None]
        mean[k] = round(float(np.mean(vals)), 4) if vals else None
    if cov["n_events_pred"]:
        mean["no_off_rate"] = cov["no_off_rate"]
    # 95% CI（主指标 on F1 与 Δt；A.4）
    mean["f1_ci95"] = bootstrap_ci([r.get("f1") for r in eval_rows], seed=seed)
    mean["dt_ms_ci95"] = bootstrap_ci([r.get("dt_ms") for r in eval_rows],
                                      seed=seed)
    # 延迟（R21）：p50/p95/max 由 rows[*].ms 复算
    ms = sorted(r.get("ms") for r in eval_rows if r.get("ms") is not None)
    if ms:
        mean["ms_p50"] = round(float(np.percentile(ms, 50)), 1)
        mean["ms_p95"] = round(float(np.percentile(ms, 95)), 1)
        mean["ms_max"] = round(float(ms[-1]), 1)
    else:
        for k in ("ms_p50", "ms_p95", "ms_max"):
            mean[k] = None
    # 微平均（附表，A.5）：事件级
    m = cov["matched_total"]
    g = cov["n_events_pred"]
    om = cov["off_matched_total"]
    gt_off_total = int(sum(r.get("gt_off_notes", 0) or 0 for r in eval_rows))
    micro_p = m / g if g else 0.0
    gt_total = cov["n_events_gt"]
    micro_r = m / gt_total if gt_total else 0.0
    micro = {"f1": round(2 * micro_p * micro_r
                         / (micro_p + micro_r), 4)
             if (micro_p + micro_r) > 0 else 0.0,
             "precision": round(micro_p, 4), "recall": round(micro_r, 4)}
    if gt_off_total or om:
        op = om / g if g else 0.0
        orr = om / gt_off_total if gt_off_total else 0.0
        # R9：op+orr==0（如有 GT off 但零预测）显式 None，不许除零崩溃
        micro["off_f1"] = (round(2 * op * orr / (op + orr), 4)
                           if (op + orr) > 0 else None)
    return {"mean": mean, "micro": micro, "coverage": cov}


def failure_tags(row):
    """R12 归因标签（字典进报告第 8 节；双方标签可互比）。多标签：
    漏起音/多起音按「未匹配计数」判（零匹配段也能归因）；off 缺失/力度/
    时值按该侧指标越线判。"""
    tags = []
    gt = row.get("gt_notes") or 0
    pred = row.get("pred_notes") or 0
    matched = row.get("matched") or 0
    if gt > matched:
        tags.append("漏起音")
    if pred > matched:
        tags.append("多起音")
    if (row.get("no_off") or 0) > 0:
        tags.append("off 缺失")
    if (row.get("vel_mae") or 0) > 20:
        tags.append("力度偏差")
    if (row.get("dur_mae_ms") or 0) > 100:
        tags.append("时值偏差")
    return tags or ["其它"]


def worst_segments(rows, k=10):
    """dev_test 上 F1 最差的 k 个段（R12）。"""
    rows2 = [r for r in rows if r.get("_skip") is not True
             and r.get("f1") is not None]
    rows2.sort(key=lambda r: (r["f1"], -(r.get("gt_notes") or 0)))
    out = []
    for r in rows2[:k]:
        out.append({"name": r.get("name") or r.get("clip"),
                    "f1": r.get("f1"), "tags": failure_tags(r),
                    "gt_notes": r.get("gt_notes"),
                    "pred_notes": r.get("pred_notes")})
    return out


# ---------------------------------------------------------------- McNemar
def _binom_two_sided(b, c):
    """精确二项双侧 p=2·P(X>=max(b,c) | n=b+c, p=0.5)（A.4）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = max(b, c)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def mcnemar(json_a, json_b):
    """两份 v2 评测 json 的配对 McNemar（A.4）。

    主口径：GT 音符检出配对（b=仅 A 检出、c=仅 B 检出，按段名对齐后拼接
    rows[*].gt_match）。误报侧以预测音符为单元补一份。返回 dict（可直接
    嵌报告/存 sidecar）。GT 向量长度不一致的段记进 mismatches（不同 GT
    序列不能配对，调用方须检查）。"""
    ra = {r.get("name") or r.get("clip"): r for r in json_a.get("rows", [])}
    rb = {r.get("name") or r.get("clip"): r for r in json_b.get("rows", [])}
    common = sorted(set(ra) & set(rb))
    if not common:
        raise ValueError("两份 json 没有共同段名，无法配对")
    b = c = 0
    b_fp = c_fp = 0
    mismatches = []
    for name in common:
        ga, gb = ra[name].get("gt_match"), rb[name].get("gt_match")
        pa, pb = ra[name].get("pred_match"), rb[name].get("pred_match")
        if ga is None or gb is None or len(ga) != len(gb):
            mismatches.append(name)
            continue
        for x, y in zip(ga, gb):
            if x and not y:
                b += 1
            elif y and not x:
                c += 1
        if pa is not None and pb is not None and len(pa) == len(pb):
            for x, y in zip(pa, pb):
                if x and not y:
                    b_fp += 1
                elif y and not x:
                    c_fp += 1
    return {"n_segments_paired": len(common) - len(mismatches),
            "gt": {"b_only_a": b, "c_only_b": c,
                   "n": b + c, "p": round(_binom_two_sided(b, c), 6)},
            "pred_fp": {"b_only_a": b_fp, "c_only_b": c_fp,
                        "n": b_fp + c_fp,
                        "p": round(_binom_two_sided(b_fp, c_fp), 6)},
            "mismatched_segments": mismatches,
            "significant": _binom_two_sided(b, c) < 0.05}


# ---------------------------------------------------------------- CLI
def main():
    import argparse
    ap = argparse.ArgumentParser(description="附录 A 统计工具：CI / McNemar")
    ap.add_argument("jsons", nargs="+", help="echo_gap v2 json（1 份=CI；"
                                             "2 份=McNemar）")
    ap.add_argument("--save", default="", help="McNemar 结果另存路径")
    args = ap.parse_args()
    with open(args.jsons[0], encoding="utf-8") as f:
        a = json.load(f)
    if a.get("schema") != SCHEMA_VERSION:
        print("!! %s 不是 %s（旧 json 视为无效存档）"
              % (args.jsons[0], SCHEMA_VERSION))
        return 2
    if len(args.jsons) == 1:
        rows = a.get("rows") or []
        s = summarize(rows)
        print("mean: %s" % json.dumps(s["mean"], ensure_ascii=False))
        print("coverage: %s" % json.dumps(s["coverage"], ensure_ascii=False))
        return 0
    with open(args.jsons[1], encoding="utf-8") as f:
        b = json.load(f)
    r = mcnemar(a, b)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        print("已存 %s" % args.save)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
