# -*- coding: utf-8 -*-
"""test_golden_parity.py -- R7 金标准一致性测试：评测链路输出与 golden 逐位一致

被测链路：判决 -> frames_to_events（edge off + on_rel 回溯）-> pk_stats.
gap_metrics -> pk_stats.summarize（含 schema v3 的 strata/per_scenario）。
期望值由 tests/golden/_make_golden.py 生成（确定性合成，无随机无并行）；
改任何指标代码必须先重生成 golden 并在报告第 0 节声明（R7），否则本测试红。

跑法：H:\\Python\\Python310\\python.exe test_golden_parity.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from infer_stageB import frames_to_events            # noqa: E402
import pk_stats                                      # noqa: E402

GOLDEN = os.path.join(HERE, "tests", "golden")


def decode(inp, prefix, prm):
    nb = inp[prefix + "p_note"] > prm["thr"]
    evs = frames_to_events(nb, inp[prefix + "onset"] > 0.5,
                           inp[prefix + "vel"], inp[prefix + "pedal"],
                           hop_ms=prm["hop_ms"], smooth=prm["smooth"],
                           min_on=prm["min_on"], min_off=prm["min_off"],
                           dur=inp[prefix + "dur"], p_note=inp[prefix + "p_note"],
                           on_rel=prm["thr"] * prm["on_rel"])
    return [{"t_sec": float(e["t_sec"]), "status": e["status"],
             "note": int(e["note"]),
             "velocity": int(e.get("velocity", 100))}
            for e in evs if e["status"] in ("note_on", "note_off")]


def _row_from(pred, gt, prm, name, scenario, dur_sec, prob=None):
    """与 _make_golden.make_row 同步骤：gap_metrics + 调用方附加字段。
    schema v4：prob（概率场）+ thr（判决阈值）成对给 -> A.11 归因三分类。"""
    row = pk_stats.gap_metrics(pred, gt, prm["sr"], prob=prob,
                               thr_note=(prm["thr"] if prob is not None
                                         else None))
    row["name"] = name
    row["ms"] = 42.0
    row["gt_off_notes"] = sum(1 for e in gt if not e["on"])
    row["scenario"] = scenario
    row["dur_sec"] = dur_sec
    row["halluc_onset_rate"] = pk_stats.halluc_onset_rate(
        row["pred_notes"], dur_sec, scenario)
    return row


def _cmp_row(tag, got, want, fails):
    """行指标逐键对比（列表/字典键整比对，None 显式，数值 1e-12）。"""
    for k, w in want.items():
        g = got.get(k)
        if isinstance(w, (list, dict, str)):   # 载体键整比对；scenario 字符串
            if g != w:
                fails.append("%s.%s 不一致" % (tag, k))
        elif w is None:
            if g is not None:
                fails.append("%s.%s 应为 None，得到 %r" % (tag, k, g))
        elif g is None or abs(float(g) - float(w)) > 1e-12:
            fails.append("%s.%s: %r != %r" % (tag, k, g, w))


def _cmp_block(blk, got, want, fails):
    for k, w in want.items():
        g = got.get(k)
        if isinstance(w, float) and isinstance(g, float):
            if abs(g - w) > 1e-12:
                fails.append("%s.%s: %r != %r" % (blk, k, g, w))
        elif g != w:
            fails.append("%s.%s: %r != %r" % (blk, k, g, w))


def main():
    with open(os.path.join(GOLDEN, "golden_expected.json"),
              encoding="utf-8") as f:
        exp = json.load(f)
    with open(os.path.join(GOLDEN, "golden_gt.json"), encoding="utf-8") as f:
        gt = json.load(f)
    inp = np.load(os.path.join(GOLDEN, "golden_inputs.npz"))
    prm = exp["params"]
    dur1, dur2 = prm["dur_sec"][:2]
    sc1, sc2 = prm["scenarios"][:2]

    pred = decode(inp, "", prm)
    pred_f7 = decode(inp, "f7_", prm)
    pred_attr = decode(inp, "attr_", prm)

    fails = []
    for tag, got, want in (("pred", pred, exp["pred_events"]),
                           ("pred_f7", pred_f7, exp["f7"]["pred_events"]),
                           ("pred_attr", pred_attr,
                            exp["attr"]["pred_events"])):
        if got != want:
            fails.append("%s 事件不一致（%d vs %d）"
                         % (tag, len(got), len(want)))

    row1 = _row_from(pred, gt, prm, "golden_seg", sc1, dur1,
                     prob=inp["p_note"])
    row2 = _row_from(pred_f7, [], prm, "golden_f7", sc2, dur2,
                     prob=inp["f7_p_note"])
    _cmp_row("row", row1, exp["row"], fails)
    _cmp_row("row_f7", row2, exp["f7"]["row"], fails)

    # A.11（schema v4）：段3 归因载体（需要段3 GT——从 inputs 重建，与
    # _make_golden.gt_events 同构；GT 判定不依赖实现变更）
    T3 = int(inp["attr_p_note"].shape[0])
    note3 = inp["attr_note"]
    vel3 = inp["attr_vel"]
    gt3 = []
    for k in range(note3.shape[1]):
        col = note3[:, k].astype(np.int8)
        d = np.diff(np.concatenate([[0], col, [0]]))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            gt3.append({"sample": int(s * prm["hop_ms"] / 1000.0 * prm["sr"]),
                        "note": 21 + k,
                        "velocity": int(round(float(vel3[s, k])
                                              * 127.0 / 31.0)),
                        "on": True})
            gt3.append({"sample": int(e * prm["hop_ms"] / 1000.0 * prm["sr"]),
                        "note": 21 + k, "velocity": 0, "on": False})
    dur3 = round(T3 * prm["hop_ms"] / 1000.0, 3)
    row3 = _row_from(pred_attr, gt3, prm, "golden_attr", None, dur3,
                     prob=inp["attr_p_note"])
    _cmp_row("row_attr", row3, exp["attr"]["row"], fails)
    # 互斥完备：三桶计数和 == 漏检数；载体三分类各 ≥1（不是空转夹具）
    fa = row3["failure_attribution"]
    n_missed = row3["gt_notes"] - row3["matched"]
    if sum(fa[k] for k in ("below_thr", "late", "no_peak", "no_prob")) \
            != n_missed:
        fails.append("A.11 不完备：%s != 漏检 %d" % (fa, n_missed))
    for k in ("below_thr", "late", "no_peak"):
        if fa.get(k, 0) < 1:
            fails.append("夹具未钉住 A.11 %s 载体（%s）" % (k, fa))
    if not fa.get("prob_available"):
        fails.append("A.11 prob_available 应为 True（golden 带概率场）")

    summ = pk_stats.summarize([row1, row2])
    for blk in ("mean", "micro", "coverage", "strata", "per_scenario",
                "failure_attribution"):
        _cmp_block(blk, summ.get(blk), exp[blk], fails)
    summ3 = pk_stats.summarize([row3])
    _cmp_block("attr_summary", summ3.get("failure_attribution"),
               exp["attr"]["summary"], fails)

    # R9 空预测用例：零预测 + 有 GT off -> 不崩溃、micro.off_f1 显式 None
    if "empty_pred" in exp:
        empty = _row_from([], gt, prm, "golden_empty", None, dur1)
        esum = pk_stats.summarize([empty])
        if esum["micro"].get("off_f1") is not None:
            fails.append("empty_pred：micro.off_f1 应为 None，得到 %r"
                         % esum["micro"].get("off_f1"))
        for blk in ("micro", "coverage"):
            if esum[blk] != exp["empty_pred"][blk]:
                fails.append("empty_pred.%s 与 golden 不一致" % blk)
    else:
        fails.append("golden 缺 empty_pred 块（先重生成 golden）")

    # CR4 最小断言：新路径确实被夹具钉住（不是全 null 的空转）
    if exp["row"].get("reattack_rate") is None \
            or exp["row"].get("reattack_events") != 1:
        fails.append("夹具未钉住 A.6 再触发（reattack=%r events=%r）"
                     % (exp["row"].get("reattack_rate"),
                        exp["row"].get("reattack_events")))
    if exp["row"].get("chord_recall") is None:
        fails.append("夹具未钉住 A.7 和弦组")
    if exp["f7"]["row"].get("halluc_onset_rate") is None:
        fails.append("夹具未钉住 A.8 幻觉率")
    if exp["mean"].get("dt_p95_ms") is None:
        fails.append("夹具未钉住 A.9 dt_p95")
    if not exp.get("per_scenario") or sc2 not in exp["per_scenario"]:
        fails.append("夹具未钉住 per_scenario（F7 逐族块）")
    st = (exp.get("strata") or {}).get("pitch") or {}
    if not any(b.get("n_gt") for b in st.values()):
        fails.append("夹具未钉住 A.10 分层（pitch 层无 GT 事件）")

    if fails:
        print("!! golden 一致性不通过：")
        for f_ in fails:
            print("  - %s" % f_)
        return 1
    print("test_golden_parity OK：pred %d+%d+%d 事件、row/mean/micro/"
          "coverage/strata/per_scenario/failure_attribution 与 golden 逐位"
          "一致（含 empty_pred R9 用例、A.6-A.10 夹具断言、A.11 归因载体"
          " %s）" % (len(pred), len(pred_f7), len(pred_attr), fa))
    return 0


if __name__ == "__main__":
    sys.exit(main())
