# -*- coding: utf-8 -*-
"""test_golden_parity.py -- R7 金标准一致性测试：评测链路输出与 golden 逐位一致

被测链路：判决 -> frames_to_events（edge off + on_rel 回溯）-> pk_stats.
gap_metrics -> pk_stats.summarize。期望值由 tests/golden/_make_golden.py
生成（确定性合成，无随机无并行）；改任何指标代码必须先重生成 golden 并在
报告第 0 节声明（R7），否则本测试红。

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


def main():
    with open(os.path.join(GOLDEN, "golden_expected.json"),
              encoding="utf-8") as f:
        exp = json.load(f)
    with open(os.path.join(GOLDEN, "golden_gt.json"), encoding="utf-8") as f:
        gt = json.load(f)
    inp = np.load(os.path.join(GOLDEN, "golden_inputs.npz"))
    prm = exp["params"]

    nb = inp["p_note"] > prm["thr"]
    evs = frames_to_events(nb, inp["onset"] > 0.5, inp["vel"], inp["pedal"],
                           hop_ms=prm["hop_ms"], smooth=prm["smooth"],
                           min_on=prm["min_on"], min_off=prm["min_off"],
                           dur=inp["dur"], p_note=inp["p_note"],
                           on_rel=prm["thr"] * prm["on_rel"])
    pred = [{"t_sec": float(e["t_sec"]), "status": e["status"],
             "note": int(e["note"]),
             "velocity": int(e.get("velocity", 100))}
            for e in evs if e["status"] in ("note_on", "note_off")]

    fails = []
    if pred != exp["pred_events"]:
        for i, (a, b) in enumerate(zip(pred, exp["pred_events"])):
            if a != b:
                fails.append("pred 事件 %d 不一致：%r vs %r" % (i, a, b))
        if len(pred) != len(exp["pred_events"]):
            fails.append("pred 事件数 %d != %d"
                         % (len(pred), len(exp["pred_events"])))

    row = pk_stats.gap_metrics(pred, gt, prm["sr"])
    # 与生成器同一步骤：补上调用方附加的字段后再逐键对比
    row["ms"] = 42.0
    row["gt_off_notes"] = sum(1 for e in gt if not e["on"])
    for k, want in exp["row"].items():
        got = row.get(k)
        if isinstance(want, list):          # gt_match/pred_match
            if got != want:
                fails.append("row.%s 不一致" % k)
        elif want is None:
            if got is not None:
                fails.append("row.%s 应为 None，得到 %r" % (k, got))
        elif got is None or abs(float(got) - float(want)) > 1e-12:
            fails.append("row.%s: %r != %r" % (k, got, want))

    row["name"] = "golden_seg"
    summ = pk_stats.summarize([row])
    for blk in ("mean", "micro", "coverage"):
        for k, want in exp[blk].items():
            got = summ[blk].get(k)
            if isinstance(want, float) and isinstance(got, float):
                if abs(got - want) > 1e-12:
                    fails.append("%s.%s: %r != %r" % (blk, k, got, want))
            elif got != want:
                fails.append("%s.%s: %r != %r" % (blk, k, got, want))

    # R9 空预测用例（2026-10-25 增）：零预测 + 有 GT off -> 不崩溃、
    # micro.off_f1 显式 None，与 golden 的 empty_pred 块逐位一致
    if "empty_pred" in exp:
        empty = pk_stats.gap_metrics([], gt, prm["sr"])
        empty["name"] = "golden_empty"
        empty["ms"] = 42.0
        empty["gt_off_notes"] = sum(1 for e in gt if not e["on"])
        esum = pk_stats.summarize([empty])
        if esum["micro"].get("off_f1") is not None:
            fails.append("empty_pred：micro.off_f1 应为 None，得到 %r"
                         % esum["micro"].get("off_f1"))
        for blk in ("micro", "coverage"):
            if esum[blk] != exp["empty_pred"][blk]:
                fails.append("empty_pred.%s 与 golden 不一致" % blk)
    else:
        fails.append("golden 缺 empty_pred 块（先重生成 golden）")

    if fails:
        print("!! golden 一致性不通过：")
        for f_ in fails:
            print("  - %s" % f_)
        return 1
    print("test_golden_parity OK：pred %d 事件、row/mean/micro/coverage "
          "与 golden 逐位一致（含 empty_pred R9 用例）" % len(pred))
    return 0


if __name__ == "__main__":
    sys.exit(main())
