# -*- coding: utf-8 -*-
"""test_eval_coverage.py -- R9 全错 fixture：覆盖率/空值必须显式，不静默丢

构造一个「模型全错」的评测 fixture（预测空 + 预测全是误报 + 零匹配段），
断言 pk_stats.summarize 的 coverage 能解释每一个空值：
  * 零匹配段的 dt/vel/dur 为 None -> null_cells 计数 + 段名列表显式；
  * no_off / no_off_rate、n_events_gt/pred、skip 段计数齐全；
  * micro 与 macro 两口径并排（A.5）。

跑法：H:\\Python\\Python310\\python.exe test_eval_coverage.py
"""
import sys

sys.path.insert(0, __file__.rsplit("\\", 1)[0])

import pk_stats                                      # noqa: E402

SR = 48000


def _row(name, pred, gt):
    r = pk_stats.gap_metrics(pred, gt, SR)
    r["name"] = name
    return r


def main():
    gt_note = [{"sample": 4800, "note": 60, "velocity": 100, "on": True},
               {"sample": 9600, "note": 60, "velocity": 0, "on": False},
               {"sample": 24000, "note": 64, "velocity": 90, "on": True},
               {"sample": 28800, "note": 64, "velocity": 0, "on": False}]

    # 段1：预测全空 -> dt/vel/dur 全 None、recall 0、no_off 0
    r1 = _row("all_miss", [], gt_note)
    assert r1["pred_notes"] == 0 and r1["matched"] == 0, r1
    assert r1["dt_ms"] is None and r1["vel_mae"] is None, r1
    assert r1["dur_mae_ms"] is None and r1["off_dt_ms"] is None, r1

    # 段2：预测全是同键但完全不搭的误报 -> 零匹配，no_off=1（无 off 事件）
    pred_fp = [{"t_sec": 0.9, "status": "note_on", "note": 60, "velocity": 40}]
    r2 = _row("all_wrong", pred_fp, gt_note)
    assert r2["matched"] == 0 and r2["no_off"] == 1, r2

    # 段3：正常半对（给 macro 一个非退化值）
    pred_ok = [{"t_sec": 0.1, "status": "note_on", "note": 60, "velocity": 100},
               {"t_sec": 0.2, "status": "note_off", "note": 60},
               {"t_sec": 0.5, "status": "note_on", "note": 64, "velocity": 90},
               {"t_sec": 0.65, "status": "note_off", "note": 64}]
    r3 = _row("half_ok", pred_ok, gt_note)

    rows = [r1, r2, r3]
    s = pk_stats.summarize(rows)

    cov = s["coverage"]
    assert cov["n_segments_eval"] == 3, cov
    # 宏平均口径下每段独立计事件：GT 2 音/段 × 3 段 = 6；预测 0+1+2 = 3
    assert cov["n_events_gt"] == 6 and cov["n_events_pred"] == 3, cov
    assert cov["matched_total"] == 2, cov            # 只有 half_ok 全对
    assert cov["no_off_total"] == 1, cov             # all_wrong 的那个误报
    # R9 核心：None 不静默丢——null_cells 计数 + 段名列表
    nc = cov["null_cells"]
    assert nc.get("dt_ms") == 2, nc                  # all_miss/all_wrong
    assert nc.get("vel_mae") == 2 and nc.get("dur_mae_ms") == 2, nc
    ns = cov["null_segments"]
    assert set(ns["dt_ms"]) == {"all_miss", "all_wrong"}, ns
    # macro 对 f1 是全段平均（含 0）；对 None 指标只在有值段上平均
    mean = s["mean"]
    assert abs(mean["f1"] - (0.0 + 0.0 + r3["f1"]) / 3.0) < 1e-3, mean
    assert abs(mean["dt_ms"] - r3["dt_ms"]) < 1e-3, mean   # 只有 1 段有值
    # 微平均口径并排（A.5）：2 matched / 3 pred / 6 gt
    micro = s["micro"]
    assert abs(micro["precision"] - 2 / 3.0) < 1e-3, micro
    assert abs(micro["recall"] - 2 / 6.0) < 1e-3, micro
    # no_off 率入汇总（R9）
    assert abs(cov["no_off_rate"] - 1 / 3.0) < 1e-3, cov
    # 失败案例标签（R12）
    tags = pk_stats.failure_tags(r1)
    assert "漏起音" in tags, tags
    tags2 = pk_stats.failure_tags(r2)
    assert "多起音" in tags2 and "off 缺失" in tags2, tags2

    # skip 段显式：推理失败段带 _skip 标记进 rows 也不影响 coverage 解释
    rows2 = rows + [{"name": "dead", "_skip": True}]
    s2 = pk_stats.summarize(rows2)
    assert s2["coverage"]["n_segments_eval"] == 3, s2["coverage"]
    assert s2["coverage"]["n_segments_skip"] == 1, s2["coverage"]

    print("test_eval_coverage OK：null_cells=%s no_off=%d/%s "
          "macro_f1=%.3f micro_f1=%.3f"
          % (nc, cov["no_off_total"], cov["n_events_pred"],
             mean["f1"], micro["f1"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
