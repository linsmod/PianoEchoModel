# -*- coding: utf-8 -*-
"""_make_golden.py -- 生成 R7 金标准夹具（tests/golden/，委员会参考实现口径）

金标准 = 固定的合成概率矩阵 + GT 事件，走「frames_to_events + gap_metrics +
summarize」全链，期望值逐位入库。双方评测器改动任何指标代码都必须先更新
golden 并在报告第 0 节声明（R7）；test_golden_parity.py 保证本仓库的实现
与夹具逐位一致（浮点精确相等：所有输出都是确定性运算，无并行/随机）。

schema v3（CR4）起夹具覆盖 A.6–A.10 全部新路径：
  * 段1 golden_seg（scenario=null）：长音窗内概率塌陷 -> 第二个未配对
    预测 on（A.6 reattack）；双音 12ms 滚奏和弦 + 5 音同刻簇（A.7 和弦组
    + 复音 1/2/5+ 桶）；跨低/中/高音域与 8 档力度（A.10 音域/力度分层）；
    闭合长音 1.08s（时值 >1s 桶）+ 悬尾音（dur=None 载体）；FP blob
    （0.62 不过阈 / 0.95 过阈各一组）。
  * 段2 golden_f7（scenario=F7）：无 GT + 2 个预测 on -> A.8 幻觉率 +
    per_scenario 逐族块。
  * 段3 golden_attr（schema v4，A.11 失败归因载体，scenario=null）：
    below_thr（GT on + 概率平台 0.75<0.9 -> 漏检但概率窗有响应）、
    no_peak（GT on + 概率全 0 -> 预测侧该键整窗无 on）、late（同键连击
    A/B，预测 on 只在 B——A 距它 66ms ∈ (50,100] 容差窗，峰存在但迟到）；
    三分类各 ≥1 且 sum == 漏检数（互斥完备断言）。
  * 空预测用例（R9）：有 GT off、预测为空 -> micro.off_f1 显式 None。

跑法（生成/重生成）：
  H:\\Python\\Python310\\python.exe tests\\golden\\_make_golden.py
产物：
  golden_inputs.npz     p_note/note/onset/vel/pedal/dur（段1）+ f7_* 前缀（段2）
  golden_gt.json        GT 事件（sample 口径，与 events.jsonl/load_gt 一致）
  golden_expected.json  期望的 pred 事件 + 行指标 + 汇总（mean/micro/coverage/
                        strata/per_scenario）
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # 仓库根（tests/golden 的上两级）
sys.path.insert(0, ROOT)

from infer_stageB import frames_to_events            # noqa: E402
import pk_contract                                  # noqa: E402
import pk_stats                                      # noqa: E402

SR = 48000
HOP_MS = 6.0
THR = 0.9
ON_REL = 0.6                          # 解码 profile 的默认回溯系数
SEED = 20261024
T1 = 620                              # 段1 帧数（3.72s）
T2 = 200                              # 段2 帧数（1.2s，F7 静音）
T3 = 140                              # 段3 帧数（0.84s，A.11 归因载体）
F7_SCENARIO = pk_contract.SILENCE_SCENARIO


def build_seg1():
    """确定性合成：旋律（含 A.6 塌陷再触发）+ 和弦 + 5 音簇 + 闭合长音 +
    悬尾音 + 假阳性 blob（考验匹配/回溯/汇总/分层）。数组索引 k=MIDI-21。"""
    rng = np.random.RandomState(SEED)
    T, N = T1, 88
    note = np.zeros((T, N), np.uint8)
    onset = np.zeros((T, N), np.uint8)
    vel = np.zeros((T, N), np.uint8)
    dur = np.zeros((T, N), np.float32)        # log1p 域
    p_note = np.zeros((T, N), np.float32)
    pedal = np.zeros((T, 3), np.float32)
    pedal[100:180, 0] = 1.0                   # 一段延音踏板

    def strike(t, k, d, v, plateau=0.93):
        onset[t, k] = 1
        note[t:t + d, k] = 1
        vel[t:t + d, k] = v
        dur[t, k] = np.log1p(float(d) - 1.0)
        return t + d

    # 旋律：idx 21..32（MIDI 42..53，中音区），同键连击 + 力度 4 档
    plan = [(21, 30, 12), (23, 25, 18), (25, 62, 10), (28, 35, 6),
            (30, 30, 26), (32, 50, 22)]
    t = 5
    starts = {}
    for k, d, v in plan:
        end = strike(t, k, d, v)
        # 概率场：起音后爬坡（考验 on_rel 回溯），平台 0.93，释放前微降
        ramp = np.minimum(np.arange(d) / 8.0, 1.0)
        p_note[t:t + d, k] = 0.55 + 0.40 * ramp - 0.02 * (np.arange(d) > d - 4)
        starts[k] = t
        t = end + int(rng.randint(3, 8))      # 音间空隙（下降沿可辨）
    # A.6 再触发载体：长音 25（62 帧=372ms>300ms）发声窗中段塌陷 6 帧 ->
    # 预测先 off 再 on，第二个 on 距 gt_on 216ms（>50ms 容差）不配对
    t25 = starts[25]
    p_note[t25 + 30:t25 + 36, 25] = 0.3

    # A.7 和弦组：idx 35/37/40（MIDI 56/58/61）0/12/24ms 滚奏（<30ms 组窗，
    # 复音 3 落「3-4」桶）
    for k, off, v in ((35, 0, 8), (37, 2, 15), (40, 4, 5)):
        strike(t + off, k, 45, v)
        p_note[t + off:t + off + 45, k] = 0.93
    t += 45 + int(rng.randint(3, 8))
    # 5 音同刻簇（MIDI 81/83/85/88/90：中中高高高；复音 5+ 桶；力度分层）
    for k, v in zip((60, 62, 64, 67, 69), (20, 5, 30, 10, 2)):
        strike(t, k, 40, v)
        p_note[t:t + 40, k] = 0.93
    t += 40 + int(rng.randint(3, 8))
    # 闭合长音 idx 48（MIDI 69）：180 帧=1.08s -> 时值 >1s 桶
    strike(t, 48, 180, 12)
    p_note[t:t + 180, 48] = 0.95
    t += 180 + int(rng.randint(3, 8))
    # 尾部一个 note 悬着不释放（dur 头口径会补 off；edge 口径悬到段尾；
    # GT 侧无 off -> 时值分层显式剔除的载体）
    dur[t, 33] = np.log1p(float(T - t) + 9.0)   # dur 故意偏大（考验 dur MAE）
    onset[t, 33] = 1
    note[t:T, 33] = 1
    vel[t:T, 33] = 20
    p_note[t:T, 33] = 0.94

    # 假阳性 blob：短促、概率 0.62（过 0.5 但不过 0.9 判决，考验 thr 校准）
    for tf, k in ((12, 40), (14, 40), (16, 40), (150, 45), (152, 45)):
        p_note[tf, k] = 0.62
    # GT 侧没有但概率高过判决阈的「幻觉」（FP，进指标与分层 pred 侧）
    p_note[200:208, 50] = 0.95
    return {"p_note": p_note, "note": note, "onset": onset, "vel": vel,
            "pedal": pedal, "dur": dur}


def build_seg2():
    """F7 静音段：无任何 GT 音符，两个过阈 blob -> A.8 幻觉率。"""
    T, N = T2, 88
    note = np.zeros((T, N), np.uint8)
    onset = np.zeros((T, N), np.uint8)
    vel = np.zeros((T, N), np.uint8)
    dur = np.zeros((T, N), np.float32)
    p_note = np.zeros((T, N), np.float32)
    pedal = np.zeros((T, 3), np.float32)
    p_note[30:42, 70] = 0.95                 # MIDI 91（高音区 FP）
    p_note[120:132, 72] = 0.95               # MIDI 93
    return {"f7_p_note": p_note, "f7_note": note, "f7_onset": onset,
            "f7_vel": vel, "f7_pedal": pedal, "f7_dur": dur}


def build_seg3():
    """A.11 失败归因载体段（schema v4）：三分类各一个漏检 GT on。
    below_thr：k=40（MIDI 61）概率平台 0.75（>0 且 <THR=0.9）-> 判决不出
    on，概率窗（GT 帧 ±tol）max=0.75 -> below_thr；
    no_peak：k=45（MIDI 66）概率全 0 -> 预测侧该键整窗无 on；
    late：k=50（MIDI 71）同键连击 A(帧90,8帧)+B(帧101,20帧)，概率只在 B
    过阈 -> 预测 on@101 配给 B；A 距 on@101 = 11 帧 = 66ms ∈ (50,100]ms
    -> late（峰存在但迟到/被连击占用）。"""
    T, N = T3, 88
    note = np.zeros((T, N), np.uint8)
    onset = np.zeros((T, N), np.uint8)
    vel = np.zeros((T, N), np.uint8)
    dur = np.zeros((T, N), np.float32)
    p_note = np.zeros((T, N), np.float32)
    pedal = np.zeros((T, 3), np.float32)

    def strike(t, k, d, v):
        onset[t, k] = 1
        note[t:t + d, k] = 1
        vel[t:t + d, k] = v
        dur[t, k] = np.log1p(float(d) - 1.0)

    # below_thr：GT on 帧 10 起 25 帧；概率平台 0.75 从帧 8 起 30 帧
    strike(10, 40, 25, 15)
    p_note[8:38, 40] = 0.75
    # no_peak：GT on 帧 60 起 25 帧；概率全 0
    strike(60, 45, 25, 20)
    # late：同键连击 A(90, 8) + B(101, 20)；概率只在 B 过阈
    strike(90, 50, 8, 10)
    strike(101, 50, 20, 12)
    p_note[101:121, 50] = 0.93
    return {"attr_p_note": p_note, "attr_note": note, "attr_onset": onset,
            "attr_vel": vel, "attr_pedal": pedal, "attr_dur": dur}


def gt_events(inp, prefix=""):
    """GT 事件（sample 口径）：note 上升沿为起音、下降沿为止音（与
    eval_echo_gap.load_gt 的输入同构）。"""
    note = inp[prefix + "note"]
    vel = inp[prefix + "vel"]
    T, N = note.shape
    out = []
    for k in range(N):
        col = note[:, k].astype(np.int8)
        d = np.diff(np.concatenate([[0], col, [0]]))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            out.append({"sample": int(s * HOP_MS / 1000.0 * SR),
                        "note": 21 + k,
                        "velocity": int(round(float(vel[s, k])
                                              * 127.0 / 31.0)),
                        "on": True})
            out.append({"sample": int(e * HOP_MS / 1000.0 * SR),
                        "note": 21 + k, "velocity": 0, "on": False})
    out.sort(key=lambda e: e["sample"])
    return out


def decode_pred(inp, prefix=""):
    """判决 -> frames_to_events（edge off + on_rel 回溯）-> pred 事件列表。"""
    p_note = inp[prefix + "p_note"]
    nb = p_note > THR
    evs = frames_to_events(nb, inp[prefix + "onset"] > 0.5,
                           inp[prefix + "vel"], inp[prefix + "pedal"],
                           hop_ms=HOP_MS, smooth=3, min_on=6, min_off=3,
                           dur=inp[prefix + "dur"], p_note=p_note,
                           on_rel=THR * ON_REL)
    return [{"t_sec": float(e["t_sec"]), "status": e["status"],
             "note": int(e["note"]),
             "velocity": int(e.get("velocity", 100))}
            for e in evs if e["status"] in ("note_on", "note_off")]


def make_row(pred, gt, name, scenario, dur_sec, ms=42.0,
             prob=None, thr_note=None):
    """gap_metrics + 调用方附加字段（与 eval_echo_gap 同步骤）。
    schema v4：prob/thr_note 成对给出时 A.11 失败归因三分类完整。"""
    row = pk_stats.gap_metrics(pred, gt, SR, prob=prob, thr_note=thr_note)
    row["name"] = name
    row["ms"] = ms
    row["gt_off_notes"] = sum(1 for e in gt if not e["on"])
    row["scenario"] = scenario
    row["dur_sec"] = dur_sec
    row["halluc_onset_rate"] = pk_stats.halluc_onset_rate(
        row["pred_notes"], dur_sec, scenario)
    return row


def main():
    seg1 = build_seg1()
    seg2 = build_seg2()
    seg3 = build_seg3()
    inp = dict(seg1)
    inp.update(seg2)
    inp.update(seg3)
    gt = gt_events(seg1)
    gt3 = gt_events(seg3, prefix="attr_")

    pred1 = decode_pred(seg1)
    pred2 = decode_pred(seg2, prefix="f7_")
    pred3 = decode_pred(seg3, prefix="attr_")
    dur1 = round(T1 * HOP_MS / 1000.0, 3)
    dur2 = round(T2 * HOP_MS / 1000.0, 3)
    dur3 = round(T3 * HOP_MS / 1000.0, 3)
    row1 = make_row(pred1, gt, "golden_seg", None, dur1,
                    prob=seg1["p_note"], thr_note=THR)
    row2 = make_row(pred2, [], "golden_f7", F7_SCENARIO, dur2,
                    prob=seg2["f7_p_note"], thr_note=THR)
    row3 = make_row(pred3, gt3, "golden_attr", None, dur3,
                    prob=seg3["attr_p_note"], thr_note=THR)
    summ = pk_stats.summarize([row1, row2])
    summ3 = pk_stats.summarize([row3])

    # R9 空预测用例：有 GT off 事件、预测为空 -> micro.off_f1 显式 None
    empty = make_row([], gt, "golden_empty", None, dur1)
    esum = pk_stats.summarize([empty])

    expected = {"params": {"sr": SR, "hop_ms": HOP_MS, "thr": THR,
                           "on_rel": ON_REL, "smooth": 3, "min_on": 6,
                           "min_off": 3, "off_from": "edge",
                           "dur_sec": [dur1, dur2, dur3],
                           "scenarios": [None, F7_SCENARIO, None]},
                "pred_events": pred1,
                "row": {k: v for k, v in row1.items() if k != "name"},
                "f7": {"pred_events": pred2,
                       "row": {k: v for k, v in row2.items()
                               if k != "name"}},
                "attr": {"pred_events": pred3,
                         "row": {k: v for k, v in row3.items()
                                 if k != "name"},
                         "summary": summ3["failure_attribution"]},
                "mean": summ["mean"], "micro": summ["micro"],
                "coverage": summ["coverage"],
                "strata": summ["strata"],
                "failure_attribution": summ["failure_attribution"],
                "per_scenario": summ["per_scenario"],
                "empty_pred": {"micro": esum["micro"],
                               "coverage": esum["coverage"]}}
    np.savez_compressed(os.path.join(HERE, "golden_inputs.npz"), **inp)
    with open(os.path.join(HERE, "golden_gt.json"), "w",
              encoding="utf-8") as f:
        json.dump(gt, f, ensure_ascii=False)
    with open(os.path.join(HERE, "golden_expected.json"), "w",
              encoding="utf-8") as f:
        json.dump(expected, f, ensure_ascii=False, indent=1)
    st = summ["strata"]
    print("golden 已生成：GT=%d 事件，pred=%d+%d+%d 事件，F1=%s/%s/%s"
          % (len(gt), len(pred1), len(pred2), len(pred3),
             row1["f1"], row2["f1"], row3["f1"]))
    print("  reattack=%s(n_held=%d) chord=%s/%s 幻觉=%s 次/min"
          % (row1["reattack_rate"], row1["n_held"], row1["chord_recall"],
             row1["chord_full_rate"], row2["halluc_onset_rate"]))
    print("  A.11 归因（段3）：%s" % row3["failure_attribution"])
    print("  分层音域 F1: %s" % {k: v["f1"] for k, v in st["pitch"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
