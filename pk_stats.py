# -*- coding: utf-8 -*-
"""pk_stats.py -- 附录 A 指标字典的参考实现（唯一权威口径，A.1–A.10）

《MODEL PK 下一版测试体系与规范 v1.0》R6/R7/R9/R11 + chroma12 内容定义
CR4：指标定义、汇总口径、覆盖率与显著性检验都收敛到这一份实现；
eval_echo_gap 与线上 echo_bridge._gap 都委托本模块，双方 golden 测试
逐位对齐的就是这里的输出。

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

CR4 增补（A.6–A.10，schema v3；定义=内容定义 §3，段内计算、段级宏平均、
空值显式）：
  * A.6 reattack_rate 再触发率：对每个「on 已配对且 GT 持续 >300ms」的音，
    其 GT 发声窗 (gt_on+tol_on, gt_off+tol_off] 内同键的**未配对**预测 on
    计数 a_i；rate = Σa_i / N_held。OOD 误报主族（长衰减中同键重复起发）
    由此从 FP 里单列【E1】。
  * A.7 chord_recall / chord_full_rate 和弦完整率：GT on 按时刻排序，落在
    30ms 组窗（锚组首）内同起的 ≥2 音为一组；chord_recall = 组内配对率
    的组均值，chord_full_rate = 全配对组占比。只定义 GT 侧。
  * A.8 halluc_onset_rate 静音幻觉率：仅 F7 段，预测 on 总数 / 段时长
    （次/分钟）。非 F7 段显式 None（halluc_onset_rate()）。
  * A.9 dt_p95_ms：匹配对 |Δt| 的 95 分位，**事件池口径**（全段合并后取
    分位）；数据载体 rows[*].dt_pairs_ms（与 gt_match 同类实现补充）。
  * A.10 分层 F1：音域（低 21–59/中 60–83/高 84–108）、复音度（事件时刻
    同侧同时发声数 1/2/3–4/5+）、力度（8 档，(v-1)//16+1）、时值
    （<0.2s/0.2–1s/>1s）四类，事件微平均、层内重算，**评测器直接产出**
    （strata 块），不允许参赛方后处理分层。配对归属：recall 侧按 GT 事件
    的桶、precision 侧按预测事件的桶（同侧同规则）；无 off 的事件不进
    时值层、复音度按已闭合区间计数（至少记 1）。

A.11 失败归因块（failure_attribution，schema v4；chroma12 委员会强化
任务 P0-2，定义=该文档 + 附录 B v4）：对**漏检 GT on 事件**三分类计数，
三类对应不同改进路线（解码侧可解 / 时序校准 / 结构侧）：
  * late    放宽容差 2× 后可配对：同键预测 on 存在于 (tol_on, 2·tol_on]
            窗（不论该预测事件配对与否——被同键连击占用也是峰存在但错位）；
  * below_thr 峰幅度不足被 thr_note 砍：GT on 时刻 ±tol_on 帧窗内该键
            max p_note ∈ (0, thr_note)（「该帧」取 ±tol 窗以容忍概率爬坡
            滞后；需要概率场——infer(with_prob=True) 的内部调试字段）；
  * no_peak 预测侧该键整窗无 on：其余全部（概率无响应 / 过阈峰被
            min_on/smooth 后处理吞掉——后者事件级同为「无 on」）；
  * no_prob 概率场不可用（第三方 runner 无 with_prob）时 late 之外的
            漏检进此桶（below_thr/no_peak 无法区分，R9 显式不冒充）。
分类判定顺序 late -> below_thr -> no_peak，互斥完备（prob 可用时
sum(三桶) = 漏检数）。rows[*].failure_attribution 为段级计数块；
summarize 顶层 failure_attribution 为全集聚合，per_scenario 逐族同块
（dev_test 全族可复算）。概率场帧域与 hop 对齐契约 HOP_MS（check_hop_ms
护住），GT sample -> 帧按 hop_ms 换算。

行内新增字段（对附录 B 的实现补充，双库同步）：
  rows[*].gt_match / pred_match —— McNemar（A.4）的数据载体：按 GT/预测
  起音顺序的 0/1 检出向量。R12 的 worst（失败案例 top-10）同为实现补充。
  rows[*].scenario / dur_sec —— CR4 族标签与段时长（A.8/per_scenario 用）。
  rows[*].dt_pairs_ms —— A.9 事件池数据载体。
  rows[*].gt_buckets / pred_buckets —— A.10 分层载体（与 *_match 同序）。
"""
import json
import math

import numpy as np

from pk_contract import SCHEMA_VERSION, TOL_ON_MS, TOL_OFF_MS, \
    BOOTSTRAP_N, CHORD_WIN_MS, HELD_MIN_MS, SILENCE_SCENARIO, \
    PITCH_BUCKETS, VEL_LEVELS, DUR_EDGES_S, POLY_BUCKETS, HOP_MS  # noqa: E402

# 汇总里允许为 None 的指标（零匹配段/无和弦段/非 F7 段）：显式计数（R9）
NULLABLE = ("dt_ms", "vel_mae", "off_dt_ms", "dur_mae_ms",
            "reattack_rate", "chord_recall", "chord_full_rate",
            "halluc_onset_rate")
MACRO_KEYS = ("f1", "precision", "recall", "dt_ms", "vel_mae",
              "off_f1", "off_recall", "off_dt_ms", "dur_mae_ms", "ms",
              "reattack_rate", "chord_recall", "chord_full_rate",
              "halluc_onset_rate")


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


def _close_times(ons, offs):
    """同键 on→off 栈式闭合（off 归最近未闭合 on；同刻 off 先于 on 处理）。
    ons: [(t, key, vel)]，offs: [(t, key)]。返回按 on 索引的 off_t 列表，
    无闭合（悬到段尾）为 None。"""
    res = [None] * len(ons)
    stack = {}
    evs = sorted([(ons[i][0], 0, i, ons[i][1]) for i in range(len(ons))]
                 + [(offs[j][0], -1, j, offs[j][1]) for j in range(len(offs))])
    for _t, _k, idx, key in evs:
        if _k == 0:
            stack.setdefault(key, []).append(idx)
        else:
            st = stack.get(key)
            if st:
                res[st.pop()] = _t
    return res


def _pitch_bucket(note):
    for lab, lo, hi in PITCH_BUCKETS:
        if lo <= note <= hi:
            return lab
    return PITCH_BUCKETS[-1][0] if note > PITCH_BUCKETS[-1][2] \
        else PITCH_BUCKETS[0][0]


def _vel_bucket(v):
    return str(min(VEL_LEVELS, max(1, (int(v) - 1) // 16 + 1)))


def _poly_bucket(n):
    if n <= 1:
        return "1"
    if n == 2:
        return "2"
    if n <= 4:
        return "3-4"
    return "5+"


def _dur_bucket_s(sec):
    lo, hi = DUR_EDGES_S
    if sec is None:
        return None
    if sec < lo:
        return "<0.2s"
    if sec <= hi:
        return "0.2-1s"
    return ">1s"


def _event_buckets(ons, off_ts):
    """A.10 事件的音域/力度/复音度桶（与 ons 索引同序；时值桶需 sr，由
    gap_metrics 就地补）。复音度＝同侧已闭合区间在事件 on 时刻的覆盖数
    （含自身闭合则 ≥1，无人覆盖记 1）。"""
    closed = [(ons[i][0], off_ts[i]) for i in range(len(ons))
              if off_ts[i] is not None]
    pitch, vel, poly = [], [], []
    for i, (t, key, v) in enumerate(ons):
        pitch.append(_pitch_bucket(key))
        vel.append(_vel_bucket(v))
        poly.append(_poly_bucket(max(1, sum(1 for a, b in closed
                                            if a <= t < b))))
    return {"pitch": pitch, "vel": vel, "poly": poly}


def halluc_onset_rate(pred_notes, dur_sec, scenario):
    """A.8 静音幻觉率（F7 段专用）：预测 on 总数 / 段时长，单位次/分钟。
    非 F7 段或时长缺失 -> None（显式，进 null_cells，R9）。"""
    if scenario != SILENCE_SCENARIO or not dur_sec:
        return None
    return round(float(pred_notes) / (float(dur_sec) / 60.0), 2)


ATTR_KEYS = ("below_thr", "late", "no_peak", "no_prob")


def failure_attribution(p_on, u_on, u_hit, tol_samples, prob, thr_note, sr,
                        hop_ms=None):
    """A.11 失败归因（docstring 口径）：漏检 GT on 事件三分类计数。

    p_on/u_on: (t_samples, key, vel) 列表；u_hit: GT 配对索引集合；
    tol_samples: on 容差（采样点）；prob: 概率场 [T,N]（None=不可用）；
    thr_note: 判决阈值（prob 可用时必给）；hop_ms: 概率场帧移（缺省契约值）。
    返回 dict（ATTR_KEYS + prob_available）；漏检=0 时全 0 计数。"""
    out = {k: 0 for k in ATTR_KEYS}
    missed = [j for j in range(len(u_on)) if j not in u_hit]
    if not missed:
        out["prob_available"] = prob is not None
        return out
    if (prob is None) != (thr_note is None):
        raise ValueError("failure_attribution：prob 与 thr_note 必须成对给"
                         "（prob 场无阈值无法判 below_thr，阈值无概率场无意义）")
    # late：同键预测 on 在 (tol, 2·tol] 窗（事件级判定，与概率场无关）
    p_t = [(p_on[i][0], p_on[i][1]) for i in range(len(p_on))]
    for j in missed:
        t_gt, key = u_on[j][0], u_on[j][1]
        if any(k == key and tol_samples < abs(tp - t_gt) <= 2.0 * tol_samples
               for tp, k in p_t):
            out["late"] += 1
            continue
        if prob is None:
            out["no_prob"] += 1
            continue
        # 概率窗：GT on 采样点 -> 帧（帧心近似 frame*hop），半径 = ceil(tol/每帧样本)
        fph = float(hop_ms if hop_ms else HOP_MS) / 1000.0 * sr
        if fph <= 0:
            out["no_prob"] += 1
            continue
        f_gt = int(round(t_gt / fph))
        rad = max(1, int(math.ceil(tol_samples / fph)))
        lo, hi = max(0, f_gt - rad), min(prob.shape[0], f_gt + rad + 1)
        k = int(key) - 21
        if not (0 <= k < prob.shape[1]) or lo >= hi:
            out["no_prob"] += 1
            continue
        p_max = float(np.max(prob[lo:hi, k]))
        if p_max <= 0.0:
            out["no_peak"] += 1
        elif p_max < float(thr_note):
            out["below_thr"] += 1
        else:
            # 过阈峰无 on 事件（被 min_on/smooth 等后处理吞掉）——事件级
            # 「预测侧该键整窗无 on」，按口径落 no_peak（docstring A.11）
            out["no_peak"] += 1
    out["prob_available"] = prob is not None
    return out


def gap_metrics(pred, gt, sr, tol_on_ms=TOL_ON_MS, tol_off_ms=TOL_OFF_MS,
                prob=None, thr_note=None, hop_ms=None):
    """一段的附录 A.3 指标。pred/gt 为事件列表（status/note/velocity，
    pred 用 t_sec 秒、gt 用 sample 采样点——与 eval_echo_gap.load_gt 和
    echo_bridge 的输入口径一致）。

    A.11（schema v4）：prob=概率场 [T,N] + thr_note=判决阈值成对给出时，
    失败归因三分类完整；缺省（第三方 runner）时漏检归因落 no_prob 桶
    （显式，不冒充三分类）。返回行 dict（见模块 docstring）。"""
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

    # ---- CR4 增补（A.6/A.7/A.9/A.10；常量口径见 pk_contract）----
    # 同键 on→off 闭合（栈式，off 归最近未闭合 on）；用**全量** off 事件，
    # 不受 off 匹配的 on_keys 过滤影响（时值/复音度是事件自身属性）
    gt_offs_all = [(float(e["sample"]), int(e["note"]))
                   for e in gt if not e.get("on")]
    pred_offs_all = [(float(e.get("t_sec", 0.0)) * sr, int(e["note"]))
                     for e in pred if e.get("status") == "note_off"]
    gt_close = _close_times(u_on, gt_offs_all)
    pred_close = _close_times(p_on, pred_offs_all)

    # A.6 reattack：配对长音（GT 持续 >HELD_MIN_MS）发声窗
    # (gt_on+tol_on, gt_off+tol_off] 内同键未配对预测 on 计数
    unmatched_pred = [i for i in range(len(p_on)) if i not in p_hit]
    reattack_events = 0
    n_held = 0
    for j in range(len(u_on)):
        if j not in u_hit or gt_close[j] is None:
            continue
        t_on, key, _v = u_on[j]
        if (gt_close[j] - t_on) / sr * 1000.0 <= HELD_MIN_MS:
            continue
        n_held += 1
        lo, hi = t_on + tol_on, gt_close[j] + tol_off
        for i in unmatched_pred:
            if p_on[i][1] == key and lo < p_on[i][0] <= hi:
                reattack_events += 1

    # A.7 和弦：GT on 按时刻排序，30ms 组窗（锚组首）内同起，≥2 音成组
    order = sorted(range(len(u_on)), key=lambda j: u_on[j][0])
    chord_win = CHORD_WIN_MS * sr / 1000.0
    chord_groups, cur = [], []
    for j in order:
        if cur and u_on[j][0] - u_on[cur[0]][0] > chord_win:
            if len(cur) >= 2:
                chord_groups.append(cur)
            cur = []
        cur.append(j)
    if len(cur) >= 2:
        chord_groups.append(cur)
    if chord_groups:
        recs = [sum(1 for j in g if j in u_hit) / len(g)
                for g in chord_groups]
        chord_recall = round(float(np.mean(recs)), 4)
        chord_full = round(sum(1 for r in recs if r >= 1.0)
                           / len(chord_groups), 4)
    else:
        chord_recall = chord_full = None

    # A.9/A.10 数据载体（dt_pairs_ms 池化取 p95；buckets 与 *_match 同序）
    dt_pairs_ms = [round(x, 1) for x in dts]
    gt_buckets = _event_buckets(u_on, gt_close)
    pred_buckets = _event_buckets(p_on, pred_close)
    gt_buckets["dur"] = [_dur_bucket_s(
        None if gt_close[j] is None
        else (gt_close[j] - u_on[j][0]) / sr) for j in range(len(u_on))]
    pred_buckets["dur"] = [_dur_bucket_s(
        None if pred_close[i] is None
        else (pred_close[i] - p_on[i][0]) / sr) for i in range(len(p_on))]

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
            # CR4（schema v3）
            "reattack_rate": round(reattack_events / n_held, 4)
            if n_held else None,
            "reattack_events": reattack_events, "n_held": n_held,
            "chord_recall": chord_recall, "chord_full_rate": chord_full,
            "dt_pairs_ms": dt_pairs_ms,
            "gt_buckets": gt_buckets, "pred_buckets": pred_buckets,
            "gt_match": gt_match, "pred_match": pred_match,
            # A.11 失败归因（schema v4；漏检 GT on 的三分类计数块）
            "failure_attribution": failure_attribution(
                p_on, u_on, u_hit, tol_on, prob, thr_note, sr,
                hop_ms=hop_ms)}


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


def _macro_of(rows):
    """宏平均块（A.5 主表同款）：None 段跳过，全空指标显式 None。"""
    out = {}
    for k in MACRO_KEYS:
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    return out


def _strata_block(eval_rows):
    """A.10 分层 F1（事件微平均、层内重算，schema v3 的 strata 块）。

    recall 侧按 GT 事件桶、precision 侧按预测事件桶（同侧同规则配对归属）；
    无桶事件（悬尾音不进时值层）只从该侧分母剔除。空桶（两侧都无事件）
    指标显式 None（R9）。"""
    dims = {"pitch": [lab for lab, _lo, _hi in PITCH_BUCKETS],
            "poly": list(POLY_BUCKETS),
            "vel": [str(i) for i in range(1, VEL_LEVELS + 1)],
            "dur": ["<0.2s", "0.2-1s", ">1s"]}
    strata = {}
    for dim, labels in dims.items():
        cnt = {lab: {"n_gt": 0, "n_pred": 0, "n_matched_gt": 0,
                     "n_matched_pred": 0} for lab in labels}
        for r in eval_rows:
            gm = r.get("gt_match") or []
            gb = (r.get("gt_buckets") or {}).get(dim) or []
            for hit, lab in zip(gm, gb):
                if lab is None:
                    continue
                cnt[lab]["n_gt"] += 1
                cnt[lab]["n_matched_gt"] += 1 if hit else 0
            pm = r.get("pred_match") or []
            pb = (r.get("pred_buckets") or {}).get(dim) or []
            for hit, lab in zip(pm, pb):
                if lab is None:
                    continue
                cnt[lab]["n_pred"] += 1
                cnt[lab]["n_matched_pred"] += 1 if hit else 0
        block = {}
        for lab in labels:
            b = cnt[lab]
            rec = (b["n_matched_gt"] / b["n_gt"]) if b["n_gt"] else None
            prec = (b["n_matched_pred"] / b["n_pred"]) if b["n_pred"] else None
            if b["n_gt"] == 0 and b["n_pred"] == 0:
                f1 = None
            elif (prec is not None and prec == 0.0) or \
                    (rec is not None and rec == 0.0):
                f1 = 0.0
            elif prec is None or rec is None:
                f1 = None
            else:
                f1 = round(2 * prec * rec / (prec + rec), 4)
            block[lab] = {"n_gt": b["n_gt"], "n_pred": b["n_pred"],
                          "n_matched_gt": b["n_matched_gt"],
                          "n_matched_pred": b["n_matched_pred"],
                          "precision": round(prec, 4) if prec is not None
                          else None,
                          "recall": round(rec, 4) if rec is not None
                          else None,
                          "f1": f1}
        strata[dim] = block
    return strata


def _attr_total(rows):
    """A.11 聚合块：段级归因计数相加；prob_available = 各段 AND（任一段
    概率场不可用则整集三分类降级，no_prob>0 即可读出）。"""
    out = {k: int(sum((r.get("failure_attribution") or {}).get(k) or 0
                      for r in rows)) for k in ATTR_KEYS}
    out["prob_available"] = all(
        bool((r.get("failure_attribution") or {}).get("prob_available"))
        for r in rows) if rows else False
    return out


def _per_scenario(eval_rows):
    """CR4 逐族 mean 块：按 rows[*].scenario 分组（无标签段不入；全无标签
    返回 None——schema 缺省显式 null）。每族独立给宏平均与事件计数
    （schema v4：含 A.11 失败归因逐族计数，dev_test 全族可复算）。"""
    sids = sorted({r["scenario"] for r in eval_rows if r.get("scenario")})
    if not sids:
        return None
    per = {}
    for sid in sids:
        rows_s = [r for r in eval_rows if r.get("scenario") == sid]
        per[sid] = {"n_segments": len(rows_s),
                    "n_events_gt": int(sum(r.get("gt_notes") or 0
                                           for r in rows_s)),
                    "n_events_pred": int(sum(r.get("pred_notes") or 0
                                             for r in rows_s)),
                    "matched_total": int(sum(r.get("matched") or 0
                                             for r in rows_s)),
                    "failure_attribution": _attr_total(rows_s),
                    "mean": _macro_of(rows_s)}
    return per


def summarize(rows, seed=1234):
    """行列表 -> 附录 B 的 mean/micro/coverage/strata/per_scenario 块
    （R9 覆盖率显式，无静默丢）。

    rows 至少含 gap_metrics 的指标键（f1/precision/recall/dt_ms/vel_mae/
    off_f1/off_recall/off_dt_ms/dur_mae_ms/no_off/pred_notes/gt_notes/
    matched/off_matched/ms；CR4 增补：reattack_rate/chord_recall/
    chord_full_rate/dt_pairs_ms/gt_buckets/pred_buckets/scenario；
    schema v4 增补：failure_attribution——缺该键的行按全 no_prob 计）。"""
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

    mean = _macro_of(eval_rows)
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
    # A.9 Δt p95（事件池口径：全段匹配对合并后取分位，schema v3）
    pooled = [x for r in eval_rows for x in (r.get("dt_pairs_ms") or [])]
    mean["dt_p95_ms"] = round(float(np.percentile(pooled, 95)), 1) \
        if pooled else None
    return {"mean": mean, "micro": micro, "coverage": cov,
            "strata": _strata_block(eval_rows),
            "failure_attribution": _attr_total(eval_rows),
            "per_scenario": _per_scenario(eval_rows)}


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
    """两份 v3 评测 json 的配对 McNemar（A.4）。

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
    ap.add_argument("jsons", nargs="+", help="echo_gap v3 json（1 份=CI；"
                                             "2 份=McNemar）")
    ap.add_argument("--save", default="", help="McNemar 结果另存路径")
    args = ap.parse_args()
    with open(args.jsons[0], encoding="utf-8") as f:
        a = json.load(f)
    if a.get("schema") != SCHEMA_VERSION:
        print("!! %s 不是 %s（v3 及更早 json 视为无效存档；重跑 eval 出 %s）"
              % (args.jsons[0], SCHEMA_VERSION, SCHEMA_VERSION))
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
