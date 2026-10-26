# -*- coding: utf-8 -*-
"""Echo Replay 诊断报告：对 recordings 复述输入做封闭复现评测。

只取 recordings 里的 **in 档**（输入窗内用户实弹键，GT 权威）+ 按
(模型 ckpt, BEST/LAST) 分组的 **out 档**文件名里的模型身份；模型输出
不参与评测——每个 pair 用「Pianoteq 离线渲染 → PianoInference 官方推理
→ pk_stats 官方指标」封闭复现，与 app/线上解码链路无关，可复现、可对比。

产出（runs/echo_replay/<UTC>/，禁覆盖）：
  report.json  全量数据（逐段 rows + 每模型 summarize + 明细）
  report.md    人读报告（模型总览 / 逐模型逐族指标 + 自动问题诊断 / 失败明细）
  latest.json  指针

指标覆盖：pk_stats 附录 A 全字典（on/off 双侧、dt/vel/dur、reattack、
chord_recall/chord_full、halluc、dt p95、strata 分层）；族维度：段 scenario
为启发式推断（F1 mono / F2 chord / F3 sweep / F7 silence，F4/F5/F6/F8
无可靠启发式映射，逐族表显式 n=0）——线上即兴输入没有官方族 GT，
官方 F1–F8 全族口径以 eval_echo_gap（chroma12 dev_test）为准。

用法：
  python echo_replay_report.py --since "2026-10-26 10:50" [--until "2026-10-26 11:10"]
      [--date 261026] [--models chroma12_b1_s3456/best,chroma12_b1/best]
      [--limit N] [--out runs/echo_replay]
  python echo_replay_report.py --freeze base          # 本次 pair 集存 freeze/base.json
  python echo_replay_report.py --frozen base --models <tag>/best
      # 复跑固定回归集（可换 --models 对比；忽略时间窗过滤）
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.chdir(HERE)

import pk_stats                                       # noqa: E402
from pk_stats import match_pairs                      # noqa: E402
from pk_contract import SCENARIOS, TOL_ON_MS, TOL_OFF_MS, CHORD_WIN_MS, \
    PITCH_BUCKETS                                     # noqa: E402

try:    # 私有符号不进硬依赖：pk_stats 升版移除时退到本地镜像（口径一致）
    from pk_stats import _close_times                  # noqa: E402
except ImportError:                                    # pragma: no cover
    def _close_times(ons, offs):
        """镜像 pk_stats._close_times（同键 on→off 栈式闭合）；两处须同步。"""
        res = [None] * len(ons)
        stack = {}
        evs = sorted([(ons[i][0], 0, i, ons[i][1]) for i in range(len(ons))]
                     + [(offs[j][0], -1, j, offs[j][1])
                        for j in range(len(offs))])
        for _t, _k, idx, key in evs:
            if _k == 0:
                stack.setdefault(key, []).append(idx)
            else:
                st = stack.get(key)
                if st:
                    res[st.pop()] = _t
        return res
from gen_chord_dataset import load_notes              # noqa: E402
from vst_render import notes_to_midi_events, render_midi  # noqa: E402
from inference import PianoInference                  # noqa: E402

REC = os.path.join(HERE, "recordings")
SR = 48000
RE_IN = re.compile(r"^(?P<date>\d{6})_(?P<rid>[^ -]+?)-in-(?P<n>\d+)n\.mid$")
RE_OUT = re.compile(r"^(?P<date>\d{6})_(?P<rid>[^ -]+?)-(?P<tag>.+)-"
                    r"(?P<variant>BEST|LAST)-(?P<n>\d+)n\.mid$")
VAR_PT = {"BEST": "best.pt", "LAST": "last.pt"}


# ---------------------------------------------------------------- 扫描/分组
def scan_recordings(args):
    """返回 [(rid, in_path, mtime)] 与 [(rid, tag, variant, out_path)]。"""
    ins, outs = {}, {}
    for f in glob.glob(os.path.join(REC, "*.mid")):
        base = os.path.basename(f)
        m = RE_IN.match(base)
        if m:
            ins[m.group("rid")] = f
            continue
        m = RE_OUT.match(base)
        if m:
            outs[(m.group("rid"), m.group("tag"), m.group("variant"))] = f
    # 时间窗（mtime 为主；--date 限定文件名日期前缀）
    lo = parse_when(args.since, "lo") if args.since else None
    hi = parse_when(args.until, "hi") if args.until else None
    def keep(p):
        if args.date and not os.path.basename(p).startswith(args.date):
            return False
        mt = os.path.getmtime(p)
        if lo and mt < lo:
            return False
        if hi and mt > hi:
            return False
        return True
    ins = {r: p for r, p in ins.items() if keep(p)}
    outs = {k: p for k, p in outs.items() if keep(p)}
    return ins, outs


def parse_when(s, which):
    """'HH:MM'（按 recordings 最新日期）/ 'YYYY-MM-DD HH:MM' / 'YYYY-MM-DD'。"""
    s = s.strip()
    try:
        if re.match(r"^\d{1,2}:\d{2}$", s):
            latest = max((os.path.getmtime(p) for p in glob.glob(
                os.path.join(REC, "*.mid"))), default=time.time())
            day = datetime.fromtimestamp(latest).strftime("%Y-%m-%d")
            return time.mktime(time.strptime("%s %s" % (day, s),
                                             "%Y-%m-%d %H:%M"))
        if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
            return time.mktime(time.strptime(s, "%Y-%m-%d"))
        return time.mktime(time.strptime(s, "%Y-%m-%d %H:%M"))
    except ValueError as e:
        raise SystemExit("无法解析时间 %r: %s" % (s, e))


def build_pairs(ins, outs, models):
    """有效 pair = rid 有 in 档（输入窗内实弹 >0）。

    - 未指定 --models：按 out 档实际身份组对（窗内真实出现过的模型）；
    - 指定 --models：每个指定模型回放窗内全部 in 档（跨模型同输入对比，
      不要求该模型在线时出过 out 档）。"""
    pairs = []
    if models:
        for tag, variant in models:
            for rid, in_path in sorted(ins.items()):
                n_in = int(RE_IN.match(os.path.basename(in_path)).group("n"))
                pairs.append({"rid": rid, "tag": tag,
                              "variant": variant or "BEST",
                              "in_path": in_path, "out_path": None,
                              "n_in": n_in, "n_out": None,
                              "mtime": os.path.getmtime(in_path)})
        return pairs
    for (rid, tag, variant), out_path in sorted(outs.items()):
        in_path = ins.get(rid)
        if not in_path:
            continue
        n_in = int(RE_IN.match(os.path.basename(in_path)).group("n"))
        n_out = int(RE_OUT.match(os.path.basename(out_path)).group("n"))
        pairs.append({"rid": rid, "tag": tag, "variant": variant,
                      "in_path": in_path, "out_path": out_path,
                      "n_in": n_in, "n_out": n_out,
                      "mtime": os.path.getmtime(out_path)})
    return pairs


def parse_models(s):
    if not s:
        return None
    out = []
    for tok in s.split(","):
        tok = tok.strip().replace("\\", "/")
        if "/" in tok:
            t, v = tok.rsplit("/", 1)
            out.append((t, v.upper()))
        else:
            out.append((tok, None))
    return out


# ---------------------------------------------------------------- 音域分层
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#",
               "G", "G#", "A", "A#", "B")
PITCH_LABEL = {"low": "低音", "mid": "中音", "high": "高音"}


def pitch_bucket(note):
    """音域分层口径 = pk_contract.PITCH_BUCKETS（与 pk_stats._pitch_bucket
    同逻辑；口径改常量即同步，不另设第二套）。"""
    for lab, lo, hi in PITCH_BUCKETS:
        if lo <= note <= hi:
            return lab
    return PITCH_BUCKETS[-1][0] if note > PITCH_BUCKETS[-1][2] \
        else PITCH_BUCKETS[0][0]


def note_name(note):
    return "%s%d" % (_NOTE_NAMES[note % 12], note // 12 - 1)


# ---------------------------------------------------------------- 族推断
def infer_scenario(notes):
    """启发式族标签（非官方 GT，仅供分族诊断）：同刻 2 音组=F2、
    >=5 音=F6、快连单音=F3、空=F7、其余=F1。F4/F5/F8 不做映射。"""
    if not notes:
        return "F7"
    ons = sorted(s for _p, s, _e, _v in notes)
    win = CHORD_WIN_MS / 1000.0
    groups, cur = [], [ons[0]]
    for t in ons[1:]:
        (cur.append(t) if t - cur[-1] <= win else
         (groups.append(cur), cur := [t]))
    groups.append(cur)
    poly = max(len(g) for g in groups)
    if poly >= 5:
        return "F6"
    if poly >= 2:
        return "F2"
    iois = [b - a for a, b in zip(ons, ons[1:])]
    if len(ons) >= 6 and iois and statistics.median(iois) < 0.12:
        return "F3"
    return "F1"


# ---------------------------------------------------------------- 评测
def gt_events(notes, sr):
    out = []
    for p, s, e, v in notes:
        out.append({"sample": int(round(s * sr)), "note": p,
                    "velocity": v, "on": True})
        out.append({"sample": int(round(e * sr)), "note": p, "on": False})
    return out


def detail_lists(pred_events, notes, sr, tol_on_ms, tol_off_ms):
    """漏/多/再触发/幻觉 明细（诊断用，口径与 gap_metrics 一致）。"""
    tol_on = tol_on_ms * sr / 1000.0
    tol_off = tol_off_ms * sr / 1000.0
    p_on = [(float(e.get("t_sec", 0.0)) * sr, int(e["note"]),
             int(e.get("velocity", 100)))
            for e in pred_events if e.get("status") == "note_on"]
    u_on = [(float(e["sample"]), int(e["note"]), int(e.get("velocity", 100)))
            for e in gt_events(notes, sr) if e.get("on")]
    on_pairs = match_pairs(p_on, u_on, tol_on)
    u_hit = {j for _i, j, _d in on_pairs}
    p_hit = {i for i, _j, _d in on_pairs}
    u_offs = [(float(e["sample"]), int(e["note"]))
              for e in gt_events(notes, sr) if not e.get("on")]
    gt_close = _close_times(u_on, u_offs)
    miss = [{"t": u_on[j][0] / sr, "note": u_on[j][1], "vel": u_on[j][2]}
            for j in range(len(u_on)) if j not in u_hit]
    extra, reatt, halluc = [], [], []
    for i in range(len(p_on)):
        if i in p_hit:
            continue
        t, n, v = p_on[i]
        e = {"t": t / sr, "note": n, "vel": v}
        extra.append(e)
        # 同键再触发：t 落在某个同键 GT 长音发声窗内
        in_reatt = any(
            n == u_on[j][1] and gt_close[j] is not None
            and u_on[j][0] + tol_on < t <= gt_close[j] + tol_off
            for j in range(len(u_on)) if j in u_hit)
        (reatt if in_reatt else halluc).append(e)
    return {"miss": miss, "extra": extra,
            "reattack": reatt, "halluc": halluc}


class Replay(object):
    """渲染缓存（按 rid）+ 推理引擎缓存（按 tag/variant）。"""

    def __init__(self):
        self._pcm, self._notes, self._eng = {}, {}, {}

    def segment(self, rid, in_path):
        if rid not in self._pcm:
            notes = load_notes(in_path)
            midi_evs = notes_to_midi_events(notes, SR, pedal=True, seed=0)
            self._pcm[rid] = render_midi(midi_evs, SR)
            self._notes[rid] = notes
        return self._pcm[rid], self._notes[rid]

    def engine(self, tag, variant):
        key = (tag, variant)
        if key not in self._eng:
            ckpt = os.path.join(HERE, "runs", "bridge", tag, VAR_PT[variant])
            if not os.path.exists(ckpt):
                self._eng[key] = None
            else:
                eng = PianoInference(ckpt, None)
                eng.load()
                if not eng.ready:
                    self._eng[key] = None
                else:
                    self._eng[key] = eng
        return self._eng[key]

    def run(self, tag, variant, pcm, notes, tol_on_ms, tol_off_ms):
        eng = self.engine(tag, variant)
        if eng is None:
            return None, "ckpt 不存在或加载失败"
        r = eng.infer(pcm, SR)
        if not r.get("ok"):
            return None, str(r.get("error"))
        row = pk_stats.gap_metrics(r["events"], gt_events(notes, SR), SR,
                                   tol_on_ms=tol_on_ms,
                                   tol_off_ms=tol_off_ms)
        row["scenario"] = infer_scenario(notes)
        row["dur_sec"] = round(len(pcm) / float(SR), 3)
        row["ms"] = r.get("latency_ms")
        row["frames"] = r.get("frames")
        hist = {lab: 0 for lab, _lo, _hi in PITCH_BUCKETS}
        for p, _s, _e, _v in notes:
            hist[pitch_bucket(p)] += 1
        row["gt_pitch_hist"] = hist
        row["halluc_onset_rate"] = pk_stats.halluc_onset_rate(
            row["pred_notes"], row["dur_sec"], row["scenario"])
        row["detail"] = detail_lists(r["events"], notes, SR,
                                     tol_on_ms, tol_off_ms)
        return row, None


# ---------------------------------------------------------------- 诊断
def top_counter(items, key="note", k=4):
    c = {}
    for e in items:
        c[e[key]] = c.get(e[key], 0) + 1
    return sorted(c.items(), key=lambda kv: -kv[1])[:k]


def diagnose(summary, rows):
    """自动判读：把指标/明细翻译成问题清单（中文，可直接进报告）。"""
    m, probs = summary["mean"], []
    cov = summary["coverage"]
    reatt = m.get("reattack_rate")
    if reatt is not None and reatt > 0.30:
        probs.append("同键再触发主导（reattack=%.2f）：长衰减期间概率回升过阈值"
                     "造成同键重复起音，是 precision=%.2f 偏低的主因"
                     % (reatt, m["precision"]))
    n_h = sum(len(r["detail"]["halluc"]) for r in rows)
    n_p = cov["n_events_pred"] or 1
    if n_h / n_p > 0.10:
        top = top_counter([e for r in rows for e in r["detail"]["halluc"]])
        probs.append("幻觉音 %.1f%%（top 音符 %s）：渲染音频中的谐波分量被稳定误读"
                     % (100.0 * n_h / n_p,
                        ", ".join("%d×%d" % kv for kv in top)))
    # 音域分层漏检集中（口径 = PITCH_BUCKETS）：某桶漏检率 >= 整体 1.5 倍
    # 且桶内漏检 >=5 才报，防小样本误读；二轮低音/音区补强的靶点证据。
    miss = [e for r in rows for e in r["detail"]["miss"]]
    tot_lab = {}
    for r in rows:
        for lab, n in (r.get("gt_pitch_hist") or {}).items():
            tot_lab[lab] = tot_lab.get(lab, 0) + n
    n_gt_lab = sum(tot_lab.values()) or cov["n_events_gt"] or 0
    if miss and n_gt_lab:
        rate_all = len(miss) / float(n_gt_lab)
        by = {}
        for e in miss:
            by.setdefault(pitch_bucket(e["note"]), []).append(e)
        for lab, _lo, _hi in PITCH_BUCKETS:
            n_lab = tot_lab.get(lab, 0)
            sub = by.get(lab) or []
            if n_lab < 5 or len(sub) < 5:
                continue
            rate = len(sub) / float(n_lab)
            if rate >= 1.5 * rate_all:
                top = top_counter(sub, k=3)
                probs.append("%s漏检集中（%s %d/%d=%.0f%% vs 整体 %.0f%%；"
                             "top 音名 %s）——音区偏置/数据侧补强的靶点"
                             % (PITCH_LABEL[lab], PITCH_LABEL[lab],
                                len(sub), n_lab, 100.0 * rate,
                                100.0 * rate_all,
                                ", ".join("%s×%d" % (note_name(n), c)
                                          for n, c in top)))
    cr, cf = m.get("chord_recall"), m.get("chord_full_rate")
    if cr is not None and (cr < 0.70 or (cf is not None and cf < 0.40)):
        probs.append("和弦召回不足（chord_recall=%.2f, full=%s）：多音同起概率峰"
                     "摊平/分裂，个别音迟到或被轻音掩蔽"
                     % (cr, ("%.2f" % cf) if cf is not None else "n/a"))
    if m["off_f1"] < 0.30:
        probs.append("off 头失效（off F1=%.2f, no_off %d/%d, dur MAE=%s）："
                     "时值基本不可用"
                     % (m["off_f1"], cov.get("no_off_total", 0),
                        cov["n_events_pred"],
                        ("%.0fms" % m["dur_mae_ms"])
                        if m["dur_mae_ms"] is not None else "n/a"))
    if m.get("vel_mae") is not None and m["vel_mae"] > 15:
        probs.append("力度偏差大（vel MAE=%.1f）" % m["vel_mae"])
    p95 = None
    dts = [d for r in rows for d in (r.get("dt_pairs_ms") or [])]
    if dts:
        dts.sort()
        p95 = dts[int(0.95 * (len(dts) - 1))]
        late = sum(1 for d in dts if d > 30.0) / len(dts)
        if late > 0.25:
            probs.append("起音峰滞后（dt>30ms 占 %.0f%%，p95=%.0fms）：thr/迟滞"
                         "抬高了判决点" % (100 * late, p95))
    if m.get("dt_ms") is not None and p95 and p95 > 30.0 and \
            not any("抖动" in x for x in probs):
        probs.append("起音时序抖动（Δt p95=%.0fms）" % p95)
    # A.11（schema v4）失败归因对齐：漏检三分类与 eval_echo_gap 同口径。
    # echo_replay 的推理走默认 infer（不带概率场）——below_thr/no_peak
    # 不可分，显式提示用 eval_echo_gap（with_prob=True）复算完整三分类。
    fa_tot = {"late": 0, "below_thr": 0, "no_peak": 0, "no_prob": 0}
    prob_ok = True
    for r in rows:
        b = r.get("failure_attribution")
        if not b:
            continue
        for k in fa_tot:
            fa_tot[k] += int(b.get(k) or 0)
        prob_ok = prob_ok and bool(b.get("prob_available"))
    if fa_tot["late"] > 0:
        probs.append("起音迟到归因 %d 处（2×容差窗内同键有峰但未配对）："
                     "判决/回溯滞后，解码侧可缓解" % fa_tot["late"])
    if fa_tot["no_prob"] > 0:
        if prob_ok:
            probs.append("归因计数异常（no_prob>0 但概率场可用）——评测链路"
                         "不一致，检查 pk_stats 口径")
        else:
            probs.append("漏检 %d 处 below_thr/no_peak 不可分（线上推理不带"
                         "概率场）：完整三分类用 eval_echo_gap 复算"
                         % fa_tot["no_prob"])
    elif fa_tot["below_thr"] > 0:
        probs.append("below_thr 主导（漏检 %d 处峰幅度不足被 thr 砍）：解码"
                     "侧可解，优先扫 thr/on_rel" % fa_tot["below_thr"])
    elif fa_tot["no_peak"] > 0:
        probs.append("no_peak 主导（漏检 %d 处该键整窗无 on）：结构侧问题，"
                     "调解码无用" % fa_tot["no_peak"])
    if not probs:
        probs.append("未触发诊断阈值，指标正常范围内")
    return probs


# ---------------------------------------------------------------- 报告
def fmt(v, suf="", nd=3):
    if v is None:
        return "—"
    return ("%.0f%s" % (v, suf)) if (suf and abs(v) >= 100) else \
           (("%%.%df%%s" % nd) % (v, suf))


def write_md(path, meta, blocks, all_models):
    L = ["# Echo Replay 诊断报告", ""]
    L.append("- 生成： %s" % meta["created_at"])
    L.append("- 时间窗： %s ~ %s（mtime）" % (meta["since"] or "不限",
                                             meta["until"] or "不限"))
    L.append("- 数据： recordings 有效复述 pair %d 组（in 档为 GT）；"
             "up 档不参与" % meta["n_pairs"])
    L.append("- 方法： 封闭复现 = 输入 MIDI → Pianoteq 离线渲染（训练同链路"
             "同增益标定）→ PianoInference 官方整段推理 → pk_stats 指标"
             "（tol=%.0f/%.0fms）。**不经过 app/线上解码链路**。"
             % (meta["tol_on_ms"], meta["tol_off_ms"]))
    L.append("- 族标签： 段 scenario 为启发式推断（F1 mono / F2 chord / "
             "F3 sweep / F7 silence）；F4/F5/F6/F8 无可靠启发式，逐族表"
             "显式 n=0。官方全族口径以 eval_echo_gap（chroma12 dev_test）为准。")
    L.append("")
    L.append("## 1. 模型总览")
    L.append("")
    L.append("> 样本量提示：本表 n 来自真实复述窗，通常远小于 dev_test 354 段；"
             "CI 半宽大，模型间差值小于 CI 半宽时不得宣称优劣。")
    L.append("")
    L.append("| 模型 | 段 | gt/pred | on F1（95% CI） | P | R | Δt ms | "
             "vel MAE | off F1 | no_off | reattach | chord_full |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for mk, summ in all_models.items():
        m, cov = summ["mean"], summ["coverage"]
        ci = m.get("f1_ci95") or [None, None]
        L.append("| %s | %d | %d/%d | %s (%s–%s) | %s | %s | %s | %s | %s | "
                 "%s | %s | %s |" % (
            mk, cov["n_segments_eval"], cov.get("n_events_gt", 0),
            cov["n_events_pred"], fmt(m["f1"]), fmt(ci[0], "", 2),
            fmt(ci[1], "", 2), fmt(m["precision"]),
            fmt(m["recall"]), fmt(m["dt_ms"], "", 1), fmt(m["vel_mae"], "", 1),
            fmt(m["off_f1"], "", 2),
            "%d/%d" % (cov.get("no_off_total", 0), cov["n_events_pred"]),
            fmt(m.get("reattack_rate"), "", 2),
            fmt(m.get("chord_full_rate"), "", 2)))
    L.append("")
    for mi, mk in enumerate(all_models, 1):
        summ, rows, probs = blocks[mk]
        L.append("## %d. %s" % (mi + 1, mk))
        L.append("")
        L.append("### %d.1 逐族指标（mean，无样本族显式为空）" % (mi + 1))
        L.append("")
        L.append("| 族 | 段 | gt | pred | on F1 | P | R | Δt | vel | "
                 "off F1 | reatt | chordR | full |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        per = summ.get("per_scenario") or {}
        for sid, sname in SCENARIOS.items():
            blk = per.get(sid)
            if not blk:
                L.append("| %s %s | 0 | — | — | — | — | — | — | — | — | — | "
                         "— | — |" % (sid, sname))
                continue
            mm = blk["mean"]
            L.append("| %s %s | %d | %d | %d | %s | %s | %s | %s | %s | %s | "
                     "%s | %s | %s |" % (
                         sid, sname, blk["n_segments"], blk["n_events_gt"],
                         blk["n_events_pred"], fmt(mm["f1"]),
                         fmt(mm["precision"]), fmt(mm["recall"]),
                         fmt(mm["dt_ms"], "", 1), fmt(mm["vel_mae"], "", 1),
                         fmt(mm["off_f1"], "", 2),
                         fmt(mm.get("reattack_rate"), "", 2),
                         fmt(mm.get("chord_recall"), "", 2),
                         fmt(mm.get("chord_full_rate"), "", 2)))
        L.append("")
        L.append("### %d.2 自动问题诊断" % (mi + 1))
        L.append("")
        for p in probs:
            L.append("- %s" % p)
        L.append("")
        L.append("### %d.3 典型失败段（F1 最低 3 段）" % (mi + 1))
        L.append("")
        worst = pk_stats.worst_segments(rows, k=3)
        for w in worst:
            r = next(x for x in rows if x["name"] == w["name"])
            d = r["detail"]
            L.append("- **%s**（%s, %.1fs, gt=%d pred=%d F1=%.3f）" % (
                w["name"], r["scenario"], r["dur_sec"], r["gt_notes"],
                r["pred_notes"], r["f1"]))
            if d["miss"]:
                L.append("  - 漏: %s" % ", ".join(
                    "%d@%.2fs(v%d)" % (e["note"], e["t"], e["vel"])
                    for e in d["miss"]))
            if d["reattack"]:
                L.append("  - 同键再触发: %s" % ", ".join(
                    "%d@%.2fs(v%d)" % (e["note"], e["t"], e["vel"])
                    for e in d["reattack"]))
            if d["halluc"]:
                L.append("  - 幻觉: %s" % ", ".join(
                    "%d@%.2fs(v%d)" % (e["note"], e["t"], e["vel"])
                    for e in d["halluc"]))
        L.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ---------------------------------------------------------------- 主流程
def out_dir_versioned(root):
    d0 = os.path.join(root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    d, i = d0, 1
    while os.path.exists(d):
        i += 1
        d = "%s_%d" % (d0, i)
    os.makedirs(d)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", help="mtime 起点 HH:MM / YYYY-MM-DD HH:MM")
    ap.add_argument("--until", help="mtime 终点")
    ap.add_argument("--date", help="文件名日期前缀过滤（YYMMDD）")
    ap.add_argument("--models", help="逗号分隔 tag 或 tag/variant（默认窗内全部）")
    ap.add_argument("--limit", type=int, default=0, help="每组模型最多评 N 段")
    ap.add_argument("--tol-on-ms", type=float, default=TOL_ON_MS)
    ap.add_argument("--tol-off-ms", type=float, default=TOL_OFF_MS)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "echo_replay"))
    ap.add_argument("--freeze", metavar="NAME",
                    help="把本次 pair 集存为回归快照 <out>/freeze/NAME.json")
    ap.add_argument("--frozen", metavar="NAME",
                    help="复跑回归快照 NAME（忽略 --since/--until/--date/--models）")
    args = ap.parse_args()

    freeze_dir = os.path.join(HERE, "runs", "echo_replay", "freeze")
    if args.frozen:
        fp = (args.frozen if os.path.isabs(args.frozen) else
              os.path.join(freeze_dir, args.frozen + ".json"))
        with open(fp, encoding="utf-8") as f:
            snap = json.load(f)
        # 快照只存文件名，in/out 重拼当前 recordings（目录迁移不失效）
        pairs = []
        for p in snap["pairs"]:
            q = dict(p)
            q["in_path"] = os.path.join(REC, p["in_path"])
            if p.get("out_path"):
                q["out_path"] = os.path.join(REC, p["out_path"])
            q["mtime"] = os.path.getmtime(q["in_path"]) \
                if os.path.exists(q["in_path"]) else 0.0
            pairs.append(q)
        outs = {}
        empty = []
        print("回归集 %s：pair %d 组"
              % (os.path.basename(fp), len(pairs)))
    else:
        ins, outs = scan_recordings(args)
        pairs = build_pairs(ins, outs, parse_models(args.models))
        # 输入窗内无实弹的 in 档没有评测意义（GT 为空不算 F7 诊断素材）
        empty = [p for p in pairs if p["n_in"] == 0]
        pairs = [p for p in pairs if p["n_in"] > 0]
        if not pairs:
            print("时间窗内没有有效复述 pair（in>0 且有模型 out）")
            return 1
        print("有效 pair %d 组（剔除空输入 %d 组）；out 档 %d 个"
              % (len(pairs), len(empty), len(outs)))
    if args.freeze:
        os.makedirs(freeze_dir, exist_ok=True)
        fp = os.path.join(freeze_dir, args.freeze + ".json")
        snap = [{"rid": p["rid"], "tag": p["tag"], "variant": p["variant"],
                 "in_path": os.path.basename(p["in_path"]),
                 "out_path": (os.path.basename(p["out_path"])
                              if p.get("out_path") else None),
                 "n_in": p["n_in"], "n_out": p.get("n_out")}
                for p in pairs]
        with open(fp, "w", encoding="utf-8") as f:
            json.dump({"created_at": time.strftime(
                           "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "n_pairs": len(snap), "pairs": snap},
                      f, ensure_ascii=False, indent=1)
        print("回归快照已存: %s（复跑 --frozen %s）" % (fp, args.freeze))

    rp = Replay()
    models = sorted({(p["tag"], p["variant"]) for p in pairs})
    blocks, all_models, json_models = {}, {}, {}
    for tag, variant in models:
        mk = "%s/%s" % (tag, variant.lower())
        rows = []
        sel = [p for p in pairs
               if p["tag"] == tag and p["variant"] == variant]
        if args.limit:
            sel = sel[:args.limit]
        print("\n== %s（%d 段）" % (mk, len(sel)))
        for p in sel:
            pcm, notes = rp.segment(p["rid"], p["in_path"])
            row, err = rp.run(tag, variant, pcm, notes,
                              args.tol_on_ms, args.tol_off_ms)
            if err:
                print("  %s 推理失败: %s" % (p["rid"], err))
                continue
            row["name"] = "%s/%s" % (p["rid"], variant.lower())
            row["clip"] = row["name"]
            rows.append(row)
            print("  %-14s %-3s gt=%2d pred=%2d F1=%.3f offF1=%s reatt=%s"
                  % (p["rid"], row["scenario"], row["gt_notes"],
                     row["pred_notes"], row["f1"],
                     fmt(row["off_f1"], "", 2),
                     fmt(row.get("reattack_rate"), "", 2)))
        if not rows:
            print("  （无可用结果，跳过）")
            continue
        summ = pk_stats.summarize(rows)
        probs = diagnose(summ, rows)
        blocks[mk] = (summ, rows, probs)
        all_models[mk] = summ
        print("  on F1=%s P=%s R=%s offF1=%s" % (
            fmt(summ["mean"]["f1"]), fmt(summ["mean"]["precision"]),
            fmt(summ["mean"]["recall"]), fmt(summ["mean"]["off_f1"], "", 2)))
        for p in probs:
            print("  [问题] %s" % p)
        # json 序列化（detail 保留，rows 不含大数组）
        json_models[mk] = {"summary": summ,
                           "problems": probs,
                           "rows": [{k: v for k, v in r.items()
                                     if k != "detail"} for r in rows],
                           "details": {r["name"]: r["detail"]
                                       for r in rows}}

    d = out_dir_versioned(args.out)
    meta = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "since": args.since, "until": args.until, "date": args.date,
            "frozen": args.frozen, "freeze_name": args.freeze,
            "n_pairs": len(pairs), "n_out_files": len(outs),
            "tol_on_ms": args.tol_on_ms, "tol_off_ms": args.tol_off_ms,
            "models": ["%s/%s" % (t, v.lower()) for t, v in models],
            "scenario_note": "启发式族标签（F1/F2/F3/F7），非官方 GT"}
    rep = {"meta": meta, "models": json_models,
           "empty_inputs": [p["rid"] for p in empty]}
    with open(os.path.join(d, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    write_md(os.path.join(d, "report.md"), meta, blocks, all_models)
    with open(os.path.join(args.out, "latest.json"), "w",
              encoding="utf-8") as f:
        json.dump({"dir": os.path.basename(d), "created_at":
                   meta["created_at"]}, f, ensure_ascii=False, indent=1)
    print("\n报告: %s" % d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
