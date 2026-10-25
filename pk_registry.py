# -*- coding: utf-8 -*-
"""pk_registry.py -- H5 榜单登记：盲测聚合 -> 族×指标矩阵 + 门槛 + Holm

委员会动作（OM4/CR5/CR9）：输入各提交的盲测**完整** json（pk_blind_eval 的
委员会侧产物）+ 参考实现 json，输出当期榜单条目（版本化追加写，
leaderboard/<赛季>/；禁止覆盖历史——继承 R6 纪律）。

条目内容：
  * 族×指标矩阵（计分 7 族 F1–F7；F8 诊断列 n/a）：on/off F1、Δt、力度/
    时值 MAE、F7 幻觉率，逐族带 95% CI；
  * vs 参考实现逐族 McNemar + **Holm 多重比较校正**（CR9：家族=7 计分族，
    α=0.05）；校正后 p<0.05 才可宣称该族"超参考"；
  * CR5 门槛状态列：门槛 = 参考逐族成绩 − 容许带（默认 on/off F1 带 0.10、
    dur MAE ×1.5 倍率、F7 幻觉 ≤30 次/分钟；当轮公示可覆盖）+
    不回退条款（F1 mono ≥ 0.93 锚定值）；
  * 延迟列（参考机实测，OM5 全提交直接可比）+ 达标族计数。

用法：
  H:\\Python\\Python310\\python.exe pk_registry.py \\
      --blind-jsons full_A.json full_B.json --reference ref_full.json \\
      --season chroma12v1 [--out-root F:\\ModelPK-chroma12v1\\leaderboard]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pk_contract                                   # noqa: E402

SCHEMA = "leaderboard/v1"
SCORING_FAMILIES = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")   # F8 诊断不计分
ALPHA = 0.05

# CR5 容许带（provisional，当轮公示可覆盖：--band-on/--band-off/--dur-x）
BAND_ON_F1 = 0.10
BAND_OFF_F1 = 0.10
DUR_X = 1.5
HALLUC_MAX = 30.0          # F7：幻觉 ≤30 次/分钟
F1_MONO_FLOOR = 0.93       # 不回退条款锚定（scale12 轮 fresh 基线 − 2×CI）


def holm(pvals):
    """Holm 校正（CR9）：返回逐项校正 p 与显著性。
    pvals: {family: p}；步降比较 p_(i) <= α/(m-i)。"""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (fam, p) in enumerate(items):
        a = min(1.0, max(running, (m - i) * p))
        running = a
        adj[fam] = {"p": p, "p_holm": round(a, 6),
                    "significant": bool(a < ALPHA)}
    return adj


def _fam_metrics(per_scenario, fam):
    """per_scenario 块 -> 族指标行（缺族/缺指标显式 None）。
    榜单不带段级 CI（那是反馈 json 的口径）；门槛与 McNemar 不需要 CI。"""
    blk = (per_scenario or {}).get(fam)
    mean = (blk or {}).get("mean") or {}
    return {"f1": mean.get("f1"), "off_f1": mean.get("off_f1"),
            "precision": mean.get("precision"), "recall": mean.get("recall"),
            "dt_ms": mean.get("dt_ms"), "vel_mae": mean.get("vel_mae"),
            "dur_mae_ms": mean.get("dur_mae_ms"),
            "reattack_rate": mean.get("reattack_rate"),
            "halluc_onset_rate": mean.get("halluc_onset_rate"),
            "n_segments": (blk or {}).get("n_segments")}


def _gate(ref_fam, sub_fam, fam):
    """CR5 门槛列：参考成绩 − 容许带；无数据 n/a。"""
    if fam == "F7":
        h = sub_fam.get("halluc_onset_rate")
        if h is None:
            return "n/a"
        return "pass" if h <= HALLUC_MAX else "fail"
    rf, sf = ref_fam.get("f1"), sub_fam.get("f1")
    ro, so = ref_fam.get("off_f1"), sub_fam.get("off_f1")
    rd, sd = ref_fam.get("dur_mae_ms"), sub_fam.get("dur_mae_ms")
    if sf is None:
        return "n/a"
    out = []
    if rf is not None:
        out.append("pass" if sf >= rf - BAND_ON_F1 else "fail")
    if ro is not None and so is not None:
        out.append("pass" if so >= ro - BAND_OFF_F1 else "fail")
    if rd is not None and sd is not None:
        out.append("pass" if sd <= rd * DUR_X else "fail")
    if not out:
        return "n/a"
    return "pass" if all(o == "pass" for o in out) else "fail"


def build_entry(blind_doc, ref_doc):
    """一份盲测完整 json -> 榜单条目。"""
    team = blind_doc.get("team") or blind_doc.get("submission", "?")
    ref_ps = ref_doc.get("per_scenario") or {}
    sub_ps = blind_doc.get("per_scenario") or {}
    families, gates = {}, {}
    n_pass = 0
    for fam in SCORING_FAMILIES:
        ref_fam = _fam_metrics(ref_ps, fam)
        sub_fam = _fam_metrics(sub_ps, fam)
        families[fam] = sub_fam
        g = _gate(ref_fam, sub_fam, fam)
        gates[fam] = g
        if g == "pass":
            n_pass += 1
    f1m = (families["F1"] or {}).get("f1")
    gates["f1_mono_floor"] = ("n/a" if f1m is None
                              else ("pass" if f1m >= F1_MONO_FLOOR else "fail"))
    gates["n_pass_families"] = n_pass
    mc = blind_doc.get("mcnemar_vs_reference") or {}
    pvals = {f: mc[f]["p"] for f in SCORING_FAMILIES
             if f in mc and mc[f].get("p") is not None}
    lat = blind_doc.get("latency_ms_all") or []
    lat.sort()
    return {"team": team,
            "submission": blind_doc.get("submission"),
            "n_seeds": len(blind_doc.get("seeds") or []),
            "schema_of_source": blind_doc.get("schema"),
            "families": families,
            "mcnemar_vs_reference": mc or None,
            "mcnemar_holm": holm(pvals) if pvals else None,
            "gates": gates,
            "latency": {"p50": lat[len(lat) // 2] if lat else None,
                        "max": lat[-1] if lat else None}}


def register(blind_jsons, reference, season, out_root, bands=None):
    """全部提交 -> 榜单条目 json（版本化追加）+ index 追加。"""
    with open(reference, encoding="utf-8") as f:
        ref_doc = json.load(f)
    entries = []
    for p in blind_jsons:
        with open(p, encoding="utf-8") as f:
            entries.append(build_entry(json.load(f), ref_doc))
    board = {"schema": SCHEMA, "season": season,
             "harness": pk_contract.HARNESS_VERSION,
             "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "git": pk_contract.git_info(),
             "reference": {"submission": ref_doc.get("submission"),
                           "families": {f: _fam_metrics(
                               ref_doc.get("per_scenario") or {}, f)
                               for f in SCORING_FAMILIES}},
             "bands": bands or {"on_f1": BAND_ON_F1, "off_f1": BAND_OFF_F1,
                                "dur_x": DUR_X, "halluc_max": HALLUC_MAX,
                                "f1_mono_floor": F1_MONO_FLOOR},
             "entries": entries}
    out_dir = os.path.join(out_root, season)
    os.makedirs(out_dir, exist_ok=True)
    # 版本化输出（禁止覆盖历史，R6 纪律）：同秒多次登记时递增后缀
    base = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = os.path.join(out_dir, "%s_board.json" % base)
    k = 2
    while os.path.exists(out):
        out = os.path.join(out_dir, "%s_board_%d.json" % (base, k))
        k += 1
    with open(out, "w", encoding="utf-8") as f:
        json.dump(board, f, ensure_ascii=False, indent=2)
    # index 追加（只增不改历史条目）
    idx_path = os.path.join(out_dir, "index.json")
    idx = {"season": season, "boards": []}
    if os.path.exists(idx_path):
        try:
            with open(idx_path, encoding="utf-8") as f:
                idx = json.load(f)
        except ValueError:
            pass
    idx["boards"].append({"file": os.path.basename(out),
                          "created_at": board["created_at"],
                          "n_entries": len(entries)})
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)
    return out, board


def main():
    ap = argparse.ArgumentParser(description="H5 榜单登记（委员会动作）")
    ap.add_argument("--blind-jsons", nargs="+", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--season", default="chroma12v1")
    ap.add_argument("--out-root", default=r"F:\ModelPK-chroma12v1\leaderboard")
    args = ap.parse_args()
    out, board = register(args.blind_jsons, args.reference, args.season,
                          args.out_root)
    print("榜单写入 %s（%d 提交）" % (out, len(board["entries"])))
    for e in board["entries"]:
        print("  %s: 达标族 %d/7  F1=%.3f  %s"
              % (e["team"], e["gates"]["n_pass_families"],
                 (e["families"]["F1"] or {}).get("f1") or float("nan"),
                 e["gates"]["f1_mono_floor"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
