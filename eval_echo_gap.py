# -*- coding: utf-8 -*-
"""
eval_echo_gap.py -- 离线量一份「复述 gap」（与页面同口径；附录 B schema v4）

链路：把数据段的 out.wav 当"麦克风听到的音频"喂给推理，GT 用 events.jsonl，
事件匹配/指标/汇总全部走 pk_stats（附录 A 唯一权威实现），与线上
echo_bridge._gap 逐位同源（R7 golden 测试钉住）。

R2  切分单一权威：段集来自 <root>/split_manifest.json 的 dev_test（探针恒
    在其中），不再 glob+tail；manifest 与 pack 对账失败直接报错。
R6  输出 schema v4（版本化目录，禁止覆盖历史）：
      runs/bridge/<tag>/eval/<UTC时间戳>_<decode标签>/echo_gap.json
    + latest.json 指针。双方字段一致，旧 json（v3 及以前）视为无效存档。
R8  匹配容差 = pk_contract.TOL_ON/TOL_OFF_MS（50ms，与线上一致），写入
    match 字段；不再有硬编码 100ms。
R9  覆盖率显式（pk_stats.summarize）：零匹配段不静默丢。
R11 bootstrap 95% CI 内嵌 mean；gt_match/pred_match 载体供 McNemar
    （pk_stats.py a.json b.json 交叉评估后补算）。
R17 manifest.json（环境/git/args/数据指纹）随评测落盘，缺指纹的结果无效。
R21 延迟协议：先跑 --warmup 段（默认 10，丢弃）再全量计时；p50/p95/max
    由 rows[*].ms 复算。
R22 解码默认值 = decode_profile.json（与线上/CLI 同源）；CLI 显式覆盖会
    记进 decode 块（decode_label 反映在输出目录名里）。
CR4（chroma12 内容定义 §3，schema v3 增补）：
    rows[*].scenario（段 meta.json 的族标签，缺省显式 null）与 dur_sec；
    顶层 strata（A.10 分层 F1）、per_scenario（逐族 mean）块；
    A.6–A.9 新指标（reattack/chord/halluc/dt_p95）由 pk_stats 产出。
    doc["harness"] = pk_contract.HARNESS_VERSION（H7 pin 版本）。
A.11（schema v4，chroma12 委员会强化任务 P0-2）：
    推理走 with_prob=True 携带概率场 -> rows[*].failure_attribution
    漏检三分类（below_thr/late/no_peak；概率场不可用落 no_prob），
    顶层 failure_attribution 聚合 + per_scenario 逐族计数（全族可复算）。

用法：
  H:\\Python\\Python310\\python.exe eval_echo_gap.py \\
      --ckpt runs/bridge/scale12b_b1/best.pt --root dataset/scale12b
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from audio_feats import load_wav_mono      # noqa: E402
from inference import PianoInference       # noqa: E402
import pk_contract                         # noqa: E402
import pk_stats                            # noqa: E402


def load_gt(events_path):
    user = []
    with open(events_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            st = e.get("status")
            # note_off 也必须收：off 侧指标（off_f1 / dur_mae / no_off）
            # 全靠它，只收 note_on 会让 off 指标恒为 0（看起来像模型不会止音）
            if st in ("note_on", "note_off"):
                user.append({"sample": int(e.get("sample", 0)),
                             "note": int(e["note"]),
                             "velocity": int(e.get("velocity", 0)),
                             "on": st == "note_on"})
    return user


def dev_test_wavs(root, split="dev_test"):
    """R2：评测段集 = split_manifest 的指定划分（默认 dev_test），与
    pack/训练同一份权威。split 供 R14 扫描走 calib；dev_test 只读。
    返回 [(段名, wav 路径)]；缺 events.jsonl 的段计入 skip（coverage 解释）。"""
    import split_manifest as _sm
    man = _sm.load(root)
    out = []
    for name in man["splits"][split]:
        sub = name.replace("__", os.sep)
        w = os.path.join(root, sub, "out.wav")
        if os.path.exists(w) and os.path.exists(
                os.path.join(root, sub, "events.jsonl")):
            out.append((name, w))
        else:
            out.append((name, None))
    return out


def seg_scenario(root, name):
    """CR4：段的场景族标签（<root>/<段>/meta.json 的 "scenario" 键）。
    chroma12 段必带；旧数据集（scale12b 等）没有 -> None（rows 显式 null）。"""
    p = os.path.join(root, name.replace("__", os.sep), "meta.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f).get("scenario")
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/bridge/scale12b_b1/best.pt")
    ap.add_argument("--stats", default="",
                    help="归一化统计（缺省按 ckpt 旁的 dataset_stats.json）")
    ap.add_argument("--root", default="dataset/scale12b",
                    help="数据集根（切分清单所在；R2 必须有 split_manifest）")
    ap.add_argument("--split", default="dev_test",
                    help="评测段集（split_manifest 划分名；R14：扫描只许 "
                         "calib，dev_test 只读；正式自评默认 dev_test）")
    ap.add_argument("--limit", type=int, default=0,
                    help="只跑评测段集前 N 段（0=全量；正式自评必须 0）")
    ap.add_argument("--warmup", type=int, default=pk_contract.WARMUP_SEGS,
                    help="R21 延迟协议：正式计时前先跑 N 段丢弃（0=关）")
    ap.add_argument("--out", default="",
                    help="评测输出目录（缺省 runs/bridge/<tag>/eval/"
                         "<UTC>_<decode标签>/；交叉评估 S6 用它区分矩阵格）")
    ap.add_argument("--label", default="",
                    help="输出目录标签（缺省按 decode 配置生成）")
    # ---- 解码覆盖项（缺省读 decode_profile.json；显式给出才覆盖并记录）----
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--commit", default=None, choices=["pos", "all"])
    ap.add_argument("--init", default=None,
                    help="去噪初始化：zero（默认）| aux")
    ap.add_argument("--agg-win", type=int, default=None,
                    help="hybrid 解码滑窗帧数（>0 开启；0=关闭）")
    ap.add_argument("--on-rel", type=float, default=None,
                    help="onset 回溯吸附（0=关闭）")
    ap.add_argument("--off-rel", type=float, default=None,
                    help="off 回溯吸附（0=关闭）")
    ap.add_argument("--min-off", type=int, default=None,
                    help="off 最短持续帧数（缺省读 decode_profile）")
    ap.add_argument("--off-from", default=None,
                    choices=["edge", "dur", "close"],
                    help="off 时刻来源（缺省读 decode_profile；close=S1 off "
                         "专用监督头，旧 ckpt 自动回退 edge）")
    ap.add_argument("--thr-close", type=float, default=None,
                    help="close 头判决阈值（缺省 0.5）")
    ap.add_argument("--thr", type=float, default=None,
                    help="判决阈值（缺省跟随 ckpt['thr_note']，R16）")
    ap.add_argument("--tol-on-ms", type=float, default=pk_contract.TOL_ON_MS)
    ap.add_argument("--tol-off-ms", type=float, default=pk_contract.TOL_OFF_MS)
    ap.add_argument("--hop-ms", type=float, default=0.0,
                    help="特征/事件换算的 hop（0=按 ckpt 契约自适应）")
    args = ap.parse_args()

    prof = pk_contract.load_profile()
    decode = {"mode": prof.get("mode", "denoise"),
              "rounds": int(args.rounds if args.rounds is not None
                            else prof.get("rounds", 1)),
              "commit": args.commit or prof.get("commit", "pos"),
              "init": args.init or prof.get("init", "zero"),
              "on_rel": float(args.on_rel if args.on_rel is not None
                              else prof.get("on_rel", 0.0)),
              "off_rel": float(args.off_rel if args.off_rel is not None
                               else prof.get("off_rel", 0.0)),
              "agg_win": int(args.agg_win if args.agg_win is not None
                             else prof.get("agg_win", 0)),
              "min_on": int(prof.get("min_on", 6)),
              "min_off": int(args.min_off if args.min_off is not None
                             else prof.get("min_off", 3)),
              "off_from": args.off_from or prof.get("off_from", "edge"),
              "thr_close": float(args.thr_close if args.thr_close is not None
                                 else prof.get("thr_close", 0.5)),
              "profile_md5": prof.get("profile_md5", "")}
    label = args.label or pk_contract.decode_label(prof)

    root = args.root if os.path.isabs(args.root) else os.path.join(HERE, args.root)
    segs = dev_test_wavs(root, args.split)
    skipped = [{"name": n, "reason": "缺 out.wav/events.jsonl"}
               for n, w in segs if w is None]
    todo = [(n, w) for n, w in segs if w is not None]
    if args.limit > 0:
        todo = todo[:args.limit]
    if not todo:
        print("%s 没有可评测的段（root=%s）" % (args.split, root), flush=True)
        return 1
    split_md5 = pk_contract.file_md5(
        os.path.join(root, "split_manifest.json"))

    ckpt_path = args.ckpt if os.path.isabs(args.ckpt) \
        else os.path.join(HERE, args.ckpt)
    eng = PianoInference(ckpt_path, (args.stats or None),
                         hop_ms=(args.hop_ms or None),
                         rounds=decode["rounds"], init=decode["init"],
                         commit=decode["commit"], agg_win=decode["agg_win"],
                         on_rel=decode["on_rel"], off_rel=decode["off_rel"],
                         thr=args.thr,
                         min_on=decode["min_on"], min_off=decode["min_off"],
                         off_from=decode["off_from"],
                         thr_close=decode["thr_close"])
    eng.load()
    decode["thr_note"] = eng.thr    # 实效阈值（显式 --thr 覆盖记录在 manifest）
    print("ckpt=%s  epoch=%s  thr=%s  ready=%s"
          % (os.path.basename(os.path.dirname(ckpt_path)),
             getattr(eng, "epoch", "?"), eng.thr, eng.ready), flush=True)

    # R21：warmup 段先跑（丢弃），正式计时从下一段开始
    if args.warmup > 0:
        w0 = todo[0][1]
        pcm0, sr0 = load_wav_mono(w0)
        t0 = time.time()
        for _ in range(args.warmup):
            eng.infer(pcm0, sr0)
        print("warmup %d 段完成（%.1fs，延迟不进统计）"
              % (args.warmup, time.time() - t0), flush=True)

    rows = []
    for i, (name, w) in enumerate(todo, 1):
        pcm, sr = load_wav_mono(w)
        r = eng.infer(pcm, sr, with_prob=True)
        if not r.get("ok"):
            print("  %s 推理失败: %s" % (name, r.get("error")), flush=True)
            skipped.append({"name": name, "reason": str(r.get("error"))})
            continue
        gt = load_gt(os.path.join(os.path.dirname(w), "events.jsonl"))
        scenario = seg_scenario(root, name)
        dur_sec = round(len(pcm) / float(sr), 3)
        g = pk_stats.gap_metrics(r["events"], gt, sr,
                                 tol_on_ms=args.tol_on_ms,
                                 tol_off_ms=args.tol_off_ms,
                                 prob=r.get("prob"), thr_note=eng.thr,
                                 hop_ms=eng.hop_ms)
        g["name"] = name
        g["clip"] = name
        g["frames"] = r.get("frames")
        g["ms"] = r.get("latency_ms")
        g["gt_off_notes"] = sum(1 for e in gt if not e.get("on"))
        g["scenario"] = scenario           # CR4：族标签（旧数据集显式 null）
        g["dur_sec"] = dur_sec
        g["halluc_onset_rate"] = pk_stats.halluc_onset_rate(
            g["pred_notes"], dur_sec, scenario)
        rows.append(g)
        print("  [%d/%d] %-26s pred=%3d gt=%3d F1=%.3f Δt=%s vel=%s (%.0fms)"
              % (i, len(todo), name[:26], g["pred_notes"], g["gt_notes"],
                 g["f1"], g["dt_ms"], g["vel_mae"], g["ms"] or 0), flush=True)

    if not rows:
        print("没有可用结果", flush=True)
        return 1
    summ = pk_stats.summarize(rows)
    summ["coverage"]["skipped"] = skipped
    worst = pk_stats.worst_segments(rows)

    print("\n=== 汇总（%d 段，tol=%.0f/%.0fms）==="
          % (summ["coverage"]["n_segments_eval"], args.tol_on_ms,
             args.tol_off_ms), flush=True)
    m = summ["mean"]
    # R9：全零匹配段集的 dt/vel/dur 可能是 None（显式空值），打印用 n/a
    fmt = lambda v, suf="": ("n/a" if v is None else
                             ("%.1f%s" % (v, suf) if suf else "%.3f" % v))
    print("on  : F1=%s  precision=%s  recall=%s  Δt=%s  力度MAE=%s"
          % (fmt(m["f1"]), fmt(m["precision"]), fmt(m["recall"]),
             fmt(m["dt_ms"], "ms"), fmt(m["vel_mae"])),
          flush=True)
    print("off : F1=%s  recall=%s  时长MAE=%s  no_off=%d/%d"
          % (fmt(m["off_f1"]), fmt(m["off_recall"]),
             fmt(m["dur_mae_ms"], "ms"),
             summ["coverage"]["no_off_total"],
             summ["coverage"]["n_events_pred"]), flush=True)
    print("F1 95%%CI=%s  Δt 95%%CI=%s" % (m["f1_ci95"], m["dt_ms_ci95"]),
          flush=True)
    # CR4 新口径（n/a 处理同 R9：空值显式）
    print("新口径: 再触发率=%s  和弦recall=%s  和弦全配=%s  Δt p95=%s"
          % (fmt(m.get("reattack_rate")), fmt(m.get("chord_recall")),
             fmt(m.get("chord_full_rate")), fmt(m.get("dt_p95_ms"), "ms")),
          flush=True)
    if m.get("halluc_onset_rate") is not None:
        print("静音幻觉率（F7）=%s 次/分钟" % m["halluc_onset_rate"],
              flush=True)
    if summ.get("strata"):
        st = summ["strata"]
        pitch_line = "  ".join("%s F1=%s" % (lab, fmt(b.get("f1")))
                               for lab, b in st["pitch"].items())
        print("分层音域: %s" % pitch_line, flush=True)
    # A.11（schema v4）：漏检归因三分类（概率场不可用时 no_prob 显式）
    fa = summ.get("failure_attribution") or {}
    if fa:
        print("漏检归因: below_thr=%d late=%d no_peak=%d no_prob=%d "
              "(prob_available=%s)"
              % (fa.get("below_thr", 0), fa.get("late", 0),
                 fa.get("no_peak", 0), fa.get("no_prob", 0),
                 fa.get("prob_available")), flush=True)
    if summ.get("per_scenario"):
        scen_line = "  ".join(
            "%s F1=%s(n=%d)" % (sid, fmt(v["mean"].get("f1")),
                                v["n_segments"])
            for sid, v in summ["per_scenario"].items())
        print("逐族: %s" % scen_line, flush=True)
    print("延迟: p50=%.0fms  p95=%.0fms  max=%.0fms"
          % (m["ms_p50"], m["ms_p95"], m["ms_max"]), flush=True)
    if summ["coverage"]["null_cells"]:
        print("null_cells（R9 显式）: %s" % summ["coverage"]["null_cells"],
              flush=True)
    if worst:
        print("worst-10（R12）: " + ", ".join(
            "%s F1=%.3f[%s]" % (w["name"], w["f1"], "/".join(w["tags"]))
            for w in worst[:5]) + (" …" if len(worst) > 5 else ""), flush=True)

    # ---- 附录 B schema v4 组装 ----
    info = (eng.compat or {}).get("info") or {}
    git = pk_contract.git_info()
    doc = {
        "schema": pk_contract.SCHEMA_VERSION,
        "harness": pk_contract.HARNESS_VERSION,   # H7：参赛方 pin 的版本指纹
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": {"repo": git.get("repo", ""), "rev": git.get("rev", ""),
                "dirty": git.get("dirty")},
        "ckpt": {"path": args.ckpt,
                 "sha256": pk_contract.file_sha256(ckpt_path),
                 "stage": info.get("stage"),
                 "thr_note": eng.thr,
                 "gain_sig": info.get("gain_sig"),
                 "hop_ms": eng.hop_ms,
                 "contract_md5": getattr(eng, "contract_md5", None),
                 "epoch": eng.epoch},
        "decode": decode,
        "match": {"tol_on_ms": float(args.tol_on_ms),
                  "tol_off_ms": float(args.tol_off_ms)},
        "data": {"root": args.root,
                 "pack_sha256": info.get("pack_sha256"),
                 "split_md5": split_md5,
                 "n_segments_gt": summ["coverage"]["n_segments_eval"],
                 "test_scope": args.split},
        "env": pk_contract.env_info(),
        "rows": rows,
        "mean": summ["mean"],
        "micro": summ["micro"],
        "coverage": summ["coverage"],
        # CR4（schema v3）：分层 F1（A.10）与逐族 mean；无族标签段集时
        # per_scenario 显式 null
        "strata": summ["strata"],
        # A.11（schema v4）：失败归因聚合块（逐族计数在 per_scenario 内）
        "failure_attribution": summ["failure_attribution"],
        "per_scenario": summ["per_scenario"],
        "mcnemar": None,          # 交叉评估后用 pk_stats --mcnemar 补算（A.4）
        "worst": worst,
    }

    # ---- 版本化输出（R6/G15：禁止覆盖历史）----
    if args.out:
        eval_dir = args.out if os.path.isabs(args.out) \
            else os.path.join(HERE, args.out)
    else:
        tag = os.path.basename(os.path.dirname(ckpt_path))
        stage = os.path.basename(os.path.dirname(os.path.dirname(ckpt_path)))
        eval_dir = os.path.join(HERE, "runs", stage, tag, "eval",
                                "%s_%s" % (time.strftime("%Y%m%dT%H%M%SZ",
                                                         time.gmtime()), label))
    os.makedirs(eval_dir, exist_ok=True)
    out = os.path.join(eval_dir, "echo_gap.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    # R17 运行清单（缺指纹的评测结果视为无效）
    pk_contract.write_manifest(eval_dir, vars(args), extra={
        "kind": "eval_echo_gap", "schema": pk_contract.SCHEMA_VERSION,
        "harness": pk_contract.HARNESS_VERSION,
        "output": out,
        "data": {"root": args.root, "split_md5": split_md5,
                 "n_segments": len(todo)}})
    # latest.json 指针（同级 eval/ 目录下）
    latest = os.path.join(os.path.dirname(eval_dir), "latest.json")
    try:
        with open(latest, "w", encoding="utf-8") as f:
            json.dump({"echo_gap": os.path.relpath(out, os.path.dirname(latest))
                       .replace(os.sep, "/"), "updated_at": doc["created_at"]},
                      f, ensure_ascii=False, indent=2)
    except OSError:
        pass
    print("写入 %s" % out, flush=True)
    print("manifest: %s" % os.path.join(eval_dir, "manifest.json"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
