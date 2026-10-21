# -*- coding: utf-8 -*-
"""
make_dataset.py -- 一键生成 ardour8 两份数据集（一对一、目录深度照搬），全程报进度

做的事（顺序固定）：
  1. MIDI Progressions -> dataset/ardour8/progressions
  2. MIDI Chords      -> dataset/ardour8/chords
  3. 各自跑 build_dataset：算 features（若缺）/ manifest.json / dataset_stats.json
  4. 打印汇总表

特性：
  * 每 5 秒必刷一行进度（即使输出被重定向到文件，也是 flush 过的，不会静默）
  * 断点续跑：已完成的目录自动 skip；Ctrl+C 中断后重跑同一条命令即可
  * 渲染进程内直接算 features.npz，不用二次读盘

用法：
  # 全量（64 并发；实测 progressions 约 4.4 rec/s、chords 更快）
  H:\\Python\\Python310\\python.exe make_dataset.py --workers 64

  # 只看计划不渲染
  H:\\Python\\Python310\\python.exe make_dataset.py --dry-run
  # 只做 progressions / 只重建 manifest
  H:\\Python\\Python310\\python.exe make_dataset.py --only progressions
  H:\\Python\\Python310\\python.exe make_dataset.py --skip-render
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_chord_dataset as G
import build_dataset as B


def human(sec):
    sec = float(sec)
    if sec < 90:
        return "%.0f 秒" % sec
    if sec < 5400:
        return "%.1f 分钟" % (sec / 60.0)
    return "%.1f 小时" % (sec / 3600.0)


def read_summary(root):
    mf = os.path.join(root, "manifest.json")
    sf = os.path.join(root, "dataset_stats.json")
    if not (os.path.exists(mf) and os.path.exists(sf)):
        return None
    with open(mf, encoding="utf-8") as f:
        man = json.load(f)
    with open(sf, encoding="utf-8") as f:
        st = json.load(f)
    return {"recs": len(man), "frames": st.get("total_frames", 0),
            "dur": st.get("total_duration_sec", 0.0),
            "splits": st.get("splits", {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ardour8", choices=sorted(G.PAIR_PRESETS))
    ap.add_argument("--pair", action="append", default=[], metavar="SRC::OUT",
                    help="自定义映射（可重复），给了就不再用 --preset")
    ap.add_argument("--only", default="",
                    help="只处理名字含该子串的那一对（如 progressions / chords）")
    ap.add_argument("--workers", type=int, default=32,
                    help="并发进程数（每进程常驻一个 VST 实例，~0.9s/段）")
    ap.add_argument("--report-sec", type=float, default=5.0)
    ap.add_argument("--no-reuse-vst", dest="reuse_vst", action="store_false",
                    default=True, help="关闭每 worker 常驻 VST（退回每段新建，慢 3.7 倍）")
    ap.add_argument("--vst-flush-sec", type=float, default=3.0)
    ap.add_argument("--vst-path", default=None)
    ap.add_argument("--limit", type=int, default=0, help="每对只做前 N 个（0=全量）")
    ap.add_argument("--no-features", dest="features", action="store_false",
                    default=True, help="不渲染 features.npz")
    ap.add_argument("--force", action="store_true", help="已完成的也重做")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划与工作量")
    ap.add_argument("--skip-render", action="store_true", help="跳过渲染，只重建 manifest")
    ap.add_argument("--skip-build", action="store_true", help="渲染完不跑 build_dataset")
    ap.add_argument("--sr", type=int, default=G.SR)
    ap.add_argument("--hop-ms", type=float, default=G.HOP_MS)
    args = ap.parse_args()
    G.install_quiet_excepthook()

    if args.pair:
        pairs = []
        for spec in args.pair:
            if "::" not in spec:
                print("--pair 格式应为 SRC::OUT：%s" % spec, flush=True)
                return 2
            s, o = spec.split("::", 1)
            pairs.append((s, o))
    else:
        pairs = list(G.PAIR_PRESETS[args.preset])
    pairs = [(s, o) for s, o in pairs
             if not args.only or args.only.lower() in o.lower()]
    if not pairs:
        print("没有匹配的目录对", flush=True)
        return 1

    # run_pair 需要的参数集合
    ns = argparse.Namespace(sr=args.sr, hop_ms=args.hop_ms,
                            features=args.features, force=args.force,
                            rebuild=False, build_only=False, limit=args.limit,
                            workers=args.workers, report_sec=args.report_sec,
                            reuse_vst=args.reuse_vst,
                            vst_flush_sec=args.vst_flush_sec,
                            vst_path=args.vst_path)

    plan = []
    print("%s\n生成计划（%s，workers=%d，features=%s）"
          % ("=" * 74, args.preset, args.workers, args.features), flush=True)
    for k, (src, out) in enumerate(pairs):
        out_dir = out if os.path.isabs(out) else os.path.join(HERE, out)
        items = G.build_index(src, out_dir)
        todo = sum(1 for name, _r, _p in items[:args.limit or len(items)]
                   if G.need_work(name, out_dir, args.features, args.force))
        # 常驻 VST 后实测单段 ≈0.9s（progressions，12s 音频）/ ≈0.7s（chords）
        per = 0.9 if "progression" in out_dir.lower() else 0.7
        est = todo * per / max(1, args.workers)
        plan.append({"src": src, "out": out_dir, "total": len(items),
                     "todo": todo, "est": est, "seed_base": k * 100000})
        print("  %-58s 共 %5d 个 mid，待做 %5d，预计 %s"
              % (out_dir.replace(HERE + os.sep, ""), len(items), todo,
                 human(est)), flush=True)

    if args.dry_run:
        return 0

    t_all = time.time()
    done_pairs = []
    try:
        if not args.skip_render:
            for p in plan:
                res = G.run_pair(p["src"], p["out"], ns, seed_base=p["seed_base"])
                if res and res.get("interrupted"):
                    return 130
                if res and res.get("aborted"):
                    # 任一 rec 崩溃 -> 立刻终止全部（不再渲染下一个目录、不重建 manifest）
                    print("\n%s\n!!! 已中止：%s 渲染失败，全部任务停止（退出码 1）。\n"
                          "    修复后重跑同一命令即可从断点继续。"
                          % ("=" * 74, p["out"].replace(HERE + os.sep, "")),
                          flush=True)
                    return 1
                done_pairs.append(p["out"])
        else:
            done_pairs = [p["out"] for p in plan]

        if not args.skip_build:
            for out_dir in done_pairs:
                print("\n%s\n== 重建 manifest：%s" % ("=" * 74, out_dir), flush=True)
                t0 = time.time()
                # 不用 --strict：损坏的 npz 是被中断的渲染留下的，扫描完记清单
                # 再好修；真正的崩溃仍会在后面被 bad 清单体现。
                sys.argv = ["build_dataset", out_dir, "--hop-ms",
                            str(args.hop_ms)]
                B.main()
                print("  用时 %s" % human(time.time() - t0), flush=True)
                badf = os.path.join(out_dir, "bad_files.txt")
                if os.path.exists(badf):
                    with open(badf, encoding="utf-8") as f:
                        bad = [l.strip() for l in f if l.strip()]
                    print("\n!!! 有 %d 段读取失败（清单 %s）。全部任务停止。\n"
                          "    修复：删掉这些目录下的 features.npz，再跑 "
                          "make_dataset.py --only <名字> 重渲。" % (len(bad), badf),
                          flush=True)
                    for n in bad[:10]:
                        print("    " + n, flush=True)
                    return 4
    except (KeyboardInterrupt, InterruptedError):
        print("\n已中断（Ctrl+C）。已完成的目录都已落盘，重跑同一命令即可续跑。",
              flush=True)
        return 130

    print("\n%s\n汇总" % ("=" * 74), flush=True)
    for p in plan:
        s = read_summary(p["out"])
        rel = p["out"].replace(HERE + os.sep, "")
        if s is None:
            print("  %-58s  (无 manifest)" % rel, flush=True)
        else:
            print("  %-58s %5d 段 %7.0fs 音频 %8d 帧  splits=%s"
                  % (rel, s["recs"], s["dur"], s["frames"], s["splits"]),
                  flush=True)
    print("总用时 %s" % human(time.time() - t_all), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
