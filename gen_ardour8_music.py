# -*- coding: utf-8 -*-
"""
gen_ardour8_music.py -- 保留语义的Ardour8数据生成

直接从原始Ardour8路径读取MIDI，保留目录结构，不破坏音乐语义。
使用gen_chord_dataset的run_pair逻辑（多进程VST渲染）。

目录结构：
  H:/Program Files/Ardour8/share/ardour8/media/MIDI Chords/
    01 - C Major - A minor/
      1 Triad/
      2 7th and 9th/
      3 All chords/
      4 Progression/
  H:/Program Files/Ardour8/share/ardour8/media/MIDI Progressions/
    Major/
    Minor/
  H:/Program Files/Ardour8/share/ardour8/media/MIDI Beats/
    8beat/
    16beat/
    ...

输出：
  dataset/ardour8_music/chords/<原层级>/<原文件名>/
    out.wav, events.jsonl, meta.json, features.npz
  dataset/ardour8_music/progressions/Major/<原文件名>/
    ...
  dataset/ardour8_music/beats/8beat/<原文件名>/
    ...
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gen_chord_dataset import run_pair  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ardour-path", 
                    default="H:/Program Files/Ardour8/share/ardour8/media")
    ap.add_argument("--out", default="dataset/ardour8_music")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--features", action="store_true", default=False,
                    help="渲染后直接算 mel/cqt 写 features.npz（默认关，只生成pack）")
    ap.add_argument("--no-features", dest="features", action="store_false")
    ap.add_argument("--force", action="store_true",
                    help="强制重渲染已存在的文件")
    ap.add_argument("--build-pack", action="store_true",
                    help="渲染完成后直接生成pack（替代build_dataset）")
    ap.add_argument("--subset", default="all",
                    choices=["all", "chords", "progressions", "beats"],
                    help="只处理某个子集")
    ap.add_argument("--vst-path", default="",
                    help="VST路径（默认自动检测）")
    ap.add_argument("--reuse-vst", action="store_true", default=True,
                    help="VST实例常驻复用（默认开）")
    ap.add_argument("--no-reuse-vst", dest="reuse_vst", action="store_false")
    ap.add_argument("--vst-flush-sec", type=float, default=3.0,
                    help="复用VST前的静音冲刷时长（默认3s）")
    ap.add_argument("--limit", type=int, default=0,
                    help="限制渲染数量（0=全部）")
    ap.add_argument("--report-sec", type=float, default=5.0,
                    help="进度报告间隔（秒）")
    ap.add_argument("--pack-path", default="",
                    help="pack输出路径（如 F:/packs/music_composed.pack）")
    ap.add_argument("--hop-ms", type=float, default=6.0,
                    help="时间网格hop（默认6ms）")
    ap.add_argument("--workers-pack", type=int, default=12,
                    help="pack生成时的worker数")
    args = ap.parse_args()

    ardour_root = args.ardour_path
    out_root = args.out

    # 定义要处理的子集
    subsets = []
    if args.subset == "all":
        subsets = [
            ("MIDI Chords", "chords"),
            ("MIDI Progressions", "progressions"),
            ("MIDI Beats", "beats")
        ]
    elif args.subset == "chords":
        subsets = [("MIDI Chords", "chords")]
    elif args.subset == "progressions":
        subsets = [("MIDI Progressions", "progressions")]
    elif args.subset == "beats":
        subsets = [("MIDI Beats", "beats")]

    # 临时参数对象（模拟gen_chord_dataset的args）
    class Args:
        def __init__(self):
            self.sr = 48000
            self.hop_ms = args.hop_ms
            self.features = False  # 总是False，只生成pack不生成features.npz
            self.force = args.force
            self.workers = args.workers
            self.vst_path = args.vst_path
            self.reuse_vst = args.reuse_vst
            self.vst_flush_sec = args.vst_flush_sec
            self.limit = args.limit
            self.report_sec = args.report_sec
            self.rebuild = False
            self.build_only = False

    args_obj = Args()

    for src_name, out_name in subsets:
        src_dir = os.path.join(ardour_root, src_name)
        out_dir = os.path.join(out_root, out_name)
        
        if not os.path.exists(src_dir):
            print(f"跳过不存在的目录：{src_dir}")
            continue

        print(f"\n处理 {src_name} -> {out_name}")
        run_pair(src_dir, out_dir, args_obj)

    print(f"\n完成：所有子集处理完毕")

    # 直接生成pack（跳过features.npz和build_dataset）
    if args.build_pack:
        if not args.pack_path:
            print("!! --build-pack 需要 --pack-path 参数")
            return
        
        print(f"\n生成pack到 {args.pack_path}...")
        from audio_grid import build_cache
        result = build_cache(
            root=out_root,
            cache_dir=os.path.join(out_root, f"cache_{out_name}"),
            limit=0,
            workers=args.workers_pack,
            bpo=36,
            fmax=8000.0,
            hop_ms=args.hop_ms,
            seed=0,
            report_sec=5.0,
            pack_path=args.pack_path
        )
        if result == 0:
            print(f"Pack生成完成：{args.pack_path}")
        else:
            print(f"Pack生成失败，返回码：{result}")


if __name__ == "__main__":
    main()
