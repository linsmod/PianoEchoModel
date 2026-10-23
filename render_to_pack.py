# -*- coding: utf-8 -*-
"""
render_to_pack.py -- 渲染MIDI到wav+events，然后直接生成pack（跳过features.npz）

流程：
1. 从MIDI目录读取
2. VST渲染（多进程）
3. 写out.wav + events.jsonl + meta.json
4. 直接调用audio_grid.py生成pack

不生成features.npz，只生成pack。
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gen_chord_dataset import run_pair  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset/music_composed/progressions")
    ap.add_argument("--out", default="dataset/music_composed")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--force", action="store_true",
                    help="强制重渲染已存在的文件")
    ap.add_argument("--pack-path", required=True,
                    help="pack输出路径（如 F:/packs/music_composed.pack）")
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
    ap.add_argument("--hop-ms", type=float, default=6.0,
                    help="时间网格hop（默认6ms）")
    ap.add_argument("--workers-pack", type=int, default=12,
                    help="pack生成时的worker数")
    args = ap.parse_args()

    src_dir = args.src
    out_dir = args.out

    # 临时参数对象（模拟gen_chord_dataset的args）
    class Args:
        def __init__(self):
            self.sr = 48000
            self.hop_ms = args.hop_ms
            self.features = False  # 不生成features.npz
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

    print(f"\n渲染MIDI：{src_dir} -> {out_dir}")
    run_pair(src_dir, out_dir, args_obj)

    print(f"\n渲染完成，开始生成pack到 {args.pack_path}...")
    from audio_grid import build_cache
    result = build_cache(
        root=out_dir,
        cache_dir=os.path.join(out_dir, "cache"),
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
        print(f"\n完成：pack已生成 {args.pack_path}")
    else:
        print(f"\nPack生成失败，返回码：{result}")


if __name__ == "__main__":
    main()
