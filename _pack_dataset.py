# -*- coding: utf-8 -*-
"""_pack_dataset.py -- 把数据集打成单文件（packio.PACKv01）。

  H:\\Python\\Python310\\python.exe _pack_dataset.py <pack路径> <cache目录> <root目录> [--verify N]

例：
  ... _pack_dataset.py E:/packs/grid_prog_all.pack cache/grid_prog_all dataset/ardour8/progressions --verify 100

特性：断点续传（.part + .idx.jsonl 对账）、每 100 段进度、分阶段打点、
异常栈打到 stderr（启动时请把 stderr 也重定向进日志）。
"""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from packio import pack_dataset                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("cache")
    ap.add_argument("root")
    ap.add_argument("--verify", type=int, default=100,
                    help="随机抽多少段做字节级回读校验（0=关）")
    ap.add_argument("--force", action="store_true",
                    help="成品已存在也强制重打（默认跳过）")
    args = ap.parse_args()
    t0 = time.time()
    try:
        st = pack_dataset(args.pack, args.cache, args.root, verify=args.verify,
                          force=args.force,
                          progress=lambda m: print(m, flush=True))
    except Exception:                                     # noqa: BLE001
        traceback.print_exc()
        print("PACK FAILED（异常栈在上方；.part/.idx.jsonl 已保留，可直接重跑续传）",
              flush=True)
        return 2
    print("CLI 统计=%s  总用时 %.1fmin" % (st, (time.time() - t0) / 60), flush=True)
    return 1 if st["verify_bad"] else 0


if __name__ == "__main__":
    sys.exit(main())
