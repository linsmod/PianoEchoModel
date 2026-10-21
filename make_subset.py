# -*- coding: utf-8 -*-
"""
make_subset.py -- 从已有数据集里抽一小批样本，做成独立的小数据集根（用于快速判定实验）

做的事：随机抽 N 段 -> 复制 features.npz/events.jsonl/meta.json 到 <out>/<父目录>__<曲名>/
        -> 调 build_dataset 生成 manifest.json / dataset_stats.json（按 0.8/0.1/0.1 划分）
out.wav 不复制（训练只用 features.npz；要复听再回源目录）。

用法：
  H:\\Python\\Python310\\python.exe make_subset.py \
      --src dataset/ardour8/progressions --out runs/probe_prog60 --n 60 --seed 7
"""
import argparse
import json
import os
import random
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def find_recs(root):
    recs = []
    for dp, dns, fns in os.walk(root):
        if "features.npz" in fns:
            recs.append(dp)
            dns[:] = []
    recs.sort()
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--copy-wav", action="store_true", help="连 out.wav 一起复制")
    ap.add_argument("--force", action="store_true", help="目标已存在也重建")
    args = ap.parse_args()

    src = args.src if os.path.isabs(args.src) else os.path.join(HERE, args.src)
    out = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    if os.path.isdir(out) and args.force:
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)

    recs = find_recs(src)
    if not recs:
        print("源目录没有含 features.npz 的录制：%s" % src, flush=True)
        return 2
    k = min(args.n, len(recs))
    rng = random.Random(args.seed)
    picked = rng.sample(recs, k)
    print("从 %d 段中抽 %d 段 -> %s" % (len(recs), k, out), flush=True)

    used = set()
    for i, d in enumerate(picked, 1):
        base = os.path.basename(d)
        parent = os.path.basename(os.path.dirname(d)) or "root"
        name = "%s__%s" % (parent, base)
        while name.lower() in used:
            name += "_"
        used.add(name.lower())
        dst = os.path.join(out, name)
        os.makedirs(dst, exist_ok=True)
        files = ["features.npz", "events.jsonl", "meta.json"]
        if args.copy_wav:
            files.append("out.wav")
        for f in files:
            s = os.path.join(d, f)
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(dst, f))
        if i % 10 == 0 or i == k:
            print("  复制 %d/%d" % (i, k), flush=True)

    # 用法与 main() 一致：python build_dataset.py <root> --hop-ms 5
    import build_dataset as B
    sys.argv = ["build_dataset", out, "--hop-ms", "5"]
    B.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
