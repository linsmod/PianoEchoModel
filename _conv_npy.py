# -*- coding: utf-8 -*-
"""_conv_npy.py -- 把 cache/grid_*/*.npz 转成未压缩 .npy（db/dbfs 各一个），
训练侧改 mmap 直读，消除 DataLoader 的 npz 解压 CPU 开销。

规则：
- 只新增 .npy，不删 .npz（切过去并验证后再问用户删）；
- 每个文件写完后重新加载，与源做字节级比对，不一致即报错；
- 已存在 .npy 的跳过（可续跑）。
"""
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

CACHE = sys.argv[1] if len(sys.argv) > 1 else "cache/grid_prog_all"
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 6


def conv_one(npz_path):
    stem = npz_path[:-4]
    dbn, dbfn = stem + ".db.npy", stem + ".dbfs.npy"
    if os.path.exists(dbn) and os.path.exists(dbfn):
        return (npz_path, "skip", 0)
    g = np.load(npz_path)
    db, dbfs = g["db"], g["dbfs"]
    np.save(dbn, db)
    np.save(dbfn, dbfs)
    # 字节级校验：mmap 回来与源逐字节相同
    b2 = np.load(dbn, mmap_mode="r")
    f2 = np.load(dbfn, mmap_mode="r")
    if b2.shape != db.shape or b2.dtype != db.dtype or b2.tobytes() != db.tobytes():
        return (npz_path, "MISMATCH-db", 0)
    if f2.shape != dbfs.shape or f2.tobytes() != dbfs.tobytes():
        return (npz_path, "MISMATCH-dbfs", 0)
    return (npz_path, "ok", db.nbytes + dbfs.nbytes)


def main():
    files = sorted(glob.glob(os.path.join(CACHE, "*.npz")))
    print("待转换 %d 个 npz -> %s（workers=%d）" % (len(files), CACHE, WORKERS),
          flush=True)
    t0 = time.time()
    ok = skip = bad = 0
    nb = 0
    with Pool(WORKERS) as p:
        for path, st, nbytes in p.imap_unordered(conv_one, files, chunksize=8):
            nb += nbytes
            if st == "ok":
                ok += 1
            elif st == "skip":
                skip += 1
            else:
                bad += 1
                print("!! %s: %s" % (path, st), flush=True)
            done = ok + skip + bad
            if done % 500 == 0:
                el = time.time() - t0
                print("  [%d/%d] ok=%d skip=%d bad=%d  %.2fGB 已用 %.1fmin  %.1f文件/s"
                      % (done, len(files), ok, skip, bad, nb / 1e9, el / 60,
                         done / max(1e-9, el)), flush=True)
    el = time.time() - t0
    print("完成：ok=%d skip=%d bad=%d  写出 %.2fGB  用时 %.1fmin"
          % (ok, skip, bad, nb / 1e9, el / 60), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
