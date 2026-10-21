# -*- coding: utf-8 -*-
"""_del_npz.py -- 删除已被 .npy 完全替代的 grid npz（释放磁盘）。

安全规则（硬约束）：
- 仅当 <stem>.db.npy 与 <stem>.dbfs.npy 都存在，且与 npz 内容**逐字节相同**
  时才删该 npz；校验失败一律跳过并列出，绝不删没验证过的文件；
- norm.json 不碰（hop/统计的唯一来源）；
- --dry-run 只查不删。

用法：
  H:\\Python\\Python310\\python.exe _del_npz.py cache/grid_prog_all --dry-run
  H:\\Python\\Python310\\python.exe _del_npz.py cache/grid_prog_all
"""
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
CACHE = args[0] if args else "cache/grid_prog_all"
DRY = "--dry-run" in sys.argv
WORKERS = 6


def check_and_maybe_delete(npz_path):
    stem = npz_path[:-4]
    dbn, dbfn = stem + ".db.npy", stem + ".dbfs.npy"
    if not (os.path.exists(dbn) and os.path.exists(dbfn)):
        return (npz_path, "skip-no-npy", 0)
    g = None
    try:
        g = np.load(npz_path)
        db, dbfs = g["db"], g["dbfs"]
        b2 = np.load(dbn, mmap_mode="r")
        f2 = np.load(dbfn, mmap_mode="r")
        if (b2.shape != db.shape or b2.dtype != db.dtype
                or b2.tobytes() != db.tobytes()
                or f2.shape != dbfs.shape or f2.tobytes() != dbfs.tobytes()):
            return (npz_path, "skip-mismatch", 0)
    except Exception as e:                     # noqa: BLE001
        return (npz_path, "skip-error:%s" % e, 0)
    finally:
        if g is not None:
            g.close()   # 必须先关 npz 句柄：Windows 上开着句柄删文件会 sharing violation
    size = os.path.getsize(npz_path)
    if DRY:
        return (npz_path, "deleted", size)
    try:
        os.remove(npz_path)
    except OSError as e:
        return (npz_path, "skip-delerror:%s" % e, 0)
    return (npz_path, "deleted", size)


def main():
    files = sorted(glob.glob(os.path.join(CACHE, "*.npz")))
    total = sum(os.path.getsize(p) for p in files)
    print("%s：%d 个 npz，合计 %.2f GB%s"
          % (CACHE, len(files), total / 1e9,
             "（dry-run，只校验不删）" if DRY else ""), flush=True)
    if not files:
        print("没有 npz 了", flush=True)
        return 0
    t0 = time.time()
    t_last = t0
    n_del = n_skip = 0
    freed = 0
    with Pool(WORKERS) as p:
        for path, st, size in p.imap_unordered(check_and_maybe_delete, files,
                                               chunksize=16):
            if st == "deleted":
                n_del += 1
                freed += size
            else:
                n_skip += 1
                print("  !! %s: %s" % (os.path.basename(path), st), flush=True)
            done = n_del + n_skip
            now = time.time()
            if now - t_last >= 5.0:      # 每 5 秒一条统计
                t_last = now
                print("  [%d/%d] 已删 %d，跳过 %d，释放 %.2f GB，"
                      "%.1f 文件/s，已用 %.0fs"
                      % (done, len(files), n_del, n_skip, freed / 1e9,
                         done / max(1e-9, now - t0), now - t0), flush=True)
    print("完成：删除 %d，跳过 %d，释放 %.2f GB，用时 %.0fs"
          % (n_del, n_skip, freed / 1e9, time.time() - t0), flush=True)
    return 0 if n_skip == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
