# -*- coding: utf-8 -*-
"""packio.py -- 数据集单文件打包（PACKv01）的读写。

为什么需要：5280 个小文件（db.npy/dbfs.npy + features.npz）放在机械盘上，
DataLoader 的随机窗口访问 = 随机读 + 逐文件打开 + npz 现场解压，GPU 被饿死
（实测 24MB/s@100% busy、GPU 锯齿 84%/0%）。打包成单文件后：一次 mmap、
按段取视图（零拷贝）、无解压、无逐文件打开；配合页缓存（23GB 工作集 < 36GB
可用内存），第二个 epoch 起基本零磁盘 I/O。

布局（小端）：
  [8B magic "PACKv01"][段数据...][index JSON][4B index_len]
  ——长度放在最后，reader 从文件尾往前 4 字节即可定位，无需知道 JSON 多长。
  trailer JSON = {"segments": [...], "norm": {hop_ms/mean/std/...}}；
  "norm" 为可选项：整包归一化统计内嵌后随 pack 走，训练/推理不必再找
  cache/norm.json（旧 pack 没有该键，PackReader.norm 为 None，可用
  stamp_norm() 补录，只重写尾部 JSON、不动数据区）。
  段内数组顺序（C 连续、无对齐填充）：
    db f2[T,295]  dbfs f4[T]  note u1[T,88]  onset u1[T,88]
    velocity u1[T,88]  pedal f4[T,3]  mel_in f2[T,128]  cqt_in f2[T,128]

用法：
  # 写入（唯一入口：续传对账/每段双 flush/结构自检都只在 PackWriter 里）
  from packio import PackWriter
  w = PackWriter(r"E:/packs/grid_prog_all.pack")
  w.add_segment("seg0", {"db": db, "dbfs": dbfs, "note": note, ...})
  w.close()
  # 旧输入适配（cache 网格 + features.npz；_pack_dataset.py 是 CLI 包装）
  from packio import pack_dataset
  pack_dataset(r"E:/packs/grid_prog_all.pack", "cache/grid_prog_all",
               "dataset/ardour8/progressions")
  # 读取
  r = PackReader(path); a = r.arrays("Major__A - I I IV iii")   # {key: view}
"""
import json
import os
import struct

import numpy as np

MAGIC = b"PACKv01"
# (key, dtype, 每帧的形状尾部)；db 的 295 / 88 / 128 / 3 与现行口径绑定
ARRAYS = (
    ("db", np.float16, (295,)),
    ("dbfs", np.float32, ()),
    ("note", np.uint8, (88,)),
    ("onset", np.uint8, (88,)),
    ("velocity", np.uint8, (88,)),
    ("pedal", np.float32, (3,)),
    ("mel_in", np.float16, (128,)),
    ("cqt_in", np.float16, (128,)),
)


def seg_nbytes(T):
    """一段 T 帧在 pack 里占多少字节（与写入顺序一致）。"""
    return sum(int(np.dtype(dt).itemsize) * T * max(1, int(np.prod(tail)))
               for _k, dt, tail in ARRAYS)


class PackReader:
    """打开 pack 文件，按段名取数组视图（memmap 视图，只读，勿就地改）。"""

    def __init__(self, path):
        self.path = path
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(0)
            if f.read(len(MAGIC)) != MAGIC:
                raise ValueError("不是 PACKv01 文件: %s" % path)
            f.seek(size - 4)
            (n,) = struct.unpack("<I", f.read(4))
            f.seek(size - 4 - n)
            idx = json.loads(f.read(n).decode("utf-8"))
        self.base = len(MAGIC)
        self.segs = {}
        for s in idx["segments"]:
            self.segs[s["name"]] = (s["off"], s["T"])
        # 原始清单条目（带 s1/s2/cnt 等附加字段）：增量打包时从老 pack
        # 搬段要用（见 audio_grid._build_cache_pack）
        self.entries = idx["segments"]
        # 整包归一化统计（hop_ms/mean/std/gain_sig/...）：新 pack 内嵌，
        # 旧 pack 没有该键 -> None（调用方回退 cache/norm.json 或 stamp 补录）
        self.norm = idx.get("norm")
        self._mm = None

    def __contains__(self, name):
        return name in self.segs

    def __len__(self):
        return len(self.segs)

    def _mmap(self):
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._mm

    def close(self):
        """释放 mmap。Windows 上 mmap 未释放时无法 truncate 文件（stamp 会
        PermissionError），重写 trailer 前必须先 close。"""
        if self._mm is not None:
            self._mm._mmap.close()
            self._mm = None

    def arrays(self, name):
        """{key: ndarray 视图}；视图共享 mmap，只在碰到的页上触发读盘。"""
        off, T = self.segs[name]
        mm = self._mmap()
        out = {}
        p = self.base + off
        for key, dt, tail in ARRAYS:
            n = T * max(1, int(np.prod(tail)))
            a = np.frombuffer(mm, dtype=dt, count=n, offset=p)
            out[key] = a.reshape((T,) + tail) if tail else a.reshape(T)
            p += a.nbytes
        return out


# ---------------------------------------------------------------- 打包
def _feature_files(root):
    """与 GridDataset/BridgeDataset 完全相同的配对口径：
    features.npz 目录相对路径（os.sep -> __）作 key。"""
    import glob
    feats = {}
    for p in glob.glob(os.path.join(root, "**", "features.npz"), recursive=True):
        rel = os.path.relpath(os.path.dirname(p), root)
        feats[rel.replace(os.sep, "__")] = p
    return feats


def _cache_stems(cache_dir):
    """cache 下的段名列表（顺序 = sorted(npz) 顺序，保证训练/val 划分不变）。
    优先按 .npz 枚举；npz 已删（npy 化）则按 .db.npy。"""
    import glob
    npz = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
    if npz:
        return [os.path.splitext(os.path.basename(p))[0] for p in npz]
    return [os.path.basename(p)[:-len(".db.npy")] for p in
            sorted(glob.glob(os.path.join(cache_dir, "*.db.npy")))]


def _read_grid(cache_dir, stem):
    """db/dbfs：优先 .npy（mmap），否则 npz。"""
    dbn = os.path.join(cache_dir, stem + ".db.npy")
    if os.path.exists(dbn):
        return (np.load(dbn, mmap_mode="r"),
                np.load(os.path.join(cache_dir, stem + ".dbfs.npy"),
                        mmap_mode="r"))
    g = np.load(os.path.join(cache_dir, stem + ".npz"))
    return g["db"], g["dbfs"]


def existing_complete(pack_path, expected_segments):
    """成品已存在且索引段数对得上 → True（幂等跳过，不重打）。"""
    if not os.path.exists(pack_path):
        return False
    try:
        return len(PackReader(pack_path)) == expected_segments
    except Exception:                                     # noqa: BLE001
        return False                                       # 读不了就重打


NORM_KEYS = ("n_bins", "hop_ms", "mean", "std")


def stamp_norm(pack_path, norm):
    """把归一化统计嵌进已有 pack 的 trailer（数据区一个字节都不动）。

    用途：给「先于 norm 内嵌」打好的成品 pack 补录（如 music_composed.pack），
    也供 build_cache 收尾时回填。只重写尾部 JSON：截掉旧 trailer、追加
    新 trailer + 4B 长度，段偏移/数据全部原样。返回 pack 里的 norm。
    """
    if not isinstance(norm, dict):
        raise TypeError("norm 必须是 dict（packio.NORM_KEYS 里的字段）")
    miss = [k for k in NORM_KEYS if k not in norm]
    if miss:
        raise ValueError("norm 缺少字段: %s" % ", ".join(miss))
    size = os.path.getsize(pack_path)
    with open(pack_path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError("不是 PACKv01 文件: %s" % pack_path)
        f.seek(size - 4)
        (n,) = struct.unpack("<I", f.read(4))
        f.seek(size - 4 - n)
        idx = json.loads(f.read(n).decode("utf-8"))
    data_end = size - 4 - n          # 段数据区结尾（trailer 起点）
    idx["norm"] = norm
    blob = json.dumps(idx, ensure_ascii=False).encode("utf-8")
    with open(pack_path, "r+b") as f:
        f.truncate(data_end)
        f.seek(data_end)
        f.write(blob)
        f.write(struct.pack("<I", len(blob)))
        f.flush()
        os.fsync(f.fileno())
    rd = PackReader(pack_path)       # 复核：段索引未动 + norm 读得回来
    if len(rd) != len(idx["segments"]) or rd.norm != norm:
        raise RuntimeError("stamp 后复核失败：%s" % pack_path)
    return rd.norm


class PackWriter:
    """PACKv01 唯一写入口：断点续传 + 每段双 flush + 收尾结构自检。

    用法：
        w = PackWriter(pack_path)                  # 自动对账/清残留
        while ...:
            w.add_segment(name, {key: ndarray})    # 顺序写，可带 extra 字段
        w.close()                                  # trailer + rename + 自检

    可靠性约定（两条流都按段 flush，缺一不可）：
      数据流  每写完一段就 flush。只 flush 清单不 flush 数据时，掉电后
              page cache 丢失、.part 磁盘实际大小 < os.path.getsize()，
              续传对账会把未落盘的段误判为已完成，坏数据静默进 pack。
      清单    每段一行 append + flush；条目可带附加字段（如归一化统计
              s1/s2/cnt），续传时原样保留在 self.entries 里。
      对账    按 .part 实际大小（此时 == 落盘大小）作废尾部越界条目，
              .part 截断到最后一个完整段末尾，从下一段继续。
    """

    def __init__(self, pack_path, progress=None, norm=None):
        self.path = pack_path
        self.part = pack_path + ".part"
        self.sidecar = pack_path + ".idx.jsonl"
        self.progress = progress or (lambda m: None)
        self.entries = []
        # 整包归一化统计：close() 时写进 trailer（norm 随 pack 走，训练/
        # 推理不必再找 cache/norm.json）。统计要在所有段写完才有，所以
        # 也允许 close() 后用 stamp_norm() 补录。
        self.norm = norm
        os.makedirs(os.path.dirname(os.path.abspath(pack_path)), exist_ok=True)
        self._reconcile()
        self._out = open(self.part, "r+b" if self.entries else "wb")
        self._sc = open(self.sidecar, "a", encoding="utf-8")
        if not self.entries:
            self._out.write(MAGIC)
            self._out.flush()
        else:
            self._out.seek(0, os.SEEK_END)   # 续传：追加位置在文件尾
        self._done = {e["name"] for e in self.entries}
        self._closed = False

    # ---- 续传对账 ----
    def _reconcile(self):
        if not (os.path.exists(self.sidecar) and os.path.exists(self.part)):
            for p in (self.part, self.sidecar):
                if os.path.exists(p):
                    os.remove(p)
                    self.progress("清理残留：%s" % os.path.basename(p))
            return
        with open(self.sidecar, encoding="utf-8") as f:
            loaded = [json.loads(l) for l in f if l.strip()]
        n_sc = len(loaded)
        size = os.path.getsize(self.part)
        while loaded and loaded[-1]["off"] + loaded[-1]["bytes"] > size:
            loaded.pop()
        with open(self.part, "r+b") as f:
            f.truncate(len(MAGIC) + sum(e["bytes"] for e in loaded))
        with open(self.sidecar, "w", encoding="utf-8") as f:   # 重写为保留条目
            for e in loaded:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        self.entries = loaded
        self.progress(
            "续传：清单 %d 条保留 %d（作废 %d），.part 截断到 %.2fGB，"
            "从第 %d 段继续"
            % (n_sc, len(loaded), n_sc - len(loaded),
               os.path.getsize(self.part) / 1e9, len(loaded) + 1))

    def has(self, name):
        return name in self._done

    def __len__(self):
        return len(self.entries)

    def add_segment(self, name, arrays, extra=None):
        """写一段。arrays 必须含全部 packio.ARRAYS key（帧数须一致）；
        extra 合并进清单条目（如归一化统计）。已写过（续传）则跳过。"""
        if name in self._done:
            return False
        blobs = []
        T = None
        for key, dt, tail in ARRAYS:
            a = np.asarray(arrays[key])
            if a.dtype != dt:
                a = a.astype(dt)
            if T is None:
                T = a.shape[0]
            elif a.shape[0] != T:
                raise ValueError("%s 的 %s 帧数 %d != %d"
                                 % (name, key, a.shape[0], T))
            blobs.append(np.ascontiguousarray(a).tobytes())
        off = self._out.tell() - len(MAGIC)
        for b in blobs:
            self._out.write(b)
        self._out.flush()                    # 数据流立即落盘（对账可靠性）
        e = {"name": name, "T": int(T), "off": int(off),
             "bytes": int(sum(len(b) for b in blobs))}
        if extra:
            e.update(extra)
        self.entries.append(e)
        self._sc.write(json.dumps(e, ensure_ascii=False) + "\n")
        self._sc.flush()                     # 清单同步 append+flush
        self._done.add(name)
        return True

    def close(self):
        """写 trailer -> rename 成成品 -> 结构自检 -> 清理 sidecar。"""
        if self._closed:
            return
        idx = {"segments": self.entries}
        if self.norm is not None:
            idx["norm"] = self.norm
        idx_bytes = json.dumps(idx, ensure_ascii=False).encode("utf-8")
        # trailer：先 JSON 后长度（reader 从尾读 4 字节定位，见模块 docstring）
        self._out.write(idx_bytes)
        self._out.write(struct.pack("<I", len(idx_bytes)))
        self._out.flush()
        self._out.close()
        self._sc.close()
        self.progress("数据+trailer 写完：%d 段  %.2fGB"
                      % (len(self.entries),
                         os.path.getsize(self.part) / 1e9))
        os.replace(self.part, self.path)
        self.progress("rename 成成品：%s" % self.path)
        self._closed = True
        self._verify(idx_bytes)
        if os.path.exists(self.sidecar):
            os.remove(self.sidecar)
            self.progress("清理 sidecar：%s" % os.path.basename(self.sidecar))

    def _verify(self, idx_bytes):
        """结构自检：重开文件，全量核对 offset/字节数/总大小。
        注意 off 以 magic 之后为 0 起算；文件 = magic + 数据区 + 4B 长 + JSON。"""
        rd = PackReader(self.path)
        assert len(rd) == len(self.entries), \
            "索引段数不符 %d != %d" % (len(rd), len(self.entries))
        exp = 0
        for j, e in enumerate(self.entries):
            assert e["off"] == exp, "第 %d 段 offset 不连续" % j
            assert e["bytes"] == seg_nbytes(e["T"]), "第 %d 段字节数不符" % j
            exp += e["bytes"]
        assert (len(MAGIC) + exp + 4 + len(idx_bytes)
                == os.path.getsize(self.path)), "文件大小不符"
        self.progress("结构自检通过：%d 段、offset 连续、总大小吻合（%.2fGB）"
                      % (len(self.entries),
                         os.path.getsize(self.path) / 1e9))


def _load_segment_arrays(cache_dir, stem, fp):
    """一段的 8 个数组：db/dbfs 来自 cache 网格，其余来自 features.npz。"""
    db, dbfs = _read_grid(cache_dir, stem)
    f = np.load(fp)
    T = min(len(db), len(f["note"]))
    out = {"db": db[:T], "dbfs": dbfs[:T]}
    for k in ("note", "onset", "velocity", "pedal", "mel_in", "cqt_in"):
        out[k] = f[k][:T]
    return out


def _verify_pack(pack_path, cache_dir, full, verify, progress):
    """抽样字节级回读：抽 verify 段，与源文件逐数组比对（0=关）。"""
    if verify <= 0 or not full:
        return 0
    rd = PackReader(pack_path)
    sample = full[::max(1, len(full) // verify)]
    nbad = 0
    for j, (stem, fp) in enumerate(sample):
        a = rd.arrays(stem)
        src = _load_segment_arrays(cache_dir, stem, fp)
        for k, v in src.items():
            if a[k].tobytes() != np.ascontiguousarray(v).tobytes():
                nbad += 1
                progress("!! %s 的 %s 回读不一致" % (stem, k))
        if (j + 1) % 20 == 0:
            progress("  回读校验 %d/%d，不一致 %d 处"
                     % (j + 1, len(sample), nbad))
    progress("回读 %d 段，不一致 %d 处" % (len(sample), nbad))
    return nbad


def pack_dataset(pack_path, cache_dir, root, verify=100, progress=None,
                 force=False):
    """旧输入适配：cache 网格 + features.npz -> PackWriter。返回统计 dict。

    新流程（root 下 out.wav + events.jsonl 直出）请用
    audio_grid.build_cache(--pack)；本函数保留给 _pack_dataset.py CLI
    （cache 目录模式）。断点续传/对账/结构自检都在 PackWriter 里，
    这里只做输入拼装 + 字节级回读。
    """
    import time
    progress = progress or (lambda m: None)
    t0 = time.time()
    feats = _feature_files(root)
    stems = _cache_stems(cache_dir)
    full = [(s, feats[s]) for s in stems if s in feats]
    progress("配对 %d/%d 段" % (len(full), len(stems)))
    # 幂等：成品已存在且索引完整（段数对得上）就跳过，不重打 15 分钟
    if not force and existing_complete(pack_path, len(full)):
        progress("成品已存在且索引完整：%s（%d 段，%.2fGiB），跳过"
                 "（--force 可强制重打）"
                 % (pack_path, len(full),
                    os.path.getsize(pack_path) / 2 ** 30))
        return {"segments": len(full), "skipped": True,
                "bytes": os.path.getsize(pack_path), "verify_bad": 0}
    if os.path.exists(pack_path):
        progress("删除旧成品（可能残缺）：%s（%.2fGB）"
                 % (pack_path, os.path.getsize(pack_path) / 1e9))
        os.remove(pack_path)
    w = PackWriter(pack_path, progress=progress)
    todo = [(s, fp) for s, fp in full if not w.has(s)]
    n_all = len(full)
    for stem, fp in todo:
        w.add_segment(stem, _load_segment_arrays(cache_dir, stem, fp))
        dn = len(w)
        if dn % 100 == 0 or dn == n_all:
            el = time.time() - t0
            rate = dn / max(1e-9, el)
            progress("  [%d/%d] %.2fGB  %.2f 段/s  已用 %.1fmin  剩 %.1fmin"
                     % (dn, n_all, os.path.getsize(w.part) / 1e9, rate,
                        el / 60, (n_all - dn) / max(1e-9, rate) / 60))
    w.close()
    nbad = _verify_pack(pack_path, cache_dir, full, verify, progress)
    progress("完成：%s  %d 段  %.2fGB  回读校验不一致 %d 处  总用时 %.1fmin"
             % (pack_path, len(w), os.path.getsize(pack_path) / 1e9,
                nbad, (time.time() - t0) / 60))
    return {"segments": len(w), "bytes": os.path.getsize(pack_path),
            "verify_bad": nbad}
