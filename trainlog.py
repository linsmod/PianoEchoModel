# -*- coding: utf-8 -*-
"""
trainlog.py -- 把 stdout/stderr 同时写进 run 目录（runs/xxx/<tag>/train.log）

用法：
    import trainlog
    trainlog.setup(out_dir)          # 之后所有 print 同时进控制台和 train.log
    trainlog.setup(out_dir, echo=False)   # 后台跑时不刷控制台

日志每行带相对时间前缀（[ 12.3s]），中断后重跑同一个 tag 会**追加**，
不会覆盖上一次的记录。
"""
import os
import sys
import time


class _Tee(object):
    def __init__(self, path, stream):
        self.f = open(path, "a", encoding="utf-8", buffering=1)
        self.s = stream
        self.t0 = time.time()
        self.at_start = True

    def write(self, data):
        if not data:
            return 0
        try:
            self.s.write(data)
        except Exception:      # noqa: BLE001
            pass
        out = []
        for line in data.splitlines(keepends=True):
            if self.at_start:
                out.append("[%6.1fs] " % (time.time() - self.t0))
            out.append(line)
            self.at_start = line.endswith("\n")
            if line.endswith("\n"):
                self.at_start = True
        self.f.write("".join(out))
        return len(data)

    def flush(self):
        for s in (self.s, self.f):
            try:
                s.flush()
            except Exception:  # noqa: BLE001
                pass

    def isatty(self):
        return False


def setup(out_dir, name="train.log", echo=True):
    """重定向 stdout/stderr 到 <out_dir>/<name>；返回日志路径。"""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    stream = sys.__stdout__ if echo else open(os.devnull, "w")
    tee = _Tee(path, stream)
    sys.stdout = tee
    sys.stderr = tee
    return path


def fmt_eta(done, total, t_start):
    el = time.time() - t_start
    rate = done / max(1e-9, el)
    eta = (total - done) / max(1e-9, rate)
    return el, rate, eta
