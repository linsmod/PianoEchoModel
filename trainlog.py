# -*- coding: utf-8 -*-
"""
trainlog.py -- 把 stdout/stderr 同时写进 run 目录（runs/xxx/<tag>/train.log）

用法：
    import trainlog
    trainlog.setup(out_dir)          # 之后所有 print 同时进控制台和 train.log
    trainlog.setup(out_dir, echo=False)   # 后台跑时不刷控制台

日志每行带相对时间前缀（[ 12.3s]），中断后重跑同一个 tag 会**追加**，
不会覆盖上一次的记录。

单实例锁：trainlog.setup 后调 lock_run(out_dir)，在 run 目录写 .run.pid。
已有活进程占用就拒绝启动——防止两个训练进程抢同一个目录（踩过：取消的
工具调用没杀掉 python，二次启动把 best/last.pt 和 train.log 写花）。
"""
import atexit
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


def _pid_alive(pid):
    """探活：进程在跑就 True。

    Windows 上 os.kill(pid, 0) 对**已退出**的 pid 也不抛异常（实测
    NO_EXCEPTION），会把死 pid 判成活着 -> 锁误拒启动、逼人手工删
    .run.pid（2026-10-23 连踩两次）。Windows 改问 tasklist 精确核对；
    且 PID 会被复用——只认 python 镜像，别的进程占着这个 pid 不算
    「训练还在跑」。tasklist 查不动时保守判活（拒绝启动交给人判断，
    好过两个训练写花同一个目录）。
    """
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import subprocess
            out = subprocess.run(
                ["tasklist", "/FI", "PID eq %d" % int(pid), "/NH", "/FO", "CSV"],
                capture_output=True, text=True, timeout=15).stdout.strip()
        except Exception:                                     # noqa: BLE001
            return True
        if not out or '"' not in out or "no tasks are running" in out.lower():
            return False
        return "python" in out.lower()
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    except Exception:                                         # noqa: BLE001
        return True
    return True


def _unlink_if_mine(path):
    try:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                if int(f.read().strip() or 0) == os.getpid():
                    os.remove(path)
    except Exception:      # noqa: BLE001
        pass


def lock_run(out_dir, name="train"):
    """单实例锁：<out_dir>/.run.pid。已有活进程在跑就 SystemExit 拒载，
    过期 pid（进程已死）自动清理后接管。atexit 自动解锁。"""
    path = os.path.join(out_dir, ".run.pid")
    if os.path.exists(path):
        old = 0
        try:
            with open(path, encoding="utf-8") as f:
                old = int(f.read().strip() or 0)
        except Exception:      # noqa: BLE001
            old = 0
        if _pid_alive(old):
            raise SystemExit(
                "run 目录 %s 正被进程 %d 占用（%s 已在跑）。\n"
                "如确认那进程已死/僵住，删掉 %s 再启动。"
                % (out_dir, old, name, path))
        print("锁：清理过期 pid 文件 %s（pid %d 已不在）" % (path, old),
              flush=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    atexit.register(_unlink_if_mine, path)
    return path


def fmt_eta(done, total, t_start):
    el = time.time() - t_start
    rate = done / max(1e-9, el)
    eta = (total - done) / max(1e-9, rate)
    return el, rate, eta
