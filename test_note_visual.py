# -*- coding: utf-8 -*-
"""
test_note_visual.py -- 验证“活动音随 SSE 每帧下发”，琴键高亮能跟上 MIDI 输入

流程（真实设备）：
  1. 打开 ASIO + 启动输出
  2. 连上 SSE，读帧，确认帧里带 notes 字段
  3. POST note on(60) -> 1 秒内应出现 notes 含 60 的帧
  4. POST note off(60) -> 1 秒内应出现 notes 不含 60 的帧

MIDI 输入走的是同一份 engine._active_notes（_on_midi_event 里 add/discard），
所以这条链路通过即代表 MIDI 弹奏也能实时点亮琴键。
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("TEST_PORT", "8237"))


def http(method, path, body=None, timeout=30):
    url = "http://127.0.0.1:%d%s" % (PORT, path)
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_port(timeout=25.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            socket.create_connection(("127.0.0.1", PORT), timeout=0.5).close()
            return True
        except OSError:
            time.sleep(0.2)
    return False


class SSEReader:
    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        self.sock.sendall(b"GET /api/stream HTTP/1.1\r\nHost: x\r\n\r\n")
        self.buf = b""
        # 丢掉响应头
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            self.buf += chunk
        self.buf = self.buf.split(b"\r\n\r\n", 1)[1]
        self.frames = []

    def poll(self, seconds):
        """读取 seconds 秒内的所有 data 帧（返回新增的帧列表）。"""
        deadline = time.time() + seconds
        got = []
        self.sock.settimeout(0.2)
        while time.time() < deadline:
            try:
                chunk = self.sock.recv(65536)
                if not chunk:
                    break
                self.buf += chunk
            except socket.timeout:
                pass
            while b"\n\n" in self.buf:
                raw, self.buf = self.buf.split(b"\n\n", 1)
                for line in raw.split(b"\n"):
                    if line.startswith(b"data: "):
                        try:
                            got.append(json.loads(line[6:].decode("utf-8")))
                        except Exception:  # noqa: BLE001
                            pass
        self.frames.extend(got)
        return got

    def close(self):
        try:
            self.sock.close()
        except Exception:  # noqa: BLE001
            pass


def wait_for(pred, reader, seconds=1.5):
    t0 = time.time()
    while time.time() - t0 < seconds:
        for f in reader.poll(0.3):
            if pred(f):
                return f
    return None


def main():
    proc = subprocess.Popen([sys.executable, "-u", "server.py", str(PORT)],
                            cwd=BASE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    rd = None
    try:
        assert wait_port(), "服务未启动"
        o = http("POST", "/api/open", {"index": 0})
        assert o.get("ok"), o
        s = http("POST", "/api/start", {"capture": False})
        assert s.get("ok"), s
        print("已打开 %s 并启动输出" % o["driver"]["name"])

        # note_on 需要先有音源（engine.note_on 在无插件时返回错误）
        vsts = http("GET", "/api/vst").get("plugins") or []
        assert vsts, "没有可用 VST 插件"
        v = http("POST", "/api/vst/load", {"path": vsts[0]["path"]}, timeout=120)
        assert v.get("ok"), v
        print("已加载音源: %s" % v["vst"]["name"])

        rd = SSEReader(PORT)
        frames = rd.poll(1.0)
        assert any("notes" in f for f in frames), "SSE 帧里没有 notes 字段"
        base = [f for f in frames if "notes" in f][-1]
        print("  [ok] 帧结构含 notes=%s（每帧约 %.0f 帧/秒）"
              % (base["notes"], len([f for f in frames if "rms" in f]) / 1.0))

        # note on
        r = http("POST", "/api/note", {"note": 60, "on": True})
        assert r.get("ok"), r
        f = wait_for(lambda x: 60 in x.get("notes", []), rd)
        assert f is not None, "note on 后没有出现 notes 含 60 的帧"
        print("  [ok] note on(60) -> 帧 notes=%s" % f["notes"])

        # 再按一个音，验证多音
        http("POST", "/api/note", {"note": 64, "on": True})
        f = wait_for(lambda x: {60, 64} <= set(x.get("notes", [])), rd)
        assert f is not None, "多音没有被一起下发"
        print("  [ok] 多音 -> 帧 notes=%s" % f["notes"])

        # note off
        http("POST", "/api/note", {"note": 60, "on": False})
        f = wait_for(lambda x: 60 not in x.get("notes", []) and 64 in x.get("notes", []), rd)
        assert f is not None, "note off 后 60 仍在 notes 里"
        print("  [ok] note off(60) -> 帧 notes=%s" % f["notes"])

        http("POST", "/api/note", {"note": 64, "on": False})
        f = wait_for(lambda x: not x.get("notes"), rd)
        assert f is not None, "全部松开后 notes 未清空"
        print("  [ok] 全部松开 -> 帧 notes=%s" % f["notes"])

        print("ALL NOTE VISUAL TESTS PASSED")
        return 0
    finally:
        if rd is not None:
            rd.close()
        try:
            http("POST", "/api/close", {}, timeout=5)
        except Exception:  # noqa: BLE001
            pass
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
