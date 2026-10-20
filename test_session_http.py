# -*- coding: utf-8 -*-
"""
test_session_http.py -- 会话保持 + 断开回收的 HTTP 集成测试

流程：
  1. 无 cookie 请求 -> 应下发 Set-Cookie 并分配 sid
  2. 带 cookie 再请求 -> 复用同一 sid（会话保持）
  3. 用 cookie 建立 SSE -> 会话 sse 计数应变为 1
  4. POST /api/session/close -> 会话被回收，SSE 连接应被服务端主动断开
  5. 用旧 cookie 再请求 -> 旧会话已不存在，应分配新 sid

不打开 ASIO 设备（engine 处于 closed，close 调用安全）。
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("TEST_PORT", "8231"))


def http(method, path, sid=None, body=None, timeout=5.0):
    url = "http://127.0.0.1:%d%s" % (PORT, path)
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if sid:
        headers["Cookie"] = "asio_sid=" + sid
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        return r.status, r.headers, raw


def wait_port(timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            s = socket.create_connection(("127.0.0.1", PORT), timeout=0.5)
            s.close()
            return True
        except OSError:
            time.sleep(0.2)
    return False


def parse_sid(headers):
    sc = headers.get("Set-Cookie") or ""
    for part in sc.split(";"):
        k, _, v = part.strip().partition("=")
        if k == "asio_sid":
            return v
    return None


def read_until_eof(sock, timeout=8.0):
    sock.settimeout(timeout)
    buf = b""
    try:
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
    except socket.timeout:
        pass
    return buf


def main():
    proc = subprocess.Popen([sys.executable, "-u", "server.py", str(PORT)],
                            cwd=BASE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    sock = None
    try:
        assert wait_port(), "服务未启动"
        print("服务已启动 :%d" % PORT)

        # 1. 无 cookie
        st, hdr, body = http("GET", "/api/session")
        sid1 = parse_sid(hdr)
        assert st == 200 and sid1, ("应下发 cookie", st, dict(hdr))
        info = json.loads(body)
        assert info["sid"] == sid1 and info["all"]["count"] == 1, info
        print("  [ok] 新会话: sid=%s ttl=%s" % (sid1[:8], info["ttl"]))

        # 2. 带 cookie -> 复用
        st, hdr, body = http("GET", "/api/session", sid=sid1)
        info = json.loads(body)
        assert parse_sid(hdr) is None, "复用时不应重新下发 cookie"
        assert info["sid"] == sid1, (info["sid"], sid1)
        print("  [ok] 会话保持: 同一 sid 复用（未下发新 cookie）")

        # 3. SSE 挂载
        sock = socket.create_connection(("127.0.0.1", PORT), timeout=5)
        sock.sendall(("GET /api/stream HTTP/1.1\r\nHost: x\r\n"
                      "Cookie: asio_sid=%s\r\n\r\n" % sid1).encode())
        sock.settimeout(5)
        # 响应头与首帧可能分属不同 TCP 段，读到出现 data: 为止
        first = b""
        deadline = time.time() + 5
        while time.time() < deadline and b"data:" not in first:
            chunk = sock.recv(4096)
            if not chunk:
                break
            first += chunk
        assert b"text/event-stream" in first, first[:200]
        assert sid1.encode() in first, first[:400]
        time.sleep(0.3)
        st, hdr, body = http("GET", "/api/session", sid=sid1)
        info = json.loads(body)
        assert info["session"]["sse"] == 1, info["session"]
        print("  [ok] SSE 已挂到会话: sse=1")

        # 4. 显式关闭 -> 会话回收 + SSE 被服务端断开
        st, hdr, body = http("POST", "/api/session/close", sid=sid1, body={})
        r = json.loads(body)
        assert r["closed"] and r["sse_unsubscribed"] == 1, r
        print("  [ok] 会话关闭: sse 退订=%d 补note_off=%d 释放引擎=%s"
              % (r["sse_unsubscribed"], r["notes_off"], r["engine_released"]))

        tail = read_until_eof(sock)
        assert tail is not None
        print("  [ok] SSE 连接已被服务端主动断开（收到 %d 字节后 EOF）" % len(tail))
        sock.close()
        sock = None

        # 5. 旧 cookie 再来 -> 新会话
        st, hdr, body = http("GET", "/api/session", sid=sid1)
        sid2 = parse_sid(hdr)
        info = json.loads(body)
        assert sid2 and sid2 != sid1 and info["sid"] == sid2, (sid1, sid2, info)
        assert info["all"]["count"] == 1, info["all"]
        print("  [ok] 旧会话已回收: 重新分配 sid=%s, 当前会话数=%d"
              % (sid2[:8], info["all"]["count"]))

        print("ALL SESSION HTTP TESTS PASSED")
        return 0
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:  # noqa: BLE001
                pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
