# -*- coding: utf-8 -*-
"""
test_session_ttl.py -- TTL 到期自动回收 + 页面下发 cookie 的验证

用 ASIO_SESSION_TTL=1 启动服务，验证：
  1. 页面 / 与 /piano 首次访问会下发 Set-Cookie，且页面含 sendBeacon 关闭钩子
  2. 带未知 cookie 调 /api/session/close 不会凭空创建会话
  3. 会话空闲超过 TTL（无 SSE）后被扫描器回收，旧 cookie 再来分配新 sid
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("TEST_PORT", "8232"))


def http(method, path, sid=None, body=None, timeout=8.0):
    url = "http://127.0.0.1:%d%s" % (PORT, path)
    data = json.dumps(body).encode() if body is not None else None
    headers = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if sid:
        headers["Cookie"] = "asio_sid=" + sid
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.headers, r.read()


def sid_of(headers):
    for part in (headers.get("Set-Cookie") or "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == "asio_sid":
            return v
    return None


def wait_port(timeout=25.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            socket.create_connection(("127.0.0.1", PORT), timeout=0.5).close()
            return True
        except OSError:
            time.sleep(0.2)
    return False


def main():
    env = dict(os.environ, ASIO_SESSION_TTL="1")
    proc = subprocess.Popen([sys.executable, "-u", "server.py", str(PORT)],
                            cwd=BASE, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert wait_port(), "服务未启动"
        print("服务已启动 :%d (TTL=1s)" % PORT)

        # 1. 页面下发 cookie + 含 sendBeacon 钩子
        st, hdr, body = http("GET", "/")
        sid_x = sid_of(hdr)
        assert st == 200 and sid_x, ("首页应下发 cookie", st)
        html = body.decode("utf-8", "replace")
        assert "sendBeacon('/api/session/close'" in html, "首页缺少会话关闭钩子"
        print("  [ok] GET / 下发 cookie=%s，含 sendBeacon 钩子" % sid_x[:8])

        st, hdr, body = http("GET", "/piano")
        sid_p = sid_of(hdr)
        assert st == 200 and sid_p and sid_p != sid_x, ("钢琴页应新建会话", sid_p, sid_x)
        assert "sendBeacon('/api/session/close'" in body.decode("utf-8", "replace")
        print("  [ok] GET /piano 下发新 cookie=%s，含 sendBeacon 钩子" % sid_p[:8])

        # 2. 未知 cookie 关闭：不应凭空造会话
        st, hdr, body = http("POST", "/api/session/close", sid="deadbeef" * 4, body={})
        r = json.loads(body)
        assert r.get("closed") is False and r.get("reason") == "already-gone", r
        print("  [ok] 未知 cookie 关闭: 未创建会话 (%s)" % r.get("reason"))

        # 3. TTL 到期回收（扫描器每 5s 一轮，这里等 8s）
        st, hdr, body = http("GET", "/api/session", sid=sid_p)
        info = json.loads(body)
        assert info["sid"] == sid_p, info
        print("  [ok] 回收前: 会话存在，当前会话数=%d" % info["all"]["count"])
        time.sleep(8)
        st, hdr, body = http("GET", "/api/session", sid=sid_p)
        new_sid = sid_of(hdr)
        info = json.loads(body)
        assert new_sid and new_sid != sid_p, ("TTL 到期应分配新 sid", new_sid, sid_p)
        assert info["sid"] == new_sid, info
        print("  [ok] TTL 到期已回收: 旧 sid 失效，新 sid=%s，会话数=%d"
              % (new_sid[:8], info["all"]["count"]))

        print("ALL SESSION TTL TESTS PASSED")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
