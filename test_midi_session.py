# -*- coding: utf-8 -*-
"""
test_midi_session.py -- MIDI 资源绑定到会话、随会话释放（真实 MIDI 设备）

验证点：
  1. 会话 A 打开 MIDI -> A 的会话信息里能看到该设备
  2. 会话 B 调 /api/midi/close -> 不应关掉 A 的设备（not-owner）
  3. 会话 A 结束（/api/session/close）-> MIDI 随 A 释放（midi_released=True），
     此时 B 仍然存在，所以引擎（ASIO/VST）不应被释放
  4. /api/state 里 midi 为空
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("TEST_PORT", "8239"))


def http(method, path, sid=None, body=None, timeout=30):
    url = "http://127.0.0.1:%d%s" % (PORT, path)
    data = json.dumps(body).encode() if body is not None else None
    headers = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if sid:
        headers["Cookie"] = "asio_sid=" + sid
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), r.headers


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
    proc = subprocess.Popen([sys.executable, "-u", "server.py", str(PORT)],
                            cwd=BASE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        assert wait_port(), "服务未启动"
        midis = http("GET", "/api/midi/devices")[0].get("devices") or []
        if not midis:
            print("  [skip] 没有 MIDI 输入设备，无法验证（逻辑已由 test_session 覆盖）")
            return 0

        # 会话 A / B
        a_info, a_hdr = http("GET", "/api/session")
        sid_a = a_info["sid"]
        b_info, _ = http("GET", "/api/session")
        sid_b = b_info["sid"]
        assert sid_a != sid_b, "应得到两个不同会话"
        print("两个会话: A=%s B=%s" % (sid_a[:8], sid_b[:8]))

        idx = midis[0]["index"]
        r, _ = http("POST", "/api/midi/open", sid=sid_a, body={"index": idx})
        assert r.get("ok"), r
        assert r.get("stolen_from") is None, r
        print("  [ok] 会话 A 打开 MIDI 槽位 0: %s" % r["midi"]["name"])

        st, _ = http("GET", "/api/session", sid=sid_a)
        assert st["session"]["midi"] == r["midi"]["name"], st["session"]
        print("  [ok] A 的会话信息记录 midi=%s" % st["session"]["midi"])

        # 幂等：同一会话重复接入同一台设备，不应关了再开
        again, _ = http("POST", "/api/midi/open", sid=sid_a, body={"index": idx})
        assert again.get("ok") and again.get("already") is True, again
        print("  [ok] 重复接入同一设备 -> already=True（刷新页面不会闪烁）")

        # 第二路：槽位 1 接入另一台设备（只有一台时两路指向同一设备会占用失败，
        # 属预期，跳过）
        if len(midis) > 1:
            idx2 = midis[1]["index"]
            r1b, _ = http("POST", "/api/midi/open", sid=sid_a,
                          body={"index": idx2, "slot": 1})
            assert r1b.get("ok"), r1b
            st, _ = http("GET", "/api/session", sid=sid_a)
            assert st["session"]["midi2"] == r1b["midi"]["name"], st["session"]
            state = http("GET", "/api/state")[0]
            assert (state.get("midi") or {}).get("name") == r["midi"]["name"], state
            assert (state.get("midi2") or {}).get("name") == r1b["midi"]["name"], state
            print("  [ok] 槽位 1 接入第二路: %s（两路快照各自可见）" % r1b["midi"]["name"])

            # 槽位互不影响：关掉槽位 0，槽位 1 应仍在
            rc, _ = http("POST", "/api/midi/close", sid=sid_a, body={"slot": 0})
            assert rc.get("ok") and rc.get("closed") is True, rc
            state = http("GET", "/api/state")[0]
            assert not (state.get("midi") or {}).get("name"), state.get("midi")
            assert (state.get("midi2") or {}).get("name"), state.get("midi2")
            print("  [ok] 只关槽位 0：槽位 1 的设备仍在")
            # 恢复槽位 0，供后面的“随会话释放”验证覆盖两路
            r0b, _ = http("POST", "/api/midi/open", sid=sid_a, body={"index": idx})
            assert r0b.get("ok"), r0b

        # B 关闭：不应影响 A
        r2, _ = http("POST", "/api/midi/close", sid=sid_b, body={})
        assert r2.get("already") and r2.get("reason") == "not-owner", r2
        state = http("GET", "/api/state")[0]
        assert (state.get("midi") or {}).get("name") == r["midi"]["name"], state.get("midi")
        print("  [ok] 非持有者 B 关闭无效（not-owner），A 的设备仍在")

        # 会话 A 结束 -> MIDI 随会话释放，但 B 还在，引擎不释放
        r3, _ = http("POST", "/api/session/close", sid=sid_a, body={})
        assert r3.get("closed") and r3.get("midi_released") is True, r3
        assert r3.get("engine_released") is False, r3
        state = http("GET", "/api/state")[0]
        assert not (state.get("midi") or {}).get("name"), state.get("midi")
        assert not (state.get("midi2") or {}).get("name"), state.get("midi2")
        print("  [ok] 会话 A 结束 -> 两路 MIDI 均已释放（midi_released=True），引擎保留")

        # 模拟“页面刷新”：旧会话已关闭，新会话重新接入同一台设备应真的打开
        # （而不是返回 already —— 因为设备归属属于旧会话，已随会话释放）
        new_info, _ = http("GET", "/api/session", sid=sid_a)
        sid_c = new_info["sid"]
        assert sid_c != sid_a, (sid_c, sid_a)
        r4, _ = http("POST", "/api/midi/open", sid=sid_c, body={"index": idx})
        assert r4.get("ok") and not r4.get("already"), r4
        print("  [ok] 刷新后新会话重新接入同一设备成功（不是 already）")

        print("ALL MIDI SESSION TESTS PASSED")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
