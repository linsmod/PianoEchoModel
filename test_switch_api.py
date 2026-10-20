# -*- coding: utf-8 -*-
"""
test_switch_api.py -- 验证页面“切换 = 关旧的、开新的”所调用的接口序列

页面下拉切换时实际发出的请求：
  设备:  POST /api/open(index)        （服务端内部先 close 旧驱动）
  VST :  POST /api/vst/load(path)     （服务端内部先 effClose 旧实例）
  MIDI:  POST /api/midi/close -> /api/midi/open(index)

这里按同样顺序打接口，确认每一步都成立、状态确实换到新对象上。
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("TEST_PORT", "8233"))


def http(method, path, body=None):
    url = "http://127.0.0.1:%d%s" % (PORT, path)
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=60) as r:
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


def main():
    proc = subprocess.Popen([sys.executable, "-u", "server.py", str(PORT)],
                            cwd=BASE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        assert wait_port(), "服务未启动"
        devs = http("GET", "/api/devices").get("devices") or []
        vsts = http("GET", "/api/vst").get("plugins") or []
        midis = http("GET", "/api/midi/devices").get("devices") or []
        print("设备 %d 个 / VST %d 个 / MIDI %d 个" % (len(devs), len(vsts), len(midis)))

        # ---- 设备切换 ----
        if not devs:
            print("  [skip] 无 ASIO 设备")
        else:
            r = http("POST", "/api/open", {"index": 0})
            assert r.get("ok"), r
            s = http("POST", "/api/start", {"capture": False})
            assert s.get("ok"), s
            name0 = http("GET", "/api/state")["driver"]["name"]
            print("  [ok] 打开设备0: %s 并启动输出" % name0)

            if len(devs) > 1:
                r = http("POST", "/api/open", {"index": 1})
                assert r.get("ok"), r
                name1 = http("GET", "/api/state")["driver"]["name"]
                assert name1 == r["driver"]["name"], (name1, r["driver"]["name"])
                print("  [ok] 切换到设备1: %s（旧驱动已释放）" % name1)
                r = http("POST", "/api/open", {"index": 0})
                assert r.get("ok") and http("GET", "/api/state")["driver"]["name"] == name0
                print("  [ok] 再切回设备0: %s" % name0)
            else:
                print("  [skip] 只有 1 个 ASIO 设备，跳过设备间切换")

        # ---- VST 切换（同一插件重复加载 = 销毁旧实例再建新的）----
        if not vsts:
            print("  [skip] 无 VST 插件")
        else:
            path = vsts[0]["path"]
            for i in (1, 2):
                r = http("POST", "/api/vst/load", {"path": path})
                assert r.get("ok"), r
                assert r["vst"]["name"], r
                print("  [ok] 第 %d 次加载 VST: %s（旧实例已 effClose）"
                      % (i, r["vst"]["name"]))
            st = http("GET", "/api/state")
            assert st["vst"]["name"], st["vst"]
            print("  [ok] 状态一致: 当前 VST=%s" % st["vst"]["name"])
            r = http("POST", "/api/vst/unload")
            assert r.get("ok") and not http("GET", "/api/state")["vst"].get("name")
            print("  [ok] 选回占位符 = 卸载，状态已清空")

        # ---- MIDI 切换：close -> open -> close ----
        if not midis:
            print("  [skip] 无 MIDI 输入设备")
        else:
            idx = midis[0]["index"]
            opened = http("POST", "/api/midi/open", {"index": idx})
            assert opened.get("ok"), opened
            print("  [ok] MIDI 接入: %s" % opened["midi"]["name"])
            for round_ in (1, 2):
                c = http("POST", "/api/midi/close", {})
                assert c.get("ok"), c
                o = http("POST", "/api/midi/open", {"index": idx})
                assert o.get("ok"), o
                print("  [ok] 第 %d 轮 断开->重新接入: %s" % (round_, o["midi"]["name"]))
            http("POST", "/api/midi/close", {})

        http("POST", "/api/close", {})
        print("ALL SWITCH API TESTS PASSED")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
