# -*- coding: utf-8 -*-
"""
test_open_idempotent.py -- 复现并验证“尚未加载 VST 插件”的根因

场景：另一个页面（如监控页）对**同一台设备**再发一次 /api/open。
修复前：_do_open 开头无条件 _do_close()，把已加载的 VST 一起销毁 ->
        钢琴页再弹就报“尚未加载 VST 插件”，而页面上的加载步骤仍是绿勾。
修复后：同一 clsid 且已连接时直接返回 already=True，VST 保持加载。

验证：
  1. open(0) + start + vst_load  -> vst 有名
  2. 再 open(0)                  -> already=True，且 vst 仍然有名   ← 关键
  3. open(另一台设备)            -> 真正切换，vst 被销毁（符合预期）
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("TEST_PORT", "8238"))


def http(method, path, body=None, timeout=120):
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


def vst_name():
    return (http("GET", "/api/state").get("vst") or {}).get("name") or ""


def main():
    proc = subprocess.Popen([sys.executable, "-u", "server.py", str(PORT)],
                            cwd=BASE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        assert wait_port(), "服务未启动"
        devs = http("GET", "/api/devices").get("devices") or []
        vsts = http("GET", "/api/vst").get("plugins") or []
        assert devs and vsts, "缺少设备或插件"

        o = http("POST", "/api/open", {"index": 0})
        assert o.get("ok") and not o.get("already"), o
        assert http("POST", "/api/start", {"capture": False}).get("ok")
        v = http("POST", "/api/vst/load", {"path": vsts[0]["path"]})
        assert v.get("ok"), v
        name = vst_name()
        assert name, "音源未加载"
        print("  [ok] 首次连接 + 载入音源: %s" % name)

        # 关键：模拟“第二个页面打开同一设备”
        o2 = http("POST", "/api/open", {"index": 0})
        assert o2.get("ok"), o2
        assert o2.get("already") is True, ("同设备应返回 already", o2)
        still = vst_name()
        assert still == name, ("同设备重开不应卸载音源", still, name)
        print("  [ok] 再次 open 同一设备 -> already=True，音源仍在: %s" % still)

        # 复核：音源在，note 就能用
        r = http("POST", "/api/note", {"note": 60, "on": True})
        assert r.get("ok"), r
        http("POST", "/api/note", {"note": 60, "on": False})
        print("  [ok] 重开后弹奏正常，无“尚未加载 VST 插件”")

        # 真正切换设备时才应卸载
        if len(devs) > 1:
            o3 = http("POST", "/api/open", {"index": 1})
            assert o3.get("ok") and not o3.get("already"), o3
            assert vst_name() == "", "切换设备后音源应被销毁（页面会自动恢复）"
            print("  [ok] 切换到另一设备 -> 音源释放（符合预期，前端会自动恢复）")
        else:
            print("  [skip] 只有一台设备，跳过切换校验")

        http("POST", "/api/close", {})
        print("ALL OPEN IDEMPOTENT TESTS PASSED")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
