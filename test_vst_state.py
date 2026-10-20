# -*- coding: utf-8 -*-
"""
test_vst_state.py -- 音源配置（chunk）自动保存 / 恢复（桩对象，不加载真实插件）

对应 DAW 的“保存工程”：effGetChunk 拿到插件状态块写盘，重新加载后 effSetChunk 塞回去。
  * 卸载/切换/退出前（_destroy_vst）自动存；
  * 加载插件后（_do_vstload 内部）自动恢复；
  * 同一个插件路径对应同一个状态文件，不同插件互不覆盖。

用法：python test_vst_state.py
"""

import os
import shutil
import tempfile
import threading

import asio_engine as ae
from asio_engine import AsioEngine

bad = 0


def check(desc, got, want):
    global bad
    ok = got == want
    if not ok:
        bad += 1
    print("  [%s] %s  got=%r want=%r" % ("ok" if ok else "FAIL", desc, got, want))


class FakeVST(object):
    def __init__(self, chunk=b"KONTAKT-CHUNK-BYTES"):
        self.chunk = chunk
        self.set_calls = []
        self.closed = False
        self.editor_opened = False

    def get_chunk(self, program=False):
        return self.chunk

    def set_chunk(self, data, program=False):
        self.set_calls.append(bytes(data))
        return True

    def all_notes_off(self, ch=0):
        pass

    def unload(self):
        pass

    def editor_close(self):
        self.closed = True
        self.editor_opened = False


def make_engine(vst=None, path=r"C:\VST\Kontakt 8.dll"):
    eng = object.__new__(AsioEngine)
    eng._vst_lock = threading.RLock()
    eng.vst = vst if vst is not None else FakeVST()
    eng.vst_info = {"path": path, "name": os.path.basename(path)}
    eng._active_notes = set()
    eng._editor_hwnd = None
    eng._editor_last_idle = 0.0
    return eng


tmp = tempfile.mkdtemp(prefix="vst_state_")
old_dir = ae.VST_STATE_DIR
ae.VST_STATE_DIR = tmp
try:
    print("== 1. 保存：chunk 写盘 ==")
    eng = make_engine()
    r = eng.save_vst_state()
    check("保存成功", r.get("ok"), True)
    check("字节数", r.get("bytes"), len(b"KONTAKT-CHUNK-BYTES"))
    check("文件已存在", os.path.exists(r.get("file") or ""), True)

    print("== 2. 恢复：同一个插件路径能读回并塞回去 ==")
    v2 = FakeVST(chunk=b"")
    eng2 = make_engine(v2)
    r2 = eng2._restore_vst_state(v2)
    check("恢复成功", r2.get("ok"), True)
    check("塞回的正是保存的内容", v2.set_calls, [b"KONTAKT-CHUNK-BYTES"])

    print("== 3. 销毁插件前自动保存（相当于切插件/关会话）==")
    v3 = FakeVST(chunk=b"AUTO-SAVE")
    v3.editor_opened = True          # 界面开着的时候销毁插件
    eng3 = make_engine(v3)
    eng3._destroy_vst()
    check("插件已销毁", eng3.vst, None)
    check("界面开着的要补 effEditClose", v3.closed, True)
    saved = eng3._vst_state_file(r"C:\VST\Kontakt 8.dll")
    with open(saved, "rb") as f:
        check("销毁前自动存下的内容", f.read(), b"AUTO-SAVE")

    print("== 3b. 没开过界面：不必多调一次 effEditClose ==")
    v3b = FakeVST()
    eng3b = make_engine(v3b)
    eng3b._destroy_vst()
    check("没开过界面就不调 editor_close", v3b.closed, False)

    print("== 4. 不同插件各存各的，互不覆盖 ==")
    a = make_engine(FakeVST(b"PLUGIN-A"), path=r"C:\VST\A.dll")
    ra = a.save_vst_state()
    b = make_engine(FakeVST(b"PLUGIN-B"), path=r"C:\VST\B.dll")
    rb = b.save_vst_state()
    check("两个文件不同", ra.get("file") != rb.get("file"), True)
    vb = FakeVST(chunk=b"")
    b2 = make_engine(vb, path=r"C:\VST\A.dll")
    b2._restore_vst_state(vb)
    check("A 的配置恢复到 A", vb.set_calls, [b"PLUGIN-A"])

    print("== 5. 没有插件 / 没有保存过：不报异常 ==")
    eng4 = make_engine(vst=None)
    eng4.vst = None
    check("无插件保存失败但正常返回", eng4.save_vst_state().get("ok"), False)
    v5 = FakeVST()
    eng5 = make_engine(v5, path=r"C:\VST\Never-Saved.dll")
    r5 = eng5._restore_vst_state(v5)
    check("没有状态文件时不动插件", (r5.get("ok"), v5.set_calls), (False, []))
finally:
    ae.VST_STATE_DIR = old_dir
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL VST STATE TESTS PASSED" if not bad else "FAILED")
raise SystemExit(1 if bad else 0)
