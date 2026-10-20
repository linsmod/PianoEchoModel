# -*- coding: utf-8 -*-
"""
midi_input.py -- Windows WinMM MIDI 输入设备枚举 / 打开 / 接收（纯 ctypes）

要点：
  * winmm 是系统组件，与 ASIO/VST 的 in-proc COM 不同，不受 32/64 位插件限制；
    64 位 Python 可以打开 32 位 MIDI 驱动。
  * midiInProc 是 CALLBACK（__stdcall），必须用 WINFUNCTYPE；CFUNCTYPE 会炸栈。
  * 回调由 winmm 自己的工作线程触发，这里只做字节解析并转交 on_event 回调，
    调用方需保证 on_event 尽快返回（入队即可）。
"""

import ctypes
from ctypes import wintypes

_winmm = ctypes.windll.winmm

MAXPNAMELEN = 32
MIM_DATA = 0x03C3
MIM_LONGDATA = 0x03C4
MIM_ERROR = 0x03C5
CALLBACK_FUNCTION = 0x00030000
MHDR_PREPARED = 0x00000002


class MIDIINCAPS(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.DWORD),   # MMVERSION = UINT
        ("szPname", ctypes.c_char * MAXPNAMELEN),
        ("dwSupport", wintypes.DWORD),
    ]


class MIDIHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_void_p),
        ("dwFlags", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_void_p),
    ]


# void CALLBACK MidiInProc(HMIDIIN, UINT wMsg, DWORD_PTR dwInstance,
#                          DWORD_PTR dwParam1, DWORD_PTR dwParam2)  —— 共 5 个参数
_MIDIINPROC = ctypes.WINFUNCTYPE(None, wintypes.HANDLE, wintypes.UINT,
                                 wintypes.WPARAM, wintypes.LPARAM, wintypes.LPARAM)

_winmm.midiInGetNumDevs.restype = wintypes.UINT
_winmm.midiInGetNumDevs.argtypes = []
_winmm.midiInGetDevCapsA.restype = wintypes.UINT
_winmm.midiInGetDevCapsA.argtypes = [wintypes.UINT, ctypes.POINTER(MIDIINCAPS), wintypes.UINT]
_winmm.midiInOpen.restype = wintypes.UINT
_winmm.midiInOpen.argtypes = [ctypes.POINTER(wintypes.HANDLE), wintypes.UINT,
                              _MIDIINPROC, wintypes.WPARAM, wintypes.DWORD]
_winmm.midiInStart.restype = wintypes.UINT
_winmm.midiInStart.argtypes = [wintypes.HANDLE]
_winmm.midiInStop.restype = wintypes.UINT
_winmm.midiInStop.argtypes = [wintypes.HANDLE]
_winmm.midiInReset.restype = wintypes.UINT
_winmm.midiInReset.argtypes = [wintypes.HANDLE]
_winmm.midiInClose.restype = wintypes.UINT
_winmm.midiInClose.argtypes = [wintypes.HANDLE]
_winmm.midiInPrepareHeader.restype = wintypes.UINT
_winmm.midiInPrepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(MIDIHDR), wintypes.UINT]
_winmm.midiInUnprepareHeader.restype = wintypes.UINT
_winmm.midiInUnprepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(MIDIHDR), wintypes.UINT]
_winmm.midiInAddBuffer.restype = wintypes.UINT
_winmm.midiInAddBuffer.argtypes = [wintypes.HANDLE, ctypes.POINTER(MIDIHDR), wintypes.UINT]


def device_name(index):
    caps = MIDIINCAPS()
    if _winmm.midiInGetDevCapsA(index, ctypes.byref(caps), ctypes.sizeof(caps)) != 0:
        return "MIDI In %d" % index
    return caps.szPname.split(b"\0", 1)[0].decode("mbcs", "replace") or ("MIDI In %d" % index)


def enumerate_midi_devices():
    """枚举 MIDI 输入设备（winmm 视角，与 Python 位数无关）。"""
    out = []
    for i in range(_winmm.midiInGetNumDevs()):
        out.append({"index": i, "name": device_name(i)})
    return out


class MidiInput(object):
    """打开一个 MIDI 输入设备，短消息（MIM_DATA）转交 on_event(b0, b1, b2)。"""

    def __init__(self, index, on_event):
        self.index = int(index)
        self.on_event = on_event
        self.name = device_name(self.index)
        self.handle = None
        self.running = False
        self.last_event = None       # 最近一条 (b0,b1,b2)，供 UI 显示
        self._proc = None            # 保持回调引用，防止被 GC
        self._buf = None
        self._hdr = None

    def open(self):
        def proc(h, msg, instance, p1, p2):
            try:
                if msg == MIM_DATA:
                    b0 = p1 & 0xFF
                    b1 = (p1 >> 8) & 0xFF
                    b2 = (p1 >> 16) & 0xFF
                    self.last_event = (b0, b1, b2)
                    self.on_event(b0, b1, b2)
            except Exception:  # noqa: BLE001  回调线程里绝不能抛
                pass

        self._proc = _MIDIINPROC(proc)
        h = wintypes.HANDLE()
        r = _winmm.midiInOpen(ctypes.byref(h), self.index, self._proc, 0, CALLBACK_FUNCTION)
        if r != 0:
            self._proc = None
            raise RuntimeError("midiInOpen 失败 MMRESULT=%d（设备被占用？）" % r)
        self.handle = h

        # 准备一个 SysEx 缓冲：部分驱动/音源矩阵消息需要，短消息不受影响
        self._buf = ctypes.create_string_buffer(1024)
        self._hdr = MIDIHDR()
        self._hdr.lpData = ctypes.addressof(self._buf)
        self._hdr.dwBufferLength = 1024
        self._hdr.dwFlags = 0
        _winmm.midiInPrepareHeader(self.handle, ctypes.byref(self._hdr),
                                   ctypes.sizeof(self._hdr))
        _winmm.midiInAddBuffer(self.handle, ctypes.byref(self._hdr),
                               ctypes.sizeof(self._hdr))

        r = _winmm.midiInStart(self.handle)
        if r != 0:
            self.close()
            raise RuntimeError("midiInStart 失败 MMRESULT=%d" % r)
        self.running = True
        return self

    def close(self):
        if self.handle:
            try:
                _winmm.midiInStop(self.handle)
                _winmm.midiInReset(self.handle)
                if self._hdr is not None and (self._hdr.dwFlags & MHDR_PREPARED):
                    _winmm.midiInUnprepareHeader(self.handle, ctypes.byref(self._hdr),
                                                 ctypes.sizeof(self._hdr))
                _winmm.midiInClose(self.handle)
            except Exception:  # noqa: BLE001
                pass
        self.handle = None
        self.running = False
        self._proc = None
        self._hdr = None
        self._buf = None
