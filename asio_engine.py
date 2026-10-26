# -*- coding: utf-8 -*-
"""
asio_engine.py -- 用纯 ctypes 枚举 / 连接 / 采集 ASIO 设备（不依赖 pywin32）

实现参照 freepiano 源码：
  src/asio/asiolist.cpp   枚举 HKLM\\SOFTWARE\\ASIO，读 Description/CLSID，
                          CoCreateInstance(clsid, clsid 同时当作 IID 使用)
  src/asio/iasiodrv.h     IASIO 虚表顺序（IUnknown 3 个方法之后依次为
                          init/getDriverName/getDriverVersion/getErrorMessage/
                          start/stop/getChannels/getLatencies/getBufferSize/...）
  src/output_asio.cpp     createBuffers + bufferSwitch 回调的标准用法

注意：
  * ASIO 驱动是 in-proc COM server，绝大多数为 32 位（freepiano 也是 Win32
    编译），因此必须用 32 位 Python 运行，否则 CoCreateInstance 会失败。
  * 所有 ASIO 调用都发生在一根专用线程（asio-engine），bufferSwitch 回调由
    驱动线程触发，只做 RMS/Peak 统计，并通过订阅队列广播给 SSE 客户端。
"""

import ctypes
import hashlib
import logging
import os
import platform
import queue
import threading
from collections import deque
import time
import traceback
import wave
from ctypes import wintypes

import numpy as np

# 落盘日志由 server.py 启动时统一配置（RotatingFileHandler + 控制台）；
# 本模块只负责在关键失败点（引擎/UI 线程超时、命令异常、note 拒绝、驱动
# 释放失败）留下记录——这些以前只进内存 last_error 或干脆被吞，进程一重启
# 就无从排查"切驱动没反应/音符不上卷轴"这类问题。
log = logging.getLogger("asio")

from vst_host import VSTPlugin
from midi_input import MidiInput, enumerate_midi_devices
from recorder import SessionRecorder

try:
    import winreg
except ImportError:  # 非 Windows 平台
    winreg = None

# --------------------------------------------------------------------------
# ASIO 常量（src/asio/asio.h）
# --------------------------------------------------------------------------
ASE_OK = 0
ASE_SUCCESS = 0x3F4847A0
ASE_NotPresent = -1000

# ASIOSampleType（x86 小端，asio.h）
ASIOSTInt16LSB = 16
ASIOSTInt24LSB = 17
ASIOSTInt32LSB = 18
ASIOSTFloat32LSB = 19
ASIOSTFloat64LSB = 20
ASIOSTInt32LSB16 = 24
ASIOSTInt32LSB18 = 25
ASIOSTInt32LSB20 = 26
ASIOSTInt32LSB24 = 27

SAMPLE_TYPE_NAMES = {
    ASIOSTInt16LSB: "Int16",
    ASIOSTInt24LSB: "Int24",
    ASIOSTInt32LSB: "Int32",
    ASIOSTFloat32LSB: "Float32",
    ASIOSTFloat64LSB: "Float64",
    ASIOSTInt32LSB16: "Int32(16bit)",
    ASIOSTInt32LSB18: "Int32(18bit)",
    ASIOSTInt32LSB20: "Int32(20bit)",
    ASIOSTInt32LSB24: "Int32(24bit)",
}

# 32 位容器、高位对齐类型 -> (右移位数, 满幅值)
_INT32_SHIFT = {
    ASIOSTInt32LSB16: (16, 32768.0),
    ASIOSTInt32LSB18: (14, 131072.0),
    ASIOSTInt32LSB20: (12, 524288.0),
    ASIOSTInt32LSB24: (8, 8388608.0),
}

CLSCTX_INPROC_SERVER = 1


# --------------------------------------------------------------------------
# 结构体（asio.h 使用 #pragma pack(push,4)，这里显式对齐）
# --------------------------------------------------------------------------
class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_byte * 8),
    ]


class ASIOSamples(ctypes.Structure):  # NATIVE_INT64 = 0
    _fields_ = [("hi", wintypes.ULONG), ("lo", wintypes.ULONG)]


class ASIOTimeStamp(ASIOSamples):
    pass


class ASIOBufferInfo(ctypes.Structure):
    _fields_ = [
        ("isInput", wintypes.LONG),
        ("channelNum", wintypes.LONG),
        ("buffers", ctypes.c_void_p * 2),
    ]


class ASIOChannelInfo(ctypes.Structure):
    _fields_ = [
        ("channel", wintypes.LONG),
        ("isInput", wintypes.LONG),
        ("isActive", wintypes.LONG),
        ("channelGroup", wintypes.LONG),
        ("type", wintypes.LONG),
        ("name", ctypes.c_char * 32),
    ]


class ASIOTimeCode(ctypes.Structure):
    _fields_ = [
        ("speed", ctypes.c_double),
        ("timeCodeSamples", ASIOSamples),
        ("flags", wintypes.ULONG),
        ("future", ctypes.c_char * 64),
    ]


class AsioTimeInfo(ctypes.Structure):
    _fields_ = [
        ("speed", ctypes.c_double),
        ("systemTime", ASIOTimeStamp),
        ("samplePosition", ASIOSamples),
        ("sampleRate", ctypes.c_double),
        ("flags", wintypes.ULONG),
        ("reserved", ctypes.c_char * 12),
    ]


class ASIOTime(ctypes.Structure):
    _fields_ = [
        ("reserved", wintypes.LONG * 4),
        ("timeInfo", AsioTimeInfo),
        ("timeCode", ASIOTimeCode),
    ]


class ASIOCallbacks(ctypes.Structure):
    _fields_ = [
        ("bufferSwitch", ctypes.c_void_p),
        ("sampleRateDidChange", ctypes.c_void_p),
        ("asioMessage", ctypes.c_void_p),
        ("bufferSwitchTimeInfo", ctypes.c_void_p),
    ]


# AsioTimeInfoFlags（asio.h）
kSystemTimeValid = 1
kSamplePositionValid = 2
kSampleRateValid = 4
kSpeedValid = 8

# asioMessage selectors（asio.h）
kAsioSelectorSupported = 1
kAsioEngineVersion = 2
kAsioResetRequest = 3
kAsioBufferSizeChange = 4
kAsioResyncRequest = 5
kAsioLatenciesChanged = 6
kAsioSupportsTimeInfo = 7
kAsioSupportsTimeCode = 8
kAsioSupportsInputMonitor = 10


_ole32 = ctypes.windll.ole32
_ole32.CoCreateInstance.restype = ctypes.c_long  # HRESULT
_ole32.CoCreateInstance.argtypes = [
    ctypes.POINTER(GUID),
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.POINTER(GUID),
    ctypes.POINTER(ctypes.c_void_p),
]

# 消息泵（控制面板线程用）：驱动面板窗口建在调用线程上，
# 没有消息循环的线程上的窗口收不到任何消息，表现为"卡死"。
_user32 = ctypes.windll.user32
_user32.GetMessageW.restype = wintypes.LONG  # >0 有消息；0 = WM_QUIT；-1 = 错误
_user32.GetMessageW.argtypes = [
    ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT,
]
_user32.DispatchMessageW.restype = ctypes.c_long
_user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
_user32.PostThreadMessageW.restype = wintypes.BOOL
_user32.PostThreadMessageW.argtypes = [
    wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
]

WM_QUIT = 0x0012
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
WM_SIZE = 0x0005
PM_REMOVE = 0x0001
GW_CHILD = 5
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
_GWNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
_WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT,
                              wintypes.WPARAM, wintypes.LPARAM)


class WNDCLASSW(ctypes.Structure):
    """WNDCLASSW：注册自己的窗口类（不要用系统 STATIC 类当顶层窗口）。"""
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", ctypes.c_void_p),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HANDLE),
        ("hIcon", wintypes.HANDLE),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HANDLE),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]


_EDITOR_CLASS = "AsioSsePluginEditor"
_EDITOR_CLASS_REGISTERED = False
_EDITOR_PROC = None            # 保持 WNDPROC 引用，否则会被 GC
_EDITOR_OWNERS = {}            # hwnd -> engine（WNDPROC 里按窗口找引擎）

# SetWindowPos 的“插到最前/取消最前”，用来把后台进程建的窗口顶到前面
HWND_TOPMOST = -1
HWND_NOTOPMOST = -2
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010

# 窗口相关 API 的签名（默认按 C int 传参在 x64 上会截断句柄）
_kernel32 = ctypes.windll.kernel32
_kernel32.GetModuleHandleW.restype = wintypes.HANDLE
_kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]

_user32.CreateWindowExW.restype = wintypes.HWND
_user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, ctypes.c_void_p, wintypes.HANDLE, ctypes.c_void_p]
_user32.SetWindowPos.restype = wintypes.BOOL
_user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT]
_user32.IsWindow.restype = wintypes.BOOL
_user32.IsWindow.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.restype = wintypes.BOOL
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.DestroyWindow.argtypes = [wintypes.HWND]
_user32.BringWindowToTop.argtypes = [wintypes.HWND]
_user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                 wintypes.WPARAM, wintypes.LPARAM]
_user32.DefWindowProcW.restype = ctypes.c_ssize_t
_user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT,
                                   wintypes.WPARAM, wintypes.LPARAM]
_user32.RegisterClassW.restype = wintypes.WORD
_user32.RegisterClassW.argtypes = [ctypes.c_void_p]
_user32.LoadCursorW.restype = wintypes.HANDLE
_user32.GetClientRect.restype = wintypes.BOOL
_user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
_user32.GetWindow.restype = wintypes.HWND
_user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.AdjustWindowRect.restype = wintypes.BOOL
_user32.AdjustWindowRect.argtypes = [ctypes.POINTER(wintypes.RECT),
                                     wintypes.DWORD, wintypes.BOOL]


def window_size_for_client(w, h):
    """客户区 w*h -> 带边框窗口的外框尺寸（避免手工 +16/+39 的误差）。"""
    rc = wintypes.RECT(0, 0, int(w), int(h))
    _user32.AdjustWindowRect(ctypes.byref(rc), WS_OVERLAPPEDWINDOW, False)
    return (rc.right - rc.left, rc.bottom - rc.top)


def _editor_wndproc(hwnd, msg, wparam, lparam):
    """插件界面父窗口的窗口过程。

    之前用系统类 "STATIC" 当顶层窗口，Static 的 wndproc 对 WM_NCHITTEST 返回
    HTTRANSPARENT（它是给标签控件用的），鼠标点击被当成“穿透”，于是拖边框/点 X 都没反应，
    只有不经过命中测试的键盘快捷键能用。这里注册自己的类，其余消息一律交回 DefWindowProc。
    """
    key = int(hwnd) if hwnd else 0
    eng = _EDITOR_OWNERS.get(key)
    if msg == WM_CLOSE:
        if eng is not None:
            eng._editor_on_close(hwnd)  # 先保存配置，再 effEditClose + 销毁窗口
        else:
            _user32.DestroyWindow(hwnd)
        return 0
    if msg == WM_DESTROY:
        _EDITOR_OWNERS.pop(key, None)
        return 0
    if msg == WM_SIZE and eng is not None:
        eng._editor_resize(hwnd)        # 让插件子窗口跟着父窗口缩放
        return 0
    return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)


def register_editor_class(hinst):
    """注册（一次）插件界面窗口类。"""
    global _EDITOR_CLASS_REGISTERED, _EDITOR_PROC
    if _EDITOR_CLASS_REGISTERED:
        return
    _EDITOR_PROC = _WNDPROC(_editor_wndproc)
    wc = WNDCLASSW()
    wc.style = 0x0002 | 0x0020          # CS_HREDRAW | CS_VREDRAW
    wc.lpfnWndProc = ctypes.cast(_EDITOR_PROC, ctypes.c_void_p)
    wc.hInstance = hinst
    wc.hCursor = _user32.LoadCursorW(None, 32512)     # IDC_ARROW
    wc.hbrBackground = ctypes.c_void_p(6)             # COLOR_WINDOW + 1
    wc.lpszClassName = _EDITOR_CLASS
    _user32.RegisterClassW(ctypes.byref(wc))
    _EDITOR_CLASS_REGISTERED = True


def thread_windows(tid):
    """指定线程当前拥有的顶层窗口列表。"""
    if not tid:
        return []
    found = []

    @_GWNDENUMPROC
    def _cb(hwnd, lparam):
        found.append(hwnd)
        return True

    try:
        _user32.EnumThreadWindows(int(tid), _cb, 0)
    except Exception:  # noqa: BLE001
        return []
    return found


def thread_window_count(tid):
    """指定线程当前拥有的顶层窗口数（判断非模态窗口是否还开着）。"""
    return len(thread_windows(tid))


def bring_window_front(hwnd):
    """把窗口提到所有普通窗口前面。

    后台进程直接 SetForegroundWindow 会被前台窗口规则拦住，
    所以先 topmost 闪一下再取消 topmost，窗口就已经在最上层了；
    焦点抢不到也无所谓，至少不会“开在所有窗口后面”。
    """
    if not hwnd or not _user32.IsWindow(hwnd):
        return False
    try:
        _user32.ShowWindow(hwnd, SW_SHOW)
        _user32.SetWindowPos(hwnd, wintypes.HWND(HWND_TOPMOST), 0, 0, 0, 0,
                             SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        _user32.SetWindowPos(hwnd, wintypes.HWND(HWND_NOTOPMOST), 0, 0, 0, 0,
                             SWP_NOMOVE | SWP_NOSIZE)
        _user32.BringWindowToTop(hwnd)
        _user32.SetForegroundWindow(hwnd)
    except Exception:  # noqa: BLE001
        return False
    return True
WS_OVERLAPPEDWINDOW = 0x00CF0000
WS_VISIBLE = 0x10000000
SW_SHOW = 5

# VST 状态块（chunk）落盘目录：相当于 DAW 工程里保存的那块“音源配置”
VST_STATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vst_state")


# --------------------------------------------------------------------------
# IASIO 封装（按虚表索引调用）
# --------------------------------------------------------------------------
class IASIO(object):
    """IASIO COM 对象封装，虚表索引见 iasiodrv.h。"""

    def __init__(self, ptr):
        self._ptr = ctypes.c_void_p(ptr)
        # COM 对象布局：*(void**)obj 才是虚表指针，需要两次解引用：
        #   vtable = *(void***)obj;  method = vtable[index]
        p_obj = ctypes.cast(self._ptr, ctypes.POINTER(ctypes.c_void_p))
        self._vtbl = ctypes.cast(ctypes.c_void_p(p_obj[0]), ctypes.POINTER(ctypes.c_void_p))
        self._fns = {}

    def _call(self, index, restype, argtypes, *args):
        fn = self._fns.get(index)
        if fn is None:
            addr = self._vtbl[index]
            if addr is None:
                raise RuntimeError("IASIO 虚表项 %d 为空" % index)
            if not isinstance(addr, int):  # 个别 ctypes 版本返回 c_void_p 实例
                addr = addr.value
            # 虚表方法的调用约定是 method(this, arg1, ...)，原型第一个参数必须是 this
            fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(addr)
            self._fns[index] = fn
        return fn(self._ptr, *args)

    # IUnknown
    def release(self):
        return self._call(2, wintypes.ULONG, [])

    # 3: ASIOBool init(void *sysHandle)
    def init(self, sys_ref=0):
        return self._call(3, wintypes.LONG, [wintypes.LPVOID], sys_ref)

    # 4: void getDriverName(char *name)
    def get_driver_name(self):
        buf = ctypes.create_string_buffer(32)
        self._call(4, None, [ctypes.c_char_p], buf)
        return buf.value.decode("mbcs", "replace")

    # 5: long getDriverVersion()
    def get_driver_version(self):
        return self._call(5, wintypes.LONG, [])

    # 6: void getErrorMessage(char *string)
    def get_error_message(self):
        buf = ctypes.create_string_buffer(124)
        self._call(6, None, [ctypes.c_char_p], buf)
        return buf.value.decode("mbcs", "replace")

    # 7/8: start / stop
    def start(self):
        return self._call(7, wintypes.LONG, [])

    def stop(self):
        return self._call(8, wintypes.LONG, [])

    # 9: getChannels
    def get_channels(self):
        n_in = wintypes.LONG()
        n_out = wintypes.LONG()
        err = self._call(
            9, wintypes.LONG,
            [ctypes.POINTER(wintypes.LONG), ctypes.POINTER(wintypes.LONG)],
            ctypes.byref(n_in), ctypes.byref(n_out),
        )
        return err, n_in.value, n_out.value

    # 10: getLatencies
    def get_latencies(self):
        li = wintypes.LONG()
        lo = wintypes.LONG()
        err = self._call(
            10, wintypes.LONG,
            [ctypes.POINTER(wintypes.LONG), ctypes.POINTER(wintypes.LONG)],
            ctypes.byref(li), ctypes.byref(lo),
        )
        return err, li.value, lo.value

    # 11: getBufferSize
    def get_buffer_size(self):
        v = (wintypes.LONG(), wintypes.LONG(), wintypes.LONG(), wintypes.LONG())
        err = self._call(
            11, wintypes.LONG,
            [ctypes.POINTER(wintypes.LONG)] * 4,
            ctypes.byref(v[0]), ctypes.byref(v[1]), ctypes.byref(v[2]), ctypes.byref(v[3]),
        )
        return err, [x.value for x in v]

    # 12: canSampleRate
    def can_sample_rate(self, rate):
        return self._call(12, wintypes.LONG, [ctypes.c_double], float(rate))

    # 13: getSampleRate
    def get_sample_rate(self):
        rate = ctypes.c_double()
        err = self._call(13, wintypes.LONG, [ctypes.POINTER(ctypes.c_double)], ctypes.byref(rate))
        return err, rate.value

    # 14: setSampleRate
    def set_sample_rate(self, rate):
        return self._call(14, wintypes.LONG, [ctypes.c_double], float(rate))

    # 17: getSamplePosition
    def get_sample_position(self):
        sp = ASIOSamples()
        ts = ASIOTimeStamp()
        err = self._call(
            17, wintypes.LONG,
            [ctypes.POINTER(ASIOSamples), ctypes.POINTER(ASIOTimeStamp)],
            ctypes.byref(sp), ctypes.byref(ts),
        )
        if err != ASE_OK:
            return None
        return sp.hi * 4294967296 + sp.lo

    # 18: getChannelInfo
    def get_channel_info(self, channel, is_input):
        ci = ASIOChannelInfo()
        ci.channel = channel
        ci.isInput = 1 if is_input else 0
        err = self._call(18, wintypes.LONG, [ctypes.POINTER(ASIOChannelInfo)], ctypes.byref(ci))
        if err != ASE_OK:
            return None
        return ci

    # 19: createBuffers
    def create_buffers(self, infos, num_channels, buffer_size, callbacks):
        return self._call(
            19, wintypes.LONG,
            [ctypes.POINTER(ASIOBufferInfo), wintypes.LONG, wintypes.LONG,
             ctypes.POINTER(ASIOCallbacks)],
            infos, num_channels, buffer_size, callbacks,
        )

    # 20: disposeBuffers
    def dispose_buffers(self):
        return self._call(20, wintypes.LONG, [])

    # 21: controlPanel
    def control_panel(self):
        return self._call(21, wintypes.LONG, [])

    # 23: outputReady
    def output_ready(self):
        return self._call(23, wintypes.LONG, [])


# --------------------------------------------------------------------------
# 设备枚举（与 asiolist.cpp 的 AsioDriverList 构造逻辑一致）
# --------------------------------------------------------------------------
def enumerate_drivers():
    """枚举 HKLM\\SOFTWARE\\ASIO 下的驱动，返回 [{name, clsid, key}, ...]

    遵循进程位数的注册表视图：32 位 Python 看到的是 32 位驱动。
    """
    drivers = []
    if winreg is None:
        return drivers
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\ASIO", 0, winreg.KEY_READ)
    except OSError:
        return drivers
    try:
        i = 0
        while True:
            try:
                subname = winreg.EnumKey(root, i)
            except OSError:
                break
            i += 1
            try:
                sub = winreg.OpenKey(root, subname, 0, winreg.KEY_READ)
            except OSError:
                continue
            try:
                try:
                    desc = winreg.QueryValueEx(sub, "Description")[0]
                except OSError:
                    desc = subname
                try:
                    clsid = winreg.QueryValueEx(sub, "CLSID")[0]
                except OSError:
                    continue
                drivers.append({"name": desc, "clsid": clsid, "key": subname})
            finally:
                winreg.CloseKey(sub)
    finally:
        winreg.CloseKey(root)
    return drivers


def clsid_from_string(s):
    s = s.strip().strip("{}").lower()
    a, b, c, d, e = s.split("-")
    g = GUID()
    g.Data1 = int(a, 16)
    g.Data2 = int(b, 16)
    g.Data3 = int(c, 16)
    g.Data4 = (ctypes.c_byte * 8).from_buffer_copy(bytes.fromhex(d + e))
    return g


# --------------------------------------------------------------------------
# 缓冲采样读写（支持常见 ASIOSampleType）
# --------------------------------------------------------------------------
def read_float(addr, n, sample_type):
    """把驱动缓冲读成 float32 numpy 数组（值域约 [-1, 1)），返回副本。"""
    if not addr or n <= 0:
        return None
    if sample_type == ASIOSTInt16LSB:
        a = np.ctypeslib.as_array(ctypes.cast(addr, ctypes.POINTER(ctypes.c_int16)), (n,))
        return a.astype(np.float32) * (1.0 / 32768.0)
    if sample_type == ASIOSTInt32LSB:
        a = np.ctypeslib.as_array(ctypes.cast(addr, ctypes.POINTER(ctypes.c_int32)), (n,))
        return a.astype(np.float32) * (1.0 / 2147483648.0)
    if sample_type == ASIOSTFloat32LSB:
        a = np.ctypeslib.as_array(ctypes.cast(addr, ctypes.POINTER(ctypes.c_float)), (n,))
        return a.copy()
    if sample_type == ASIOSTFloat64LSB:
        a = np.ctypeslib.as_array(ctypes.cast(addr, ctypes.POINTER(ctypes.c_double)), (n,))
        return a.astype(np.float32)
    if sample_type == ASIOSTInt24LSB:
        raw = ctypes.string_at(addr, n * 3)
        u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n, 3)
        v = (u8[:, 0].astype(np.int32)
             | (u8[:, 1].astype(np.int32) << 8)
             | (u8[:, 2].astype(np.int8).astype(np.int32) << 16))
        return v.astype(np.float32) * (1.0 / 8388608.0)
    if sample_type in _INT32_SHIFT:
        shift, full = _INT32_SHIFT[sample_type]
        a = np.ctypeslib.as_array(ctypes.cast(addr, ctypes.POINTER(ctypes.c_int32)), (n,))
        return (a >> shift).astype(np.float32) * (1.0 / full)
    return None


def _finite_or_zero(data):
    """把 NaN/Inf 换成 0（返回 float32 数组）。

    为什么必须做：np.clip 不会拦住 NaN，`.astype(np.int32)` 遇到 NaN 会
    得到 INT_MIN 这类垃圾值（并抛 RuntimeWarning），写进驱动就是一声爆音；
    NaN 还会顺着环形缓冲污染「复述」的推理输入。
    """
    a = np.asarray(data)
    if a.dtype.kind != "f":
        a = a.astype(np.float32)
    if np.isfinite(a).all():          # 绝大多数 block 走这里，一次 isfinite 开销可忽略
        return a
    return np.nan_to_num(a, copy=True, nan=0.0, posinf=0.0, neginf=0.0)


def _clean_channel(ch, n):
    """插件输出通道 -> (float32[:n], 是否含非法值)。"""
    a = np.asarray(ch, dtype=np.float32)
    if a.size > n:
        a = a[:n]
    if np.isfinite(a).all():
        return a, 0
    return (np.nan_to_num(a, copy=True, nan=0.0, posinf=0.0, neginf=0.0), 1)


def write_float(addr, n, sample_type, data):
    """把 float32 数组写入驱动输出缓冲。"""
    if not addr or n <= 0:
        return
    data = _finite_or_zero(data)
    if sample_type in (ASIOSTFloat32LSB, ASIOSTFloat64LSB):
        if sample_type == ASIOSTFloat32LSB:
            arr = np.ctypeslib.as_array(
                ctypes.cast(addr, ctypes.POINTER(ctypes.c_float)), (n,))
            np.copyto(arr, data.astype(np.float32))
        else:
            arr = np.ctypeslib.as_array(
                ctypes.cast(addr, ctypes.POINTER(ctypes.c_double)), (n,))
            np.copyto(arr, data.astype(np.float64))
        return
    # 定点转换必须在 float64 里做：float32 表示不了 2147483647，
    # 1.0 * 2147483647.0 会被舍入成 2^31（超出 int32），满幅样本就触发
    # "invalid value encountered in cast" 并写进 INT_MIN。
    d64 = np.clip(data, -1.0, 1.0).astype(np.float64)
    if sample_type == ASIOSTInt16LSB:
        arr = np.ctypeslib.as_array(ctypes.cast(addr, ctypes.POINTER(ctypes.c_int16)), (n,))
        np.copyto(arr, (d64 * 32767.0).astype(np.int16))
    elif sample_type == ASIOSTInt32LSB:
        arr = np.ctypeslib.as_array(ctypes.cast(addr, ctypes.POINTER(ctypes.c_int32)), (n,))
        np.copyto(arr, (d64 * 2147483647.0).astype(np.int32))
    elif sample_type == ASIOSTInt24LSB:
        v = (d64 * 8388607.0).astype(np.int32)
        u8 = np.empty((n, 3), dtype=np.uint8)
        u8[:, 0] = v & 0xFF
        u8[:, 1] = (v >> 8) & 0xFF
        u8[:, 2] = (v >> 16) & 0xFF
        ctypes.memmove(addr, u8.tobytes(), n * 3)
    elif sample_type in _INT32_SHIFT:
        shift, full = _INT32_SHIFT[sample_type]
        arr = np.ctypeslib.as_array(ctypes.cast(addr, ctypes.POINTER(ctypes.c_int32)), (n,))
        np.copyto(arr, ((d64 * (full - 1.0)).astype(np.int32) << shift))


def write_wav_16(path, left, right, sample_rate):
    """把两路 float32 存成 16bit PCM WAV（现场取证用：能直接听，也能离线分析）。"""
    n = min(len(left), len(right))
    if n <= 0:
        return False
    data = np.stack([np.clip(np.asarray(left[:n], dtype=np.float32), -1.0, 1.0),
                     np.clip(np.asarray(right[:n], dtype=np.float32), -1.0, 1.0)], axis=1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes((data * 32767.0).astype(np.int16).tobytes())
    return True


def audio_stats(x):
    """电平统计：峰值/RMS/非有限值/削波，用来一眼看出“有没有脏数据”。"""
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return {"samples": 0}
    return {"samples": int(x.size),
            "peak": round(float(np.max(np.abs(x))), 4),
            "rms": round(float(np.sqrt(np.mean(x * x))), 4),
            "nan": int(np.count_nonzero(~np.isfinite(x))),
            "clip": int(np.count_nonzero(np.abs(x) > 1.0))}


# --------------------------------------------------------------------------
# ASIO 引擎（专用线程 + 订阅广播）
# --------------------------------------------------------------------------
# 会改变对外可见状态的命令：执行完立刻推一帧 status 给 SSE 订阅者。
# （vstparam / vstprogram 这类高频且不改变 presentation 的命令不推，避免刷屏）
_STATUS_CMDS = frozenset((
    "open", "close", "start", "stop",
    "vstload", "vstunload", "midiopen", "midiclose", "mixer",
    "panel", "tone", "recstart", "recstop",
))

# 会把音频流停掉的命令：开工前先广播一帧 busy——执行期间电平帧断档是
# 预期，前端看门狗在命令窗口内不把 500ms 心跳误判成断流（弹「连接已
# 断开」）。不含 vstload：加载插件不碰驱动，电平帧照流。
_BUSY_CMDS = frozenset(("open", "close", "stop", "start"))

# SSE 电平帧的最小广播间隔（秒）：约 60Hz。音频块越小（128 样本 ≈ 375 帧/秒）
# 越需要它——前端 rAF 只要 60fps，每块全量 json.dumps + SSE 写盘是纯浪费，
# 还会和音频回调抢 GIL（同进程里音符 POST 的处理、复述推理都被拖慢，
# 表现为"弹奏延迟忽高忽低"）。
_BCAST_MIN_INTERVAL = 1.0 / 60.0


def _elem_max(a, b):
    """逐元素取大（电平区间累积用）。同源列表等长；不等长时按短的截断。"""
    return [x if x >= y else y for x, y in zip(a, b)]


class UIThread(object):
    """专用 UI 线程：STA + Win32 消息循环 + 命令队列。

    为什么需要它：窗口消息只能由创建窗口的线程处理（OS 限制），而 VST2 / Qt 插件
    又要求 effOpen/effEdit* /effClose 与插件实例同线程（Kontakt 是 Qt，跨线程会报
    "installEventFilter: objects in a different thread"）。把插件的整个生命周期
    放到这条线程上，一次性满足两个约束，和 DAW 的线程模型一致。
    """

    def __init__(self, on_idle=None, name="vst-ui"):
        self._q = queue.Queue()
        self._on_idle = on_idle      # 每轮循环调用（泵完消息后），用于 effEditIdle
        self._name = name
        self._thread = None
        self._stop = threading.Event()
        self._ready = threading.Event()

    @property
    def alive(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.alive:
            return
        self._stop.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._main, name=self._name, daemon=True)
        self._thread.start()
        self._ready.wait(3.0)

    def _main(self):
        _ole32.CoInitialize(None)   # STA：插件界面（Qt / COM）要求
        self._ready.set()
        msg = wintypes.MSG()
        try:
            while not self._stop.is_set():
                try:
                    fn, box, ev = self._q.get(timeout=0.01)
                except queue.Empty:
                    fn = None
                if fn is not None:
                    try:
                        box["r"] = fn()
                    except Exception as e:  # noqa: BLE001
                        box["e"] = e
                    finally:
                        ev.set()
                # 消息循环：非阻塞地派发本线程所有窗口的消息
                while _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                    if msg.message == WM_QUIT:
                        self._stop.set()
                        break
                    _user32.TranslateMessage(ctypes.byref(msg))
                    _user32.DispatchMessageW(ctypes.byref(msg))
                if self._on_idle is not None:
                    try:
                        self._on_idle()
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            _ole32.CoUninitialize()

    def call(self, fn, timeout=60.0):
        """在 UI 线程执行 fn 并等结果；UI 线程没起来时退化为本线程直接执行。"""
        if not self.alive or threading.current_thread() is self._thread:
            return fn()          # 已在 UI 线程里就直接跑，避免自己等自己
        box, ev = {}, threading.Event()
        self._q.put((fn, box, ev))
        if not ev.wait(timeout):
            log.warning("UI 线程 %.0fs 无响应（插件界面卡死/Kontakt 正在加载大库？"
                        "执行的是 %s）", timeout, getattr(fn, "__name__", repr(fn)))
            raise RuntimeError("UI 线程无响应")
        if "e" in box:
            raise box["e"]
        return box.get("r")

    def stop(self):
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(2.0)
        self._thread = None


# 事件归属：每个按键事件必须落在某个 port 上（MIDI 通道另外单记）。
#   PORT_USER = 1  MIDI1 用户设备（两个输入槽都归它，页面上让用户选）
#   PORT_WEB  = 2  MIDI2 WebUI（HTML 页面弹奏）
#   PORT_ECHO = 3  MIDI3 PianoModel（复述模型回弹）
# 归属在事件入账时就定死，页面/评估都直接用，不靠上游猜。
# 放在模块级：方法体里是裸名引用，类属性在方法里解析不到。
PORT_USER, PORT_WEB, PORT_ECHO = 1, 2, 3
PORT_NAMES = {PORT_USER: "MIDI1", PORT_WEB: "MIDI2", PORT_ECHO: "MIDI3"}

# VST 槽位：0=USER（用户弹奏：页面 + MIDI 键盘），1=MODEL（复述回弹专用）。
# 两槽各自持一个插件实例，回调里混音后写驱动；port→槽映射见 _slot_for_port。
SLOT_USER, SLOT_MODEL = 0, 1
SLOT_NAMES = {SLOT_USER: "USER", SLOT_MODEL: "MODEL"}


class AsioEngine(object):
    # 活动音记账的兜底上限：真弹不到这个数，超了说明 note off 丢了
    MAX_TRACKED_NOTES = 64

    def __init__(self, max_channels=32):
        self.max_channels = max_channels
        self._thread = None
        self._cmd_q = queue.Queue()
        self._stop_evt = threading.Event()
        self._busy_cmd = ""       # 引擎线程正在执行的命令（_post 超时日志指认卡点）

        self.state = "closed"  # closed / open / running
        self.driver = None
        self.num_in = 0
        self.num_out = 0
        self.driver_info = {}
        self.input_names = []
        self.output_names = []
        self.buffer_size = 0
        self.sample_rate = 48000.0
        self.buf_list = []       # createBuffers 之后的通道缓冲信息
        self.last_error = ""
        self._test_tone = False
        self._tone_phase = 0.0
        self._post_output = False
        # 启动/切换后的前几个 block 不送插件（mains on 的瞬态很容易是一声爆音）
        self._prime_blocks = 0
        # 驱动侧报告参数变化（采样率变化 / kAsioResetRequest 即控制面板改了
        # 缓冲大小）时置位：回调在驱动线程，不能在那里碰插件与缓冲，
        # 只能打标记，由 engine 线程按 ASIO/VST 各自的规定顺序重配。
        self._reconfig_pending = False
        self._reconfig_at = 0.0     # 上次重配时刻（限流：驱动可能反复发 reset 请求）
        # 回调速率诊断：正常情况下 blocks_per_sec ≈ sample_rate / buffer_size。
        # 若接近两倍，说明驱动把 bufferSwitch 和 bufferSwitchTimeInfo 都调了，
        # 插件每块被推进两次 —— 听感就是“音高对但内容被压缩/抢拍”。
        self.blocks_per_sec = 0.0
        self._blk_count = 0
        self._blk_win = time.monotonic()
        # 回调健康度：ctypes 回调里的异常会被吞进 stderr，驱动则一直循环播放
        # 缓冲里的旧数据（~buffer_rate 的嗡嗡声）。这里记下来，能从接口直接看到。
        self._cb_entries = 0
        self._cb_ok = 0
        self._audio_errors = 0
        self._last_audio_error = ""
        # 插件/输入里的 NaN/Inf 次数（清零处理，避免写进驱动变成爆音）
        self._nonfinite = 0
        # 现场取证：/api/probe 期间，把“插件渲染出来的”和“最终写进驱动的”各录一份
        self._probe = None
        # 训练数据采集器（二阶段数据合成入口，前置版）：监听输入 RMS 触发录制
        self.recorder = None
        # 复述（echo）用：滚动保存最近 N 秒的「插件输出」单声道波形，
        # 以及最近按过的音（含采样位置），供模型推理和 gap 对比
        self._echo_cap = int(max(5.0, 30.0) * 48000)
        self._echo_ring = np.zeros(self._echo_cap, dtype=np.float32)
        self._echo_pos = 0            # 环形写指针
        self._echo_samples = 0        # 累计写入样本数（时间基准）
        # 样本号 -> 墙钟的锚点：每次 start 用当前累计样本重新对齐（stop 期间
        # 计数不动、映射冻结；重启后按新锚点续上）。None = 还没启动过。
        # 注意：这个映射只供"样本 <-> 墙钟"的粗换算（复述取音频用）。卷轴/MIDI
        # 时间线的音符时刻**不用它**——设备实际采样率与标称值有偏差时样本时钟
        # 会相对墙钟线性漂移（见 _log_note 的 tw）。
        self._echo_t0 = None
        self._start_wall = None               # 本次 start 的墙钟锚（_log_note 用）
        self._echo_sr = None
        self._pc0 = None                   # start 时的 perf_counter（tw 的锚）
        self._note_log = deque(maxlen=4096)   # (sample_pos, note, on, velocity, port, channel, seq, t_wall)
        self._log_seq = 0                     # 记账序号（严格单调，增量游标用它）
        self._log_unsent = []                 # 已记账、还没随电平帧播出去的事件（SSE 推）
        self._bcast_at = 0.0                  # 上次电平帧广播时刻（节流，约 60Hz）
        self._bcast_accum = None              # 区间累积的电平（取 max，不漏峰值）
        # 复述播放期间置 True：回写音频写静音（时间基照常推进），防止模型把
        # 自己上轮回弹的声音当输入再转写，auto 模式下形成回声反馈
        self._echo_mute = False
        self._rec_blk_peak = 0.0   # 最近一块取音总线（Ducker 后）的峰值，喂前端 REC 竖表

        # VST 插件（双槽位）：在音频回调（bufferSwitch）内各自处理再混音。
        #   槽 0 = USER：用户弹奏（WebUI + MIDI 键盘，port USER/WEB）
        #   槽 1 = MODEL：复述回弹（port ECHO）专用，两路声音互不打架
        self.vsts = {SLOT_USER: None, SLOT_MODEL: None}
        self.vst_infos = {SLOT_USER: {}, SLOT_MODEL: {}}
        self._active_notes = set()   # (port, channel, note) 尚未收到 note off 的音
        # 混音台：每槽增益/静音 + 复述取音口径（转写/采集吃哪路，pre-gain）。
        # echo_duck = 闪避（ducking）：模型回弹播放期间压制取音总线（防回声反馈）。
        # 默认关（放开）——模型回弹默认不进取音总线（model_send[1]=False），
        # 压制反而会把用户跟着弹的音一起吃掉；MODEL 槽开 send 后才有反馈风险。
        # model_send = 各槽是否喂模型输入（send，per-slot，与 mutes 互相独立）：
        # 默认 [True, False] = 模型只听 USER 轨（与旧 echo_src="user" 等价）
        # 走命令队列改（"mixer" 命令），回调里逐块只读
        self._mixer = {"gains": [1.0, 1.0], "mutes": [False, False],
                       "echo_src": "user", "echo_duck": False, "master": 1.0,
                       "master_mute": False, "model_send": [True, False]}
        # MIDI 输入设备（winmm，见 midi_input.py）：两个独立槽位，可同时各接一路
        self.midis = {}       # slot -> MidiInput
        self.midi_info = {}   # slot -> {"index": int, "name": str}
        # 是否创建输入缓冲（采集）。钢琴页只做输出，置 False
        self.capture_inputs = True
        # MIDI 接入不经过引擎命令队列（winmm 线程安全，可与 ASIO 连接并行）
        self._midi_lock = threading.Lock()
        # 插件实例锁：保护“音频回调调用 process”与“引擎线程 effClose 销毁”互斥。
        # 不加锁的话，卸载时 effClose 会与回调里的 process 撞车（use-after-free）。
        # 用 RLock：销毁流程内部会再次进入同一线程的 note 路径。
        self._vst_lock = threading.RLock()

        self.callbacks = ASIOCallbacks()
        self._cb_refs = []       # 防止 CFUNCTYPE 回调被 GC

        self._subs = []
        self._subs_lock = threading.Lock()
        self._idle_timer = None  # 所有浏览器端断开后的自动释放定时器
        # None = 引擎不自作主张关闭：生命周期交给会话层（sessions.SessionStore），
        # 会话 TTL 到期或显式关闭时才释放，短时断线（刷新）可复用同一会话。
        self.idle_timeout = None

        # 控制面板线程（STA + 消息泵），见 _do_panel
        self._panel_thread = None
        self._panel_tid = None

        # 插件界面窗口：建在 UI 线程上（见 UIThread），_editor_tick 在那边维护。
        # 每槽一个窗口；_editor_slots 反查 hwnd->slot（窗口过程按它分派）
        self._editor_hwnds = {SLOT_USER: None, SLOT_MODEL: None}
        self._editor_slots = {}       # hwnd -> slot
        self._editor_last_idle = 0.0
        # 音源配置（chunk）自动保存：插件通过 audioMasterAutomate 报“脏”，
        # 安静 2 秒后落盘；关窗口/卸载/退出时再补一次（按槽各记各的）
        self._vst_saved_at = {SLOT_USER: 0.0, SLOT_MODEL: 0.0}
        self._vst_autosave_try = {SLOT_USER: 0.0, SLOT_MODEL: 0.0}
        # 插件通过 audioMasterSizeWindow 请求的编辑器尺寸（由 UI 线程应用）
        self._editor_req_size = (0, 0)
        # 插件生命周期（load/effOpen/effEdit*/effClose）全部在 UI 线程执行
        self._ui = UIThread(on_idle=self._editor_tick, name="vst-ui")

    # ---------------- 线程 ----------------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._ui.start()          # 先起 UI 线程：插件的 open/editor 都靠它
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._thread_main, name="asio-engine", daemon=True)
        self._thread.start()

    def stop_ui(self):
        """进程退出前调：先关插件界面，再停 UI 线程。"""
        try:
            self._ui.call(self._close_vst_editor)
        except Exception:  # noqa: BLE001
            pass
        self._ui.stop()

    def _ui_call(self, fn, timeout=60.0):
        """把插件相关调用投递到 UI 线程（没有 UI 线程时本线程执行，便于单测）。"""
        ui = getattr(self, "_ui", None)
        if ui is None:
            return fn()
        return ui.call(fn, timeout=timeout)

    def _editor_tick(self):
        """UI 线程每轮调用：用户关窗口 -> 存配置 + effEditClose；否则定时 effEditIdle。

        两个槽各查各的窗口/实例；同一线程上开两个插件界面没有问题
        （窗口必须归创建它的线程管，UIThread 正是为此存在）。
        """
        now = time.time()
        idle_due = now - getattr(self, "_editor_last_idle", 0.0) >= 0.05
        for slot in (SLOT_USER, SLOT_MODEL):
            hwnd = self._editor_hwnds.get(slot)
            v = self.vsts.get(slot)
            if hwnd and not _user32.IsWindow(hwnd):
                # 用户点了标题栏的 X：窗口已销毁，先落盘再通知插件收尾
                self._editor_hwnds[slot] = None
                self._editor_slots.pop(int(hwnd), None)
                if v is not None and getattr(v, "dirty_at", 0.0) > self._vst_saved_at[slot]:
                    try:
                        self.save_vst_state(slot)
                    except Exception:  # noqa: BLE001
                        pass
                if v is not None and getattr(v, "editor_opened", False):
                    try:
                        v.editor_close()
                    except Exception:  # noqa: BLE001
                        pass
                continue
            if not hwnd:
                continue
            v = self.vsts.get(slot)
            # 插件请求过新尺寸：把窗口调到刚好装下编辑器（不留空白）
            req = getattr(self, "_editor_req_size", (0, 0))
            if req[0] > 0 and req[1] > 0:
                self._editor_req_size = (0, 0)
                self._apply_editor_size(hwnd, req[0], req[1])
            # 自动保存：插件报过“我变了”，且已安静 2 秒 -> 落盘（相当于 DAW 的自动保存）
            if v is not None:
                dirty_at = getattr(v, "dirty_at", 0.0)
                if (dirty_at > self._vst_saved_at[slot]
                        and time.time() - dirty_at > 2.0
                        and time.time() - self._vst_autosave_try[slot] > 5.0):
                    self._vst_autosave_try[slot] = time.time()
                    try:
                        self.save_vst_state(slot)
                    except Exception:  # noqa: BLE001
                        pass
            if idle_due and v is not None:
                try:
                    v.editor_idle()   # Kontakt 靠它刷新画面
                except Exception:  # noqa: BLE001
                    pass
        if idle_due:
            self._editor_last_idle = now

    def _editor_on_close(self, hwnd):
        """WM_CLOSE（用户点 X）：落盘配置 -> effEditClose -> 销毁窗口。"""
        slot = self._editor_slots.get(int(hwnd or 0), SLOT_USER)
        v = self.vsts.get(slot)
        if v is not None and getattr(v, "dirty_at", 0.0) > self._vst_saved_at[slot]:
            try:
                self.save_vst_state(slot)
            except Exception:  # noqa: BLE001
                pass
        if v is not None and getattr(v, "editor_opened", False):
            try:
                v.editor_close()
            except Exception:  # noqa: BLE001
                pass
        self._editor_hwnds[slot] = None
        self._editor_slots.pop(int(hwnd or 0), None)
        if hwnd and _user32.IsWindow(hwnd):
            try:
                _user32.DestroyWindow(hwnd)
            except Exception:  # noqa: BLE001
                pass

    def _editor_resize(self, hwnd):
        """WM_SIZE：把插件子窗口拉伸到父窗口 client 区域。"""
        if not hwnd:
            return
        rc = wintypes.RECT()
        if not _user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return
        child = _user32.GetWindow(hwnd, GW_CHILD)
        if child:
            try:
                _user32.SetWindowPos(child, None, 0, 0, rc.right, rc.bottom,
                                     SWP_NOZORDER | SWP_NOACTIVATE)
            except Exception:  # noqa: BLE001
                pass

    def _on_plugin_size(self, w, h):
        """插件要求改尺寸（audioMasterSizeWindow）——可能来自任意线程，只记录。"""
        self._editor_req_size = (int(w), int(h))

    def _apply_editor_size(self, hwnd, w, h):
        """把窗口客户区精确调到插件要的尺寸（不多渲染空白）。"""
        if not hwnd or w <= 0 or h <= 0:
            return
        ww, wh = window_size_for_client(w, h)
        try:
            _user32.SetWindowPos(hwnd, None, 0, 0, ww, wh,
                                 SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE)
        except Exception:  # noqa: BLE001
            pass

    def _thread_main(self):
        _ole32.CoInitialize(None)  # ASIO 宿主通常需要 STA
        while not self._stop_evt.is_set():
            try:
                name, args, reply = self._cmd_q.get(timeout=0.05)
            except queue.Empty:
                # 驱动侧发起的参数变化：在本线程按标准顺序重配（回调里做不了）
                if self._reconfig_pending:
                    self._reconfig_pending = False
                    # 只有参数真的变了才重建：部分驱动（如 Generic Low Latency
                    # ASIO）会反复发 kAsioResetRequest，无条件重建会让音频流
                    # 反复 stop/start —— 听感是断续/咕噜，严重时干脆没声。
                    if (self._driver_params_changed()
                            and time.monotonic() - self._reconfig_at > 1.5):
                        self._reconfig_at = time.monotonic()
                        self._announce_busy("reconfig")   # 重配同样 stop/start 流
                        try:
                            self._reconfigure_output()
                        except Exception as e:  # noqa: BLE001
                            self.last_error = "重配失败: %s: %s" % (type(e).__name__, e)
                        try:
                            self.push_status()
                        except Exception:  # noqa: BLE001
                            pass
                continue
            try:
                handler = getattr(self, "_do_" + name)
                if name in _BUSY_CMDS:
                    self._announce_busy(name)  # 执行期间电平帧停：先给前端打个招呼
                self._busy_cmd = name          # 供 _post 超时日志指认卡在哪条命令
                reply["result"] = handler(args)
            except Exception as e:  # noqa: BLE001
                log.exception("引擎命令 %s 执行异常", name)
                reply["result"] = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
            finally:
                self._busy_cmd = ""
                reply["event"].set()
            # 状态推送：所有状态变更都发生在本线程，执行完顺手推一帧
            if name in _STATUS_CMDS:
                try:
                    self.push_status()
                except Exception:  # noqa: BLE001
                    pass
        _ole32.CoUninitialize()

    def _post(self, name, args=None, timeout=20.0):
        reply = {"event": threading.Event(), "result": None}
        self._cmd_q.put((name, args or {}, reply))
        if not reply["event"].wait(timeout):
            # 引擎线程还卡在上一个 handler 里（ASIO 驱动 / VST UI 线程调用
            # 本身无超时）：这条命令排不上队，之后的命令也会一个个同样超时。
            # 必须落盘留痕，否则用户只看到"切驱动没反应"，无从定位。
            log.warning("引擎命令 %s 等待 %.0fs 超时（引擎线程正忙于: %s）",
                        name, timeout, self._busy_cmd or "空闲/未知")
            return {"ok": False, "error": "engine 超时"}
        result = reply["result"]
        return result if isinstance(result, dict) else {"ok": bool(result)}

    # ---------------- 对外 API（线程安全） ----------------
    def open(self, index):
        return self._post("open", {"index": index})

    def close(self):
        return self._post("close")

    def start_stream(self, capture=True):
        return self._post("start", {"capture": bool(capture)})

    def stop_stream(self):
        return self._post("stop")

    def control_panel(self):
        return self._post("panel")

    def set_test_tone(self, enable):
        return self._post("tone", {"enable": bool(enable)})

    def probe(self, seconds=2.0):
        """现场取证：录“插件输出”与“写进驱动的数据”各一份 WAV（见 _do_probe）。"""
        return self._post("probe", {"seconds": float(seconds)},
                          timeout=float(seconds) + 15.0)

    # ---------------- 训练数据采集（二阶段数据合成入口） ----------------
    def rec_start(self, threshold=0.02, seconds=5.0, out_dir=None):
        """监听输入 RMS，超过阈值自动录 N 秒；同时落 out.wav / out_with_env.wav /
        events.jsonl（见 recorder.SessionRecorder 与 _do_recstart）。"""
        return self._post("recstart", {"threshold": float(threshold),
                                       "seconds": float(seconds),
                                       "out_dir": out_dir})

    def rec_stop(self):
        return self._post("recstop", {})

    def recorder_state(self):
        if self.recorder is None:
            return {"armed": False, "state": "off"}
        return self.recorder.state_info()

    # ---------------- VST / 钢琴 ----------------
    # 说明：vst_load / vst_unload 走引擎命令队列（与 ASIO open/start 同线程串行）。
    # 曾改为“在 HTTP 线程直接加载”以与 ASIO 连接并行，实测会与时序竞争导致
    # CoCreateInstance 返回 0x800401F0（CO_E_NOTINITIALIZED）——Windows 层的
    # COM/DLL 初始化竞态，依赖反转治不了，只能串行或重试。故改回串行。
    def vst_load(self, path, slot=SLOT_USER):
        return self._post("vstload", {"path": path, "slot": int(slot)})

    def vst_unload(self, slot=SLOT_USER):
        return self._post("vstunload", {"slot": int(slot)})

    def vst_set_program(self, index, slot=SLOT_USER):
        return self._post("vstprogram", {"index": index, "slot": int(slot)})

    def vst_set_param(self, index, value, slot=SLOT_USER):
        return self._post("vstparam", {"index": index, "value": value,
                                       "slot": int(slot)})

    def vst_editor(self, slot=SLOT_USER):
        """打开/关闭插件界面（Kontakt 必须先在里面加载音色库）。"""
        return self._post("vstpanel", {"slot": int(slot)})

    def vst_save_state(self, slot=SLOT_USER):
        """手动保存音源配置（等价于 DAW 的“保存工程”）。"""
        return self._post("vstsave", {"slot": int(slot)})

    def set_mixer(self, gains=None, mutes=None, echo_src=None, echo_duck=None,
                  master=None, master_mute=None, model_send=None):
        """混音台：每槽增益/静音 + 复述取音口径 + 闪避开关 + MASTER 全局推子/静音
        + 各槽 send（喂模型输入）。走命令队列，改完推状态帧。"""
        args = {}
        if gains is not None:
            args["gains"] = list(gains)
        if mutes is not None:
            args["mutes"] = list(mutes)
        if echo_src is not None:
            args["echo_src"] = echo_src
        if echo_duck is not None:
            args["echo_duck"] = bool(echo_duck)
        if master is not None:
            args["master"] = master
        if master_mute is not None:
            args["master_mute"] = bool(master_mute)
        if model_send is not None:
            args["model_send"] = list(model_send)
        return self._post("mixer", args)

    # ---------------- 音源配置（chunk）落盘 ----------------
    def _vst_state_file(self, path=None, slot=SLOT_USER):
        """每个（槽位, 插件）一个状态文件：vst_state/s<槽>-<插件名>-<路径哈希>.bin。

        槽位进文件名：两个槽加载同一个插件（如都开 Pianoteq）时各存各的
        音色配置，不会互相覆盖。
        """
        path = path or (self.vst_infos.get(slot) or {}).get("path") or ""
        if not path:
            return None
        base = "".join(c if (c.isalnum() or c in "._-") else "_"
                       for c in os.path.basename(path))[:40]
        digest = hashlib.sha1(path.lower().encode("utf-8", "replace")).hexdigest()[:12]
        return os.path.join(VST_STATE_DIR, "s%d-%s-%s.bin" % (slot, base, digest))

    def _store_chunk(self, v, target=None, lock=True, slot=SLOT_USER):
        """把插件状态块写盘（Kontakt 的库/乐器/输出映射都在里面）。

        lock=False 用于“实例已经从槽位摘掉/尚未发布”的场景：此时音频回调和
        按键都碰不到它，没必要再抢音频锁（抢了只会让加载/卸载期间的输入卡住）。
        """
        target = target or self._vst_state_file(slot=slot)
        if v is None or not target:
            return {"ok": False, "error": "没有插件路径"}
        try:
            if lock:
                with self._vst_lock:
                    data = v.get_chunk()
            else:
                data = v.get_chunk()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": "取状态失败: %s: %s" % (type(e).__name__, e)}
        if not data:
            return {"ok": False, "error": "插件没有返回状态块"}
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            tmp = target + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, target)   # 原子替换：写一半崩了也不会毁掉旧状态
        except OSError as e:
            return {"ok": False, "error": "写状态文件失败: %s" % e}
        self._vst_saved_at[slot] = time.time()
        return {"ok": True, "file": target, "bytes": len(data)}

    def save_vst_state(self, slot=SLOT_USER):
        return self._store_chunk(self.vsts.get(slot), lock=True, slot=slot)

    def _restore_vst_state(self, v, slot=SLOT_USER):
        """加载插件后把上次保存的状态块塞回去（等价于 DAW 打开工程时的 effSetChunk）。

        在实例发布之前调用，所以不需要持音频锁。
        """
        target = self._vst_state_file(slot=slot)
        if not target or not os.path.exists(target):
            return {"ok": False, "reason": "无保存的状态"}
        try:
            with open(target, "rb") as f:
                data = f.read()
        except OSError as e:
            return {"ok": False, "error": str(e)}
        try:
            ok = v.set_chunk(data)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": "恢复失败: %s: %s" % (type(e).__name__, e)}
        return {"ok": bool(ok), "bytes": len(data)}

    def _destroy_vst(self, slot=SLOT_USER):
        """销毁指定槽的插件：存状态块 -> 关编辑器 -> 放音 -> mains off -> effClose。

        只清本槽的挂音（按 port 反查槽位），另一槽的声音不受影响。
        实测结论（probe_reinstantiate.py，Kontakt 8 Portable x64）：
          * 每个创建过的实例都必须 effClose，漏一个进程退出时就 0xC0000005 访问冲突；
          * "启动过 -> 卸载 -> 再实例化" 完全正常（3/3 成功），无需驻留缓存；
          * 曾经猜测的"再实例化必崩"是并发竞态造成的误判，已由串行化修复。
        """
        # 编辑器窗口和它引用的实例都必须先收尾（顺序：effEditClose -> effClose）
        self._close_vst_editor(slot)
        with self._vst_lock:   # 等音频回调里正在进行的 process() 退出
            v = self.vsts.get(slot)
            self.vsts[slot] = None
            # 实例即将 effClose：挂着的声音随之中断。先按各音自己的 port 补
            # off 记账再清掉本槽的活动音——静默清账的话页面拿不到 off，卷轴上会
            # 留下无结尾的音（刷新后新页面重载音源、引擎关闭都走这里）
            for port, ch, note in list(self._active_notes):
                if self._slot_for_port(port) == slot:
                    self._log_note(self._echo_samples, note, False, 0, port, ch)
            self._active_notes = {k for k in self._active_notes
                                  if self._slot_for_port(k[0]) != slot}
        target = self._vst_state_file(slot=slot)   # vst_info 清空之前先把路径算好
        if v is not None:
            # 相当于 DAW 保存工程：把当前音源配置存下来，下次加载自动恢复。
            # 实例已摘除（谁都碰不到），所以不用持锁，effClose/写盘慢也不影响音频与按键。
            try:
                self._store_chunk(v, target, lock=False, slot=slot)
            except Exception:  # noqa: BLE001
                pass
            try:
                v.all_notes_off(0)
            except Exception:  # noqa: BLE001
                pass
            try:
                v.unload()
            except Exception:  # noqa: BLE001
                pass
        self.vst_infos[slot] = {}

    @staticmethod
    def _slot_for_port(port):
        """音符去哪个 VST 槽：模型回弹（PORT_ECHO）走 MODEL 槽，
        用户弹奏（WebUI/MIDI 键盘）走 USER 槽——两路互不打架。"""
        return SLOT_MODEL if port == PORT_ECHO else SLOT_USER

    def _destroy_all_vst(self):
        """两个槽的插件全部卸载（引擎关闭/驱动丢弃时）。"""
        self._destroy_vst(SLOT_USER)
        self._destroy_vst(SLOT_MODEL)

    def _log_note(self, sp, note, on, vel, port, ch):
        """按键日志记账（调用方必须持有 self._vst_lock）。

        seq 严格单调：页面的增量游标用它。不能用样本位游标——同一音频块里的
        多个事件样本位相同（和弦齐奏、快速反复时 on/off 会落进同一个块），
        按样本位取 "> since" 会把同块的后几个事件永久漏掉（note_off 成片丢）。
        """
        self._log_seq += 1
        # 墙钟时刻 tw（卷轴/MIDI 时间线唯一的时间基准）：
        #   * perf_counter 是平滑的单调钟（µs 级），以 start 时捕获的
        #     (系统时钟, perf_counter) 为锚换算回墙钟，与浏览器 Date.now()
        #     同一把尺子——音符在卷轴上不漂移；
        #   * 绝不能用 t0 + sp/sr 推导：sp 按设备实际时钟走，sr 是标称值，
        #     两者有偏差时误差随运行时间线性累积（音符起点逐渐向左漂，
        #     USB 声卡/外接时钟/面板改率都会触发）；
        #   * sp 仍按样本记账，供复述取音频与 gap 对齐用（那边要的是样本精度）。
        if self._start_wall is not None:
            # 墙钟锚 = 本次 start 的 time.time()：tw ≈ 当前墙钟（平滑单调，
            # 见 _do_start）。以前误用 _echo_t0（样本时间轴原点，含累计样本
            # 时长）当锚——切驱动重启流后 tw 恒定落后墙钟（差=echo_samples/sr，
            # 实测 40s），页面把所有音符判陈旧丢弃，卷轴永久不渲染
            tw = self._start_wall + (time.perf_counter() - self._pc0)
        else:
            tw = time.time()          # 还没启动过：退化到系统时钟
        ev = (int(sp), int(note), bool(on), int(vel),
              int(port), int(ch) & 0x0F, int(self._log_seq), round(float(tw), 4))
        self._note_log.append(ev)
        self._log_unsent.append(ev)

    def note_on(self, note, velocity=100, channel=0, port=PORT_WEB):
        """线程安全：MIDI 直接入队，由音频回调统一发给插件（弹奏延迟最低）。

        port 标定事件归属（见类常量）：默认 PORT_WEB = WebUI 页面弹奏；
        复述回弹传 PORT_ECHO（不计入 gap 的 ground truth）。
        音符同时按 port 路由到对应 VST 槽（用户→USER，模型→MODEL）。
        """
        with self._vst_lock:   # 与 _destroy_vst 的 effClose 互斥
            slot = self._slot_for_port(port)
            v = self.vsts.get(slot)
            if v is None:
                log.info("note_on 拒绝 note=%d：尚未加载 VST（%s 槽）",
                         note, SLOT_NAMES[slot])
                return {"ok": False,
                        "error": "尚未加载 VST 插件（%s 槽）" % SLOT_NAMES[slot]}
            # 音频链路没就绪（正在连接/切换/启动）时不入队：
            # 这些事件会在恢复后的第一块里一次性弹出，听感就是一串爆音
            if self.state != "running" or not v.running:
                # 拒掉的音不进按键日志（页面卷轴无从显示）——留一条 INFO
                # 便于对照"卷轴空白"时刻定位是流没起来而不是推送丢了
                log.info("note_on 拒绝 note=%d：音频未就绪（state=%s vst_running=%s）",
                         note, self.state, v.running)
                return {"ok": False, "error": "音频未就绪"}
            v.note_on(note, velocity, channel)
            self._track_note_on(v, channel, note, port)
            self._log_note(self._echo_samples, note, True, velocity, port, channel)
        return {"ok": True}

    def _track_note_on(self, v, channel, note, port=PORT_WEB):
        """记录活动音（页面高亮用），并对“off 丢失”造成的堆积兜底。

        正常情况下集合里只有正按着的几个音；一旦超过 MAX_TRACKED_NOTES，
        说明 note off 丢了（键盘半路拔掉 / 驱动停顿 / 上游没发 off）。
        这时直接 all notes off 并清空，别让高亮和插件里一直挂着几十个音。
        键含 port：不同来路的同一个 (channel, note) 是各自独立的音——
        WebUI 按着 C4 时 MIDI 设备再弹 C4，不该互相抵消。
        兜底只清本槽（port 反查）的音，另一槽的声音不动。
        """
        self._active_notes.add((int(port), channel & 0x0F, note & 0x7F))
        if len(self._active_notes) <= self.MAX_TRACKED_NOTES:
            return
        if v is not None:
            try:
                v.all_notes_off(0)
            except Exception:  # noqa: BLE001
                pass
        slot = self._slot_for_port(port)
        self._active_notes = {k for k in self._active_notes
                              if self._slot_for_port(k[0]) != slot}

    def note_off(self, note, channel=0, port=PORT_WEB):
        with self._vst_lock:
            v = self.vsts.get(self._slot_for_port(port))
            if v is None:
                return {"ok": False, "error": "尚未加载 VST 插件"}
            v.note_off(note, channel)
            self._active_notes.discard((int(port), channel & 0x0F, note & 0x7F))
            self._log_note(self._echo_samples, note, False, 0, port, channel)
        return {"ok": True}

    # ---------------- 复述（echo）：滚动音频 + 按键日志 ----------------
    def _echo_push(self, x):
        """音频回调里调用：把这一块的插件输出写进环形缓冲（必须不抛异常）。"""
        x = np.asarray(x, dtype=np.float32).ravel()
        k = int(x.size)
        if k <= 0:
            return
        if k > self._echo_cap:
            x = x[-self._echo_cap:]
            k = x.size
        if self._echo_mute and self._mixer.get("echo_duck"):
            # 复述播放中且混音台开了闪避：写静音但保持 _echo_samples 时间基连续。
            # 闪避关（默认放开）时模型播放照常进取音总线——echo_src=user 下没有
            # 反馈问题；mix/model 口径下用户得自己权衡（开了就压，防止自激）
            x = np.zeros(k, dtype=np.float32)
        # REC 母线本块峰值（Ducker 之后）——前端 REC 竖表画的就是
        # "模型实际收到"的信号：被压时这里就是 0，表落底
        self._rec_blk_peak = float(np.max(np.abs(x)))
        p = self._echo_pos
        end = p + k
        if end <= self._echo_cap:
            self._echo_ring[p:end] = x
        else:
            first = self._echo_cap - p
            self._echo_ring[p:] = x[:first]
            self._echo_ring[:k - first] = x[first:]
        self._echo_pos = end % self._echo_cap
        self._echo_samples += k

    def set_echo_mute(self, on):
        """复述播放期间的闪避标记（播放线程成对调用）。

        只是个标记：真正压不压制取音总线由混音台的 echo_duck 决定
        （见 _echo_push），默认放开。
        """
        self._echo_mute = bool(on)

    def echo_audio(self, seconds=6.0, end_ago=0.0):
        """取 [now-end_ago-seconds, now-end_ago) 的插件输出（单声道 float32）
        + 该段起始的绝对样本号。

        end_ago: 窗口末尾距「现在」多少秒。0 = 最近 seconds 秒（旧行为）。
          前端在监听窗冻结的那一刻就知道「这一句真正是哪一段」，把冻结偏移
          提交上来，后端按它回溯取音频——否则前后端各按自己的窗取，句边界
          对不上（页面显示「本句未复述」而模型其实复述了别的段）。
        """
        sr = int(self.sample_rate or 48000)
        n = int(max(0.5, float(seconds)) * sr)
        n = min(n, int(self._echo_cap))
        pos = int(self._echo_pos)
        # 回溯量不能越过环形缓冲的总长（留出窗口本身的长度）
        back = int(max(0.0, float(end_ago)) * sr)
        back = min(back, max(0, int(self._echo_cap) - n))
        pos = (pos - back) % self._echo_cap
        start = (pos - n) % self._echo_cap
        if start < pos:
            data = self._echo_ring[start:pos].copy()
        else:
            data = np.concatenate([self._echo_ring[start:],
                                   self._echo_ring[:pos]])
        s0 = int(self._echo_samples) - back - int(data.size)
        return data, s0, sr

    def echo_notes(self, s0, s1, ports=(PORT_USER, PORT_WEB)):
        """取 [s0, s1) 区间内的按键事件（默认只要用户弹的：MIDI1 + WebUI，
        不含 MIDI3 模型回弹——复述的 ground truth 不能把模型自己弹的算进去）。"""
        out = []
        for sp, note, on, vel, port, ch, _seq, _tw in list(self._note_log):
            if port not in ports or sp < s0 or sp >= s1:
                continue
            out.append({"sample": int(sp - s0), "note": int(note),
                        "on": bool(on), "velocity": int(vel),
                        "port": int(port), "channel": int(ch)})
        out.sort(key=lambda e: e["sample"])
        return out

    def note_log_events(self, since_seq=0, seconds=10.0):
        """按键日志增量（页面的 MIDI 时间线用）。

        游标是 seq（记账序号，严格单调）而不是样本位：同一音频块内的多个事件
        样本位相同（和弦齐奏、快速反复时 on/off 落进同一个块），按样本位取
        "> since" 会把同块的后几个事件永久漏掉——note_off 成片丢就是这么来的。
        时间窗与时刻都用记账时记下的墙钟 tw（平滑、与浏览器 Date.now() 同一
        把尺子，不随设备采样率偏差漂移，见 _log_note）。
        返回 (events, max_seq)：max_seq 是本次快照的最大序号，下次带它来。
        """
        t0 = self._echo_t0
        # 与记账同一把锁：快照与 max_seq 严格一致（不会漏也不会重）
        with self._vst_lock:
            snap = list(self._note_log)
            mx = int(self._log_seq)
        if t0 is None:
            return [], mx
        cutoff = time.time() - float(seconds)
        out = []
        for sp, note, on, vel, port, ch, seq, tw in snap:
            if seq <= int(since_seq) or tw < cutoff:
                continue
            out.append({"t": tw, "note": int(note),
                        "on": bool(on), "velocity": int(vel),
                        "port": int(port), "channel": int(ch),
                        "seq": int(seq)})
        return out, mx

    def all_notes_off(self, channel=0):
        with self._vst_lock:
            if not any(self.vsts.values()):
                return {"ok": False, "error": "尚未加载 VST 插件"}
            for v in self.vsts.values():
                if v is None:
                    continue
                try:
                    v.all_notes_off(channel)
                except Exception:  # noqa: BLE001
                    pass
            # 这些音确实被止了：按各音自己的 port 补 off 记账。静默清账的话
            # 页面（/api/notes/off、复述 panic、会话回收都走这里）拿不到 off，
            # 卷轴上会留下无结尾的音（前端正是按“off 会记账”设计的，见
            # piano.html rollOff 的注释）
            ch = channel & 0x0F
            for port, pch, note in [k for k in self._active_notes if k[1] == ch]:
                self._log_note(self._echo_samples, note, False, 0, port, pch)
            self._active_notes = {k for k in self._active_notes if k[1] != ch}
        return {"ok": True}

    def user_notes_held(self):
        """当前是否有还按着的用户音（WebUI/MIDI 设备；模型播放的音不算）。

        停手判定用：按着的音还在响，就不算"停手"。
        """
        with self._vst_lock:
            return any(k[0] != PORT_ECHO for k in self._active_notes)

    def echo_notes_held(self):
        """当前是否有还响着的模型回弹音（PORT_ECHO）。

        闭环续触发用：MODEL 轨 send 开时回弹键计入"新输入"，回弹自身
        还在响（有音没收尾）就不算一句结束，防止边播边触发。
        """
        with self._vst_lock:
            return any(k[0] == PORT_ECHO for k in self._active_notes)

    def soft_clean(self):
        """软清理：停掉所有挂着的声音并按各音自己的 port 补 off 记账。

        会话回收/断开时的统一口径（WebUI、MIDI 设备、复述回弹一视同仁）。
        off 记账后随电平帧/近史帧到达页面，卷轴上不会留下无结尾的音。
        幂等：没有活动音时是空操作。
        """
        self._panic_notes()
        return {"ok": True}

    def active_notes(self):
        with self._vst_lock:
            return sorted({n for _p, _c, n in self._active_notes})

    def active_notes_by_port(self):
        """按来源端口拆开的活动音快照：{"1": [...], "2": [...], "3": [...]}。

        端口 = 音的来源层（1=用户 MIDI 设备 / 2=WebUI / 3=模型回弹）。前端
        键盘按下状态按层独立记账、互不干扰，靠的就是这份**不合并**的快照；
        合并版 active_notes 只做旧字段兼容。
        """
        with self._vst_lock:
            by = {}
            for p, _c, n in self._active_notes:
                by.setdefault(str(int(p)), []).append(int(n))
            return {k: sorted(set(v)) for k, v in by.items()}

    # ---------------- MIDI 输入 ----------------
    def midi_devices(self):
        return enumerate_midi_devices()

    def midi_open(self, index, slot=0):
        return self._post("midiopen", {"index": index, "slot": int(slot)})

    def midi_close(self, slot=None):
        # slot=None 关闭全部两路；指定 slot 只关那一路
        return self._post("midiclose", {} if slot is None else {"slot": int(slot)})

    def snapshot(self):
        return {
            "ok": True,
            "state": self.state,
            "python_bits": platform.architecture()[0],
            "last_error": self.last_error,
            "test_tone": self._test_tone,
            "driver": self.driver_info,
            "input_names": self.input_names,
            "output_names": self.output_names,
            "vst": self.vst_infos.get(SLOT_USER, {}),
            "vst2": self.vst_infos.get(SLOT_MODEL, {}),
            "mixer": dict(self._mixer),
            "midi": self.midi_info.get(0, {}),
            "midi2": self.midi_info.get(1, {}),
            "capture_inputs": self.capture_inputs,
            "active_notes": self.active_notes(),
            "active_by_port": self.active_notes_by_port(),
            "midi_queue": self.midi_queue_info(),
            "audio": self.audio_info(),
            "recorder": self.recorder_state(),
        }

    def audio_info(self):
        """音频链路诊断：回调速率 vs 期望速率、驱动缓冲格式、插件通道数。

        排查“音色不对 / 像被压缩”这类问题的第一现场：
          * blocks_per_sec 若是 expected_bps 的两倍，说明驱动把 bufferSwitch 和
            bufferSwitchTimeInfo 都调了，插件每块被推进两次 -> 内容被抢拍压缩；
          * vst_channels 比 driver 输出多，说明多输出没接上（脏数据只看第 1/2 路）；
          * sample_types 决定 float<->驱动格式的转换分支，值不对会全盘失真。
        """
        v = self.vsts.get(SLOT_USER) or self.vsts.get(SLOT_MODEL)
        bs = int(getattr(self, "buffer_size", 0) or 0)
        sr = float(getattr(self, "sample_rate", 0) or 0)
        exp = (sr / bs) if bs else 0.0
        chans, vbs, vrun = [], 0, False
        if v is not None:
            try:
                chans = [int(getattr(v, "num_in", 0)), int(getattr(v, "num_out", 0))]
                vbs = int(getattr(v, "block_size", 0) or 0)
                vrun = bool(getattr(v, "running", False))
            except Exception:  # noqa: BLE001
                pass
        return {
            "blocks_per_sec": round(float(getattr(self, "blocks_per_sec", 0.0) or 0.0), 1),
            "expected_bps": round(exp, 1),
            "buffer_size": bs,
            "sample_rate": sr,
            "sample_types": sorted({int(b.get("type", 0))
                                    for b in (getattr(self, "buf_list", None) or [])
                                    if isinstance(b, dict)}),
            "vst_channels": chans,
            "vst_block_size": vbs,
            "vst_running": vrun,
            "callback_entries": int(getattr(self, "_cb_entries", 0) or 0),
            "callback_ok": int(getattr(self, "_cb_ok", 0) or 0),
            "callback_errors": int(getattr(self, "_audio_errors", 0) or 0),
            "callback_error": str(getattr(self, "_last_audio_error", "") or ""),
            "nonfinite_samples": int(getattr(self, "_nonfinite", 0) or 0),
            "vst_nan_blocks": int(getattr(v, "nan_blocks", 0) or 0),
        }

    def midi_queue_info(self):
        """待送出 MIDI 事件队列的诊断快照（有无堆积一眼可见）。两槽求和。"""
        pend = drop = 0
        ttl = None
        for v in self.vsts.values():
            if v is None:
                continue
            try:
                pend += int(v.pending_count())
                drop += int(v.midi_dropped)
                ttl = v.midi_event_ttl
            except Exception:  # noqa: BLE001
                pass
        return {"pending": pend, "dropped": drop, "ttl": ttl}

    def status(self):
        """轻量状态快照（供 SSE 推送）：只带 UI 要显示的字段。

        不含 vst 的 programs/params（几千条），否则每条状态都要搬运大对象。
        完整快照仍走 /api/state（页面首次加载、以及需要参数列表时）。
        """
        def _vst_brief(slot):
            vst = self.vst_infos.get(slot) or {}
            if not vst.get("name"):
                return {}
            return {"name": vst.get("name", ""), "path": vst.get("path", ""),
                    "is_synth": bool(vst.get("is_synth")),
                    "num_programs": vst.get("num_programs", 0),
                    "error": vst.get("error", ""),
                    "warn": vst.get("warn", "")}
        return {
            "kind": "state",
            "state": self.state,
            "last_error": self.last_error,
            "test_tone": self._test_tone,
            "driver": dict(self.driver_info or {}),
            "vst": _vst_brief(SLOT_USER),
            "vst2": _vst_brief(SLOT_MODEL),
            "mixer": dict(self._mixer),
            "midi": dict(self.midi_info.get(0, {})),
            "midi2": dict(self.midi_info.get(1, {})),
            "capture_inputs": self.capture_inputs,
            "active_notes": self.active_notes(),
            "active_by_port": self.active_notes_by_port(),
            "audio": self.audio_info(),
            "recorder": self.recorder_state(),
        }

    def push_status(self):
        """把当前状态广播给所有 SSE 订阅者：状态变化即时到达，前端不轮询。"""
        self._broadcast(self.status())

    def _announce_busy(self, cmd):
        """长命令（会停音频回调）开工前广播 busy 帧：电平帧断档属预期，前端
        看门狗在命令窗口内不判死；命令收尾的 push_status 自然解除豁免。"""
        try:
            self._broadcast({"kind": "busy", "cmd": cmd})
        except Exception:  # noqa: BLE001
            pass

    # ---------------- 订阅（SSE） ----------------
    def subscribe(self):
        q = queue.Queue(maxsize=32)
        with self._subs_lock:
            self._subs.append(q)
            if self._idle_timer is not None:  # 有新页面连入，取消自动释放
                self._idle_timer.cancel()
                self._idle_timer = None
        return q

    def unsubscribe(self, q):
        timer = None
        with self._subs_lock:
            try:
                self._subs.remove(q)
            except ValueError:
                pass
            # 订阅数归零时是否自动释放驱动，由 idle_timeout 决定：
            # None = 交给会话层处理（当前策略）；数值 = 定时器兜底。
            if (not self._subs and self.state != "closed"
                    and self._idle_timer is None and self.idle_timeout is not None):
                timer = threading.Timer(self.idle_timeout, self._auto_close_idle)
                timer.daemon = True
                self._idle_timer = timer
        if timer is not None:
            timer.start()

    def _auto_close_idle(self):
        with self._subs_lock:
            if self._subs:
                return
            self._idle_timer = None
        self.close()

    def _broadcast(self, frame):
        with self._subs_lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(frame)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(frame)
                except Exception:  # noqa: BLE001
                    pass

    # ---------------- 命令实现（engine 线程内） ----------------
    def _do_open(self, args):
        index = int(args.get("index", -1))
        drivers = enumerate_drivers()
        if index < 0 or index >= len(drivers):
            self.last_error = "设备索引无效"
            return {"ok": False, "error": self.last_error}
        info = drivers[index]

        # 幂等：目标设备与当前已连接的完全一致时直接返回，不再 close/reopen。
        # 否则第二个页面（如监控页）打开同一设备会把别人已加载的 VST 一起卸掉
        # ——这正是“偶尔提示 尚未加载 VST 插件”的根因。
        if (self.driver is not None and self.state != "closed"
                and self.driver_info.get("clsid") == info["clsid"]):
            return {"ok": True, "already": True, "driver": dict(self.driver_info),
                    "state": self.state}

        # 只拆自己的驱动：音源（Kontakt 里已加载的库/音色）和 MIDI 键盘都保留，
        # 它们不依赖这台驱动，重开设备不该把它们一起扔掉。
        # 切换前流在跑（应用内换设备）则记下来：开完新驱动后必须把流重新
        # start 起来——否则 state 停在 open，note_on 全被"音频未就绪"拒掉
        # （不发声也不进按键日志，页面表现为切完没反应、卷轴不出现音符）。
        was_running = self.state == "running"
        prev_capture = bool(self.capture_inputs)
        self._release_driver(keep_vst=True, keep_midi=True)
        clsid = clsid_from_string(info["clsid"])

        ptr = ctypes.c_void_p()
        hr = _ole32.CoCreateInstance(
            ctypes.byref(clsid), None, CLSCTX_INPROC_SERVER,
            ctypes.byref(clsid), ctypes.byref(ptr),
        )
        if hr != 0 or not ptr.value:
            # 偶发 COM 竞争（曾实测与 VST 并行初始化时返回 0x800401F0
            # CO_E_NOTINITIALIZED）：稍停再试一次，大部分可自愈
            time.sleep(0.2)
            ptr = ctypes.c_void_p()
            hr = _ole32.CoCreateInstance(
                ctypes.byref(clsid), None, CLSCTX_INPROC_SERVER,
                ctypes.byref(clsid), ctypes.byref(ptr),
            )
        if hr != 0 or not ptr.value:
            self.last_error = "CoCreateInstance 失败 HRESULT=0x%08X（32/64 位不匹配或驱动未安装？）" % (hr & 0xFFFFFFFF)
            return {"ok": False, "error": self.last_error}

        drv = IASIO(ptr.value)
        if not drv.init(0):
            msg = drv.get_error_message() or "未知错误"
            drv.release()
            self.last_error = "ASIO init 失败: %s" % msg
            return {"ok": False, "error": self.last_error}

        err, n_in, n_out = drv.get_channels()
        err2, sizes = drv.get_buffer_size()
        err3, rate = drv.get_sample_rate()
        name = drv.get_driver_name()
        version = drv.get_driver_version()

        self.driver = drv
        self.num_in = min(n_in, self.max_channels)
        self.num_out = min(n_out, self.max_channels)
        self.buffer_size = sizes[2] or sizes[0] or 256
        self.sample_rate = rate if (err3 == ASE_OK and rate > 0) else 48000.0

        self.input_names = []
        for ch in range(self.num_in):
            ci = drv.get_channel_info(ch, True)
            self.input_names.append(ci.name.decode("mbcs", "replace") if ci else "In %d" % ch)
        self.output_names = []
        for ch in range(self.num_out):
            ci = drv.get_channel_info(ch, False)
            self.output_names.append(ci.name.decode("mbcs", "replace") if ci else "Out %d" % ch)

        self.driver_info = {
            "name": name or info["name"],
            "version": version,
            "clsid": info["clsid"],
            "sample_rate": self.sample_rate,
            "buffer_size": self.buffer_size,
            "min_size": sizes[0],
            "max_size": sizes[1],
            "input_channels": self.num_in,
            "output_channels": self.num_out,
            "input_latency": 0,
            "output_latency": 0,
        }
        self.state = "open"
        self.last_error = ""

        restart = None
        if was_running:
            # 应用内切换：按新驱动的采样率/块大小重建缓冲、重配插件、重新
            # 开流（_do_start 全套）。失败不吞：last_error + 落盘 + 状态帧
            # 都会带出去，页面驱动卡片能看到。
            restart = self._do_start({"capture": prev_capture})
            if restart.get("ok"):
                log.info("切换驱动后自动重启音频流成功（%s）",
                         self.driver_info.get("name", "?"))
            else:
                log.warning("切换驱动后自动重启音频流失败: %s",
                            restart.get("error"))
        return {"ok": True, "driver": self.driver_info,
                "input_names": self.input_names, "output_names": self.output_names,
                "restart": restart}

    def _do_close(self, args):
        """关闭驱动 + 释放该引擎的全部资源（会话结束 / 显式关闭 / 进程退出前）。"""
        return self._release_driver(keep_vst=False, keep_midi=False)

    def _release_driver(self, keep_vst, keep_midi):
        """只拆 ASIO 驱动；keep_vst / keep_midi 为真时保留插件实例与 MIDI 句柄。

        ASIO / VST / MIDI 是三份独立资源（同进程、同引擎线程串行访问），
        各自有自己的 open/close 对：
          * 切换/重开设备只属于 ASIO 自己的生命周期 -> keep_vst/keep_midi=True；
          * 会话结束或进程退出 -> 全量释放，保证每个创建过的插件实例都恰好 effClose 一次
            （漏一个进程退出就是 0xC0000005，这才是那条注释的本意）。
        """
        if self.driver is not None:
            try:
                if self.state == "running":
                    self.driver.stop()
                    self.driver.dispose_buffers()
            except Exception as e:  # noqa: BLE001
                # 以前静默吞掉：驱动半死时 stop 失败、release 再挂，整条引擎
                # 线程就卡在这里，页面上只看到"切驱动没反应"却无线索
                self.last_error = "驱动停止失败: %s: %s" % (type(e).__name__, e)
                log.warning("driver.stop/dispose 失败: %s", self.last_error)
            try:
                self.driver.release()
            except Exception as e:  # noqa: BLE001
                self.last_error = (self.last_error + "; " if self.last_error
                                   else "") + "驱动释放失败: %s: %s" % (type(e).__name__, e)
                log.warning("driver.release 失败: %s: %s", type(e).__name__, e)
        self.driver = None
        self.buf_list = []
        self.driver_info = {}
        self.input_names = []
        self.output_names = []
        self.state = "closed"

        if keep_vst:
            # 已经没有 ASIO 回调再喂它：让插件回到 mains off（实例与音色都保留），
            # 等新驱动 start 时由 _do_start 按新的采样率/块大小重新 vst.start()
            for v in self.vsts.values():
                if v is not None and v.running:
                    try:
                        self._ui_call(v.stop)   # dispatch 必须回 UI 线程
                    except Exception:  # noqa: BLE001
                        pass
        else:
            self._ui_call(self._destroy_all_vst)

        # MIDI 输入与音频流无关：只在全量释放时才关
        if not keep_midi:
            self._do_midiclose({})
        # 面板窗口依附于驱动，关闭驱动时一并停掉面板线程的消息泵
        self._stop_panel_thread()
        return {"ok": True}

    def _install_callbacks(self):
        def on_switch(index, direct_process):
            self._audio_tick(index)

        def on_switch_timeinfo(time_info, index, direct_process):
            # timeInfo 模式：采样位置/时间信息由驱动通过参数给出，
            # 无需（也不应）再调 getSamplePosition。
            # 注意：有些驱动（如 Generic Low Latency ASIO Driver）只调用本回调、
            # 从不调用 bufferSwitch，也不经 asioMessage 协商，因此本回调必须提供，
            # 否则驱动会调 NULL 指针直接崩掉。
            pos = None
            try:
                if time_info:
                    ti = time_info.contents.timeInfo
                    if ti.flags & kSamplePositionValid:
                        pos = ti.samplePosition.hi * 4294967296 + ti.samplePosition.lo
            except Exception:  # noqa: BLE001
                pos = None
            self._audio_tick(index, pos)
            # 按 ASIO 规范返回驱动传入的 ASIOTime 指针（restype 为 c_void_p）。
            # 注意：ctypes 回调的返回值不接受 c_void_p 实例，必须返回 int 地址或 None。
            return ctypes.cast(time_info, ctypes.c_void_p).value if time_info else None

        def on_rate(rate):
            # 驱动报告采样率变了（sampleRateDidChange）。这里是驱动线程：
            # 既不能改缓冲、更不能碰插件，只能打标记，交给 engine 线程重配。
            try:
                r = float(rate)
            except Exception:  # noqa: BLE001
                return
            if r > 0 and abs(r - float(self.sample_rate or 0)) > 0.5:
                self._reconfig_pending = True

        def on_message(selector, value, message, opt):
            # 与 freepiano src/output_asio.cpp 的 callback_asio_message 对齐
            if selector == kAsioEngineVersion:
                return 2
            if selector == kAsioSelectorSupported:
                return 1 if value in (kAsioResetRequest, kAsioEngineVersion,
                                      kAsioResyncRequest, kAsioLatenciesChanged,
                                      kAsioSupportsTimeInfo,
                                      kAsioSupportsInputMonitor) else 0
            if selector == kAsioResetRequest:
                # 控制面板里改了缓冲大小/采样率：按规范宿主必须 disposeBuffers
                # 后重建并以新参数重新 start，同时让插件在新配置下重新激活。
                self._reconfig_pending = True
                return 1
            if selector in (kAsioResyncRequest, kAsioLatenciesChanged):
                return 1
            return 0

        # 注意：IASIO 虚表方法是 COM stdcall，用 CFUNCTYPE；
        # 而 ASIOCallbacks 里是普通 C 函数指针（cdecl），必须用 PYFUNCTYPE。
        # x86 下混用会造成栈双重回退、随机崩溃（x64 单一调用约定下暂时无感）。
        # 另注意：ctypes 回调的 restype 不支持 POINTER(...)，用 c_void_p 代替。
        cb_switch = ctypes.PYFUNCTYPE(None, wintypes.LONG, wintypes.LONG)(on_switch)
        cb_timeinfo = ctypes.PYFUNCTYPE(
            ctypes.c_void_p, ctypes.POINTER(ASIOTime),
            wintypes.LONG, wintypes.LONG)(on_switch_timeinfo)
        cb_rate = ctypes.PYFUNCTYPE(None, ctypes.c_double)(on_rate)
        # asioMessage 是四个入参：(selector, value, message, opt)。
        # 少写一个 LONG(value) 时 ctypes 只按原型塞 3 个值给 Python，
        # 回调每调必抛 TypeError（ctypes 吞掉并返回 0），驱动据此认定宿主
        # 连 kAsioEngineVersion / kAsioSupportsTimeInfo 都不支持。
        cb_msg = ctypes.PYFUNCTYPE(wintypes.LONG, wintypes.LONG, wintypes.LONG,
                                   ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_double))(on_message)
        self._cb_refs = [cb_switch, cb_timeinfo, cb_rate, cb_msg]
        self.callbacks = ASIOCallbacks()
        self.callbacks.bufferSwitch = ctypes.cast(cb_switch, ctypes.c_void_p)
        self.callbacks.bufferSwitchTimeInfo = ctypes.cast(cb_timeinfo, ctypes.c_void_p)
        self.callbacks.sampleRateDidChange = ctypes.cast(cb_rate, ctypes.c_void_p)
        self.callbacks.asioMessage = ctypes.cast(cb_msg, ctypes.c_void_p)

    def _create_buffers(self):
        drv = self.driver
        # capture_inputs=False 时只创建输出缓冲（钢琴页：VST 发声，不需要采集输入）
        n_in = self.num_in if self.capture_inputs else 0
        n_out = self.num_out
        n = n_in + n_out
        if n <= 0:
            raise RuntimeError("设备没有可用通道")
        infos = (ASIOBufferInfo * n)()
        for i in range(n_in):
            infos[i].isInput = 1
            infos[i].channelNum = i
            infos[i].buffers[0] = infos[i].buffers[1] = None
        for j in range(n_out):
            infos[n_in + j].isInput = 0
            infos[n_in + j].channelNum = j
            infos[n_in + j].buffers[0] = infos[n_in + j].buffers[1] = None

        self._install_callbacks()
        err = drv.create_buffers(infos, n, self.buffer_size, ctypes.byref(self.callbacks))
        if err != ASE_OK:
            raise RuntimeError("ASIOCreateBuffers 失败，错误码 %d" % err)

        self.buf_list = []
        for i in range(n):
            ci = drv.get_channel_info(infos[i].channelNum, bool(infos[i].isInput))
            self.buf_list.append({
                "is_input": bool(infos[i].isInput),
                "buffers": (infos[i].buffers[0], infos[i].buffers[1]),
                "type": ci.type if ci else ASIOSTInt16LSB,
                "name": ci.name.decode("mbcs", "replace") if ci else "",
            })

        # 延迟只有在 createBuffers 之后查询才有效（asio.h / output_asio.cpp 同此做法）
        err_lat, lat_in, lat_out = drv.get_latencies()
        if err_lat == ASE_OK:
            self.driver_info["input_latency"] = lat_in
            self.driver_info["output_latency"] = lat_out

    def _refresh_driver_params(self):
        """从驱动重读采样率/缓冲大小（控制面板随时可能改，缓存在 open 时就过期了）。

        这两个值是 ASIO 的“静态配置”：一旦变化，必须 disposeBuffers 重建，
        并让插件在新的非活动窗口里重配（见 _reconfigure_output）。
        """
        drv = self.driver
        if drv is None:
            return self.sample_rate, self.buffer_size
        err, sizes = drv.get_buffer_size()
        err3, rate = drv.get_sample_rate()
        if err == ASE_OK:
            self.buffer_size = sizes[2] or sizes[0] or self.buffer_size
        if err3 == ASE_OK and rate > 0:
            self.sample_rate = float(rate)
        if self.driver_info:
            self.driver_info.update({
                "sample_rate": self.sample_rate,
                "buffer_size": self.buffer_size,
                "min_size": sizes[0],
                "max_size": sizes[1],
            })
        return self.sample_rate, self.buffer_size

    def _driver_params_changed(self):
        """驱动报来的参数是否真的和当前不同（只读查询，不改状态）。

        驱动发 kAsioResetRequest 不等于参数一定变了；无条件重建缓冲会把
        声音打断。这里先用 getBufferSize/getSampleRate 核实。
        """
        drv = self.driver
        if drv is None or self.state != "running":
            return False
        try:
            err, sizes = drv.get_buffer_size()
            err3, rate = drv.get_sample_rate()
        except Exception:  # noqa: BLE001
            return False
        bs = (sizes[2] or sizes[0]) if err == ASE_OK else self.buffer_size
        sr = rate if (err3 == ASE_OK and rate > 0) else self.sample_rate
        return (abs(float(sr) - float(self.sample_rate)) > 0.5
                or int(bs) != int(self.buffer_size))

    def _reconfigure_output(self):
        """ASIO 参数变了（采样率 / 缓冲大小 / 驱动 reset 请求）时按固定顺序重配。

        ASIO 侧：stop -> disposeBuffers -> 读新参数 -> createBuffers -> start
        VST 侧 ：mains off（= setProcessing(false)+setActive(false)）
                 -> setSampleRate / setBlockSize（插件非活动时才允许改）
                 -> mains on（= setActive(true)+setProcessing(true)）
        要点是“两条线程都先停下，再改配置，再启动”：否则音频回调会拿着
        旧的 block_size 或旧 buffer 进插件。由 engine 线程调用（回调只打标记）。
        """
        drv = self.driver
        if drv is None or self.state != "running":
            return {"ok": True, "skipped": True}
        old_sr, old_bs = self.sample_rate, self.buffer_size

        # 1) 先停 ASIO：stop 返回后不再有 bufferSwitch，随后才能销毁缓冲
        self.state = "open"
        try:
            drv.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            drv.dispose_buffers()
        except Exception:  # noqa: BLE001
            pass
        self.buf_list = []

        # 2) 读取驱动当前的真实参数（控制面板改过的那一份）
        self._refresh_driver_params()

        # 3) 插件按新参数重新激活（参数没变则 start() 内部直接跳过）
        for slot in (SLOT_USER, SLOT_MODEL):
            v = self.vsts.get(slot)
            if v is None:
                continue
            try:
                self._ui_call(lambda: v.start(self.sample_rate, self.buffer_size),
                              timeout=120.0)
            except Exception as e:  # noqa: BLE001
                self.vst_infos[slot]["error"] = "VST 重配失败: %s" % e

        # 4) 以新缓冲大小重建并重新启动 ASIO
        self._create_buffers()
        err = drv.start()
        if err != ASE_OK:
            self.last_error = "ASIO 重启失败，错误码 %d" % err
            return {"ok": False, "error": self.last_error}
        self.state = "running"
        self.last_error = ""
        self._prime_blocks = 2      # 新流开头照旧静音两个 block，避免爆音
        self.driver_info["reconfigured"] = "%sHz/%s <- %sHz/%s" % (
            self.sample_rate, self.buffer_size, old_sr, old_bs)
        return {"ok": True, "sample_rate": self.sample_rate,
                "buffer_size": self.buffer_size}

    def _do_start(self, args):
        if self.driver is None:
            self.last_error = "尚未连接设备"
            return {"ok": False, "error": self.last_error}
        if self.state == "running":
            return {"ok": True, "already": True}
        self.capture_inputs = bool(args.get("capture", True))
        # open 之后驱动可能被控制面板改过参数：以驱动当前值为准再建缓冲
        self._refresh_driver_params()
        try:
            self._create_buffers()
        except Exception as e:  # noqa: BLE001
            self.last_error = str(e)
            self.capture_inputs = True
            return {"ok": False, "error": self.last_error}

        # 先把插件按新参数配置好（mains off -> setSampleRate -> setBlockSize -> mains on），
        # 再让驱动开始回调。反过来的话回调会先用“没 running 的插件”空跑一段，
        # 等 mains on 那一刻出现不连续（喀哒/爆音）。
        # 参数没变且插件已在跑时，start() 自己会跳过，不会无谓地打断声音。
        for slot in (SLOT_USER, SLOT_MODEL):
            v = self.vsts.get(slot)
            if v is None:
                continue
            try:
                self._ui_call(lambda: v.start(self.sample_rate, self.buffer_size))
            except Exception as e:  # noqa: BLE001
                self.vst_infos[slot]["error"] = "VST 启动失败: %s" % e

        # 按键日志的时间基：_echo_samples 跨启停累计，每次 start 用当前计数
        # 重新锚定墙钟时刻（供"样本 <-> 墙钟"粗换算，复述取音频用）。卷轴的
        # 音符时刻另用 perf_counter 锚（_pc0/_log_note 的 tw），不走这条映射。
        # 必须赶在 driver.start() 之前：回调一启动就开始记样本。
        self._echo_sr = float(self.sample_rate or 48000)
        self._pc0 = time.perf_counter()
        self._start_wall = time.time()   # _log_note 的墙钟锚（必须与 _pc0 同一刻）
        self._echo_t0 = time.time() - (int(self._echo_samples) / self._echo_sr)
        # 上一段流还没随电平帧播出去的日志事件**保留**（不随重启作废）：
        # 推给页面的增量只带记账时记下的墙钟 tw（_log_note 里按当时的锚换算，
        # 本来就对），不用样本位重算——流停止期间补记的 off（会话回收/panic）
        # 全靠它送到已连着的页面；丢掉的话卷轴上就会留下无结尾的音。
        # （样本位 sp 只供复述 echo_notes 按 _note_log 过滤，同样跨启停累计。）

        try:
            err = self.driver.start()
        except Exception as e:  # noqa: BLE001
            self.last_error = str(e)
            err = -1
        if err != ASE_OK:
            self.last_error = self.last_error or ("ASIOStart 失败，错误码 %d" % err)
            self.capture_inputs = True
            if v is not None and v.running:
                try:
                    self._ui_call(v.stop)
                except Exception:  # noqa: BLE001
                    pass
            return {"ok": False, "error": self.last_error}

        self.state = "running"
        self.last_error = ""
        self._prime_blocks = 2   # 过滤 mains on 后的头两个 block（约 20ms）
        return {"ok": True, "state": self.state, "capture_inputs": self.capture_inputs}

    def _do_stop(self, args):
        if self.driver is None:
            return {"ok": True}
        if self.state == "running":
            self.driver.stop()
            self.driver.dispose_buffers()
        self.buf_list = []
        self.state = "open"          # 先置状态
        self.capture_inputs = True   # 复位，下次 start 按调用方默认值
        for slot in (SLOT_USER, SLOT_MODEL):
            v = self.vsts.get(slot)
            if v is not None:
                try:
                    self._ui_call(v.stop)
                except Exception:  # noqa: BLE001
                    pass
        return {"ok": True, "state": self.state}

    def _do_panel(self, args):
        if self.driver is None:
            return {"ok": False, "error": "尚未连接设备"}
        if self._panel_thread is not None and self._panel_thread.is_alive():
            # 线程还活着但已经没有窗口（上一次的模态面板刚关，正在收尾）：
            # 让它退出后重新开，否则会出现“面板只能开一次”。
            if thread_window_count(self._panel_tid) > 0:
                # 面板已经开着：再点一次就是把它提到最前（而不是毫无反应）
                for h in thread_windows(self._panel_tid):
                    bring_window_front(h)
                return {"ok": True, "already": True, "open": True, "front": True}
            self._stop_panel_thread()
            self._panel_thread.join(0.5)
        drv = self.driver
        started = threading.Event()
        box = {}

        def panel_main():
            # 控制面板是 UI，必须满足两点，否则窗口建出来就是"卡死"的僵尸：
            #   1. 在 STA 线程里调用（COM 窗口惯例）；
            #   2. control_panel() 返回后继续泵消息——非模态面板调用瞬间返回，
            #      窗口后续生存完全依赖调用线程的消息循环。
            # 模态面板（如 ASIO4ALL）会在 control_panel() 里自跑消息循环，
            # 阻塞到用户关闭才返回。
            tid = threading.get_native_id()
            _ole32.CoInitialize(None)
            try:
                self._panel_tid = tid
                started.set()

                # 面板窗口是驱动在我们的线程上建的，默认会开在所有 OS 窗口后面
                # （后台进程抢不到前台焦点）。等它建好后顶到最前。
                def _bring_panel_front():
                    for _ in range(30):
                        vis = [h for h in thread_windows(tid) if _user32.IsWindowVisible(h)]
                        if vis:
                            bring_window_front(vis[0])
                            return
                        time.sleep(0.1)

                threading.Thread(target=_bring_panel_front, name="asio-panel-front",
                                 daemon=True).start()
                try:
                    box["err"] = int(drv.control_panel())
                except Exception as e:  # noqa: BLE001
                    box["error"] = str(e)
                if box.get("error"):
                    return
                # 面板返回后：本线程还有窗口（非模态面板）就继续泵消息；
                # 窗口全没了就立刻退线程。旧代码在这里用 GetMessageW 永久阻塞，
                # 线程永不结束 —— 于是第二次点击只会得到 already，面板再也开不出来。
                msg = wintypes.MSG()
                grace = time.time() + 0.3   # 给非模态面板一点时间建窗口
                while not self._stop_evt.is_set():
                    while _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                        if msg.message == WM_QUIT:
                            return
                        _user32.TranslateMessage(ctypes.byref(msg))
                        _user32.DispatchMessageW(ctypes.byref(msg))
                    if thread_window_count(tid) == 0 and time.time() > grace:
                        return
                    time.sleep(0.01)
            finally:
                if self._panel_thread is threading.current_thread():
                    self._panel_thread = None
                    self._panel_tid = None
                _ole32.CoUninitialize()

        t = threading.Thread(target=panel_main, name="asio-panel", daemon=True)
        self._panel_thread = t
        t.start()
        if not started.wait(5.0):
            self._panel_thread = None
            return {"ok": False, "error": "面板线程启动失败"}
        # 最多等 2 秒拿 control_panel 的返回值（模态面板会阻塞到用户关闭，
        # 不能一直等，否则引擎线程被面板拖住，SSE 全停）。
        deadline = time.time() + 2.0
        while "err" not in box and "error" not in box and time.time() < deadline:
            time.sleep(0.05)
        if "error" in box:
            self._stop_panel_thread()
            return {"ok": False, "error": box["error"]}
        if "err" in box:
            return {"ok": True, "result": box["err"]}
        return {"ok": True, "pending": True}  # 模态面板打开中，关闭后自动收尾

    def _stop_panel_thread(self):
        tid, self._panel_tid = self._panel_tid, None
        self._panel_thread = None
        if tid:
            _user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)

    # ---------------- VST 编辑器窗口（全部在 UI 线程上） ----------------
    def _close_vst_editor(self, slot=None):
        """关界面。**必须在 UI 线程执行**（effEditClose 与窗口同线程）。

        slot=None 关两槽（退出时用）；指定槽只关那一槽（卸载/切换音源）。
        直接 DestroyWindow 而不是 PostMessage(WM_CLOSE)：这里不需要等消息循环，
        销毁窗口后立刻 effEditClose 才是确定性的顺序。
        """
        for s in ((slot,) if slot is not None else (SLOT_USER, SLOT_MODEL)):
            hwnd = self._editor_hwnds.get(s)
            self._editor_hwnds[s] = None
            v = self.vsts.get(s)
            if hwnd:
                self._editor_slots.pop(int(hwnd), None)
            # 关界面时先把插件配置落盘（用户可能刚在界面里换了音色/库）
            if v is not None and getattr(v, "dirty_at", 0.0) > self._vst_saved_at[s]:
                try:
                    self.save_vst_state(s)
                except Exception:  # noqa: BLE001
                    pass
            if hwnd and _user32.IsWindow(hwnd):
                try:
                    _user32.DestroyWindow(hwnd)
                except Exception:  # noqa: BLE001
                    pass
            if v is not None and getattr(v, "editor_opened", False):
                try:
                    v.editor_close()
                except Exception:  # noqa: BLE001
                    pass

    def _toggle_editor(self, slot=SLOT_USER):
        """打开插件界面；已开着就把它提到最前（UI 线程执行）。

        不再做“再点一下就关”：窗口的关闭交给插件自己的 X（会先存 chunk 再收尾）
        或卸载/切换音源时的统一收尾（_close_vst_editor），误触卡片不会把界面收走。
        """
        v = self.vsts.get(slot)
        if v is None:
            return {"ok": False, "error": "尚未加载 VST 插件（%s 槽）" % SLOT_NAMES[slot]}
        hwnd = self._editor_hwnds.get(slot)
        if hwnd:
            bring_window_front(hwnd)
            return {"ok": True, "open": True, "front": True}
        w, h = v.editor_rect()
        if w <= 0 or h <= 0:
            w, h = 960, 640          # 插件没报尺寸：给个够大的默认窗口
        v.set_size_callback(self._on_plugin_size)   # 插件要求改尺寸时通知我们
        self._editor_req_size = (0, 0)
        ww, wh = window_size_for_client(w, h)
        hinst = _kernel32.GetModuleHandleW(None)
        register_editor_class(hinst)   # 自己的窗口类：鼠标拖拽/缩放/关闭才有效
        # 先建成不可见：等拿到插件真实尺寸、调好窗口大小之后再显示，
        # 否则会先闪一下默认/旧尺寸的空框然后再跳变。
        hwnd = _user32.CreateWindowExW(
            0, _EDITOR_CLASS, "VST 插件界面（%s）" % SLOT_NAMES[slot],
            WS_OVERLAPPEDWINDOW, 120, 80, ww, wh, None, None, hinst, None)
        if not hwnd:
            return {"ok": False, "error": "创建窗口失败"}
        self._editor_hwnds[slot] = hwnd
        self._editor_slots[int(hwnd)] = slot
        _EDITOR_OWNERS[int(hwnd)] = self
        try:
            ok = v.editor_open(hwnd)
        except Exception as e:  # noqa: BLE001
            ok = False
            self.last_error = "打开插件界面失败: %s" % e
        if not ok:
            self._editor_hwnds[slot] = None
            self._editor_slots.pop(int(hwnd), None)
            _EDITOR_OWNERS.pop(int(hwnd), None)
            try:
                _user32.DestroyWindow(hwnd)
            except Exception:  # noqa: BLE001
                pass
            return {"ok": False, "error": self.last_error or "插件拒绝打开界面"}

        # 尺寸优先取 effEditOpen 期间插件通过 audioMasterSizeWindow 报的值
        # （很多插件打开前报 0 或旧尺寸），其次 effEditGetRect，都没有才用默认。
        rw, rh = getattr(self, "_editor_req_size", (0, 0))
        if not (rw > 0 and rh > 0):
            rw, rh = v.editor_rect()
        self._editor_req_size = (0, 0)
        if rw > 0 and rh > 0 and (rw != w or rh != h):
            self._apply_editor_size(hwnd, rw, rh)
            w, h = rw, rh

        _user32.ShowWindow(hwnd, SW_SHOW)
        _user32.UpdateWindow(hwnd)
        bring_window_front(hwnd)   # 否则界面会开在所有 OS 窗口后面
        self._editor_last_idle = 0.0
        return {"ok": True, "open": True, "size": [w, h]}

    def _do_vstpanel(self, args):
        slot = int(args.get("slot", SLOT_USER))
        return self._ui_call(lambda: self._toggle_editor(slot))

    def _do_vstsave(self, args):
        slot = int(args.get("slot", SLOT_USER))
        return self._ui_call(lambda: self.save_vst_state(slot))

    def _do_tone(self, args):
        self._test_tone = bool(args.get("enable"))
        return {"ok": True, "test_tone": self._test_tone}

    def _do_probe(self, args):
        """现场取证：把“插件渲染出来的”和“最终写进驱动的”各录一段 WAV。

        用来区分两头：插件自己就在放屁，还是我们写出时把它弄坏了。
        播放时调用（2 秒），返回 RMS/峰值/削波 + 两份 WAV 的路径。
        """
        seconds = float(args.get("seconds", 2.0))
        if self.state != "running":
            return {"ok": False, "error": "引擎未运行（先连接设备并启动）"}
        sr = float(self.sample_rate or 48000.0)
        nblk = max(1, int(round(seconds * sr / max(1, self.buffer_size))))
        self._probe = {"vst_l": [], "vst_r": [], "drv_l": [], "drv_r": [],
                       "ch": {}, "missing": 0}
        t0 = time.time()
        while time.time() - t0 < seconds + 4.0:
            p = self._probe
            if p is None or len(p["drv_l"]) >= nblk:
                break
            time.sleep(0.02)
        p = self._probe
        self._probe = None
        if p is None or not p["vst_l"]:
            return {"ok": False, "blocks": 0,
                    "error": "没录到插件输出（VST 未加载 / 未 running / 没有回调）"}
        vst_l = np.concatenate(p["vst_l"])
        vst_r = np.concatenate(p["vst_r"]) if p["vst_r"] else vst_l
        drv_l = np.concatenate(p["drv_l"]) if p["drv_l"] else np.zeros(0, np.float32)
        drv_r = np.concatenate(p["drv_r"]) if p["drv_r"] else drv_l
        base = os.path.dirname(os.path.abspath(__file__))
        f_vst = os.path.join(base, "probe_vst.wav")
        f_drv = os.path.join(base, "probe_drv.wav")
        write_wav_16(f_vst, vst_l, vst_r, sr)
        write_wav_16(f_drv, drv_l, drv_r, sr)
        # 每一路输出的 RMS：Kontakt 若把主输出放到别的通道上，这里会立刻暴露
        ch_rms = {int(k): round(float(np.sqrt(v[0] / max(1, v[1]))), 4)
                  for k, v in (p.get("ch") or {}).items()}
        _v = next((x for x in self.vsts.values() if x is not None), None)
        return {"ok": True, "blocks": len(p["vst_l"]), "sample_rate": sr,
                "buffer_size": self.buffer_size,
                "vst_channels": ([int(_v.num_in), int(_v.num_out)]
                                 if _v is not None else []),
                "output_rms": dict(sorted(ch_rms.items())),
                "vst": audio_stats(vst_l), "driver": audio_stats(drv_l),
                "files": {"vst": f_vst, "driver": f_drv}}

    # ---------------- VST 命令（实际执行都在 UI 线程） ----------------
    def _load_vst(self, path, slot=SLOT_USER):
        """加载插件到指定槽（UI 线程执行）：effOpen / start / 恢复 chunk 都在同线程。"""
        # 先彻底销毁本槽旧插件（effClose）：实测每个实例都必须卸载，
        # 否则进程退出时访问冲突；再实例化已验证安全，无需驻留缓存
        self._destroy_vst(slot)
        try:
            vst = VSTPlugin(path).load()
        except Exception as e:  # noqa: BLE001
            return {"ok": False,
                    "error": "加载失败: %s: %s（位数不匹配或不是 VST2 插件？）"
                             % (type(e).__name__, e)}
        info = vst.info()
        try:
            info["programs"] = vst.programs()
        except Exception:  # noqa: BLE001
            info["programs"] = []
        # 另一槽已有实例在跑：提醒双实例的 CPU 开销（Kontakt ×2 在小 buffer 下可能 xrun）
        # if self.vsts.get(SLOT_USER if slot == SLOT_MODEL else SLOT_MODEL) is not None:
        #     info["warn"] = "另一槽位已有音源在跑，双实例会增加 CPU 负担"
        with self._vst_lock:   # 发布实例；音频回调从此刻起才会取到它
            self.vsts[slot] = vst
            self.vst_infos[slot] = info
        # 启动/恢复不持锁：vst.running 在 start() 末尾才置位，音频回调在那之前会跳过
        # process()，所以这里持有音频锁只会白白拖住回调（Kontakt 建档要几十~几百 ms）
        #
        # 顺序：先 start()（把采样率/块大小交给插件、mains on、起流），再 setChunk
        # 恢复音色。两种顺序实测都能出声（render_vst.py），保留“先 start”是因为
        # Kontakt 要先拿到采样率才建好引擎，chunk 里的输出映射才落得进去。
        if self.state == "running":
            try:
                self._ui_call(lambda: vst.start(self.sample_rate, self.buffer_size))
            except Exception as e:  # noqa: BLE001
                info["error"] = "VST 启动失败: %s" % e
        # 恢复上次保存的音源配置（Kontakt 加载的库/乐器/输出映射都在 chunk 里）
        try:
            r = self._restore_vst_state(vst, slot)
            if r.get("ok"):
                info["state_restored"] = r.get("bytes", 0)
            elif r.get("error"):
                info["error"] = "恢复音源配置失败: %s" % r["error"]
        except Exception as e:  # noqa: BLE001
            info["error"] = "恢复音源配置失败: %s" % e

        # 恢复 chunk 可能改了通道数（Kontakt 多输出）：重读并按新通道数重建缓冲
        if vst.refresh_io():
            info["num_inputs"] = vst.num_in
            info["num_outputs"] = vst.num_out
            if self.state == "running":
                try:
                    self._ui_call(lambda: vst.start(self.sample_rate, self.buffer_size))
                except Exception as e:  # noqa: BLE001
                    info["error"] = "VST 重配失败: %s" % e
        # 刚加载/恢复完不算脏，避免立刻又存一遍
        self._vst_saved_at[slot] = time.time()
        self._vst_autosave_try[slot] = self._vst_saved_at[slot]
        return {"ok": True, "vst": info}

    def _do_vstload(self, args):
        path = args.get("path", "")
        if not path:
            return {"ok": False, "error": "未指定插件路径"}
        slot = int(args.get("slot", SLOT_USER))
        try:
            return self._ui_call(lambda: self._load_vst(path, slot), timeout=120.0)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": "UI 线程: %s" % e}

    def _do_vstunload(self, args):
        slot = int(args.get("slot", SLOT_USER))
        try:
            self._ui_call(lambda: self._destroy_vst(slot))
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": "UI 线程: %s" % e}
        return {"ok": True}

    def _do_vstprogram(self, args):
        index = int(args.get("index", 0))
        slot = int(args.get("slot", SLOT_USER))

        def run():
            v = self.vsts.get(slot)
            if v is None:
                return {"ok": False, "error": "尚未加载 VST 插件"}
            try:
                v.set_program(index)
                v.mark_dirty()      # 换音色也算配置变化 -> 触发自动保存
                return {"ok": True, "program": v.get_program()}
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "error": str(e)}

        return self._ui_call(run)

    def _do_vstparam(self, args):
        index = int(args.get("index", 0))
        value = float(args.get("value", 0.0))
        slot = int(args.get("slot", SLOT_USER))

        def run():
            v = self.vsts.get(slot)
            if v is None:
                return {"ok": False, "error": "尚未加载 VST 插件"}
            try:
                v.set_param(index, value)
                v.mark_dirty()      # setParameter 不会回调 audioMasterAutomate，手动置脏
                return {"ok": True}
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "error": str(e)}

        return self._ui_call(run)

    def _do_mixer(self, args):
        """混音台设置：增益 0~1.5、静音开关、复述取音口径、MASTER 全局推子。
        改完推一帧状态。"""
        if "gains" in args:
            gs = args["gains"]
            self._mixer["gains"] = [max(0.0, min(1.5, float(g)))
                                    for g in (gs if isinstance(gs, (list, tuple))
                                              else [gs, gs])][:2]
            while len(self._mixer["gains"]) < 2:
                self._mixer["gains"].append(1.0)
        if "mutes" in args:
            # 允许按槽位部分更新：数组元素可为 null = 该槽不动。前端每个控件
            # 只写自己那一位（[own, null]），避免整组重发时用本地状态覆盖
            # 兄弟槽位的服务端真值（表现为两个 M 互相影响）
            ms = args["mutes"]
            ms = list(ms) if isinstance(ms, (list, tuple)) else [ms, ms]
            cur = self._mixer["mutes"]
            self._mixer["mutes"] = [
                cur[i] if i >= len(ms) or ms[i] is None else bool(ms[i])
                for i in range(2)]
        if "echo_src" in args:
            src = str(args["echo_src"])
            if src not in ("user", "model", "mix"):
                return {"ok": False, "error": "echo_src 只能是 user/model/mix"}
            # 兼容保留（旧存档恢复会带）：取音选路已由 per-slot model_send 取代
            self._mixer["echo_src"] = src
        if "model_send" in args:
            # per-slot send：该槽喂不喂模型输入。与 mutes（监听静音）互相独立；
            # 同样支持 null = 该槽不动（理由同 mutes）
            ms = args["model_send"]
            ms = list(ms) if isinstance(ms, (list, tuple)) else [ms, ms]
            cur = self._mixer["model_send"]
            self._mixer["model_send"] = [
                cur[i] if i >= len(ms) or ms[i] is None else bool(ms[i])
                for i in range(2)]
        if "echo_duck" in args:
            self._mixer["echo_duck"] = bool(args["echo_duck"])
        if "master" in args:
            # MASTER 全局推子：监听母线总增益，与逐槽增益同一量程
            self._mixer["master"] = max(0.0, min(1.5, float(args["master"])))
        if "master_mute" in args:
            # MASTER 标准静音：母线整体哑掉（推子值保持不动，解除即恢复），
            # 与逐槽 mutes 同一量纲——只管监听，取音/REC 母线不受影响
            self._mixer["master_mute"] = bool(args["master_mute"])
        return {"ok": True, "mixer": dict(self._mixer)}

    # ---------------- 训练数据采集命令 ----------------
    def _do_recstart(self, args):
        if self.state != "running":
            return {"ok": False, "error": "音频流未启动，请先 /api/start"}
        out_dir = args.get("out_dir") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "recordings")
        os.makedirs(out_dir, exist_ok=True)
        self.recorder = SessionRecorder(
            out_dir,
            threshold=float(args.get("threshold", 0.02)),
            seconds=float(args.get("seconds", 5.0)),
        )
        self.recorder.arm()
        return {"ok": True, "out_dir": out_dir,
                "threshold": self.recorder.threshold,
                "seconds": self.recorder.seconds,
                "note": "监听输入 RMS，超阈值自动录 %ds" % self.recorder.seconds}

    def _do_recstop(self, args):
        if self.recorder is not None:
            self.recorder.disarm()
        return {"ok": True, "captured": self.recorder._count if self.recorder else 0}

    # ---------------- MIDI 输入命令 ----------------
    def _do_midiopen(self, args):
        with self._midi_lock:
            slot = int(args.get("slot", 0) or 0)
            if slot not in (0, 1):
                return {"ok": False, "error": "slot 只支持 0/1"}
            index = int(args.get("index", -1))
            if index < 0:
                return {"ok": False, "error": "未指定 MIDI 设备"}
            # 幂等：本槽位已开着同一台设备就不动（页面刷新/重复初始化）
            cur = self.midi_info.get(slot)
            if cur is not None and cur.get("index") == index:
                return {"ok": True, "already": True, "slot": slot, "midi": dict(cur)}
            # 只换本槽位：另一路不受影响
            self._midi_close_locked(slot)
            try:
                m = MidiInput(index, on_event=self._on_midi_event).open()
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
            self.midis[slot] = m
            self.midi_info[slot] = {"index": index, "name": m.name}
            return {"ok": True, "slot": slot, "midi": self.midi_info[slot]}

    def _do_midiclose(self, args):
        with self._midi_lock:
            slot = args.get("slot")
            if slot is None:
                # 关闭全部两路（引擎全量释放时走这里）
                for s in list(self.midis):
                    self._midi_close_locked(s)
                return {"ok": True}
            slot = int(slot)
            if slot not in (0, 1):
                return {"ok": False, "error": "slot 只支持 0/1"}
            self._midi_close_locked(slot)
            return {"ok": True}

    def _midi_close_locked(self, slot):
        """关闭指定槽位；调用方必须持有 self._midi_lock。"""
        m = self.midis.pop(slot, None)
        self.midi_info.pop(slot, None)
        if m is not None:
            try:
                m.close()
            except Exception:  # noqa: BLE001
                pass
            # 防止 MIDI 保持的音变成粘音：放掉全部活动音
            #（活动音不区分来路，宁可多放也不留残音）
            self._panic_notes()
        return {"ok": True}

    def _panic_notes(self):
        """停掉全部挂着的声音并补 off 记账（软清理的核心，自带 _vst_lock）。

        收尾对象**不止内存记账（_active_notes）**：还有按键日志里“最后一条
        仍是 on”的音。记账可能被某些路径静默清掉（VST 重载、异常重启），
        而日志就是页面卷轴的数据源——按它收尾才能保证卷轴上不留下无结尾
        的音，也正好回答“没 off 的音也要被清理”。
        """
        with self._vst_lock:
            for v in self.vsts.values():
                if v is None:
                    continue
                try:
                    v.all_notes_off(0)
                except Exception:  # noqa: BLE001
                    pass
            pend = set(self._active_notes)
            last = {}                 # (port, ch, note) -> 日志里是否还开着
            for _sp, note, on, _vel, port, ch, _seq, _tw in self._note_log:
                k = (port, ch & 0x0F, note)
                if on:
                    last[k] = True
                else:
                    last.pop(k, None)
            pend.update(last)
            # 这些音确实被止了：按各自的 port 补 off 记账，否则卷轴上留下
            # 张着嘴的音（关 MIDI 设备时用户还按着的音，同 All-Notes-Off 口径）
            for port, ch, note in sorted(pend):
                self._log_note(self._echo_samples, note, False, 0, port, ch)
            self._active_notes = set()

    def _on_midi_event(self, b0, b1, b2):
        """winmm 工作线程调用：解析短消息，转发 VST 并维护活动音集合。

        与 _destroy_vst 互斥：否则 MIDI 线程可能在 effClose 之后/之中调 note_on。
        """
        status = b0 & 0xF0
        ch = b0 & 0x0F
        with self._vst_lock:
            v = self.vsts.get(SLOT_USER)   # MIDI 设备属于用户：只进 USER 槽
            # 就绪 = 有插件实例 且 音频链路在跑。未就绪时只更新视觉记账，
            # 绝不往插件队列里塞事件 —— 否则切换完成后第一块会一次性弹出（爆音）。
            ready = v is not None and self.state == "running" and v.running
            # 记账与“是否发声”解耦：即使没加载 VST / 音频没就绪也记录按键，
            # 这样页面上的 MIDI 键盘视觉与时间线始终可用；更关键的是不会出现
            # “on 记了、off 因掉出就绪态而丢”的张嘴音——卷轴上会一直挂在渲染
            # 位置直到 60s 强制收尾。是否送插件只由 ready 决定。
            # 复述/gap 的按键日志：MIDI 设备和鼠标点击同一口径入账（port=PORT_USER，
            # MIDI1 用户设备，两个输入槽都归它）
            if status == 0x90 and b2 > 0:
                if ready:
                    v.note_on(b1, b2, ch)
                self._log_note(self._echo_samples, b1, True, b2, PORT_USER, ch)
                self._track_note_on(v if ready else None, ch, b1, PORT_USER)
            elif status == 0x80 or (status == 0x90 and b2 == 0):
                if ready:
                    v.note_off(b1, ch)
                self._log_note(self._echo_samples, b1, False, 0, PORT_USER, ch)
                self._active_notes.discard((PORT_USER, ch, b1))
            elif status == 0xB0 and b1 in (120, 123):  # All Sound Off / All Notes Off
                if ready:
                    v.all_notes_off(ch)
                # 这些音确实被止了：补 off 记账，否则复述 gap 里它们会变成
                # "起了音整窗没有 off"的假缺陷（强释告警也会误报）。
                # 按各音自己的 port 记账（归属不能含糊）
                for k in [k for k in self._active_notes if k[1] == ch]:
                    self._log_note(self._echo_samples, k[2], False, 0,
                                   k[0], ch)
                self._active_notes = {k for k in self._active_notes if k[1] != ch}
            else:
                # CC / 弯音 / 程序变更等原样转发（延音踏板、音色选择都能用）
                if ready:
                    v.send_midi(b0, b1, b2)
        # 训练数据采集：把 MIDI 事件也收录进录制窗口（与音频同一时钟对齐）
        rec = self.recorder
        if rec is not None:
            try:
                rec.on_midi(b0, b1, b2)
            except Exception:  # noqa: BLE001
                pass

    # ---------------- bufferSwitch 回调（驱动线程） ----------------
    def _audio_tick(self, index, pos=None):
        """ASIO 回调入口：出错必须记下来，不能静默。

        回调是 ctypes 函数指针，抛异常会被吞到 stderr，而驱动不会知道宿主
        没写数据 —— 它会一直循环播放缓冲里的旧内容，听感就是 ~(采样率/块大小)
        的低频“放屁声”。这里统计入口次数与失败次数，暴露到 /api/state。
        """
        self._cb_entries += 1
        try:
            self._on_buffer_switch(index, pos)
        except Exception as e:  # noqa: BLE001
            self._audio_errors += 1
            if self._audio_errors <= 5:      # 只留前几条，避免刷屏
                self._last_audio_error = "%s: %s" % (type(e).__name__, e)
                try:
                    traceback.print_exc()
                except Exception:  # noqa: BLE001
                    pass
            return
        self._cb_ok += 1

    def _on_buffer_switch(self, index, pos=None):
        idx = 0 if index == 0 else 1
        n = self.buffer_size
        # 回调速率：正常 ≈ sample_rate / buffer_size（这里放在最前面，
        # 这样“被调了但中途抛异常”也能体现出来）
        self._blk_count += 1
        _now_m = time.monotonic()
        if _now_m - self._blk_win >= 1.0:
            self.blocks_per_sec = self._blk_count / (_now_m - self._blk_win)
            self._blk_count = 0
            self._blk_win = _now_m
        rms = []
        peak = []
        out_rms = []   # 输出通道电平（回读写入驱动缓冲的数据）
        out_peak = []
        sr = self.sample_rate or 48000.0

        # 先读全部输入（VST 有效果器输入时需要复用）
        in_floats = []
        for b in self.buf_list:
            if not b["is_input"]:
                continue
            f = read_float(b["buffers"][idx], n, b["type"])
            if f is not None and f.size and not np.isfinite(f).all():
                # 没接设备的输入通道可能残留未初始化数据（NaN/Inf），
                # 不清零就会被喂进插件、也会污染电平统计
                f = np.nan_to_num(f, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
                self._nonfinite += int(f.size)
            in_floats.append(f)
            if f is None or f.size == 0:
                rms.append(0.0)
                peak.append(0.0)
            else:
                rms.append(float(np.sqrt(np.mean(f * f))))
                peak.append(float(np.max(np.abs(f))))

        # 新流的前几个 block 不送插件：mains on 的瞬态（DC 跳变/首个 block 的冲击）
        # 很容易是一声爆音。这段时间输出静音，约 2*11ms，听不出来。
        primed = self._prime_blocks > 0
        if primed:
            self._prime_blocks -= 1

        # VST 在音频线程内处理（与 freepiano 的 vsti_process 同一位置）。
        # 与 _destroy_vst 的 effClose 互斥：先取局部引用，进锁后二次校验，
        # 避免卸载完成（或进行中）时仍调用 process -> use-after-free。
        vst_outs = None      # 混音结果（驱动输出/probe 用，已过混音台）
        slot_outs = {}       # 各槽干净输出（清 NaN 后、过增益前）
        for slot in (SLOT_USER, SLOT_MODEL):
            v = None if primed else self.vsts.get(slot)
            outs = None
            if v is not None and v.running:
                with self._vst_lock:
                    if self.vsts.get(slot) is v and v.running:
                        try:
                            outs = v.process(in_floats, n)
                        except Exception:  # noqa: BLE001
                            outs = None
            if outs:
                # 插件偶发 NaN/Inf（刚加载音色、内部缓冲未初始化、切 preset 时）：
                # 就地清零，否则会写进驱动变爆音，也会污染复述缓存/训练采集
                clean = []
                bad = 0
                for ch in outs:
                    a, was_bad = _clean_channel(ch, n)
                    bad += was_bad
                    clean.append(a)
                if bad:
                    self._nonfinite += bad * n
                    if self._nonfinite == bad * n:     # 只提示第一次，之后静默计数
                        print("[asio] 插件输出含 NaN/Inf（%d 通道），已按静音处理；"
                              "次数见 /api/state 的 nonfinite_samples" % bad,
                              flush=True)
                slot_outs[slot] = clean

        # 轨内直出电平（推子前，前端 USER/MODEL 竖表）：每槽跨通道取峰值
        slot_peak = [0.0, 0.0]
        for slot in (SLOT_USER, SLOT_MODEL):
            outs = slot_outs.get(slot)
            if outs:
                slot_peak[slot] = float(max(np.max(np.abs(ch)) for ch in outs))

        # 复述取音总线（模型听到什么）：按各槽的 **send**（model_send）门控求和，
        # 取**过增益前**的干净信号——Mute（增益/静音/母线静音）只管"听到什么"，
        # send 只管"模型听到什么"，两套开关互相独立、互不影响。
        # （旧 echo_src 单选已由 per-slot model_send 取代：user/model/mix 分别
        #   等价于门控 [T,F]/[F,T]/[T,T]；字段保留兼容旧存档，不再参与选路）
        buses = [slot_outs[s] for s in (SLOT_USER, SLOT_MODEL)
                 if self._mixer["model_send"][s] and slot_outs.get(s)]
        bus = None
        if buses:
            nch = max(len(o) for o in buses)
            bus = []
            for ci in range(nch):
                acc = None
                for outs in buses:
                    if ci < len(outs):
                        a = outs[ci][:n]
                        acc = a if acc is None else acc + a
                bus.append(np.clip(acc, -1.0, 1.0).astype(np.float32))

        # 混音：逐槽乘增益/静音再相加，再乘 MASTER 全局推子（监听母线总增益，
        # 只管听到什么——取音总线在增益前已分流，不受它影响），写驱动前削波。
        # master_mute = 母线标准静音（等价于 master 增益置 0，但推子值不动）
        mg = 0.0 if self._mixer.get("master_mute") else float(self._mixer.get("master", 1.0))
        if slot_outs:
            nch = max(len(o) for o in slot_outs.values())
            mix = []
            for ci in range(nch):
                acc = None
                for slot, outs in slot_outs.items():
                    if ci >= len(outs):
                        continue
                    g = 0.0 if self._mixer["mutes"][slot] else self._mixer["gains"][slot]
                    if g == 0.0:
                        continue
                    a = outs[ci][:n]
                    acc = a * g if acc is None else acc + a * g
                if acc is None:
                    mix.append(np.zeros(n, dtype=np.float32))
                else:
                    if mg != 1.0:
                        acc = acc * mg
                    mix.append(np.clip(acc, -1.0, 1.0).astype(np.float32))
            vst_outs = mix

        # 复述用的滚动缓存：始终按块推进（没有信号时写静音），
        # 这样环形缓冲的时间基准与 ASIO 时钟一致，note 日志的样本号才对得上
        try:
            if bus is not None and len(bus) >= 1:
                l = np.asarray(bus[0][:n], dtype=np.float32)
                if len(bus) >= 2:
                    r = np.asarray(bus[1][:n], dtype=np.float32)
                    self._echo_push((l + r) * 0.5)
                else:
                    self._echo_push(l)
            else:
                self._echo_push(np.zeros(n, dtype=np.float32))
        except Exception:   # noqa: BLE001  回调里绝不能抛
            pass
        rec_peak = self._rec_blk_peak   # 本块取音总线（Ducker 后）峰值

        # 输出：VST 优先，其次测试音，最后静音
        probe = self._probe
        # 训练数据采集：监听输入 RMS 触发、整块收录。
        # 与复述取音同一条总线（echo_src）：默认 user 槽，模型回弹不混进训练目标
        rec = self.recorder
        if rec is not None:
            try:
                rec.on_block(in_floats, bus, rms, sr, n, time.monotonic())
            except Exception:  # noqa: BLE001  回调里绝不能抛
                pass
        if probe is not None and vst_outs is not None and len(vst_outs) >= 2:
            try:
                probe["vst_l"].append(np.array(vst_outs[0][:n], dtype=np.float32, copy=True))
                probe["vst_r"].append(np.array(vst_outs[1][:n], dtype=np.float32, copy=True))
                # 每个输出通道的累计能量：能看出 Kontakt 到底把声音放在第几路上
                for ci in range(min(len(vst_outs), 16)):
                    arr = np.asarray(vst_outs[ci][:n], dtype=np.float32)
                    acc = probe["ch"].get(ci)
                    e, c = float(np.dot(arr, arr)), int(arr.size)
                    if acc is None:
                        probe["ch"][ci] = [e, c]
                    else:
                        acc[0] += e
                        acc[1] += c
            except Exception:  # noqa: BLE001
                probe["missing"] += 1
        out_i = 0
        for b in self.buf_list:
            if b["is_input"]:
                continue
            addr = b["buffers"][idx]
            if vst_outs is not None and out_i < len(vst_outs):
                data = vst_outs[out_i][:n]
            elif self._test_tone:
                t = (np.arange(n, dtype=np.float64) + self._tone_phase) / sr
                data = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
                self._tone_phase = (self._tone_phase + n) % sr
            else:
                data = np.zeros(n, dtype=np.float32)
            if probe is not None and out_i < 2:
                key = "drv_l" if out_i == 0 else "drv_r"
                if len(probe[key]) < len(probe["vst_l"]) + 1:
                    probe[key].append(np.array(data, dtype=np.float32, copy=True))
            out_i += 1
            write_float(addr, n, b["type"], data)
            # 回读输出缓冲：验证写链路真的到达驱动缓冲（静音时为 0）
            f = read_float(addr, n, b["type"])
            if f is None or f.size == 0:
                out_rms.append(0.0)
                out_peak.append(0.0)
            else:
                out_rms.append(float(np.sqrt(np.mean(f * f))))
                out_peak.append(float(np.max(np.abs(f))))

        if not self._post_output:
            # 首次回调时探测 outputReady 支持
            try:
                self._post_output = (self.driver.output_ready() == ASE_OK)
            except Exception:  # noqa: BLE001
                self._post_output = False
        elif self._post_output:
            try:
                self.driver.output_ready()
            except Exception:  # noqa: BLE001
                pass

        if pos is None:
            # 仅在非 timeInfo 模式下主动查询（timeInfo 模式下该调用已过时，
            # 且部分驱动不实现/会返回错误）
            try:
                pos = self.driver.get_sample_position()
            except Exception:  # noqa: BLE001
                pass

        # 当前活动音（含 MIDI 输入触发的音）：随每帧下发，前端可即时高亮琴键
        # （list(set) 是单次 C 调用，音频线程里安全；不要直接迭代被并发修改的 set）
        # notes_by_port 保留来源端口（1=用户 MIDI / 2=WebUI / 3=模型回弹）：
        # 前端按下状态按层独立记账靠它对账；notes 合并版只做旧字段兼容
        by_port = {}
        for p, _c, n in list(self._active_notes):
            by_port.setdefault(str(int(p)), set()).add(int(n))
        notes = sorted(set().union(*by_port.values())) if by_port else []
        notes_by_port = {k: sorted(v) for k, v in by_port.items()}
        # ---- SSE 广播：节流到约 60Hz，并把按键日志增量附在帧上 ----
        # 区间内电平取 max（不漏峰值）、活动音/pos 取最新；未到点就return，
        # 累积等下一块。日志增量只在真正广播时才取走（见下）。
        now_m = time.monotonic()
        acc = self._bcast_accum
        if acc is None:
            # 注意局部 acc 也要一起指过来：下面广播时读的是 acc，不是 self.
            acc = self._bcast_accum = {"rms": rms, "peak": peak,
                                       "out_rms": out_rms, "out_peak": out_peak,
                                       "slot_peak": slot_peak, "rec_peak": rec_peak}
        else:
            acc["rms"] = _elem_max(acc["rms"], rms)
            acc["peak"] = _elem_max(acc["peak"], peak)
            acc["out_rms"] = _elem_max(acc["out_rms"], out_rms)
            acc["out_peak"] = _elem_max(acc["out_peak"], out_peak)
            acc["slot_peak"] = _elem_max(acc["slot_peak"], slot_peak)
            acc["rec_peak"] = max(acc["rec_peak"], rec_peak)
        if now_m - self._bcast_at < _BCAST_MIN_INTERVAL:
            return
        # 按键日志增量（页面 MIDI 时间线的唯一数据源）随这条流推走：前端不再
        # 轮询 /api/notes/log——轮询既占浏览器连接池（弹奏的 note POST 要排队），
        # 又让音符最多晚 100ms 才上屏。前端按 seq 游标去重。
        log = []
        mx = int(self._log_seq)
        if self._log_unsent:
            with self._vst_lock:
                pending = self._log_unsent
                self._log_unsent = []
            # t 直接取记账时记下的墙钟 tw：与浏览器 Date.now() 同一把尺子，
            # 不像 t0 + sp/sr 那样随设备采样率偏差线性漂移（见 _log_note）
            for sp, note, on, vel, port, ch, seq, tw in pending:
                log.append({"t": tw, "note": int(note),
                            "on": bool(on), "velocity": int(vel),
                            "port": int(port), "channel": int(ch),
                            "seq": int(seq)})
                mx = int(seq)
        self._broadcast({
            "t": round(time.time(), 3),
            "rms": acc["rms"], "peak": acc["peak"],
            "out_rms": acc["out_rms"], "out_peak": acc["out_peak"],
            "slot_peak": acc["slot_peak"], "rec_peak": acc["rec_peak"],
            "pos": pos, "state": self.state, "notes": notes,
            "notes_by_port": notes_by_port,
            "log": log, "log_seq": mx,
        })
        self._bcast_accum = None
        self._bcast_at = now_m
