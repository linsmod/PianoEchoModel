# -*- coding: utf-8 -*-
"""
vst_host.py -- 纯 ctypes 的 VST2 宿主封装（不依赖任何第三方包）

实现参照 freepiano 源码：
  src/synthesizer_vst.cpp   load/open/config/midi/process/close 全流程
  src/vst/aeffect.h         AEffect 结构体、AEffectOpcodes、AudioMasterOpcodes
  src/vst/aeffectx.h        VstEvent/VstEvents/VstMidiEvent、AEffectXOpcodes
                            （枚举为隐式计数，值按官方 VST 2.4 SDK 顺序展开）

要点：
  * VST 插件导出 __cdecl 的 VSTPluginMain（或 main），必须用 ctypes.CDLL（cdecl），
    不能用 WinDLL（stdcall）。
  * VST 插件与 Python 位数必须一致（32 位插件配 32 位 Python），与 ASIO 相同。
  * MIDI 事件在音频线程（ASIO bufferSwitch）里通过 effProcessEvents 送入插件，
    因此 send_midi 只是线程安全地入队，真正的 dispatch 发生在 process()。
  * 所有 dispatcher 调用（load/program/param）应来自同一根线程（asio-engine），
    与 freepiano 用 thread_lock 保护的做法等价。
"""

import ctypes
import os
import threading
import time
from ctypes import wintypes

import numpy as np

try:
    import winreg
except ImportError:
    winreg = None

# --------------------------------------------------------------------------
# 常量（src/vst/aeffectx.h 隐式枚举按 VST 2.4 顺序展开）
# --------------------------------------------------------------------------
kEffectMagic = 0x56737450  # CCONST('V','s','t','P')

# AEffectOpcodes（Host -> Plug-in）
EFF_OPEN = 0
EFF_CLOSE = 1
EFF_SET_PROGRAM = 2
EFF_GET_PROGRAM = 3
EFF_SET_PROGRAM_NAME = 4
EFF_GET_PROGRAM_NAME = 5
EFF_GET_PARAM_LABEL = 6
EFF_GET_PARAM_DISPLAY = 7
EFF_GET_PARAM_NAME = 8
EFF_SET_SAMPLE_RATE = 10
EFF_SET_BLOCK_SIZE = 11
EFF_MAINS_CHANGED = 12
EFF_EDIT_GET_RECT = 13
EFF_EDIT_OPEN = 14
EFF_EDIT_CLOSE = 15
EFF_EDIT_IDLE = 19
EFF_GET_CHUNK = 23
EFF_SET_CHUNK = 24
EFF_PROCESS_EVENTS = 25
EFF_GET_PROGRAM_NAME_INDEXED = 29
EFF_GET_PLUG_CATEGORY = 35
EFF_GET_EFFECT_NAME = 45
EFF_GET_VENDOR_STRING = 47
EFF_GET_PRODUCT_STRING = 48
EFF_GET_VENDOR_VERSION = 49
EFF_CAN_DO = 51
EFF_BEGIN_SET_PROGRAM = 67
EFF_END_SET_PROGRAM = 68
EFF_START_PROCESS = 71
EFF_STOP_PROCESS = 72

# AudioMasterOpcodes（Plug-in -> Host）
AM_AUTOMATE = 0
AM_VERSION = 1
AM_CURRENT_ID = 2
AM_IDLE = 3
AM_GET_TIME = 7
AM_PROCESS_EVENTS = 8
AM_IO_CHANGED = 13
AM_SIZE_WINDOW = 15
AM_GET_SAMPLE_RATE = 16
AM_GET_BLOCK_SIZE = 17
AM_GET_INPUT_LATENCY = 18
AM_GET_OUTPUT_LATENCY = 19
AM_GET_CURRENT_PROCESS_LEVEL = 23
AM_GET_AUTOMATION_STATE = 24
AM_GET_VENDOR_STRING = 32
AM_GET_PRODUCT_STRING = 33
AM_GET_VENDOR_VERSION = 34
AM_VENDOR_SPECIFIC = 35
AM_CAN_DO = 37
AM_UPDATE_DISPLAY = 42

kVstVersion = 2400
kVstMidiType = 1
kVstMidiEventIsRealtime = 1 << 0
kVstProcessLevelRealtime = 2

EFF_FLAGS_HAS_EDITOR = 1 << 0
EFF_FLAGS_CAN_REPLACING = 1 << 4
EFF_FLAGS_PROGRAM_CHUNKS = 1 << 5
EFF_FLAGS_IS_SYNTH = 1 << 8

# 宿主回复 audioMasterCanDo 时声明支持的能力。
# 只声明真正实现的：audioMasterGetTime 我们返回 NULL（没有走带/时间信息），
# 就不能声明 sendVstTimeInfo；否则插件会据此去取时间信息，拿到空指针后
# 退化成“无 tempo / 无采样位置”的降级路径（Kontakt 会因此关掉一部分实时特性）。
_HOST_CANDO = frozenset([
    "sendVstEvents", "sendVstMidiEvent",
    "sizeWindow", "startStopProcess",
])

# MIDI 消息状态位（与 freepiano 的 SM_MIDI_* 一致）
MIDI_NOTE_OFF = 0x80
MIDI_NOTE_ON = 0x90
MIDI_CC = 0xB0
MIDI_ALL_NOTES_OFF = 0x7B


# --------------------------------------------------------------------------
# 结构体（aeffect.h / aeffectx.h，Windows 下 #pragma pack(8)，ctypes 默认对齐一致）
# --------------------------------------------------------------------------
class ERect(ctypes.Structure):
    """VST2 的 ERect：编辑器矩形（宽高由 right-left / bottom-top 得到）。"""
    _fields_ = [("top", wintypes.SHORT), ("left", wintypes.SHORT),
                ("bottom", wintypes.SHORT), ("right", wintypes.SHORT)]


class AEffect(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("magic", wintypes.LONG),
        ("dispatcher", ctypes.c_void_p),
        ("process", ctypes.c_void_p),
        ("setParameter", ctypes.c_void_p),
        ("getParameter", ctypes.c_void_p),
        ("numPrograms", wintypes.LONG),
        ("numParams", wintypes.LONG),
        ("numInputs", wintypes.LONG),
        ("numOutputs", wintypes.LONG),
        ("flags", wintypes.LONG),
        ("resvd1", ctypes.c_void_p),
        ("resvd2", ctypes.c_void_p),
        ("initialDelay", wintypes.LONG),
        ("realQualities", wintypes.LONG),
        ("offQualities", wintypes.LONG),
        ("ioRatio", ctypes.c_float),
        ("object", ctypes.c_void_p),
        ("user", ctypes.c_void_p),
        ("uniqueID", wintypes.LONG),
        ("version", wintypes.LONG),
        ("processReplacing", ctypes.c_void_p),
        ("processDoubleReplacing", ctypes.c_void_p),
        ("future", ctypes.c_char * 56),
    ]


class VstEvent(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("type", wintypes.LONG),
        ("byteSize", wintypes.LONG),
        ("deltaFrames", wintypes.LONG),
        ("flags", wintypes.LONG),
        ("data", ctypes.c_char * 16),
    ]


class VstMidiEvent(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("type", wintypes.LONG),
        ("byteSize", wintypes.LONG),
        ("deltaFrames", wintypes.LONG),
        ("flags", wintypes.LONG),
        ("noteLength", wintypes.LONG),
        ("noteOffset", wintypes.LONG),
        ("midiData", ctypes.c_char * 4),
        ("detune", ctypes.c_byte),
        ("noteOffVelocity", ctypes.c_byte),
        ("reserved1", ctypes.c_byte),
        ("reserved2", ctypes.c_byte),
    ]


class VstEvents(ctypes.Structure):
    """numEvents + reserved + 变长 events[] 指针数组。"""
    _pack_ = 8
    _fields_ = [
        ("numEvents", wintypes.LONG),
        ("reserved", ctypes.c_void_p),
        ("events", ctypes.c_void_p * 2),
    ]


# 函数原型（VST 全部是 __cdecl，用 CFUNCTYPE）
_HOST_CB = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, wintypes.LONG, wintypes.LONG,
                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float)
_DISPATCH = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, wintypes.LONG, wintypes.LONG,
                             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float)
_PROCESS_REPLACING = ctypes.CFUNCTYPE(None, ctypes.c_void_p,
                                      ctypes.POINTER(ctypes.c_void_p),
                                      ctypes.POINTER(ctypes.c_void_p), wintypes.LONG)
_SET_PARAMETER = ctypes.CFUNCTYPE(None, ctypes.c_void_p, wintypes.LONG, ctypes.c_float)
_GET_PARAMETER = ctypes.CFUNCTYPE(ctypes.c_float, ctypes.c_void_p, wintypes.LONG)
_PLUGIN_MAIN = ctypes.CFUNCTYPE(ctypes.c_void_p, _HOST_CB)


def _mbcs(b):
    return b.split(b"\0", 1)[0].decode("mbcs", "replace") if b else ""


# --------------------------------------------------------------------------
# 插件枚举（与 vsti_enum_plugins 一致：HKLM\SOFTWARE\VST 的 VSTPluginsPath + 额外目录）
# --------------------------------------------------------------------------
def _iter_dlls(root, depth=0):
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        full = os.path.join(root, name)
        try:
            if os.path.isdir(full):
                if depth < 4:
                    for p in _iter_dlls(full, depth + 1):
                        yield p
            elif name.lower().endswith(".dll"):
                yield full
        except OSError:
            continue


def vst_search_dirs(extra_dirs=()):
    dirs = []
    if winreg is not None:
        try:
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\VST", 0, winreg.KEY_READ)
            try:
                path, _ = winreg.QueryValueEx(key, "VSTPluginsPath")
                if path:
                    dirs.append(path)
            except OSError:
                pass
            finally:
                winreg.CloseKey(key)
        except OSError:
            pass
    dirs.extend(d for d in extra_dirs if d)
    return dirs


def enumerate_vst_plugins(extra_dirs=()):
    """递归列出 VST 目录下的 *.dll（与 freepiano 一样不做加载探测，加载时验证）。"""
    seen, out = set(), []
    for d in vst_search_dirs(extra_dirs):
        for p in _iter_dlls(d):
            if p not in seen:
                seen.add(p)
                out.append({"path": p, "name": os.path.basename(p)})
    return out


# --------------------------------------------------------------------------
# 宿主回调（Plug-in -> Host）
# --------------------------------------------------------------------------
def _make_host_callback(state):
    """state: dict，向回调提供当前 sampleRate / blockSize。"""

    def host_cb(effect, opcode, index, value, ptr, opt):
        if opcode == AM_VERSION:
            return kVstVersion
        if opcode == AM_CURRENT_ID or opcode == AM_IDLE:
            return 0
        if opcode == AM_GET_SAMPLE_RATE:
            return int(state.get("sampleRate", 44100))
        if opcode == AM_GET_BLOCK_SIZE:
            return int(state.get("blockSize", 512))
        if opcode == AM_GET_INPUT_LATENCY or opcode == AM_GET_OUTPUT_LATENCY:
            return 0
        if opcode == AM_GET_CURRENT_PROCESS_LEVEL:
            return kVstProcessLevelRealtime
        if opcode == AM_GET_AUTOMATION_STATE:
            return 0
        if opcode in (AM_GET_VENDOR_STRING, AM_GET_PRODUCT_STRING):
            if ptr:
                name = b"FreePiano-Web"
                ctypes.memmove(ptr, name, len(name) + 1)
                return 1
            return 0
        if opcode == AM_GET_VENDOR_VERSION:
            return 1
        if opcode == AM_CAN_DO:
            if ptr:
                s = _mbcs(ctypes.string_at(ptr))
                return 1 if s in _HOST_CANDO else 0
            return 0
        if opcode == AM_SIZE_WINDOW:
            # audioMasterSizeWindow(width, height)：width 走 index，height 走 value。
            # 插件（例如 Kontakt 切换视图/缩放 UI）会在这里要求改窗口尺寸，
            # 宿主应该把窗口客户区调到这个尺寸，否则就会露出空白或拉伸变形。
            try:
                w, h = int(index), int(value)
            except (TypeError, ValueError):
                w, h = 0, 0
            if w > 0 and h > 0:
                state["editorW"] = w
                state["editorH"] = h
                cb = state.get("on_size")
                if cb is not None:
                    try:
                        cb(w, h)
                    except Exception:  # noqa: BLE001
                        pass
            return 1
        if opcode in (AM_IO_CHANGED, AM_UPDATE_DISPLAY, AM_AUTOMATE,
                      AM_PROCESS_EVENTS, AM_GET_TIME, AM_VENDOR_SPECIFIC):
            if opcode in (AM_AUTOMATE, AM_UPDATE_DISPLAY, AM_IO_CHANGED):
                # 插件自己改了参数/输出映射：记脏标记，宿主据此自动保存 chunk
                state["dirty_at"] = time.time()
            return 0
        return 0

    return host_cb


# --------------------------------------------------------------------------
# VST 插件封装
# --------------------------------------------------------------------------
class VSTPlugin(object):
    # 交给 processReplacing 的指针数组容量（VST2 约定最多 64 通道，与 freepiano 同）
    SLOTS = 64

    def __init__(self, path):
        self.path = path
        self.dll = None
        self.effect = None          # AEffect 视图（内存归插件所有）
        self._addr = 0              # AEffect* 原始地址
        self._dispatch = None
        self._process_replacing = None
        self._set_parameter = None
        self._get_parameter = None
        self._state = {"sampleRate": 44100.0, "blockSize": 512}
        self.editor_opened = False   # effEditOpen 之后、effEditClose 之前为 True
        self._host_cb = None        # 保持宿主回调引用，防止被 GC
        self._midi_lock = threading.Lock()
        # 待发送的 MIDI 事件：(入队时刻, b0, b1, b2)。
        # 必须带时间戳：插件未 running（正在加载/启动）期间事件会堆积，
        # 若无时间戳会在启动后的第一个 block 里一次性全部发出 -> 爆音。
        self._midi_events = []
        self.midi_event_ttl = 0.15  # 秒：超过这个窗口仍未送出的事件直接丢弃
        self.midi_dropped = 0       # 被丢弃的事件计数（诊断用）
        self._events_buf = None     # VstMidiEvent 数组
        self._events_ptrs = None    # VstEvent* 指针数组
        self._events_hdr = None     # VstEvents 头
        self._max_events = 256
        self.running = False
        # effStartProcess/effStopProcess 是“整条音频流”的边界（VST2 规范）：
        # start() 里发一次、stop() 里发一次。绝不能每块都发 —— 实测 Kontakt
        # 收到 effStopProcess 就把所有发声的音符掐掉，每块发一次的结果是
        # 每个音只剩第一块的几十毫秒，听感就是按键一声“噗”（打屁声）。
        self._streaming = False
        self.sample_rate = 44100.0
        self.block_size = 512
        self.num_in = 0
        self.num_out = 0
        self._in_bufs = []
        self._out_bufs = []
        self._in_ptrs = None
        self._out_ptrs = None
        self._scratch = None
        self._buf_channels = (0, 0)   # 上次建缓冲时的 (num_in, num_out)
        self.nan_blocks = 0           # 输出里出现 NaN/Inf 的块数（已清零，仅计数）

    # ---------------- 加载 / 卸载 ----------------
    def load(self):
        """加载 DLL 并创建插件实例。"""
        # VST 入口是 __cdecl，必须用 CDLL（WinDLL 是 stdcall，会炸调用栈）
        self.dll = ctypes.CDLL(self.path)
        entry = None
        for name in ("VSTPluginMain", "main"):
            try:
                entry = getattr(self.dll, name)
                break
            except AttributeError:
                continue
        if entry is None:
            raise RuntimeError("找不到 VSTPluginMain/main 导出：%s" % self.path)
        entry.restype = ctypes.c_void_p
        entry.argtypes = [_HOST_CB]

        self._host_cb = _HOST_CB(_make_host_callback(self._state))
        addr = entry(self._host_cb)
        if not addr:
            raise RuntimeError("VSTPluginMain 返回空指针")
        return self.attach(addr)

    def attach(self, addr):
        """接管一个已存在的 AEffect 实例（load() 内部或测试使用）。"""
        effect = AEffect.from_address(addr)
        if effect.magic != kEffectMagic:
            raise RuntimeError("不是有效的 VST 插件（magic 不匹配）")
        self.effect = effect
        self._addr = addr

        self._dispatch = _DISPATCH(ctypes.c_void_p(effect.dispatcher).value)
        self._process_replacing = _PROCESS_REPLACING(
            ctypes.c_void_p(effect.processReplacing).value)
        self._set_parameter = _SET_PARAMETER(ctypes.c_void_p(effect.setParameter).value)
        self._get_parameter = _GET_PARAMETER(ctypes.c_void_p(effect.getParameter).value)

        self.num_in = int(effect.numInputs)
        self.num_out = int(effect.numOutputs)

        # 打开序列（与 vsti_load_plugin 一致）
        self.dispatch(EFF_OPEN, 0, 0, None, 0.0)
        self.dispatch(EFF_BEGIN_SET_PROGRAM, 0, 0, None, 0.0)
        self.dispatch(EFF_SET_PROGRAM, 0, 0, None, 0.0)
        self.dispatch(EFF_END_SET_PROGRAM, 0, 0, None, 0.0)
        return self

    def refresh_io(self):
        """重读 AEffect 的通道数，返回是否发生变化。

        Kontakt 这类多输出乐器会在加载/恢复 chunk 之后通过 audioMasterIOChanged
        声明“numInputs / numOutputs 变了”。宿主必须重读这两个字段并按新通道数
        重建缓冲：指针数组不够长时插件会往数组外的地址写，症状就是声音变成
        一堆无法解释的垃圾（音高还对，因为时序没变）。
        """
        if self.effect is None:
            return False
        try:
            ni, no = int(self.effect.numInputs), int(self.effect.numOutputs)
        except Exception:  # noqa: BLE001
            return False        # 测试替身/非 AEffect 对象：当作没变化
        if (ni, no) == (self.num_in, self.num_out):
            return False
        self.num_in, self.num_out = ni, no
        return True

    def unload(self):
        if self.effect is not None:
            try:
                if self.running:
                    self.stop()
                self.dispatch(EFF_CLOSE, 0, 0, None, 0.0)
            except Exception:  # noqa: BLE001
                pass
        self.effect = None
        self._dispatch = None
        self.dll = None  # 释放引用，进程退出时由 Windows 卸载
        self.running = False
        self._streaming = False

    # ---------------- dispatcher ----------------
    def dispatch(self, opcode, index=0, value=0, ptr=None, opt=0.0):
        if self._dispatch is None:
            raise RuntimeError("插件未加载")
        return self._dispatch(ctypes.c_void_p(self._addr), opcode, index,
                              ctypes.c_void_p(value), ptr, opt)

    def get_string(self, opcode, size=64):
        buf = ctypes.create_string_buffer(size)
        self.dispatch(opcode, 0, 0, buf, 0.0)
        return _mbcs(buf.raw)

    # ---------------- 状态块（chunk）：DAW 保存音源配置靠的就是这个 ----------------
    @property
    def dirty_at(self):
        """插件最近一次报告“我变了”的时间戳（audioMasterAutomate 等），0 表示没变过。"""
        return float(self._state.get("dirty_at", 0.0))

    def mark_dirty(self):
        """宿主自己改了参数/程序（走 setParameter 不会触发 audioMasterAutomate）。"""
        self._state["dirty_at"] = time.time()

    def set_size_callback(self, fn):
        """audioMasterSizeWindow 回调：插件要求改编辑器尺寸时通知宿主。"""
        self._state["on_size"] = fn

    @property
    def size_request(self):
        """插件最近一次通过 audioMasterSizeWindow 请求的 (宽, 高)，没有则 (0, 0)。"""
        return (int(self._state.get("editorW", 0)), int(self._state.get("editorH", 0)))

    def get_chunk(self, program=False):
        """effGetChunk -> bytes。index=0 取整个 bank（插件全部状态），1 取当前程序。

        Kontakt 这类插件的 chunk 里装着「加载了哪个库/哪个乐器/输出映射/参数」，
        采样本身不在里面（只存引用），所以换机器要先装同样的库。
        """
        if self.effect is None:
            raise RuntimeError("插件未加载")
        buf = ctypes.c_void_p()
        size = int(self.dispatch(EFF_GET_CHUNK, 1 if program else 0, 0,
                                 ctypes.byref(buf), 0.0) or 0)
        if size <= 0 or not buf.value:
            return b""
        return ctypes.string_at(buf.value, size)

    def set_chunk(self, data, program=False):
        """effSetChunk：把上次保存的状态块塞回去（恢复音源配置）。

        返回值语义各家不同：Kontakt 恢复成功也返回 0（实测），按 bool() 判会把
        成功当失败（界面就报红字，还会误判成“上次没保存”）。所以这里以“调用
        没有抛异常”为准，原始返回值留在 _state 里供诊断。
        """
        if self.effect is None:
            raise RuntimeError("插件未加载")
        data = bytes(data or b"")
        if not data:
            return False
        buf = ctypes.create_string_buffer(data, len(data))
        ret = self.dispatch(EFF_SET_CHUNK, 1 if program else 0,
                            len(data), buf, 0.0)
        self._state["last_set_chunk"] = int(ret or 0)
        return True

    # ---------------- 编辑器（effEditOpen 需要父窗口 HWND） ----------------
    def editor_rect(self):
        """effEditGetRect -> (宽, 高)；没有编辑器时返回 (0, 0)。"""
        if self.effect is None or not (int(self.effect.flags) & EFF_FLAGS_HAS_EDITOR):
            return (0, 0)
        ptr = ctypes.c_void_p()
        try:
            self.dispatch(EFF_EDIT_GET_RECT, 0, 0, ctypes.byref(ptr), 0.0)
        except Exception:  # noqa: BLE001
            return (0, 0)
        if not ptr.value:
            return (0, 0)
        r = ERect.from_address(ptr.value)
        return (max(0, int(r.right) - int(r.left)), max(0, int(r.bottom) - int(r.top)))

    def editor_open(self, hwnd):
        self.editor_opened = True
        return bool(self.dispatch(EFF_EDIT_OPEN, 0, 0,
                                  ctypes.c_void_p(int(hwnd)), 0.0))

    def editor_close(self):
        if self.effect is None:
            return
        self.editor_opened = False
        try:
            self.dispatch(EFF_EDIT_CLOSE, 0, 0, None, 0.0)
        except Exception:  # noqa: BLE001
            pass

    def editor_idle(self):
        if self.effect is None or not self.editor_opened:
            return
        try:
            self.dispatch(EFF_EDIT_IDLE, 0, 0, None, 0.0)
        except Exception:  # noqa: BLE001
            pass

    # ---------------- 配置 ----------------
    def start(self, sample_rate, block_size):
        """按 vsti_update_config 的顺序重配：mains off -> samplerate/blocksize -> mains on。

        VST2 没有 VST3 那样 setActive / setProcessing 两级开关：effMainsChanged(0)
        一次就同时完成“停止处理 + 置为非活动”。因此这里的顺序等价于 VST3 的
            setProcessing(false) -> setActive(false) -> setupProcessing(new)
            -> setActive(true) -> setProcessing(true)
        采样率与块大小属于“处理过程中不可变”的静态配置，只能在这个非活动窗口内下发；
        mains on 之后插件才按新配置重建内部资源（Kontakt 的引擎重建就在这里）。

        参数没变且已在跑时直接返回：无谓的 mains off/on 会打断正在响的音。
        """
        if self.effect is None:
            raise RuntimeError("插件未加载")
        sr, n = float(sample_rate), int(block_size)
        # 插件可能在加载/换 chunk 后通过 audioMasterIOChanged 改了通道数，
        # 那么“当前缓冲”的通道数就和插件声明的不一致了，必须跟着重配
        self.refresh_io()
        channels_changed = (self._buf_channels != (self.num_in, self.num_out))
        if (self.running and not channels_changed
                and sr == self.sample_rate and n == self.block_size):
            return False
        # 先降下 running：音频线程只认这个标志。否则它会在 mains off、
        # 重新分配 buffer 的过程中继续进插件（用旧 block_size 读新 buffer）。
        self.running = False
        # 重配前先把上一条“流”收尾（STOP_PROCESS 只能与 START_PROCESS 成对，
        # 且顺序必须是 停流 -> mains off -> ... -> mains on -> 起流）
        if self._streaming:
            self._streaming = False
            self.dispatch(EFF_STOP_PROCESS, 0, 0, None, 0.0)
        self.sample_rate = sr
        self.block_size = n
        self._state["sampleRate"] = sr
        self._state["blockSize"] = n

        # 启动前积压的事件属于“未就绪阶段”，直接丢弃；
        # 否则会在启动后的第一个 block 里一次性全发出去（爆音）
        with self._midi_lock:
            if self._midi_events:
                self.midi_dropped += len(self._midi_events)
                self._midi_events.clear()

        # 1) 非活动：setProcessing(false) + setActive(false)
        self.dispatch(EFF_MAINS_CHANGED, 0, 0, None, 0.0)
        # 2) 只在非活动时下发静态配置（setupProcessing 的等价物）
        self.dispatch(EFF_SET_SAMPLE_RATE, 0, 0, None, float(self.sample_rate))
        self.dispatch(EFF_SET_BLOCK_SIZE, 0, self.block_size, None, 0.0)

        # 3) 宿主侧缓冲先按新块大小就绪，再激活：插件在 mains on 里可能立刻
        #    查询采样率/块大小并预分配内部资源，此时看到的必须已是新配置
        n = self.block_size
        self._in_bufs = [np.zeros(n, dtype=np.float32) for _ in range(max(self.num_in, 1))]
        self._out_bufs = [np.zeros(n, dtype=np.float32) for _ in range(max(self.num_out, 1))]
        # 指针数组固定 SLOTS 项，与 freepiano 的 float *outputs[64] 一致：
        # 插件若在运行中把 numOutputs 加多（IOChanged 只有事后才能看到），
        # 多出来的写会落在同一块 scratch 上，而不是踩到堆里的任意地址。
        self._scratch = np.zeros(n, dtype=np.float32)
        scratch = self._scratch.ctypes.data
        self._buf_channels = (self.num_in, self.num_out)
        self._in_ptrs = (ctypes.c_void_p * self.SLOTS)()
        self._out_ptrs = (ctypes.c_void_p * self.SLOTS)()
        for i in range(self.SLOTS):
            self._in_ptrs[i] = (self._in_bufs[i].ctypes.data
                               if i < len(self._in_bufs) else scratch)
            self._out_ptrs[i] = (self._out_bufs[i].ctypes.data
                                 if i < len(self._out_bufs) else scratch)

        # 4) 激活：setActive(true) + setProcessing(true)
        self.dispatch(EFF_MAINS_CHANGED, 0, 1, None, 0.0)

        # 5) 起流：整条流只发一次（规范里的 vsti_start_process）。
        #    实测 Kontakt 对它的反应是“音频线程开始跑”，而 effStopProcess 会
        #    立刻掐掉所有正在发声的音 —— 所以这两个只能在流的首尾各一次。
        self.dispatch(EFF_START_PROCESS, 0, 0, None, 0.0)
        self._streaming = True

        # 初始化（mains off/on、改采样率、分配 buffer，Kontakt 要几十~几百 ms）
        # 完成之后，把这期间堆下来的事件一次性清掉，并且和 running=True 在同一把锁里
        # 原子完成：否则“清完 -> 置位”之间的空档进来的事件会留到第一个 block，
        # 以 deltaFrames=0 一次性弹出，就是那声爆音。
        with self._midi_lock:
            dropped = len(self._midi_events)
            if dropped:
                self.midi_dropped += dropped
                self._midi_events.clear()
            self.running = True
        return True

    def stop(self):
        # 收流必须在 mains off 之前：先停“流”，再让插件变成非活动
        if self.effect is not None and self._streaming:
            self._streaming = False
            self.dispatch(EFF_STOP_PROCESS, 0, 0, None, 0.0)
        if self.effect is not None and self.running:
            self.dispatch(EFF_MAINS_CHANGED, 0, 0, None, 0.0)
        self.running = False
        # 停止后残留的按键事件不该带到下次启动
        with self._midi_lock:
            if self._midi_events:
                self.midi_dropped += len(self._midi_events)
                self._midi_events.clear()
        self._in_bufs = []
        self._out_bufs = []
        self._in_ptrs = None
        self._out_ptrs = None
        self._scratch = None

    # ---------------- MIDI ----------------
    @staticmethod
    def _is_release(b0, b1, b2):
        """必须送达的事件：note off / All Sound Off(120) / All Notes Off(123)。

        TTL 只该丢“迟到的 note on”（迟到会变成错拍/爆音）；
        丢 note off 反而会让插件挂音（残音），比少弹一下严重得多。
        """
        st = b0 & 0xF0
        if st == MIDI_NOTE_OFF:
            return True
        if st == MIDI_NOTE_ON and b2 == 0:
            return True
        return st == MIDI_CC and b1 in (120, 123)

    def send_midi(self, b0, b1, b2=0):
        """线程安全入队（音频线程在 process() 时统一发送）。

        TTL 在**入队时**就要生效：插件未 running（未加载完/未启动/驱动断开）时
        没有 process()，只在出队时判 TTL 等于永远不判，队列会一直涨到 _max_events
        上限才靠“丢最旧”兜住。这里据此把过期的 note on 就地淘汰。
        """
        now = time.perf_counter()
        ttl = self.midi_event_ttl
        with self._midi_lock:
            ev = self._midi_events
            # 正常出队时队列只有 0~2 条，只有“没在出队”时才会变长，才需要扫
            if ttl and len(ev) >= 8:
                kept = []
                for e in ev:
                    if (len(e) == 4 and now - e[0] > ttl
                            and not self._is_release(e[1], e[2], e[3])):
                        self.midi_dropped += 1     # 过期且可丢：记一笔
                        continue
                    kept.append(e)
                ev = kept
                self._midi_events = ev
            if len(ev) >= self._max_events:
                ev.pop(0)   # 满则丢最旧的，保留最新输入
                self.midi_dropped += 1
            ev.append((now, b0 & 0xFF, b1 & 0xFF, b2 & 0xFF))

    def pending_count(self):
        """待送出事件数（诊断用：能直观看到“堆积”有没有发生）。"""
        with self._midi_lock:
            return len(self._midi_events)

    def note_on(self, note, velocity=100, channel=0):
        self.send_midi(MIDI_NOTE_ON | (channel & 0x0F), note & 0x7F, velocity & 0x7F)

    def note_off(self, note, channel=0):
        self.send_midi(MIDI_NOTE_OFF | (channel & 0x0F), note & 0x7F, 0)

    def all_notes_off(self, channel=0):
        self.send_midi(MIDI_CC | (channel & 0x0F), MIDI_ALL_NOTES_OFF, 0)

    def _flush_events(self):
        now = time.perf_counter()
        ttl = self.midi_event_ttl
        with self._midi_lock:
            pending = self._midi_events
            self._midi_events = []
        events = []
        for item in pending:
            if len(item) == 4:
                t, b0, b1, b2 = item
            else:                      # 兼容旧格式（无时间戳）
                t, (b0, b1, b2) = now, item
            # 过期：太晚送到会变成爆音/错拍。但 off 类事件必须送达，否则挂音
            if ttl and now - t > ttl and not self._is_release(b0, b1, b2):
                self.midi_dropped += 1
                continue
            events.append((b0, b1, b2))
        if not events:
            return
        n = len(events)
        if self._events_buf is None or len(self._events_buf) < n:
            self._events_buf = (VstMidiEvent * max(n, 64))()
            self._events_ptrs = (ctypes.c_void_p * max(n, 64))()
            # VstEvents 的 events[] 是变长数组：分配 16 字节头 + n 个指针槽，
            # 直接用 c_void_p 数组布局（slot0=numEvents+pad, slot1=reserved, slot2+=events）
            self._events_hdr = (ctypes.c_void_p * (2 + max(n, 64)))()

        hdr = self._events_hdr
        base = ctypes.addressof(self._events_buf)
        esize = ctypes.sizeof(VstMidiEvent)
        for i, (b0, b1, b2) in enumerate(events):
            e = self._events_buf[i]
            e.type = kVstMidiType
            e.byteSize = esize
            e.deltaFrames = 0
            e.flags = kVstMidiEventIsRealtime
            e.noteLength = 0
            e.noteOffset = 0
            e.midiData = bytes((b0, b1, b2, 0))
            e.detune = 0
            e.noteOffVelocity = 0
            e.reserved1 = 0
            e.reserved2 = 0
            self._events_ptrs[i] = base + i * esize
        ctypes.cast(ctypes.addressof(hdr), ctypes.POINTER(wintypes.LONG))[0] = n
        hdr[1] = None  # reserved
        for i in range(n):
            hdr[2 + i] = self._events_ptrs[i]
        self.dispatch(EFF_PROCESS_EVENTS, 0, 0, ctypes.addressof(hdr), 0.0)

    # ---------------- 音频处理 ----------------
    def process(self, asio_inputs=(), n=None):
        """处理一个 block。asio_inputs: 已读取的 ASIO 输入 float32 数组列表。
        返回插件的 float32 输出数组列表（numOutputs 个）。"""
        if self.effect is None or not self.running:
            return None
        if n is None:
            n = self.block_size
        # 重配窗口内驱动可能给出比插件当前配置更大的块（驱动已按新参数回调，
        # 而插件还没 start）：直接跳过这一块，绝不让插件越界读写。
        if n > self.block_size:
            return None

        self._flush_events()

        # synth 忽略输入；有效果器输入时喂 ASIO 输入，其余补零
        for i in range(min(self.num_in, len(self._in_bufs))):
            buf = self._in_bufs[i]
            if i < len(asio_inputs) and asio_inputs[i] is not None:
                np.copyto(buf, asio_inputs[i][:n])
            else:
                buf[:n] = 0.0

        # 这里**不发** start/stop process：它们是整条流的边界（见 start()/stop()）。
        # 曾经每块都发一对，实测 Kontakt 收到 effStopProcess 就把所有发声的音符
        # 掐掉，听感是每按一个键只有第一块（≈11ms）噗一声 —— 就是“打屁声”。
        # Pianoteq 对此无感（忽略这两个 opcode），所以只有 Kontakt 暴露。
        in_p = ctypes.cast(self._in_ptrs, ctypes.POINTER(ctypes.c_void_p))
        out_p = ctypes.cast(self._out_ptrs, ctypes.POINTER(ctypes.c_void_p))
        self._process_replacing(ctypes.c_void_p(self._addr), in_p, out_p, n)
        # 插件偶发输出 NaN/Inf（刚 start、切 preset、内部缓冲未初始化）：
        # 就地清零。否则会写进驱动（astype(int32) 得到 INT_MIN = 爆音），
        # 或者落进数据集 / 复述的推理输入里。
        for buf in self._out_bufs:
            seg = buf[:n]
            if not np.isfinite(seg).all():
                seg[np.isnan(seg)] = 0.0
                seg[np.isinf(seg)] = 0.0
                self.nan_blocks += 1
        return self._out_bufs

    # ---------------- 信息 / 程序 / 参数 ----------------
    def info(self):
        if self.effect is None:
            return {}
        name = self.get_string(EFF_GET_EFFECT_NAME) or os.path.basename(self.path)
        return {
            "path": self.path,
            "name": name,
            "vendor": self.get_string(EFF_GET_VENDOR_STRING),
            "product": self.get_string(EFF_GET_PRODUCT_STRING),
            "version": int(self.effect.version),
            "num_programs": int(self.effect.numPrograms),
            "num_params": int(self.effect.numParams),
            "num_inputs": self.num_in,
            "num_outputs": self.num_out,
            "is_synth": bool(self.effect.flags & EFF_FLAGS_IS_SYNTH),
            "has_editor": bool(self.effect.flags & EFF_FLAGS_HAS_EDITOR),
        }

    def programs(self):
        """程序名列表（优先 effGetProgramNameIndexed）。"""
        out = []
        if self.effect is None:
            return out
        for i in range(int(self.effect.numPrograms)):
            buf = ctypes.create_string_buffer(64)
            if self.dispatch(EFF_GET_PROGRAM_NAME_INDEXED, i, 0, buf, 0.0):
                out.append(_mbcs(buf.raw) or ("Program %d" % i))
            else:
                self.dispatch(EFF_SET_PROGRAM, 0, i, None, 0.0)
                buf2 = ctypes.create_string_buffer(64)
                self.dispatch(EFF_GET_PROGRAM_NAME, 0, 0, buf2, 0.0)
                out.append(_mbcs(buf2.raw) or ("Program %d" % i))
        return out

    def set_program(self, index):
        if self.effect is None:
            return False
        self.dispatch(EFF_BEGIN_SET_PROGRAM, 0, 0, None, 0.0)
        self.dispatch(EFF_SET_PROGRAM, 0, int(index), None, 0.0)
        self.dispatch(EFF_END_SET_PROGRAM, 0, 0, None, 0.0)
        return True

    def get_program(self):
        if self.effect is None:
            return 0
        return int(self.dispatch(EFF_GET_PROGRAM, 0, 0, None, 0.0) or 0)

    def params(self, limit=64):
        out = []
        if self.effect is None:
            return out
        for i in range(min(int(self.effect.numParams), limit)):
            name = ctypes.create_string_buffer(64)
            self.dispatch(EFF_GET_PARAM_NAME, i, 0, name, 0.0)
            label = ctypes.create_string_buffer(64)
            self.dispatch(EFF_GET_PARAM_LABEL, i, 0, label, 0.0)
            disp = ctypes.create_string_buffer(64)
            self.dispatch(EFF_GET_PARAM_DISPLAY, i, 0, disp, 0.0)
            out.append({
                "index": i,
                "name": _mbcs(name.raw) or ("Param %d" % i),
                "label": _mbcs(label.raw),
                "display": _mbcs(disp.raw),
                "value": self.get_param(i),
            })
        return out

    def set_param(self, index, value):
        if self.effect is None:
            return False
        self._set_parameter(ctypes.c_void_p(self._addr), int(index), float(value))
        return True

    def get_param(self, index):
        if self.effect is None:
            return 0.0
        return float(self._get_parameter(ctypes.c_void_p(self._addr), int(index)))
