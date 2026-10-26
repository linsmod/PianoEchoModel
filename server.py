# -*- coding: utf-8 -*-
"""
server.py -- ASIO -> SSE 服务器（仅 Python 标准库 + numpy）

用法：
    pip install -r requirements.txt      # 只需 numpy
    python server.py [端口]              # 默认 8080，建议用 32 位 Python

接口：
    GET  /                前端页面
    GET  /api/devices     枚举 ASIO 设备
    GET  /api/state       当前状态快照
    GET  /api/stream      SSE：每个 bufferSwitch 推送一帧 RMS/Peak 电平
    GET  /api/session     当前会话信息 + 全部会话
    POST /api/session/keepalive  手动续期
    POST /api/session/close      结束会话并回收其全部资源（页面关闭时用 sendBeacon）
    POST /api/open        {"index": 0}
    POST /api/start       创建缓冲并开始采集
    POST /api/stop        停止并释放缓冲
    POST /api/close       关闭驱动
    POST /api/panel       打开驱动控制面板
    POST /api/tone        {"enable": true}  输出 440Hz 测试音

会话模型：
    cookie `asio_sid` 标识会话；会话持有 SSE 队列与音符记账。
    还有 SSE 连接或还在请求就续期；断线后 TTL 内重连复用同一会话；
    会话结束（显式关闭 / TTL 到期 / 服务退出）时释放该会话全部资源，
    最后一个会话消失才关闭 ASIO 设备、卸载 VST。
"""

import json
import logging
import os
import queue
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from asio_engine import AsioEngine, enumerate_drivers
from midi_input import enumerate_midi_devices
from sessions import SessionStore, CLOSE_SENTINEL
from vst_host import enumerate_vst_plugins, vst_search_dirs
from echo_bridge import EchoBridge
from model_index import list_models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

COOKIE_NAME = "asio_sid"
# 会话保持时长：页面关掉/断网后 TTL 内重连复用同一会话，超时才回收全部资源
# （环境变量 ASIO_SESSION_TTL 可覆盖。曾临时调成 10s 观察回收，已恢复 60——
#   太短时网络抖动/息屏几秒就触发全量回收，页面表现为频繁"会话已结束"）
SESSION_TTL = float(os.environ.get("ASIO_SESSION_TTL", "60"))

# ---------------- MIDI 时间线落盘（传输停止时一句一档） ----------------
# 通道区分归属（与页面图例同色）：
#   0 = WebUI（MIDI2）  1 = 用户设备（MIDI1）  2 = PianoModel（MIDI3）
# format 0 单轨、PPQ 480、120BPM（1s = 960 tick），时间相对本句第一个音。
_ROLL_CH = {"local": 0, "midi": 1, "echo": 2}
_ROLL_PPQ = 480
# 已落盘的复述结果：request_id -> {"in": path, "out": path}。同一个结果重复送
# （页面重连后重放状态帧）不重复落盘——"1 个结果 - 1 组文件"。
_ECHO_SAVED = {}
# requestId 白名单：服务端生成的都是 p+hex8；来自请求体的 rid 先过这道闸，
# 不合法（路径注入面）就地换新的，不让它进文件名
_RID_RE = re.compile(r"^[a-z0-9]{1,16}$")


def _safe_rid(rid):
    rid = str(rid or "").strip()
    return rid if _RID_RE.match(rid) else "p" + uuid.uuid4().hex[:8]


def _rec_path(name):
    """recordings 落盘路径：YYMMDD_<name>.mid；重名（uuid8 撞了/同 rid 重送）
    加序号后缀，永不覆盖。日期只到天——文件系统时间属性已经到秒，文件名
    里不再重复时间戳。"""
    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    stem = "%s_%s" % (time.strftime("%y%m%d"), name)
    out = os.path.join(RECORDINGS_DIR, stem + ".mid")
    n = 1
    while os.path.exists(out):
        out = os.path.join(RECORDINGS_DIR, "%s_%d.mid" % (stem, n))
        n += 1
    return out


def _echo_tag():
    """模型身份（out 文件名用）：ckpt 相对路径末两段 → <tag>-<LAST|BEST>。
    如 runs/bridge/chroma12_b1/last.pt → chroma12_b1-LAST。"""
    ck = (echo.model_status() or {}).get("ckpt") or ""
    parts = [p for p in str(ck).replace("\\", "/").split("/") if p]
    if len(parts) >= 2:
        tag, stem = parts[-2], parts[-1]
    elif parts:
        tag, stem = "model", parts[-1]
    else:
        tag, stem = "model", "ckpt"
    if stem.lower().endswith(".pt"):
        stem = stem[:-3]
    return "%s-%s" % (tag, stem.upper()[:24])


def _vlq(n):
    """MIDI delta-time 可变长度编码。"""
    n = max(0, int(n))
    b = [n & 0x7F]
    n >>= 7
    while n:
        b.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(b))


def _roll_meta_event(kind, payload):
    # delta 0 + FF <kind> <len> <payload>：meta 事件前同样必须有时值
    return b"\x00" + bytes([0xFF, kind]) + _vlq(len(payload)) + payload


def write_roll_mid(notes, path, meta="", base=None):
    """把一次传输（一句）的音符写成 Standard MIDI File。

    notes: [{note, t0(ms), t1(ms), velocity, src}]，src ∈ local/midi/echo；
    t1 为空的音跳过（页面停止时会先把挂音收尾再送上来）。
    base: 时间原点（ms 墙钟）。None = 最早音（roll_*.mid 句子口径）；
    显式传入（如模型批的 REC 窗起点）则文件里保留音相对窗口的绝对位置，
    与卷帘 canvas 同一坐标系（echo_*.mid 用，不做「最早音=0」的平移）。
    """
    evs = []
    notes = [n for n in notes if n.get("t1") is not None]
    if notes:
        if base is None:
            base = min(float(n["t0"]) for n in notes)
        for n in notes:
            ch = _ROLL_CH.get(n.get("src") or "local", 0)
            note = max(0, min(127, int(n.get("note", 60))))
            vel = max(1, min(127, int(n.get("velocity") or 100)))
            on = max(0, int(round((float(n["t0"]) - base) * 0.96)))
            off = max(on + 1, int(round((float(n["t1"]) - base) * 0.96)))
            evs.append((on, 1, note, vel, ch))
            evs.append((off, 0, note, 0, ch))
    evs.sort(key=lambda e: (e[0], e[1]))      # 同一 tick 先 off 后 on
    data = bytearray()
    data += b"\x00\xff\x51\x03\x07\xa1\x20"   # tempo 120BPM（500000us/四分音符）
    if meta:
        data += _roll_meta_event(0x01, str(meta).encode("utf-8"))   # text
    data += _roll_meta_event(0x03, "roll".encode("utf-8"))          # track name
    last = 0
    for tick, kind, note, vel, ch in evs:
        data += _vlq(tick - last)
        last = tick
        data += bytes([(0x90 if kind else 0x80) | ch, note, vel])
    data += b"\x00\xff\x2f\x00"               # end of track
    hdr = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") \
        + (1).to_bytes(2, "big") + _ROLL_PPQ.to_bytes(2, "big")
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(b"MTrk" + len(data).to_bytes(4, "big") + bytes(data))
    return path

def _setup_logging():
    """进程级落盘日志：FileHandler **覆盖模式**（logs/server.log，每次启动重写）
    + 控制台。

    以前所有错误只进控制台（HTTP 访问日志还关着），进程窗口一关现场就没了，
    "切驱动没反应/音符不上卷轴"这类问题无从回查。子模块（asio/session/echo）
    各自 getLogger，在这里统一挂 handler；handlers 判空防止重复挂载。
    用覆盖不用追加/滚动：老日志翻旧账容易误导现场排查，每次启动只留本次现场。
    """
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    root = logging.getLogger()
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        os.makedirs(LOGS_DIR, exist_ok=True)
        fh = logging.FileHandler(os.path.join(LOGS_DIR, "server.log"),
                                 mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
        sh = logging.StreamHandler()      # 控制台保留：有窗口时仍可直接看
        sh.setFormatter(fmt)
        root.addHandler(sh)
    root.setLevel(logging.INFO)


_setup_logging()
log = logging.getLogger("server")


engine = AsioEngine()
engine.start()
store = SessionStore(engine, ttl=SESSION_TTL)
# 复述（模型听音频再弹回来）：模型直接在本进程里推理（inference.PianoInference，
# torch 延迟加载；server.py 需用 H:\Python\Python310\python.exe 启动）
echo = EchoBridge(engine, {"ckpt": os.environ.get("ECHO_CKPT"),
                           "stats": os.environ.get("ECHO_STATS")})
# 会话回收时的复述软清理：停掉正在回弹的线程/挂音、清预测批缓存（echo.last），
# 下一个连上来的页面初值帧不带旧结果（引擎侧的 soft_clean 由 sessions 自己调）
store.on_closed = lambda reason: echo.soft_clean()
# beacon 关闭被新页面认领撤销时同样清（刷新 = 软 clean 一次，两条时序都覆盖）
store.on_reclaimed = lambda: echo.soft_clean()
# 一直盯着 ckpt：训练脚本一覆盖文件就后台重建并热替换（正在跑的推理用旧模型
# 跑完，之后的请求自动用新的；加载失败保留旧模型继续服务）
try:
    echo.infer.start_watch(
        interval=float(os.environ.get("ECHO_WATCH_SEC", "2")),
        min_interval=float(os.environ.get("ECHO_WATCH_MIN_SEC", "0")))
except Exception as _e:      # noqa: BLE001
    log.warning("监听 ckpt 失败: %s", _e)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "AsioSse/1.0"
    # 关掉 Nagle：响应头与 body 是两次 write，电平/SSE 帧也是小包多发，
    # 合并在一起等 ACK 会平白多出几十毫秒（弹奏延迟、卷轴延迟的直接来源）
    disable_nagle_algorithm = True
    _pending_cookie = None

    # ---------- 会话 ----------
    def _cookies(self):
        out = {}
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k:
                out[k] = v
        return out

    def _ensure_session(self):
        """取（或新建）会话；新会话会下发 cookie。"""
        sid = self._cookies().get(COOKIE_NAME)
        sess, created = store.get_or_create(sid)
        if created or sess.sid != sid:
            self._pending_cookie = (
                "%s=%s; Path=/; Max-Age=86400; SameSite=Lax" % (COOKIE_NAME, sess.sid))
        return sess

    def _flush_cookie(self):
        if self._pending_cookie:
            self.send_header("Set-Cookie", self._pending_cookie)
            self._pending_cookie = None

    @staticmethod
    def _wants_session(path):
        if path in ("/", "/index.html", "/piano", "/piano.html"):
            return True
        return path.startswith("/api/")

    # ---------- 工具 ----------
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self._flush_cookie()
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
        except ValueError:
            n = 0
        raw = self.rfile.read(n) if n > 0 else b""
        if not raw:
            return {}          # 无体：等价于 {}（/api/midi/close 这类不需要参数）
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            # 坏 JSON 不能当成 {}：以前静默吞掉，请求会被当成“参数全默认”执行
            log.warning("请求体不是合法 JSON: %r", raw[:200])
            return {}
        return body if isinstance(body, dict) else {}

    def _send_file(self, path, content_type):
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            self._json({"error": "not found"}, 404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        # 禁缓存：否则浏览器会用启发式缓存旧版 index.html，前端修复不生效
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self._flush_cookie()
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        # HTTP 访问日志关闭：控制台只留会话回收原因（sessions.py）与真正的错误
        pass

    # 允许的静态资源扩展名（仅 STATIC_DIR 内，防目录穿越）
    _EXT_CT = {
        ".html": "text/html; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".map": "application/json; charset=utf-8",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".gif": "image/gif",
        ".svg": "image/svg+xml",
        ".ico": "image/x-icon",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
    }

    def _send_static(self, rel):
        """分发 STATIC_DIR 下的静态资源（JS/CSS/图等），仅限已知扩展名。"""
        rel = rel.lstrip("/")
        base = os.path.normpath(STATIC_DIR)
        full = os.path.normpath(os.path.join(STATIC_DIR, rel))
        # 必须在 STATIC_DIR 之内：拒绝 ../ 这类目录穿越
        if full != base and not full.startswith(base + os.sep):
            self._json({"error": "forbidden"}, 403)
            return
        ext = os.path.splitext(full)[1].lower()
        ct = self._EXT_CT.get(ext)
        if ct is None or not os.path.isfile(full):
            self._json({"error": "not found"}, 404)
            return
        self._send_file(full, ct)

    # ---------- GET ----------
    def do_GET(self):
        # 兜底：处理器抛异常时 BaseHTTPRequestHandler 的默认行为是打 stderr
        # 后线程退出、客户端只拿到连接中断——这里统一转 500 JSON + 落盘
        # traceback，前端 fetch 至少能拿到 {"ok": false} 而不是网络错误
        try:
            self._do_get_impl()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            raise                       # 连接类异常交给 handle_error 的静默分支
        except Exception:
            log.exception("GET %s 处理异常", self.path)
            try:
                self._json({"ok": False, "error": "server error"}, 500)
            except Exception:  # noqa: BLE001
                pass            # 头已发过/连接已死：再写只会再抛，留给 handle_error

    def _do_get_impl(self):
        path = self.path.split("?", 1)[0]
        sess = self._ensure_session() if self._wants_session(path) else None
        if path in ("/", "/index.html", "/piano", "/piano.html"):
            self._send_file(os.path.join(STATIC_DIR, "piano.html"), "text/html; charset=utf-8")
        elif path == "/api/session":
            info = sess.info() if sess else None
            self._json({"ok": True, "sid": sess.sid if sess else None,
                        "ttl": store.ttl, "session": info,
                        "all": store.stats()})
        elif path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/api/devices":
            self._json({"devices": enumerate_drivers()})
        elif path == "/api/midi/devices":
            self._json({"devices": enumerate_midi_devices()})
        elif path == "/api/vst":
            self._json({"plugins": enumerate_vst_plugins(),
                        "dirs": vst_search_dirs()})
        elif path == "/api/state":
            self._json(engine.snapshot())
        elif path == "/api/record/state":
            self._json(engine.recorder_state())
        elif path == "/api/echo/state":
            # since_t：页面轮询带上已见过的 last.t，避免每次重传预测批 events
            try:
                since_t = float(self.path.split("since_t=", 1)[1].split("&", 1)[0])
            except (IndexError, ValueError):
                since_t = None
            self._json({"ok": True, "state": echo.state(since_t=since_t)})
        elif path == "/api/notes/log":
            # MIDI 时间线用：按键日志增量（墙钟 + 力度 + port/channel）。
            # 游标是记账序号 seq（同一音频块内多个事件样本位相同，按样本位会漏）
            try:
                since = int(float(
                    self.path.split("since_seq=", 1)[1].split("&", 1)[0]))
            except (IndexError, ValueError):
                since = 0
            events, mx = engine.note_log_events(since)
            self._json({"ok": True, "events": events, "max_seq": mx})
        elif path == "/api/models":
            # 选模型用：runs/**/*.pt + 训练信息（epoch/val/参数量），按时间倒序
            refresh = "refresh=1" in self.path
            try:
                models = list_models(refresh=refresh)
            except Exception as e:      # noqa: BLE001
                self._json({"ok": False, "error": "%s: %s"
                            % (type(e).__name__, e), "models": []})
                return
            cur = echo.infer.ckpt
            for m in models:
                m["current"] = (m["path"] == cur)
            self._json({"ok": True, "models": models, "current": cur})
        elif path == "/api/stream":
            self._sse(sess)
        else:
            # 未命中已知接口：尝试作为 static 目录下的静态资源分发（JS/CSS/图等）
            self._send_static(path)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    # ---------- POST ----------
    def do_POST(self):
        # 兜底理由同 do_GET：坏参数（如 int() 收到非数字）以前直接打死处理
        # 线程，页面按钮永远停在 busy 态
        try:
            self._do_post_impl()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            raise
        except Exception:
            log.exception("POST %s 处理异常", self.path)
            try:
                self._json({"ok": False, "error": "server error"}, 500)
            except Exception:  # noqa: BLE001
                pass

    def _do_post_impl(self):
        path = self.path.split("?", 1)[0]
        body = self._read_body()
        sid_in = self._cookies().get(COOKIE_NAME)
        # close/keepalive 只作用于“已存在”的会话，不能因为 cookie 过期就新建会话
        no_create = path in ("/api/session/close", "/api/session/keepalive")
        if no_create:
            sess = None
        else:
            sess = self._ensure_session() if self._wants_session(path) else None
        if path == "/api/session/close":
            # 页面关闭时 sendBeacon 打过来：立刻回收本会话全部资源
            r = (store.close(sid_in, "beacon") if sid_in
                 else {"ok": True, "closed": False, "reason": "no-cookie"})
            self._json(r)
        elif path == "/api/session/keepalive":
            alive = store.touch(sid_in) if sid_in else False
            self._json({"ok": True, "alive": alive, "ttl": store.ttl})
        elif path == "/api/open":
            self._json(engine.open(int(body.get("index", -1))))
        elif path == "/api/close":
            self._json(engine.close())
        elif path == "/api/start":
            # capture=false 时只创建输出缓冲（钢琴页：只发声，不采集输入）
            self._json(engine.start_stream(bool(body.get("capture", True))))
        elif path == "/api/stop":
            self._json(engine.stop_stream())
        elif path == "/api/panel":
            self._json(engine.control_panel())
        elif path == "/api/tone":
            self._json(engine.set_test_tone(bool(body.get("enable"))))
        elif path == "/api/probe":
            # 现场取证：播放时录 2 秒，插件输出与驱动写出各存一份 WAV
            self._json(engine.probe(float(body.get("seconds", 2.0))))
        elif path == "/api/vst/load":
            self._json(engine.vst_load(body.get("path", ""),
                                       slot=int(body.get("slot", 0))))
        elif path == "/api/vst/unload":
            self._json(engine.vst_unload(slot=int(body.get("slot", 0))))
        elif path == "/api/vst/program":
            self._json(engine.vst_set_program(int(body.get("index", 0)),
                                              slot=int(body.get("slot", 0))))
        elif path == "/api/vst/param":
            self._json(engine.vst_set_param(int(body.get("index", 0)),
                                            float(body.get("value", 0.0)),
                                            slot=int(body.get("slot", 0))))
        elif path == "/api/vst/editor":
            # 打开/关闭插件界面：Kontakt 这类空宿主必须在这里加载音色库
            self._json(engine.vst_editor(slot=int(body.get("slot", 0))))
        elif path == "/api/vst/save":
            # 手动保存音源配置（chunk）；平时在卸载/切换/退出时也会自动保存
            self._json(engine.vst_save_state(slot=int(body.get("slot", 0))))
        elif path == "/api/mixer":
            # 混音台：每槽增益/静音 + 复述取音口径 + 闪避开关 + MASTER 全局推子/静音
            # + 各槽 send（喂模型输入，与静音互相独立）
            self._json(engine.set_mixer(gains=body.get("gains"),
                                        mutes=body.get("mutes"),
                                        echo_src=body.get("echo_src"),
                                        echo_duck=body.get("echo_duck"),
                                        master=body.get("master"),
                                        master_mute=body.get("master_mute"),
                                        model_send=body.get("model_send")))
        elif path == "/api/note":
            # 弹奏：低延迟路径，不走 engine 命令队列；但按会话记账，
            # 会话结束时由 SessionStore 补发 note_off，避免残音
            # 参数必须显式给出：以前 note 默认 60、on 默认 True，
            # 任何空体/坏体的请求都会凭空弹出一个 C4 并记进会话（最后变成残音）
            try:
                note = int(body["note"])
                channel = int(body.get("channel", 0))
            except (KeyError, TypeError, ValueError):
                self._json({"ok": False, "error": "缺少或非法的 note"}, 400)
                return
            if not 0 <= note <= 127:
                self._json({"ok": False, "error": "note 超出 0-127"}, 400)
                return
            if body.get("on", False):
                self._json(store.note_on(sess.sid, note,
                                         int(body.get("velocity", 100)), channel))
            else:
                self._json(store.note_off(sess.sid, note, channel))
        elif path == "/api/notes/off":
            self._json(engine.all_notes_off(int(body.get("channel", 0))))
        elif path == "/api/echo/config":
            # 复述开关：enabled 打开后才会采样/推理；auto=停手 auto_gap 秒自动复述
            # auto_gap 由页面「停手判定」下拉框驱动（监听窗 mark 冻结与服务端
            # 自动触发共用同一个值）
            self._json({"ok": True, "state": echo.configure(
                enabled=body.get("enabled"),
                auto=body.get("auto"),
                seconds=body.get("seconds"),
                auto_gap=body.get("auto_gap"),
                rounds=body.get("rounds"),
                lead_ms=body.get("lead_ms"),
                service=body.get("service"),
                max_notes=body.get("max_notes"),
                init=body.get("init"),
                commit=body.get("commit"))})
        elif path == "/api/echo/model":
            # 手动管理模型（仿 VST 的加载/卸载）：action=load|unload|reload
            # 带 path 时切换到指定 ckpt（前端「选择模型」）
            act = (body.get("action") or "load").lower()
            p = body.get("path")
            if p:
                r = echo.infer.set_ckpt(p)
                self._json({"ok": bool(r.get("ok")), "error": r.get("error"),
                            "ckpt": r.get("ckpt"), "state": echo.state()})
                return
            if act == "unload":
                echo.infer.unload()
            elif act == "reload":
                echo.infer.reload_async()
            else:
                echo.ensure_model()
                if body.get("warmup"):
                    threading.Thread(target=echo.infer.warmup,
                                     daemon=True).start()
            self._json({"ok": True, "state": echo.state()})
        elif path == "/api/echo/panic":
            echo.panic()
            self._json({"ok": True})
        elif path == "/api/echo/trigger":
            # 前端驱动复述：监听窗冻结时提交，带句子实际边界——
            #   win_ms = 句首到现在的宽度，end_ms = 窗口右缘距今多少毫秒（0=现在）
            # 服务端按 [now-end_ago-win_ms, now-end_ago] 取音，模型只听这句话
            # （含停手安静尾），回弹不再按整窗坐标延迟。request_id 前端生成
            # （与服务端 p+8hex 同口径）：句归档与复述批同 id 配对。
            # 没带 win_ms = 旧口径（服务端按自身 seconds 整窗取，_auto_loop 兜底）。
            self._json(echo.trigger(
                request_id=_safe_rid(body.get("request_id")),
                win_ms=body.get("win_ms"), end_ms=body.get("end_ms")))
        elif path == "/api/roll/save":
            # MIDI 时间线：一次传输（一句）停止时落盘（通道区分归属，见 write_roll_mid）。
            # 文件名 YYMMDD_<rid>-up-<N>n：rid = 这句关联的复述批 request_id
            # （前端配对时带上）；孤儿句（没配上复述）由前端现造一个 rid，
            # 格式与服务端一致，三份文件名规则统一
            notes = body.get("notes")
            if not isinstance(notes, list) or not notes:
                self._json({"ok": False, "error": "没有音符"}, 400)
                return
            rid = _safe_rid(body.get("request_id"))
            out = _rec_path("%s-up-%dn" % (rid, len(notes)))
            try:
                write_roll_mid(notes, out, meta=body.get("meta") or "")
            except Exception as e:      # noqa: BLE001
                self._json({"ok": False,
                            "error": "%s: %s" % (type(e).__name__, e)})
                return
            self._json({"ok": True, "path": out, "n": len(notes), "rid": rid})
        elif path == "/api/echo/save":
            # 一次复述 = 一组两份：in（这一窗用户实际弹的键，服务端在批上
            # 精确切好、前端回送）+ out（模型输出，文件名带模型身份
            # <tag>-<LAST|BEST>）。**out 为空也落盘**（0n）：模型判整窗静音
            # 本身是调试要看的结果。in/out 同一坐标系（相对输入窗起点），
            # 同 rid 与 up 三份文件名排序挨着。落盘由前端驱动（vsync 式：
            # UI 看到了才算数——页面不在就没有输入，自然没有要存的）。
            notes = body.get("notes")
            if not isinstance(notes, list):
                self._json({"ok": False, "error": "notes 缺失"}, 400)
                return
            rid = _safe_rid(body.get("request_id"))
            if rid in _ECHO_SAVED:
                # 同一个结果重复送（页面重连后重放状态帧）：还是原来那组，
                # 别再落一份
                self._json({"ok": True, **_ECHO_SAVED[rid], "dup": True})
                return
            paths = {}
            in_notes = body.get("in_notes")
            if isinstance(in_notes, list) and in_notes:
                paths["in"] = _rec_path("%s-in-%dn" % (rid, len(in_notes)))
            tag = _echo_tag()
            paths["out"] = _rec_path("%s-%s-%dn" % (rid, tag, len(notes)))
            base = body.get("base")
            base = float(base) if base is not None else None
            try:
                if "in" in paths:
                    write_roll_mid(in_notes, paths["in"],
                                   meta=(body.get("in_meta") or ""), base=base)
                # out 时间轴 = 相对输入窗起点（与 in 同轴，逐时刻可对照；
                # 与 canvas 的回弹时刻坐标系不同，见前端 rollBatchArchive）
                write_roll_mid(notes, paths["out"],
                               meta=(body.get("meta") or ""), base=base)
            except Exception as e:      # noqa: BLE001
                self._json({"ok": False,
                            "error": "%s: %s" % (type(e).__name__, e)})
                return
            _ECHO_SAVED[rid] = paths
            if len(_ECHO_SAVED) > 200:
                for k in list(_ECHO_SAVED)[:100]:
                    _ECHO_SAVED.pop(k, None)
            self._json({"ok": True, **paths, "n": len(notes), "rid": rid})
        elif path == "/api/record/start":
            # 监听输入 RMS 超阈值自动录制训练数据（见 recorder.SessionRecorder）
            self._json(engine.rec_start(
                float(body.get("threshold", 0.02)),
                float(body.get("seconds", 5.0)),
                body.get("out_dir") or None))
        elif path == "/api/record/stop":
            self._json(engine.rec_stop())
        elif path == "/api/record/state":
            self._json(engine.recorder_state())
        elif path == "/api/midi/open":
            # MIDI 设备绑定到会话+槽位（0/1 两路）：会话结束（关闭/超时）时随会话释放
            self._json(store.midi_open(sess.sid, int(body.get("index", -1)),
                                       body.get("slot", 0)))
        elif path == "/api/midi/close":
            # 不带 slot = 关闭本会话的全部两路；带 slot 只关那一路
            self._json(store.midi_close(sess.sid, body.get("slot")))
        else:
            self._json({"error": "not found"}, 404)

    # ---------- SSE ----------
    def _sse(self, sess):
        if sess is None:
            log.warning("SSE 主动断开(410)：请求无有效会话 cookie=%r，拒绝挂流",
                        self._cookies().get(COOKIE_NAME))
            self._json({"error": "会话已结束"}, 410)
            return
        q = store.attach_sse(sess.sid)
        if q is None:                      # 会话正好被回收
            log.warning("SSE 主动断开(410)：sid=%s.. 挂流时会话已被回收，拒绝挂流",
                        sess.sid[:8])
            self._json({"error": "会话已结束"}, 410)
            return
        log.info("SSE 接入：sid=%s..（连接建立，开始推帧）", sess.sid[:8])

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self._flush_cookie()
        self.end_headers()

        sid = sess.sid
        try:
            why = "unknown"                # 退出原因：各路径改写，finally 汇总打点
            # 首帧告知会话标识，前端可显示/排障
            self.wfile.write(("data: %s\n\n" % json.dumps(
                {"session": sid, "ttl": store.ttl})).encode("utf-8"))
            # 紧接着推一帧当前状态：连上即有,前端无需再轮询 /api/state
            # （之后每次状态变更由引擎在命令执行完后 push_status 广播）
            self.wfile.write(("data: %s\n\n" % json.dumps(
                store.engine.status(), ensure_ascii=False)).encode("utf-8"))
            # 按键日志近史一帧（游标 0 = 最近 10s）：页面连上即拿到刚才弹过
            # 的音，之后的增量随电平帧到达（log/log_seq 字段）——前端不再
            # 轮询 /api/notes/log，浏览器连接池全部留给弹奏的 note POST
            try:
                hist, mx = store.engine.note_log_events(0)
            except Exception as e:      # noqa: BLE001
                hist, mx = [], 0
                log.warning("按键日志近史失败: %s", e)
            if hist:
                self.wfile.write(("data: %s\n\n" % json.dumps(
                    {"kind": "log", "log": hist, "log_seq": mx},
                    ensure_ascii=False)).encode("utf-8"))
            # 复述状态一帧：echo 卡片/预测的初值（之后变化由 echo_bridge 推送）。
            # 没有它，页面在第一次状态变化前只能显示 HTML 里的默认文案。
            try:
                self.wfile.write(("data: %s\n\n" % json.dumps(
                    {"kind": "echo", "state": echo.state()},
                    ensure_ascii=False)).encode("utf-8"))
            except Exception as e:      # noqa: BLE001
                log.warning("复述状态初值推送失败: %s", e)
            self.wfile.write(b"retry: 1000\n\n")
            self.wfile.flush()
            last_touch = 0.0
            while True:
                try:
                    frame = q.get(timeout=0.5)
                except queue.Empty:
                    # 心跳同时续期：SSE 连着就说明页面还活着。
                    # 必须写成**数据帧**而不是注释行：注释不会进 onmessage，
                    # 前端拿不到“流还活着”的证据（引擎空闲时没有电平帧，
                    # 浏览器自己的 onerror 又要等 TCP 超时，可能几十秒才报）。
                    # 间隔 0.5s 是为了让前端能在 1s 内判定“流死了”（见 piano.html 看门狗）。
                    store.touch(sid)
                    self.wfile.write(b'data: {"kind": "ping"}\n\n')
                    self.wfile.flush()
                    continue
                if frame.get("__close__"):   # 会话被回收：主动收尾断开
                    why = "server-close(会话被回收，见 session 日志 close reason)"
                    log.warning("SSE 主动断开：sid=%s.. 收到关闭哨兵（会话回收"
                                "触发，服务端掐断连接）", sid[:8])
                    break
                # 有帧流时 touch 只在空闲分支走不到：限流 1s 续一次，
                # 否则引擎在跑时 last_seen 冻结，会话会被 TTL 误杀
                now = time.time()
                if now - last_touch > 1.0:
                    store.touch(sid)
                    last_touch = now
                payload = json.dumps(frame, ensure_ascii=False)
                self.wfile.write(("data: %s\n\n" % payload).encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            # 客户端先断（刷新/关页/前端看门狗 close ES）：非服务端主动断开，
            # 打点区分方向，排查"到底谁先断的"
            why = "client-disconnected(%s: %s)" % (type(e).__name__, e)
        except Exception as e:             # noqa: BLE001
            why = "unexpected(%s: %s)" % (type(e).__name__, e)
            raise
        finally:
            log.info("SSE 退出：sid=%s.. why=%s", sid[:8], why)
            store.detach_sse(sid, q)
            # SSE 结束后直接关闭连接，避免回到 keep-alive 读请求时踩到客户端中止
            self.close_connection = True


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        # 浏览器刷新/关闭页面会中断 SSE keep-alive 连接，属正常现象，不记日志
        if isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        # 其余异常落盘（默认实现只打 stderr，进程一关现场就没了）
        log.error("处理 %s 请求出错: %s: %s", client_address,
                  type(exc).__name__, exc, exc_info=True)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    srv = Server(("0.0.0.0", port), Handler)
    store.start_sweeper()
    log.info("ASIO SSE server listening on http://127.0.0.1:%d", port)
    log.info("会话保持 TTL=%ds（环境变量 ASIO_SESSION_TTL 可调），日志: %s",
             store.ttl, os.path.join(LOGS_DIR, "server.log"))
    log.info("提示：ASIO 驱动多为 32 位 COM 组件，若枚举正常但打不开设备，请改用 32 位 Python。")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        log.info("bye（Ctrl-C 退出，逐个回收会话）")
        # 关闭服务：逐个回收会话（含补 note_off），最后释放引擎
        for s in store.stats()["sessions"]:
            store.close(s["sid"], "server-shutdown")
        engine.close()
        engine.stop_ui()      # 关插件界面并停掉 UI 线程
        srv.server_close()


if __name__ == "__main__":
    main()
