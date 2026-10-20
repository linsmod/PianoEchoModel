# -*- coding: utf-8 -*-
"""
recorder.py -- 训练数据采集器（二阶段数据合成入口，前置版，不依赖 loopMIDI）

工作方式：
  * 监听 ASIO 输入（麦克风 / 线路输入）的 RMS；
  * 一旦 RMS 超过阈值，自动录制 N 秒（默认 5s）；
  * 录制期间同时落两路音频 + 一份按同一时钟对齐的 MIDI 标签：
      out.wav            —— MIDI -> VST 渲染的输出（干净合成声）
      out_with_env.wav   —— ASIO 输入（真实环境声 / 麦克风）
      events.jsonl       —— 与音频时间对齐的 MIDI 事件流（note on/off/vel/cc）
  * 一段录完回到「监听」状态，可连续采集多段；disarm() 停止。

被 AsioEngine 在 bufferSwitch 回调里用 on_block() 驱动，在 _on_midi_event
里用 on_midi() 收录 MIDI。回调内只做拷贝 + 轻量判定，写盘集中在 _finalize()
一次性完成，绝不阻塞音频线程。
"""
import json
import os
import threading
import time
import wave

import numpy as np

_STATUS = {
    0x80: "note_off",
    0x90: "note_on",
    0xA0: "aftertouch",
    0xB0: "cc",
    0xC0: "program",
    0xD0: "chanpress",
    0xE0: "pitch",
}


def write_wav_16(path, channels, sample_rate):
    """channels: list[np.float32 1D]，按列拼成多声道；单声道自动复制成双声道。"""
    if not channels:
        return 0
    arr = np.stack([np.asarray(c, dtype=np.float32) for c in channels], axis=1)
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    pcm = np.clip(arr, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return pcm.shape[0]


class SessionRecorder(object):
    STATE_OFF = "off"
    STATE_IDLE = "idle"       # armed，监听中
    STATE_REC = "recording"   # 正在录窗口

    def __init__(self, out_dir, threshold=0.02, seconds=5.0,
                 in_channels=2, out_channels=2):
        self.out_dir = out_dir
        self.threshold = float(threshold)
        self.seconds = float(seconds)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.armed = False
        self.state = self.STATE_OFF
        self._rec_seq = 0
        self._rec_target = 0
        self._blocks = []          # [(seq, mono_ts, n, in_copies, out_copies)]
        self._midi = []            # [(mono_ts, b0, b1, b2)]
        self._last_sr = 48000.0
        self._count = 0
        self.last_result = None
        self._lock = threading.Lock()   # 保护 _midi（driver 线程读、winmm 线程写）

    # ---------------- 控制 ----------------
    def arm(self, threshold=None, seconds=None):
        if threshold is not None:
            self.threshold = float(threshold)
        if seconds is not None:
            self.seconds = float(seconds)
        self.armed = True
        self.state = self.STATE_IDLE
        self._blocks = []
        self._midi = []

    def disarm(self):
        if self.state == self.STATE_REC and self._blocks:
            try:
                self._finalize(self._last_sr)
            except Exception:  # noqa: BLE001
                pass
        self.armed = False
        self.state = self.STATE_OFF

    def state_info(self):
        return {
            "armed": self.armed,
            "state": self.state,
            "threshold": self.threshold,
            "seconds": self.seconds,
            "captured": self._count,
            "current_blocks": len(self._blocks),
            "midi_buffered": len(self._midi),
            "last": self.last_result,
        }

    # ---------------- 引擎回调 ----------------
    def on_block(self, in_floats, vst_outs, rms_list, sr, n, mono_ts):
        """每个 bufferSwitch 调一次（driver 线程）。"""
        if not self.armed:
            return
        self._last_sr = float(sr)
        if self.state == self.STATE_IDLE:
            peak = max(rms_list) if rms_list else 0.0
            if peak <= self.threshold:
                return
            # 触发：进入录制窗口
            self.state = self.STATE_REC
            self._rec_seq = 0
            self._blocks = []
            self._rec_target = max(1, int(round(self.seconds * sr / n)))
        in_copies = self._pick(in_floats, self.in_channels, n)
        out_copies = self._pick(vst_outs, self.out_channels, n)
        self._blocks.append((self._rec_seq, mono_ts, n, in_copies, out_copies))
        self._rec_seq += 1
        if self._rec_seq >= self._rec_target:
            self._finalize(sr)

    def on_midi(self, b0, b1, b2):
        """MIDI 事件到达时调一次（winmm 线程）。仅在录制窗口内收录。"""
        if not self.armed or self.state != self.STATE_REC:
            return
        with self._lock:
            self._midi.append((time.monotonic(),
                               int(b0) & 0xFF, int(b1) & 0xFF, int(b2) & 0xFF))

    # ---------------- 内部 ----------------
    @staticmethod
    def _pick(channels, k, n):
        out = []
        for i in range(k):
            if i < len(channels) and channels[i] is not None and len(channels[i]) > 0:
                out.append(np.array(channels[i][:n], dtype=np.float32, copy=True))
            else:
                out.append(np.zeros(n, dtype=np.float32))
        return out

    def _next_index(self):
        best = 0
        try:
            for name in os.listdir(self.out_dir):
                if name.startswith("rec_"):
                    try:
                        best = max(best, int(name[4:].split("_")[0]))
                    except ValueError:
                        pass
        except OSError:
            pass
        return best + 1

    def _finalize(self, sr):
        blocks = self._blocks
        self._blocks = []
        self.state = self.STATE_IDLE
        if not blocks:
            return
        with self._lock:
            midi = list(self._midi)
            self._midi = []

        n0 = blocks[0][2]
        in_ch = [np.concatenate([b[3][c] for b in blocks])
                 for c in range(self.in_channels)]
        out_ch = [np.concatenate([b[4][c] for b in blocks])
                  for c in range(self.out_channels)]
        total = sum(b[2] for b in blocks)
        dur = total / float(sr)
        sr_i = int(sr)

        idx = self._next_index()
        rec_dir = os.path.join(self.out_dir, "rec_%06d" % idx)
        os.makedirs(rec_dir, exist_ok=True)
        env_path = os.path.join(rec_dir, "out_with_env.wav")
        out_path = os.path.join(rec_dir, "out.wav")
        env_n = write_wav_16(env_path, in_ch, sr_i)
        out_n = write_wav_16(out_path, out_ch, sr_i)

        # MIDI 事件对齐到样本：按 mono_ts 在块时间戳间插值
        ev_samples = self._align_midi(midi, blocks, total)

        events_path = os.path.join(rec_dir, "events.jsonl")
        with open(events_path, "w", encoding="utf-8") as f:
            for (mts, mb0, mb1, mb2), s in zip(midi, ev_samples):
                st = _STATUS.get(mb0 & 0xF0, "other")
                if st == "note_on" and mb2 == 0:
                    st = "note_off"
                rec = {
                    "sample": int(round(s)),
                    "t_sec": round(s / float(sr), 4),
                    "b0": mb0, "b1": mb1, "b2": mb2,
                    "status": st,
                    "channel": mb0 & 0x0F,
                }
                if st == "note_on":
                    rec["note"] = mb1
                    rec["velocity"] = mb2
                elif st == "note_off":
                    rec["note"] = mb1
                elif st == "cc":
                    rec["controller"] = mb1
                    rec["value"] = mb2
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        meta = {
            "index": idx,
            "sample_rate": sr_i,
            "block_size": int(n0),
            "threshold": self.threshold,
            "duration_sec": round(dur, 3),
            "env_samples": int(env_n),
            "out_samples": int(out_n),
            "midi_events": len(midi),
            "files": {
                "env_wav": "out_with_env.wav",
                "out_wav": "out.wav",
                "events": "events.jsonl",
            },
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(os.path.join(rec_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        self.last_result = meta
        self._count += 1

    @staticmethod
    def _align_midi(midi, blocks, total):
        """返回每个 MIDI 事件的样本偏移（相对录制起点）。

        块时间戳 block_ts[i] 单调递增；事件按 mono_ts 在相邻块间线性插值。
        """
        if not midi:
            return []
        block_ts = np.array([b[1] for b in blocks], dtype=np.float64)
        block_n = np.array([b[2] for b in blocks], dtype=np.int64)
        starts = np.zeros(len(block_n) + 1, dtype=np.int64)
        starts[1:] = np.cumsum(block_n)
        out = []
        for (mts, _, _, _) in midi:
            # 第一个 block_ts > mts 的位置 j
            j = int(np.searchsorted(block_ts, mts, side="right"))
            if j <= 0:
                out.append(float(starts[0]))
            elif j >= len(block_ts):
                out.append(float(total))
            else:
                sb = starts[j - 1]
                eb = starts[j]
                denom = block_ts[j] - block_ts[j - 1]
                frac = (mts - block_ts[j - 1]) / denom if denom > 0 else 0.0
                out.append(sb + frac * (eb - sb))
        return out
