# -*- coding: utf-8 -*-
"""pk_runner.py -- CR2 推理接口契约（内容定义 §4.1）的参考适配与通用加载器

CR2 契约（参赛提交的推理单元，内部实现自由）：

    load(ckpt_dir) -> runner
    runner.infer(pcm: float32 mono, sr: int) ->
        {"ok": bool, "events": [...], "latency_ms": float}
    events: note_on/note_off 字典流（note, t_sec, velocity），格式同现行

评测器（pk_intake canary / pk_blind_eval）只经该接口喂数；段切分由评测器
控制，runner 不得感知段边界之外的评测元数据（段名/族标签/GT）。

本模块两种角色：
  * 参考适配（委员会 dogfood 用）：包装本仓库 `inference.PianoInference`
    ——CR2 接口的规范实现，也是我们提交包 runner/ 里的实体；
  * 通用加载器（评测任意提交）：读 `runner/runner_spec.json`
    `{"entry": "runner.py", "loader": "load"}`，从提交目录动态 import。

依赖纪律：本文件本体 stdlib+numpy；torch 只在 load() 内部经
inference/参赛 runner 进程边界进入，import 本模块不需要 torch。
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

SPEC_NAME = "runner_spec.json"


# ---------------------------------------------------------------- 参考适配
class ReferenceRunner:
    """CR2 参考实现：`inference.PianoInference` 的薄包装。

    infer 返回即 PianoInference.infer 的返回（ok/events/latency_ms/frames），
    事件字段 status/note/t_sec/velocity 与 CR2 一致；decode 默认值来自
    ckpt['thr_note'] + decode_profile.json（R16/R22），不在此重复实现。"""

    name = "reference:PianoInference"

    def __init__(self, eng):
        self._eng = eng

    @property
    def thr(self):
        return getattr(self._eng, "thr", None)

    @property
    def info(self):
        return (self._eng.compat or {}).get("info") or {}

    def infer(self, pcm, sr):
        return self._eng.infer(pcm, sr)


def load_reference(ckpt, stats=None, hop_ms=None):
    """加载本仓库训练的 ckpt（提交包 ckpt/<seed>/best.pt 或 runs 内路径）。"""
    sys.path.insert(0, HERE)
    from inference import PianoInference       # torch 只从这里进入
    ckpt = ckpt if os.path.isabs(ckpt) else os.path.join(HERE, ckpt)
    eng = PianoInference(ckpt, stats or None, hop_ms=hop_ms or None)
    eng.load()
    return ReferenceRunner(eng)


# ---------------------------------------------------------------- 通用加载
def load_submission_runner(runner_dir, ckpt_dir=None):
    """加载提交包 runner/：按 runner_spec.json 声明的入口动态 import。

    spec: {"entry": "runner.py", "loader": "load"}——entry 相对 runner_dir，
    loader 是模块级工厂 `load(ckpt_dir) -> runner`。ckpt_dir 显式给出时
    覆盖 spec（盲测/多 seed：评测器把工厂指到具体 ckpt/<seed>/ 目录）。
    返回 runner 实例；spec 缺失/入口不存在/无 infer 都直接抛 ValueError
    （pk_intake 捕获后驳回，不给「静默跑了个默认实现」的空间）。
    """
    runner_dir = runner_dir if os.path.isabs(runner_dir) \
        else os.path.join(HERE, runner_dir)
    spec_path = os.path.join(runner_dir, SPEC_NAME)
    if not os.path.exists(spec_path):
        raise ValueError("runner/%s 缺失（CR2：申报入口）" % SPEC_NAME)
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    entry = spec.get("entry") or ""
    loader = spec.get("loader") or "load"
    entry_path = os.path.join(runner_dir, entry)
    if not entry or not os.path.isfile(entry_path):
        raise ValueError("runner 入口不存在：%s" % entry_path)
    mod_name = "pk_submission_runner_%s" % \
        os.path.splitext(os.path.basename(entry))[0]
    spec_i = importlib.util.spec_from_file_location(mod_name, entry_path)
    mod = importlib.util.module_from_spec(spec_i)
    sys.modules[mod_name] = mod
    spec_i.loader.exec_module(mod)
    factory = getattr(mod, loader, None)
    if not callable(factory):
        raise ValueError("入口 %s 没有 %s()（CR2 工厂）" % (entry, loader))
    real_ckpt = ckpt_dir or spec.get("ckpt_dir") or "../ckpt"
    if not os.path.isabs(real_ckpt):
        real_ckpt = os.path.normpath(os.path.join(runner_dir, real_ckpt))
    runner = factory(real_ckpt)
    if not callable(getattr(runner, "infer", None)):
        raise ValueError("runner.infer(pcm, sr) 不存在（CR2 接口）")
    return runner


# ---------------------------------------------------------------- 事件校验
def validate_events(events, dur_sec, sr=None):
    """CR2 events 取值域校验（pk_intake canary / pk_blind_eval 共用）。
    返回错误列表（空=通过）：status 枚举、note 21–108、velocity 1–127、
    t_sec 非负且不越段尾 100ms、note_off 也必须给 note。"""
    errs = []
    if not isinstance(events, list):
        return ["events 不是列表"]
    for i, e in enumerate(events):
        if not isinstance(e, dict):
            errs.append("events[%d] 不是字典" % i)
            continue
        st = e.get("status")
        if st not in ("note_on", "note_off"):
            errs.append("events[%d].status=%r 非法" % (i, st))
        n = e.get("note")
        if not isinstance(n, int) or not (21 <= n <= 108):
            errs.append("events[%d].note=%r 越域（21-108）" % (i, n))
        v = e.get("velocity", 100)
        if not isinstance(v, int) or not (1 <= v <= 127):
            errs.append("events[%d].velocity=%r 越域（1-127）" % (i, v))
        t = e.get("t_sec")
        if not isinstance(t, (int, float)) or t < -1e-6 or t > dur_sec + 0.1:
            errs.append("events[%d].t_sec=%r 越段（0..%.2fs）"
                        % (i, t, dur_sec + 0.1))
    return errs


def pcm_duration(pcm, sr):
    """段时长（float32 mono 数组；None/空 -> 0）。"""
    if pcm is None or len(pcm) == 0:
        return 0.0
    return float(len(pcm)) / float(sr or 48000)
