# -*- coding: utf-8 -*-
"""
model_index.py -- 扫描项目里的模型文件（runs/**/*.pt），读出训练信息给前端表格用

要点：
  * 只读 ckpt 的元信息（epoch / val / args / 参数量），不加载到 GPU；
  * 结果按 (path, mtime, size) 缓存在 runs/models_index.json，
    训练写了新文件才会重新解析（torch.load 一个 20MB ckpt 约 0.3s）；
  * 没装 torch 的 Python 也能列出文件（只有路径/时间/大小）。
"""
import glob
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "runs", "models_index.json")
# 缓存条目结构版本：加了新字段就 +1，老条目会自动重解析一次
_SCHEMA = 3

# ckpt 里的这些键是权重/优化器状态，不是元信息，透传时跳过
_HEAVY = ("model", "optim", "optimizer", "opt", "scheduler", "sched",
          "scaler", "ema", "model_ema", "rng", "state")


def _plain(v, limit=8000):
    """把 ckpt 里的值转成能进 JSON 的普通对象：张量/大对象返 None（不透传）。"""
    try:
        s = json.dumps(v, ensure_ascii=False)
    except Exception:            # noqa: BLE001  tensor / 自定义对象
        return None
    if len(s) > limit:           # 单个字段过大（如逐 epoch 日志）就别塞缓存了
        return None
    return json.loads(s)


def _load_cache():
    try:
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:      # noqa: BLE001
        return {}


def _save_cache(c):
    try:
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(c, f, ensure_ascii=False)
    except Exception:      # noqa: BLE001
        pass


def _stage_of(ck):
    val = ck.get("val") or {}
    if "mae_db" in val:
        return "声学代理"
    args = ck.get("args") or {}
    if args.get("audio_dropout") is not None or args.get("aux_w") is not None:
        return "ECHO模型"
    if (ck.get("model_cfg") or {}).get("audio_dim"):
        return "ECHO模型"
    return "阶段A(MIDI)"


def _parse(path):
    """读一个 ckpt 的元信息（失败返回 error，不影响其他文件）。"""
    try:
        import torch
    except Exception as e:      # noqa: BLE001
        return {"error": "无 torch: %s" % e}
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:      # noqa: BLE001
        return {"error": "%s: %s" % (type(e).__name__, e)}
    if not isinstance(ck, dict):
        return {"error": "不是训练 ckpt"}
    out = {"epoch": ck.get("epoch"), "preset": ck.get("preset"),
           "stage": _stage_of(ck)}
    sd = ck.get("model")
    if isinstance(sd, dict):
        n = 0
        for v in sd.values():
            if hasattr(v, "numel"):
                n += int(v.numel())
        out["params"] = n
        out["keys"] = len(sd)
    # 其余元信息整体透传：args（训练参数）、val（校验指标）、contract（契约）、
    # dataset_stats…… ckpt 里有什么就给什么，不再逐键维护白名单。
    for k, v in ck.items():
        if k in _HEAVY or k in out:
            continue
        pv = _plain(v)
        if pv is not None:
            out[k] = pv
    args = out.get("args") if isinstance(out.get("args"), dict) else {}
    cfg = out.get("model_cfg") if isinstance(out.get("model_cfg"), dict) else {}
    con = out.get("contract") if isinstance(out.get("contract"), dict) else {}
    # 上下文长度（ctx）：按帧记账，不折秒——模型能吃的最大帧数就是 ckpt 的
    # args.window；模型是帧同步的（model.py forward：T 帧进 → 每帧出音符/起音/
    # 力度/踏板 → T 帧出），所以输出侧与输入侧同长。
    win = args.get("window")
    if win is None:
        win = cfg.get("window")
    if win is None:
        win = (con.get("train_hparams") or {}).get("window")
    if win:
        out["ctx_frames"] = int(win)
    hop = con.get("hop_ms")
    if hop:
        out["hop_ms"] = float(hop)
    # 兼容性：能不能直接用于「复述」（ECHO模型 + 架构/统计口径一致）
    try:
        from ckpt_meta import verify
        con = ck.get("contract") or {}
        root = con.get("data_root") or "dataset/ardour8/progressions"
        stats = root if os.path.isabs(root) else os.path.join(HERE, root)
        stats_path = os.path.join(stats, "dataset_stats.json")
        v = verify(ck, stats_path=stats_path, expect_stage="B")
        out["compat"] = {"ok": bool(v["ok"]), "errors": v["errors"],
                         "warnings": v["warnings"],
                         "has_contract": bool(con)}
    except Exception as e:      # noqa: BLE001
        out["compat"] = {"ok": False, "errors": ["校验失败: %s" % e],
                         "warnings": [], "has_contract": False}
    return out


def list_models(refresh=False, roots=None, max_files=400):
    """返回按 mtime 倒序的模型列表（含缓存命中的元信息）。"""
    roots = roots or [os.path.join(HERE, "runs")]
    files = []
    for r in roots:
        for pat in ("**/*.pt", "**/*.pth", "**/*.ckpt"):
            files += glob.glob(os.path.join(r, pat), recursive=True)
    files = sorted(set(files))[:max_files]
    cache = _load_cache()
    out = []
    changed = False
    for p in files:
        try:
            st = os.stat(p)
        except OSError:
            continue
        key = os.path.relpath(p, HERE).replace(os.sep, "/")
        ent = cache.get(key)
        if (ent is None or refresh or ent.get("v") != _SCHEMA
                or ent.get("mtime") != st.st_mtime
                or ent.get("size") != st.st_size):
            meta = _parse(p)
            ent = {"v": _SCHEMA, "mtime": st.st_mtime, "size": st.st_size,
                   "meta": meta}
            cache[key] = ent
            changed = True
        meta = ent.get("meta") or {}
        row = {"path": key, "name": os.path.basename(p),
               "dir": os.path.dirname(key), "mtime": st.st_mtime,
               "size_mb": round(st.st_size / 1048576.0, 1)}
        row.update(meta)          # 元信息整体透传（args/val/contract/ctx…）
        row["stage"] = meta.get("stage") or ("解析失败" if meta.get("error") else "-")
        row["params"] = meta.get("params")
        row["compat"] = meta.get("compat") or {"ok": False, "errors": [],
                                               "warnings": [], "has_contract": False}
        row["error"] = meta.get("error") or ""
        out.append(row)
    if changed:
        _save_cache(cache)
    out.sort(key=lambda m: m["mtime"], reverse=True)
    return out
