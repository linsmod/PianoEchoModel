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

_VAL_KEYS = ("note_best_f1", "onset_best_f1", "pedal_best_f1", "vel_mae",
             "loss", "mae_db", "cond_dep", "note_f1", "onset_f1", "pedal_f1",
             "offset_best_f1", "note_ap", "onset_ap")
_ARG_KEYS = ("root", "tag", "epochs", "batch", "window_sec", "hop_ms", "init",
             "aux_w", "aux_pw", "lr", "preset", "ckpt_dir", "audio_dropout")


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
        return "阶段B(音频条件)"
    if (ck.get("model_cfg") or {}).get("audio_dim"):
        return "阶段B(音频条件)"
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
    val = ck.get("val") or {}
    if isinstance(val, dict):
        out["val"] = {k: val[k] for k in _VAL_KEYS if k in val}
    args = ck.get("args") or {}
    if isinstance(args, dict):
        out["args"] = {k: args[k] for k in _ARG_KEYS if k in args}
    cfg = ck.get("model_cfg") or {}
    if isinstance(cfg, dict) and cfg:
        out["cfg"] = {k: cfg[k] for k in ("d", "n_layers", "n_heads", "dropout",
                                          "audio_dim", "n_bins", "window")
                      if k in cfg}
    # 兼容性：能不能直接用于「复述」（阶段B + 架构/统计口径一致）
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
        if (ent is None or refresh or ent.get("mtime") != st.st_mtime
                or ent.get("size") != st.st_size):
            meta = _parse(p)
            ent = {"mtime": st.st_mtime, "size": st.st_size, "meta": meta}
            cache[key] = ent
            changed = True
        meta = ent.get("meta") or {}
        out.append({
            "path": key,
            "name": os.path.basename(p),
            "dir": os.path.dirname(key),
            "mtime": st.st_mtime,
            "size_mb": round(st.st_size / 1048576.0, 1),
            "epoch": meta.get("epoch"),
            "stage": meta.get("stage") or ("解析失败" if meta.get("error") else "-"),
            "params": meta.get("params"),
            "preset": meta.get("preset"),
            "val": meta.get("val") or {},
            "args": meta.get("args") or {},
            "compat": meta.get("compat") or {"ok": False, "errors": [],
                                             "warnings": [], "has_contract": False},
            "error": meta.get("error") or "",
        })
    if changed:
        _save_cache(cache)
    out.sort(key=lambda m: m["mtime"], reverse=True)
    return out
