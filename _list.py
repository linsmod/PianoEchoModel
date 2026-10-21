# -*- coding: utf-8 -*-
"""紧凑列出页面模型列表（和前端同源：model_index.list_models）。"""
import model_index

ms = model_index.list_models(refresh=True)
print("%-46s %-14s %5s %8s %-6s %s" % ("path", "stage", "ep", "params", "ok", "why"))
for m in ms:
    c = m["compat"]
    why = c["errors"][0][:44] if c["errors"] else ""
    print("%-46s %-14s %5s %8.2fM %-6s %s"
          % (m["path"][-46:], m["stage"], m["epoch"],
             (m["params"] or 0) / 1e6, c["ok"], why))
print("\n可用的（ok=True）: %d 个" % sum(1 for m in ms if m["compat"]["ok"]))
