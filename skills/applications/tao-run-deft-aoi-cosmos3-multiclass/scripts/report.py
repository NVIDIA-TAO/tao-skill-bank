# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Render a self-contained HTML snapshot. No external assets or customer images."""

from html import escape
from pathlib import Path


def esc(value):
    return escape(str(value))


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def table(headers, rows):
    return (
        "<div><table><thead><tr>"
        + "".join(f"<th>{esc(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def render(root, state):
    root = Path(root)
    def model_path(value):
        if not value or value == "base model":
            return value or "待驗證"
        path = Path(value)
        if path.is_relative_to(root):
            return str(path.relative_to(root))
        return f"共用模型 · {path.name}（完整位置見 deft_state.json）"

    parts = [
        """<!DOCTYPE html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DEFT · AOI 多類別評估</title>
<style>
body{background:#f5f7f6;color:#152d29;max-width:1120px;margin:3em auto;
font:16px/1.55 system-ui,sans-serif;padding:0 4%}header,section{padding:1.4em 2em;
margin:1em 0;background:white;border-radius:10px}header{border-top:6px solid #76b900}
h1,h2{margin:.2em 0}div{overflow:auto}table{width:100%;border-collapse:collapse}
td,th{padding:.55em;text-align:right;white-space:nowrap;border-bottom:1px solid #ddd;
font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}
th{background:#e7efeb}code{overflow-wrap:anywhere}p{overflow-wrap:anywhere}
@media print{section{break-before:page}table{font-size:10px}}
</style><header><small>DEFT / MULTI-CLASS AOI</small><h1>缺陷分類實驗</h1>"""
    ]
    final = state.get("benchmark")
    outcome = ("達標" if final["passed"] else "未達標") if final else "尚無最終評估"
    parts.append(f"<p>Benchmark · {outcome}　｜　執行狀態 {esc(state['status'])}</p>")
    parts.append(
        f"<p>{esc(state['reason'])}</p><p>目前最佳模型 <code>{esc(model_path(state.get('best', '—')))}</code></p>"
    )
    parts.append(
        "<p>OK 代表 Normal。每種缺陷單獨判定。— 代表無法計算。Proxy 用於選模型。</p></header>"
    )
    results = list(state["proxy"].items())
    if final:
        results.append(("Benchmark", final))
    if results:
        parts.append("<section><h2>各階段 KPI</h2>")
        parts.append(
            table(
                ["階段", "類別", "指標", "目標", "實測", "判定"],
                (
                    [
                        name,
                        x["class"],
                        x["metric"],
                        "≥ " + pct(x["target"]),
                        pct(x["value"]),
                        "通過" if x["pass"] else "未通過",
                    ]
                    for name, result in results
                    for x in result["checks"]
                ),
            )
        )
        parts.append("</section>")
    for name, r in results:
        parts.append(
            f"<section><h2>{esc(name)}</h2><p>無效或缺少輸出 {r['invalid']} 筆</p>"
        )
        parts.append(
            table(
                ["類別", "正確數", "預測數", "實際數", "Precision", "Recall", "F1"],
                (
                    [
                        k,
                        v["tp"],
                        v["predicted"],
                        v["support"],
                        pct(v["precision"]),
                        pct(v["recall"]),
                        pct(v["f1"]),
                    ]
                    for k, v in r["scores"].items()
                ),
            )
        )
        matrix = r["confusion"]
        cols = list(next(iter(matrix.values())))
        parts.append(
            "<h3>混淆矩陣</h3>"
            + table(
                ["真實 ↓ / 預測 →"] + cols,
                ([k] + [row[c] for c in cols] for k, row in matrix.items()),
            )
        )
        if r["mistakes"]:
            parts.append(
                "<h3>錯誤案例（前 10 筆）</h3>"
                + table(
                    ["ID", "真實", "預測"],
                    (
                        [m["id"], m["actual"], m["predicted"]]
                        for m in r["mistakes"][:10]
                    ),
                )
            )
        parts.append("</section>")
    parts.append("<section><h2>訓練與選樣</h2>")
    if state["training"]:
        parts.append(
            table(
                ["輪次", "新增", "累計", "各類新增", "Checkpoint"],
                (
                    [
                        key,
                        v["added"],
                        v["total"],
                        v["distribution"],
                        model_path(v.get("checkpoint")),
                    ]
                    for key, v in state["training"].items()
                ),
            )
        )
    else:
        parts.append("<p>尚未選樣或訓練。</p>")
    skipped = []
    for i in range(1, state["max_iterations"] + 1):
        key = f"iter{i}"
        stage = state["training"].get(key)
        if not stage:
            skipped.append(f"{key} 選樣、訓練及評估")
        elif "checkpoint" not in stage:
            skipped.append(f"{key} 訓練及評估")
        elif key not in state["proxy"]:
            skipped.append(f"{key} 評估")
    if "baseline" not in state["proxy"]:
        skipped.insert(0, "起始評估")
    if not final:
        skipped.append("Benchmark")
    if skipped:
        parts.append("<p>尚未完成或略過的階段　" + esc("、".join(skipped)) + "</p>")
    parts.append("</section></html>")
    target = root / "DEFT_REPORT.html"
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(parts), encoding="utf-8")
    tmp.replace(target)
