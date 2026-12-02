"""组合风险监控日报（风控驾驶舱）。

把 VaR 项目从"计算器"升级成券商风控的日常工作流：
    持仓 → 计量(VaR/ES/敞口/集中度) → 限额监控 → 预警归因 → 自动生成 HTML 风险日报

对应券商风险管理部日常动作：监控指标、对比限额、超限预警、风险归因、出报告。

用法：python risk_dashboard.py
输出：reports/risk_dashboard.html（浏览器打开）
"""
from __future__ import annotations

import pathlib
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import norm

from var import log_returns, var_historical, var_parametric, es_historical

PRICES = "data/prices.csv"
OUT = pathlib.Path("reports") / "risk_dashboard.html"

# ---------------- 1. 持仓层：模拟券商自营/资管组合（股数 × 最新收盘价 = 市值） ----------------
# 设计意图：腾讯作为第一大重仓 ~17%，故意超过 12% 集中度限额，日报里产生一条真实预警。
HOLDINGS = {
    "腾讯控股": 30_000,
    "阿里巴巴": 70_000,
    "美团": 80_000,
    "比亚迪股份": 60_000,
    "汇丰控股": 50_000,
    "中国移动": 60_000,
    "工商银行": 1_000_000,
    "中国银行": 1_000_000,
    "中国海洋石油": 200_000,
    "中国神华": 100_000,
}

# ---------------- 2. 限额层：券商风控常见限额 ----------------
# (指标, 类型, 限额)  类型 "max"=不得超过 / "min"=不得低于
LIMITS = [
    ("99% 1 日 VaR（占市值）", "max", 0.03),
    ("单一标的集中度", "max", 0.12),
    ("前五大持仓集中度", "max", 0.60),
]


def build_portfolio(prices: pd.DataFrame):
    """持仓 → 市值、权重、加权组合日收益。"""
    last = prices.iloc[-1]
    shares = pd.Series(HOLDINGS, dtype=float)
    shares = shares[shares.index.isin(last.index)]
    mv = (last * shares).sort_values(ascending=False)   # 市值（按大小排序，便于集中度展示）
    weights = mv / mv.sum()
    r = log_returns(prices)
    port_ret = (r[weights.index] * weights).sum(axis=1)  # 加权组合日收益
    return mv, weights, port_ret


def compute_metrics(port_ret: pd.Series, mv: pd.Series):
    """算核心风险指标。返回字典。"""
    total_mv = float(mv.sum())
    weights = mv / total_mv
    conf = 0.99

    var_h = var_historical(port_ret, conf)
    var_p = var_parametric(port_ret, conf)
    es = es_historical(port_ret, conf)

    return {
        "total_mv": total_mv,
        "var_h": var_h,
        "var_p": var_p,
        "es": es,
        "top1": float(weights.max()),
        "top5": float(weights.head(5).sum()),
        "last_ret": float(port_ret.iloc[-1]),
        "n_days": len(port_ret),
    }


def check_limits(metrics: dict, mv: pd.Series):
    """对比限额，输出监控状态（正常/接近/超限）。"""
    weights = mv / mv.sum()
    current = {
        "99% 1 日 VaR（占市值）": metrics["var_h"],
        "单一标的集中度": metrics["top1"],
        "前五大持仓集中度": metrics["top5"],
    }
    rows = []
    for name, typ, limit in LIMITS:
        val = current[name]
        ratio = val / limit  # 使用率（越接近/超过 100% 越危险）
        if ratio >= 1.0:
            status = "超限"
        elif ratio >= 0.8:
            status = "接近"
        else:
            status = "正常"
        rows.append({"name": name, "limit": limit, "value": val, "ratio": ratio, "status": status})

    # 集中度明细（每只股票）
    detail = []
    for name, v in mv.items():
        w = v / mv.sum()
        limit = 0.12
        status = "超限" if w > limit else "正常"
        detail.append({"name": name, "mv": v, "weight": w, "status": status})
    return rows, detail


def _fmt_w(x: float) -> str:
    """金额格式化（万元）。"""
    return f"{x / 1e4:,.0f} 万"


def _status_color(status: str) -> str:
    return {"正常": "#3B6D11", "接近": "#B7791F", "超限": "#A32D2D"}.get(status, "#5F5E5A")


def _status_bg(status: str) -> str:
    return {"正常": "#EAF3DE", "接近": "#FAEEDA", "超限": "#FCEBEB"}.get(status, "#F1EFE8")


def render_html(metrics: dict, limit_rows: list, detail: list) -> str:
    """生成 HTML 风险日报。"""
    mv = metrics["total_mv"]
    var_amt = metrics["var_h"] * mv

    # 限额监控表
    limit_tr = ""
    for r in limit_rows:
        c = _status_color(r["status"])
        bg = _status_bg(r["status"])
        limit_str = f"{r['limit']:.1%}" if r["limit"] < 1 else f"{r['limit']:.0%}"
        limit_tr += (
            f"<tr><td>{r['name']}</td><td>{limit_str}</td>"
            f"<td>{r['value']:.2%}</td><td>{r['ratio']:.0%}</td>"
            f"<td style='color:{c};background:{bg}'>{r['status']}</td></tr>"
        )

    # 集中度明细表
    detail_tr = ""
    for d in detail:
        c = _status_color(d["status"])
        bg = _status_bg(d["status"])
        bar_w = max(2, int(d["weight"] * 300))
        detail_tr += (
            f"<tr><td>{d['name']}</td><td>{_fmt_w(d['mv'])}</td><td>{d['weight']:.2%}</td>"
            f"<td><div style='width:{bar_w}px;height:10px;background:#85B7EB;border-radius:2px'></div></td>"
            f"<td style='color:{c};background:{bg}'>{d['status']}</td></tr>"
        )

    # 预警清单
    alerts = [r for r in limit_rows if r["status"] != "正常"]
    alert_html = ""
    for a in alerts:
        alert_html += f"<li>「{a['name']}」{a['status']}：当前 {a['value']:.2%}，限额 {a['limit']:.1%}</li>"

    today = date.today().strftime("%Y-%m-%d")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>组合风险监控日报</title>
<style>
  body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;background:#f7f7f5;color:#1f2328;margin:0;padding:24px;line-height:1.6}}
  .wrap{{max-width:880px;margin:0 auto}}
  h1{{font-size:20px;margin:0 0 4px}}
  .meta{{color:#6b7280;font-size:13px;margin-bottom:20px}}
  h2{{font-size:15px;margin:24px 0 12px;font-weight:500}}
  .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}}
  .card{{background:#fff;border:0.5px solid #e5e7eb;border-radius:12px;padding:14px 18px}}
  .card .label{{font-size:12px;color:#6b7280}}
  .card .val{{font-size:24px;font-weight:500;margin-top:4px}}
  table{{width:100%;border-collapse:collapse;background:#fff;border:0.5px solid #e5e7eb;border-radius:12px;overflow:hidden;font-size:13px}}
  th,td{{padding:10px 14px;text-align:left;border-bottom:0.5px solid #eee}}
  th{{background:#fafafa;font-weight:500;color:#444}}
  tr:last-child td{{border-bottom:none}}
  .alert{{background:#FCEBEB;border:0.5px solid #F09595;border-radius:12px;padding:12px 18px}}
  .alert ul{{margin:0;padding-left:20px}}
  .foot{{color:#9ca3af;font-size:12px;margin-top:20px}}
</style>
</head>
<body>
<div class="wrap">
  <h1>组合风险监控日报</h1>
  <div class="meta">报告日期：{today} · 数据截至 {metrics['last_date']} · 持仓 {len(detail)} 只港股 · 观察窗口 {metrics['n_days']} 个交易日</div>

  <h2>组合概览</h2>
  <div class="cards">
    <div class="card"><div class="label">组合总市值</div><div class="val">{_fmt_w(mv)}</div></div>
    <div class="card"><div class="label">99% 1日 VaR（历史模拟）</div><div class="val">{metrics['var_h']:.2%}</div></div>
    <div class="card"><div class="label">99% 1日 ES</div><div class="val">{metrics['es']:.2%}</div></div>
    <div class="card"><div class="label">前五大集中度</div><div class="val">{metrics['top5']:.1%}</div></div>
  </div>

  <h2>限额监控</h2>
  <table>
    <tr><th>指标</th><th>限额</th><th>当前值</th><th>使用率</th><th>状态</th></tr>
    {limit_tr}
  </table>

  <h2>集中度分布</h2>
  <table>
    <tr><th>标的</th><th>市值</th><th>权重</th><th>占比</th><th>状态</th></tr>
    {detail_tr}
  </table>

  <h2>预警清单</h2>
  <div class="alert">
  <ul>{alert_html if alert_html else "<li>本日无超限项，各项风险指标均在限额内</li>"}</ul>
  </div>

  <div class="foot">本报告由 risk_dashboard.py 自动生成，仅用于演示券商风控日常监控流程；持仓为模拟数据，行情为真实港股数据。</div>
</div>
</body>
</html>"""


def main() -> None:
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True, encoding="utf-8-sig")
    mv, weights, port_ret = build_portfolio(prices)
    metrics = compute_metrics(port_ret, mv)
    metrics["last_date"] = prices.index[-1].strftime("%Y-%m-%d")
    limit_rows, detail = check_limits(metrics, mv)

    html = render_html(metrics, limit_rows, detail)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"已生成 {OUT}")
    print(f"组合市值 {_fmt_w(metrics['total_mv'])}，99% VaR {metrics['var_h']:.2%}，ES {metrics['es']:.2%}，前五大集中度 {metrics['top5']:.1%}")
    print("限额监控：")
    for r in limit_rows:
        print(f"  {r['name']:20s} 当前 {r['value']:.2%} / 限额 {r['limit']:.1%} → {r['status']}")


if __name__ == "__main__":
    main()
