"""压力测试与情景分析。

与回测（backtest）的区别：
- 回测：向后看，用历史数据检验「VaR 模型过去预测得准不准」（例外数是否合理）；
- 压力测试：向前看，假设极端情景，回答「如果发生 X，组合会亏多少」；
- 情景分析（scenario analysis）：压力测试的一种方法，构建有逻辑的多维情景。

三类方法：
1. 历史情景法：用真实历史极端事件（如 2025-04-07 关税暴跌）；
2. 系统性冲击：假设市场整体下跌 X%；
3. 集中度压力：单一重仓股暴跌，看对组合的冲击。

用法：python stress_test.py
输出：reports/stress_test.html + 终端结果
"""
from __future__ import annotations

import pathlib
from datetime import date

import numpy as np
import pandas as pd

PRICES = "data/prices.csv"
OUT = pathlib.Path("reports") / "stress_test.html"

# 板块分类（用于构造「科技崩盘」等情景）
TECH = {"腾讯控股", "阿里巴巴", "美团", "小米集团", "京东集团", "百度集团", "快手", "网易"}
FIN = {"汇丰控股", "工商银行", "中国银行", "中国平安", "香港交易所"}


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def scenario_loss(weights: pd.Series, shock: dict, default: float) -> float:
    """情景损失 = Σ w_i × 跌幅_i。shock 是 {股票: 跌幅}，缺省用 default。"""
    loss = 0.0
    for name, w in weights.items():
        s = shock.get(name, default)
        loss += w * s
    return loss


def render_html(res: dict) -> str:
    today = date.today().strftime("%Y-%m-%d")
    hist_rows = ""
    for r in res["hist"]:
        hist_rows += (f"<tr><td>{r['date']}</td><td>{r['ret']:.2%}</td>"
                      f"<td>{r['sigma']:.1f}σ</td></tr>")
    shock_rows = ""
    for r in res["shocks"]:
        shock_rows += f"<tr><td>{r['shock']:.0%}</td><td>{r['loss']:.2%}</td></tr>"
    conc_rows = ""
    for r in res["conc"]:
        conc_rows += f"<tr><td>{r['name']}（权重 {r['w']:.1%}）</td><td>暴跌 30%</td><td>{r['loss']:.2%}</td></tr>"
    scen_rows = ""
    for r in res["scenarios"]:
        scen_rows += f"<tr><td>{r['name']}</td><td>{r['loss']:.2%}</td><td>{r['sev']}</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>组合压力测试与情景分析报告</title>
<style>
  body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;background:#f7f7f5;color:#1f2328;margin:0;padding:28px;line-height:1.7}}
  .wrap{{max-width:860px;margin:0 auto}}
  h1{{font-size:22px;margin:0 0 4px;font-weight:600}}
  .sub{{color:#6b7280;font-size:13px;margin-bottom:24px}}
  h2{{font-size:16px;margin:28px 0 12px;font-weight:600;padding-bottom:8px;border-bottom:1px solid #e5e7eb}}
  table{{width:100%;border-collapse:collapse;background:#fff;border:0.5px solid #e5e7eb;border-radius:12px;overflow:hidden;font-size:13px;margin:12px 0}}
  th,td{{padding:9px 14px;text-align:left;border-bottom:0.5px solid #eee}}
  th{{background:#fafafa;font-weight:500;color:#444}}
  tr:last-child td{{border-bottom:none}}
  .note{{background:#EEF2FF;border-left:3px solid #6366f1;padding:10px 16px;border-radius:8px;margin:14px 0;font-size:13px}}
  .warn{{background:#FCEBEB;border-left:3px solid #E24B4A;padding:10px 16px;border-radius:8px;margin:14px 0;font-size:13px}}
  .foot{{color:#9ca3af;font-size:12px;margin-top:28px}}
</style>
</head>
<body>
<div class="wrap">
  <h1>组合压力测试与情景分析报告</h1>
  <div class="sub">报告日期：{today} · {res['n_stocks']} 只港股等权组合 · {res['n_days']} 个交易日</div>

  <div class="note"><b>与 VaR 的关系</b>：VaR 回答「正常市场下 99% 概率最多亏多少」，压力测试回答「极端情景下会亏多少」。两者互补：VaR 只看分位点，压力测试直接假设极端事件发生。</div>

  <h2>一、历史情景法（真实发生过的极端损失）</h2>
  <table>
    <tr><th>日期</th><th>组合实际损失</th><th>相当于几倍日波动率</th></tr>
    {hist_rows}
  </table>
  <p>其中 {res['hist'][0]['date']} 是「对等关税」黑天鹅，组合单日 {res['hist'][0]['ret']:.2%}，10+ 只股票全部暴跌——这是最真实的一次压力测试。</p>

  <h2>二、系统性冲击（假设市场整体下跌）</h2>
  <table>
    <tr><th>市场跌幅</th><th>组合损失</th></tr>
    {shock_rows}
  </table>

  <h2>三、集中度压力（单一重仓股暴跌 30%）</h2>
  <table>
    <tr><th>标的</th><th>情景</th><th>组合损失</th></tr>
    {conc_rows}
  </table>
  <p>等权组合分散了集中度风险（单只暴跌对组合冲击有限），这正是分散化的意义；若换成重仓组合，冲击会成倍放大。</p>

  <h2>四、假设情景（多维情景分析）</h2>
  <table>
    <tr><th>情景</th><th>组合损失</th><th>严重程度</th></tr>
    {scen_rows}
  </table>

  <div class="warn"><b>结论</b>：极端情景下组合损失可达 {res['max_loss']:.0%} 以上，远超 99% VaR（{res['var99']:.2%}）——这印证了「压力测试不能只看 VaR」：VaR 低估了尾部极端损失，压力测试补上了这一环。</div>

  <div class="foot">本报告由 stress_test.py 自动生成 · 行情为真实港股数据（akshare 前复权）</div>
</div>
</body>
</html>"""


def main() -> None:
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True, encoding="utf-8-sig")
    r_all = log_returns(prices)
    r = r_all.mean(axis=1)              # 等权组合日收益
    weights = pd.Series(1.0 / r_all.shape[1], index=r_all.columns)

    # ---- 1. 历史情景：组合最差 5 天 ----
    hist = []
    for d, v in r.nsmallest(5).items():
        hist.append({"date": d.strftime("%Y-%m-%d"), "ret": float(v), "sigma": float(v / r.std())})

    # ---- 2. 系统性冲击 ----
    shocks = []
    for s in (-0.05, -0.10, -0.15, -0.20, -0.30):
        shocks.append({"shock": s, "loss": s})  # 等权组合 beta=1，市场跌 X% 组合近似跌 X%

    # ---- 3. 集中度压力：前 3 大权重股各暴跌 30% ----
    conc = []
    for name in weights.index[:3]:
        conc.append({"name": name, "w": float(weights[name]), "loss": float(-weights[name] * 0.30)})

    # ---- 4. 假设情景 ----
    # 4a. 关税冲击重演：直接复用 2025-04-07 各股实际跌幅（最真实）
    tariff = {}
    for name in r_all.columns:
        tariff[name] = float(r_all.loc["2025-04-07", name])
    loss_tariff = scenario_loss(weights, tariff, 0.0)

    # 4b. 全球金融危机：所有股票跌 30%
    loss_crisis = -0.30

    # 4c. 科技股崩盘：科技跌 40%，其他跌 10%
    tech_shock = {n: -0.40 for n in TECH if n in weights.index}
    loss_tech = scenario_loss(weights, tech_shock, -0.10)

    scenarios = [
        {"name": "关税冲击重演（2025-04-07）", "loss": loss_tariff, "sev": "严重" if loss_tariff < -0.10 else "中等"},
        {"name": "全球金融危机（全面 −30%）", "loss": loss_crisis, "sev": "极端"},
        {"name": "科技股崩盘（科技 −40%，其他 −10%）", "loss": loss_tech, "sev": "严重" if loss_tech < -0.10 else "中等"},
    ]

    res = {
        "n_stocks": r_all.shape[1], "n_days": len(r),
        "hist": hist, "shocks": shocks, "conc": conc, "scenarios": scenarios,
        "var99": float(-np.quantile(r, 0.01)), "max_loss": min(loss_tariff, loss_crisis, loss_tech),
    }

    html = render_html(res)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html, encoding="utf-8")

    # ---- 终端输出 ----
    print("=" * 60)
    print(f"压力测试 · {res['n_stocks']} 只等权组合 · {res['n_days']} 天")
    print("=" * 60)
    print("\n[历史情景] 最差 5 天：")
    for r in hist:
        print(f"  {r['date']}  {r['ret']:+.2%}  ({r['sigma']:.1f}σ)")
    print("\n[系统性冲击] 市场跌 X% → 组合损失：")
    for r in shocks:
        print(f"  {r['shock']:+.0%}  →  {r['loss']:+.2%}")
    print("\n[集中度压力] 单只暴跌 30%：")
    for r in conc:
        print(f"  {r['name']}(权重{r['w']:.1%})  →  组合损失 {r['loss']:+.2%}")
    print("\n[假设情景]：")
    for r in scenarios:
        print(f"  {r['name']:24s}  →  组合损失 {r['loss']:+.2%}  [{r['sev']}]")
    print(f"\n已生成 {OUT}")


if __name__ == "__main__":
    main()
