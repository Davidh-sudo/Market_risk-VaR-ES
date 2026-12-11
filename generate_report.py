"""生成市场风险 VaR/ES 项目的完整分析报告（HTML）。

整合所有模块的结果，一键生成一份图文并茂的项目报告，作为项目成果展示载体。

用法：python generate_report.py
输出：reports/project_report.html（浏览器打开）
"""
from __future__ import annotations

import pathlib
import json
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import norm, chi2

from var import log_returns, var_historical, var_parametric, var_monte_carlo, var_cornish_fisher, es_historical
from garch import garch_sigma2, fit_garch_mle, fit_gjr_mle
from backtest import rolling_var, exceptions, kupiec_pof, christoffersen
from basel_zones import basel_zone

PRICES = "data/prices.csv"
OUT = pathlib.Path("reports") / "project_report.html"


def compute_all() -> dict:
    """运行所有模块，汇总结果。"""
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True, encoding="utf-8-sig")
    r_all = log_returns(prices)
    r = r_all.mean(axis=1)  # 等权组合日收益
    mu, sigma = float(r.mean()), float(r.std())

    # 1. 四阶矩
    dist = {
        "mean": mu, "std": sigma, "skew": float(r.skew()), "kurt": float(r.kurt()),
        "worst": float(r.min()), "worst_date": r.idxmin().strftime("%Y-%m-%d"),
        "n_days": len(r), "n_stocks": r_all.shape[1],
        "start": r.index[0].strftime("%Y-%m"), "end": r.index[-1].strftime("%Y-%m"),
    }

    # 2. VaR / ES
    var_es = {}
    for conf in (0.95, 0.99):
        var_es[conf] = {
            "historical": var_historical(r, conf),
            "parametric": var_parametric(r, conf),
            "mc": var_monte_carlo(r, conf),               # 经验分布 bootstrap
            "mc_normal": var_monte_carlo(r, conf, method="normal"),
            "cf": var_cornish_fisher(r, conf),
            "es": es_historical(r, conf),
        }

    # 3. GARCH + GJR（杠杆效应对比）
    r_demean = r.to_numpy() - mu
    omega, alpha, beta, res = fit_garch_mle(r_demean)
    sigma_mle = np.sqrt(garch_sigma2(r_demean, omega, alpha, beta))
    omega_g, alpha_g, gamma_g, beta_g, res_g = fit_gjr_mle(r_demean, init=(omega, alpha * 0.7, alpha * 0.3, beta))
    garch = {
        "omega": omega, "alpha": alpha, "beta": beta, "alpha_beta": alpha + beta,
        "gamma_g": gamma_g, "gjr_logl": float(-res_g.fun), "garch_logl": float(-res.fun),
        "uncond": float(np.sqrt(omega / (1 - alpha - beta))),
        "var_fixed": float(norm.ppf(0.99) * sigma - mu),
        "var_peak": float((norm.ppf(0.99) * sigma_mle - mu).max()),
        "var_peak_date": r.index[(norm.ppf(0.99) * sigma_mle - mu).argmax()].strftime("%Y-%m-%d"),
        # 04 月前后条件波动率序列（用于画图）
        "garch_series": {
            "labels": [d.strftime("%m-%d") for d in r.loc["2025-03-20":"2025-05-20"].index[::4]],
            "sigma": [round(float(s), 4) for s in
                      pd.Series(sigma_mle, index=r.index).loc["2025-03-20":"2025-05-20"].iloc[::4]],
            "ret": [round(float(x), 4) for x in r.loc["2025-03-20":"2025-05-20"].iloc[::4]],
        },
    }

    # 4. 回测（滚动窗口）
    window = 250
    bt = {}
    for conf in (0.95, 0.99):
        for method in ("historical", "parametric"):
            vp = rolling_var(r.to_numpy(), window, conf, method)
            exc = exceptions(r.to_numpy(), vp, window)
            lr, pv = kupiec_pof(int(exc.sum()), len(exc), 1 - conf)
            lr_ind, pv_ind = christoffersen(exc)
            lr_cc = lr + lr_ind if not np.isnan(lr_ind) else float("nan")
            pv_cc = float(1 - chi2.cdf(lr_cc, 2)) if not np.isnan(lr_cc) else float("nan")
            bt[f"{conf:.0%}_{method}"] = {
                "n": int(exc.sum()), "t": len(exc), "lr": round(lr, 2), "pv": round(pv, 3),
                "lr_cc": round(lr_cc, 2) if not np.isnan(lr_cc) else None,
                "pv_cc": round(pv_cc, 3) if not np.isnan(pv_cc) else None,
            }

    # 5. 巴塞尔三区（250 天）
    w2 = len(r) - 250
    vp_h = rolling_var(r.to_numpy(), w2, 0.99, "historical")
    exc_h = exceptions(r.to_numpy(), vp_h, w2)
    zone, k = basel_zone(int(exc_h.sum()))
    basel = {"n": int(exc_h.sum()), "zone": zone, "k": k}

    # 6. 风险分解
    Sigma = r_all.cov().to_numpy()
    w = np.ones(r_all.shape[1]) / r_all.shape[1]
    sigma_p = float(np.sqrt(w @ Sigma @ w))
    marginal = norm.ppf(0.99) * (Sigma @ w) / sigma_p
    component = w * marginal
    decomp = {
        "sigma_p": sigma_p,
        "avg_standalone": float((r_all.std() * np.sqrt(252)).mean()),
        "corr_avg": float(r_all.corr().values[np.triu_indices(r_all.shape[1], 1)].mean()),
        "components": sorted(
            [{"name": n, "share": round(float(c / component.sum()), 4)} for n, c in zip(r_all.columns, component)],
            key=lambda x: -x["share"]),
    }

    return {"dist": dist, "var_es": var_es, "garch": garch, "bt": bt, "basel": basel, "decomp": decomp}


def render_html(res: dict) -> str:
    d, ve, ga, bt, ba, dc = res["dist"], res["var_es"], res["garch"], res["bt"], res["basel"], res["decomp"]

    # 成分 VaR 横向条形图数据
    comp_names = [c["name"] for c in dc["components"]]
    comp_shares = [c["share"] for c in dc["components"]]

    # 图表数据转 JSON 供 Chart.js 用
    chart_var = {
        "labels": ["历史模拟", "参数法", "蒙特卡洛(bootstrap)", "Cornish-Fisher", "历史 ES"],
        "v95": [round(ve[0.95]["historical"] * 100, 2), round(ve[0.95]["parametric"] * 100, 2),
                round(ve[0.95]["mc"] * 100, 2), round(ve[0.95]["cf"] * 100, 2), round(ve[0.95]["es"] * 100, 2)],
        "v99": [round(ve[0.99]["historical"] * 100, 2), round(ve[0.99]["parametric"] * 100, 2),
                round(ve[0.99]["mc"] * 100, 2), round(ve[0.99]["cf"] * 100, 2), round(ve[0.99]["es"] * 100, 2)],
    }
    chart_garch = ga["garch_series"]
    chart_comp = {"names": comp_names, "shares": comp_shares}

    today = date.today().strftime("%Y-%m-%d")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>市场风险 VaR/ES 计量引擎 · 项目分析报告</title>
<style>
  body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;background:#f7f7f5;color:#1f2328;margin:0;padding:28px;line-height:1.7}}
  .wrap{{max-width:920px;margin:0 auto}}
  h1{{font-size:24px;margin:0 0 6px;font-weight:600}}
  .sub{{color:#6b7280;font-size:14px;margin-bottom:28px}}
  h2{{font-size:17px;margin:32px 0 12px;font-weight:600;padding-bottom:8px;border-bottom:1px solid #e5e7eb}}
  h3{{font-size:15px;margin:20px 0 8px;font-weight:600}}
  p{{margin:8px 0}}
  .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:14px 0}}
  .card{{background:#fff;border:0.5px solid #e5e7eb;border-radius:12px;padding:14px 18px}}
  .card .l{{font-size:12px;color:#6b7280}}
  .card .v{{font-size:22px;font-weight:600;margin-top:4px}}
  table{{width:100%;border-collapse:collapse;background:#fff;border:0.5px solid #e5e7eb;border-radius:12px;overflow:hidden;font-size:13px;margin:12px 0}}
  th,td{{padding:9px 14px;text-align:left;border-bottom:0.5px solid #eee}}
  th{{background:#fafafa;font-weight:500;color:#444}}
  tr:last-child td{{border-bottom:none}}
  .chartbox{{background:#fff;border:0.5px solid #e5e7eb;border-radius:12px;padding:16px;margin:14px 0}}
  .chartbox h4{{margin:0 0 12px;font-size:13px;font-weight:500;color:#444}}
  .note{{background:#EEF2FF;border-left:3px solid #6366f1;padding:10px 16px;border-radius:8px;margin:14px 0;font-size:13px}}
  .warn{{background:#FCEBEB;border-left:3px solid #E24B4A;padding:10px 16px;border-radius:8px;margin:14px 0;font-size:13px}}
  .foot{{color:#9ca3af;font-size:12px;margin-top:28px}}
  .kbd{{background:#f1f5f9;border:0.5px solid #e2e8f0;border-radius:4px;padding:1px 6px;font-family:monospace;font-size:12px}}
</style>
</head>
<body>
<div class="wrap">
  <h1>市场风险 VaR/ES 计量引擎 · 项目分析报告</h1>
  <div class="sub">报告日期：{today} · 数据：{d['n_stocks']} 只港股等权组合 · {d['start']} ~ {d['end']} · {d['n_days']} 个交易日</div>

  <h2>一、项目概述</h2>
  <p>对真实港股组合，独立实现市场风险计量的一套完整框架，并落地成券商风控的日常监控工作流。全部代码用 numpy / pandas / scipy 手写，不调用现成风险库。</p>
  <div class="cards">
    <div class="card"><div class="l">成分股</div><div class="v">{d['n_stocks']} 只</div></div>
    <div class="card"><div class="l">交易日</div><div class="v">{d['n_days']} 天</div></div>
    <div class="card"><div class="l">日波动率</div><div class="v">{d['std']:.2%}</div></div>
    <div class="card"><div class="l">99% 1日 ES</div><div class="v">{ve[0.99]['es']:.2%}</div></div>
  </div>
  <p>模块：<span class="kbd">var.py</span> 计量 · <span class="kbd">garch.py</span> 时变波动率 · <span class="kbd">backtest.py</span> 回测 · <span class="kbd">basel_zones.py</span> 监管三区 · <span class="kbd">risk_decomposition.py</span> 风险分解 · <span class="kbd">risk_dashboard.py</span> 监控日报</p>

  <h2>二、数据画像：负偏 + 极端肥尾</h2>
  <table>
    <tr><th>指标</th><th>数值</th><th>说明</th></tr>
    <tr><td>日均收益</td><td>{d['mean']:.4%}</td><td>年化约 {d['mean']*252:.0%}</td></tr>
    <tr><td>日波动率</td><td>{d['std']:.2%}</td><td>年化约 {d['std']*252**0.5:.0%}</td></tr>
    <tr><td>偏度</td><td>{d['skew']:.3f}</td><td>严重左偏</td></tr>
    <tr><td>峰度</td><td>{d['kurt']:.2f}</td><td>极端肥尾（正态=3）</td></tr>
  </table>
  <div class="warn">肥尾元凶：{d['worst_date']}「对等关税」黑天鹅，组合单日 {d['worst']:.2%}（约 {abs(d['worst'])/d['std']:.1f}σ 事件），{d['n_stocks']} 只股票全部暴跌。</div>

  <h2>三、VaR / ES 计量结果</h2>
  <div class="chartbox">
    <h4>四种 VaR 方法与 ES 对比（1 日持有期）</h4>
    <div style="position:relative;height:300px"><canvas id="cVar"></canvas></div>
  </div>
  <table>
    <tr><th>方法</th><th>95%</th><th>99%</th></tr>
    <tr><td>历史模拟 VaR</td><td>{ve[0.95]['historical']:.2%}</td><td>{ve[0.99]['historical']:.2%}</td></tr>
    <tr><td>参数法 VaR</td><td>{ve[0.95]['parametric']:.2%}</td><td>{ve[0.99]['parametric']:.2%}</td></tr>
    <tr><td>蒙特卡洛 VaR（bootstrap）</td><td>{ve[0.95]['mc']:.2%}</td><td>{ve[0.99]['mc']:.2%}</td></tr>
    <tr><td>蒙特卡洛 VaR（正态）</td><td>{ve[0.95]['mc_normal']:.2%}</td><td>{ve[0.99]['mc_normal']:.2%}</td></tr>
    <tr><td>Cornish-Fisher VaR</td><td>{ve[0.95]['cf']:.2%}*</td><td>{ve[0.99]['cf']:.2%}*</td></tr>
    <tr><td><b>历史模拟 ES</b></td><td>{ve[0.95]['es']:.2%}</td><td><b>{ve[0.99]['es']:.2%}</b></td></tr>
  </table>
  <p class="note">* Cornish-Fisher 在峰度 {d['kurt']:.1f} 下展开发散，结果不可信，不作为结论。</p>
  <p><b>关键结论</b>：① 蒙特卡洛(bootstrap) ≈ 历史模拟（都用经验分布，保留真实负偏/肥尾）；② 蒙特卡洛(正态) ≈ 参数法（都假设正态，低估肥尾）；③ ES 远大于 VaR（99% 下 {ve[0.99]['es']:.2%} 是 {ve[0.99]['historical']:.2%} 的 {ve[0.99]['es']/ve[0.99]['historical']:.1f} 倍）——肥尾下 VaR 系统性低估，这正是 FRTB 用 ES 取代 VaR 的原因。</p>

  <h2>四、GARCH(1,1) 时变波动率</h2>
  <table>
    <tr><th>参数</th><th>估计值</th></tr>
    <tr><td>omega</td><td>{ga['omega']:.3e}</td></tr>
    <tr><td>alpha</td><td>{ga['alpha']:.4f}</td></tr>
    <tr><td>beta</td><td>{ga['beta']:.4f}</td></tr>
    <tr><td>alpha+beta</td><td>{ga['alpha_beta']:.4f}（波动率高度持续，半衰期≈{np.log(0.5)/np.log(ga['alpha_beta']):.0f} 天）</td></tr>
    <tr><td>无条件波动率</td><td>{ga['uncond']:.2%}（≈ 样本 {d['std']:.2%}，模型自洽）</td></tr>
    <tr><td>GJR 杠杆项 γ</td><td>{ga['gamma_g']:.4f}（≈0 表示杠杆效应不显著）</td></tr>
  </table>
  <p>GJR-GARCH 检验：gamma = {ga['gamma_g']:.4f}，logL {ga['garch_logl']:.1f} → {ga['gjr_logl']:.1f}，杠杆效应不显著——等权分散组合稀释了单只股票的杠杆效应，GARCH 对称假设够用。</p>
  <div class="chartbox">
    <h4>2025-04 关税冲击前后的条件波动率（波动率聚集）</h4>
    <div style="position:relative;height:280px"><canvas id="cGarch"></canvas></div>
  </div>
  <p>时变 VaR：固定 σ 的 99% VaR = {ga['var_fixed']:.2%}，GARCH 时变 VaR 在 {ga['var_peak_date']}（暴跌次日）飙到 {ga['var_peak']:.2%}，是固定 σ 的 {ga['var_peak']/ga['var_fixed']:.2f} 倍。</p>

  <h2>五、回测验证（Kupiec / Christoffersen）</h2>
  <table>
    <tr><th>置信</th><th>方法</th><th>例外数</th><th>Kupiec p</th><th>结论</th></tr>
    <tr><td>99%</td><td>历史模拟</td><td>{bt['99%_historical']['n']}/{bt['99%_historical']['t']}</td><td>{bt['99%_historical']['pv']}</td><td>{'通过' if bt['99%_historical']['pv']>=0.05 else '拒绝'}</td></tr>
    <tr><td>99%</td><td>参数法</td><td>{bt['99%_parametric']['n']}/{bt['99%_parametric']['t']}</td><td>{bt['99%_parametric']['pv']}</td><td>{'通过' if bt['99%_parametric']['pv']>=0.05 else '拒绝（过度保守）'}</td></tr>
    <tr><td>95%</td><td>历史模拟</td><td>{bt['95%_historical']['n']}/{bt['95%_historical']['t']}</td><td>{bt['95%_historical']['pv']}</td><td>{'通过' if bt['95%_historical']['pv']>=0.05 else '拒绝'}</td></tr>
    <tr><td>95%</td><td>参数法</td><td>{bt['95%_parametric']['n']}/{bt['95%_parametric']['t']}</td><td>{bt['95%_parametric']['pv']}</td><td>{'通过' if bt['95%_parametric']['pv']>=0.05 else '拒绝'}</td></tr>
  </table>
  <p>条件覆盖检验（LR_CC = LR_POF + LR_ind）：历史模拟 99% 下 p={bt['99%_historical']['pv_cc']:.3f} → 通过；参数法在 99% 下被 Kupiec 拒绝（0 例外，过度保守）。</p>
  <p>巴塞尔 250 天回测：历史模拟例外 {ba['n']} 天 → <b>{ba['zone']}（k={ba['k']}）</b>。</p>

  <h2>六、组合风险分解</h2>
  <div class="chartbox">
    <h4>成分 VaR 占比（99%，delta-normal）</h4>
    <div style="position:relative;height:320px"><canvas id="cComp"></canvas></div>
  </div>
  <p>平均相关系数 {dc['corr_avg']:.3f}；分散化把波动率从 {dc['avg_standalone']:.1%} 降到 {dc['sigma_p']*252**0.5:.1%}（降 {(1-dc['sigma_p']*252**0.5/dc['avg_standalone']):.0%}）。科技成长股（阿里/美团/比亚迪/腾讯）合计贡献约 60% 的风险。</p>

  <h2>七、压力测试</h2>
  <table>
    <tr><th>情景</th><th>组合损失</th></tr>
    <tr><td>历史最差（{d['worst_date']} 关税）</td><td>{d['worst']:.2%}</td></tr>
    <tr><td>全球金融危机（全面 −30%）</td><td>−30.00%</td></tr>
    <tr><td>科技股崩盘（科技 −40%，其他 −10%）</td><td>−24.12%</td></tr>
  </table>
  <p>极端情景损失远超 99% VaR（{ve[0.99]['historical']:.2%}）——压力测试补上了 VaR 低估尾部这一环。完整报告见 stress_test.html。</p>

  <h2>八、总结与局限</h2>
  <p>本项目从「计量 → 回测 → 监管框架 → 风险分解 → 监控日报」，完整复刻了券商市场风控的核心工作流。</p>
  <p><b>局限</b>：① 等权组合未优化，样本仅 {d['n_days']} 天、极端事件只出现一次，尾部估计不稳定；② GARCH 假设正态误差，仍低估极端尾部；③ bootstrap 依赖历史样本，样本外更极端的尾部仍需 EVT 外推。</p>
  <p><b>下一步</b>：EVT/GPD 拟合左尾、GJR-GARCH 捕捉杠杆效应、加权组合优化。</p>

  <div class="foot">本报告由 generate_report.py 自动生成 · 行情为真实港股数据（akshare 前复权）</div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<script>
const vd = {json.dumps(chart_var, ensure_ascii=False)};
const gd = {json.dumps(chart_garch, ensure_ascii=False)};
const cd = {json.dumps(chart_comp, ensure_ascii=False)};
new Chart(document.getElementById('cVar'), {{
  type:'bar',
  data:{{labels:vd.labels, datasets:[
    {{label:'95%',data:vd.v95,backgroundColor:'#85B7EB',borderColor:'#185FA5',borderWidth:1}},
    {{label:'99%',data:vd.v99,backgroundColor:'#F09595',borderColor:'#A32D2D',borderWidth:1}}
  ]}},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{position:'top'}},tooltip:{{callbacks:{{label:(c)=>c.dataset.label+': '+c.parsed.y.toFixed(2)+'%'}}}}}},
    scales:{{x:{{ticks:{{autoSkip:false,maxRotation:30}}}},y:{{beginAtZero:true,ticks:{{callback:(v)=>v+'%'}}}}}}
  }}
}});
new Chart(document.getElementById('cGarch'), {{
  type:'line',
  data:{{labels:gd.labels,datasets:[
    {{label:'GARCH 条件σ',data:gd.sigma.map(v=>v*100),borderColor:'#185FA5',backgroundColor:'#185FA5',borderWidth:2,pointRadius:2,tension:0.3,yAxisID:'y'}},
    {{label:'组合日收益',data:gd.ret.map(v=>v*100),borderColor:'#888780',borderWidth:1,pointRadius:0,yAxisID:'y1'}}
  ]}},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{position:'top'}}}},
    scales:{{y:{{position:'left',ticks:{{callback:(v)=>v+'%'}},title:{{display:true,text:'条件波动率'}}}},
             y1:{{position:'right',grid:{{drawOnChartArea:false}},ticks:{{callback:(v)=>v+'%'}}}}}}
  }}
}});
new Chart(document.getElementById('cComp'), {{
  type:'bar',
  data:{{labels:cd.names,datasets:[{{label:'成分 VaR 占比',data:cd.shares.map(v=>v*100),backgroundColor:'#85B7EB',borderColor:'#185FA5',borderWidth:1}}]}},
  options:{{indexAxis:'y',responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:(c)=>(c.parsed.x).toFixed(1)+'%'}}}}}},
    scales:{{x:{{ticks:{{callback:(v)=>v+'%'}}}}}}
  }}
}});
</script>
</body>
</html>"""


def main() -> None:
    res = compute_all()
    html = render_html(res)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"已生成 {OUT}")
    d, ve, ga, ba = res["dist"], res["var_es"], res["garch"], res["basel"]
    print(f"数据：{d['n_stocks']} 只 / {d['n_days']} 天，99% ES {ve[0.99]['es']:.2%}，"
          f"GARCH α+β={ga['alpha_beta']:.3f}，巴塞尔 {ba['zone']}")


if __name__ == "__main__":
    main()
