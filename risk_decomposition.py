"""成分股相关系数矩阵 + 组合风险分解（marginal / component VaR）。

对应 FRM 二级「市场风险」考点：组合 VaR 的边际贡献与成分贡献。

delta-normal 框架（参数法）：
    Sigma            = 日收益协方差矩阵
    sigma_p          = sqrt(w' Σ w)
    Marginal VaR_i   = z * (Σ w)_i / sigma_p   # 权重 i 增加 1 单位带来的 VaR 增量
    Component VaR_i  = w_i * Marginal VaR_i    # 成分 i 对组合 VaR 的绝对贡献
    且 sum(Component VaR) = z * sigma_p        # 成分贡献之和 = 组合波动率 VaR

用法：python risk_decomposition.py   （需先 python fetch_data.py 生成 data/prices.csv）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

PRICES = "data/prices.csv"


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def main() -> None:
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True, encoding="utf-8-sig")
    r = log_returns(prices)          # 每股日收益（DataFrame，列=股票）
    n = r.shape[1]
    w = np.ones(n) / n               # 等权

    # ---- 1) 相关系数矩阵 ----
    corr = r.corr()
    print("=" * 78)
    print("成分股日收益率相关系数矩阵")
    print("=" * 78)
    with pd.option_context("display.float_format", lambda x: f"{x:+.2f}"):
        print(corr.to_string())
    print(f"\n平均相关系数 = {corr.values[np.triu_indices(n, 1)].mean():.3f}（越高，分散化越难）")

    # ---- 2) delta-normal 风险分解 ----
    Sigma = r.cov().to_numpy()
    mu = r.mean().to_numpy()
    mu_p = float(w @ mu)
    sigma_p = float(np.sqrt(w @ Sigma @ w))
    z = norm.ppf(0.99)

    marginal = z * (Sigma @ w) / sigma_p          # 边际 VaR（向量）
    component = w * marginal                      # 成分 VaR（向量）
    var_vol_part = z * sigma_p                    # 波动率贡献部分
    var_total = var_vol_part - mu_p               # 完整参数法 VaR

    print("\n" + "=" * 78)
    print("组合 VaR 风险分解（99%，1 日持有期，delta-normal）")
    print("=" * 78)
    print(f"组合日波动率 σ_p = {sigma_p:.4f}（年化 {sigma_p*np.sqrt(252):.2%}）")
    print(f"组合 99% VaR = z·σ_p − μ = {var_vol_part:.4f} − {mu_p:.5f} = {var_total:.4f}")

    df = pd.DataFrame({
        "权重": w,
        "边际VaR": marginal,
        "成分VaR": component,
        "成分占比": component / var_vol_part,
    }, index=r.columns)
    df = df.sort_values("成分VaR", ascending=False)
    print("\n" + df.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\n成分 VaR 之和 = {component.sum():.4f}（应等于 z·σ_p = {var_vol_part:.4f}）✅ 加总自洽")

    # ---- 3) 分散化收益 ----
    avg_standalone = float((r.std() * np.sqrt(252)).mean())
    port_annual = sigma_p * np.sqrt(252)
    print("\n" + "=" * 78)
    print("分散化收益（diversification benefit）")
    print("=" * 78)
    print(f"  平均个股年化波动率 = {avg_standalone:.2%}")
    print(f"  等权组合年化波动率 = {port_annual:.2%}")
    print(f"  分散化降低的波动率 = {(1 - port_annual/avg_standalone):.1%}")


if __name__ == "__main__":
    main()
