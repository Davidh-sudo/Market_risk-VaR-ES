"""四种 VaR 算法 + ES（FRM 二级「市场风险」20% 对应）。

纯 numpy / scipy / pandas 手写，不调现成风险库——面试能讲清每一步。

用法：先 python fetch_data.py 生成 data/prices.csv，再 python var.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """对数收益率（比简单收益率更适合做 VaR，因为可加）。"""
    return np.log(prices / prices.shift(1)).dropna()


def portfolio_returns(prices: pd.DataFrame, weights=None):
    """组合日收益率（默认等权）。返回 (收益率序列, 权重数组)。"""
    r = log_returns(prices)
    if weights is None:
        weights = np.ones(r.shape[1]) / r.shape[1]
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return (r * weights).sum(axis=1), weights


# ---------------- 四种 VaR ----------------

def var_historical(r, conf: float = 0.99) -> float:
    """历史模拟法：把历史收益排序，直接取损失分布分位数（无分布假设）。"""
    return -float(np.quantile(r, 1 - conf))


def var_parametric(r, conf: float = 0.99) -> float:
    """参数法（方差-协方差 / delta-normal）：假设收益服从正态，用 z 分位点。

    注意：要用 norm.ppf(conf) 取正分位点（99% → +2.326），
    若误用 norm.ppf(1-conf) 会得到负分位点，导致 VaR 符号反掉。
    """
    z = norm.ppf(conf)
    return float(z * r.std() - r.mean())


def var_monte_carlo(r, conf: float = 0.99, n: int = 100_000, seed: int = 42) -> float:
    """蒙特卡洛法：从拟合出的正态分布抽样 n 次，取分位数。"""
    rng = np.random.default_rng(seed)
    sim = rng.normal(r.mean(), r.std(), n)
    return -float(np.quantile(sim, 1 - conf))


def var_cornish_fisher(r, conf: float = 0.99) -> float:
    """Cornish-Fisher 修正法：对偏度/峰度做修正（进阶，展示你懂"肥尾"）。"""
    from scipy.stats import skew, kurtosis
    z = norm.ppf(conf)
    s = float(skew(r))
    k = float(kurtosis(r, fisher=True))  # fisher=True 表示超额峰度（正态=0）
    z_cf = z + (s / 6) * (z**2 - 1) + (k / 24) * (z**3 - 3 * z) - (s**2 / 36) * (2 * z**3 - 5 * z)
    return float(z_cf * r.std() - r.mean())


# ---------------- ES ----------------

def es_historical(r, conf: float = 0.99) -> float:
    """历史模拟 ES：把超过 VaR 的损失取平均（比 VaR 更"一致"的风险度量）。"""
    var = var_historical(r, conf)
    tail = r[r <= -var]
    return -float(tail.mean()) if len(tail) else float("nan")


def main() -> None:
    prices = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True,
                         encoding="utf-8-sig")  # 与 fetch_data.py 的写出编码配套
    r, w = portfolio_returns(prices)

    print(f"组合：{prices.shape[1]} 只等权，{len(r)} 个交易日")
    print(f"日收益率：均值 {r.mean():.5f}，波动率 {r.std():.5f}，"
          f"偏度 {float(pd.Series(r).skew()):.3f}，峰度 {float(pd.Series(r).kurt()):.3f}")

    for conf in (0.95, 0.99):
        print(f"\n置信水平 {conf:.0%}（1 日持有期）：")
        print(f"  历史模拟   VaR = {var_historical(r, conf):.4f}")
        print(f"  参数法     VaR = {var_parametric(r, conf):.4f}")
        print(f"  蒙特卡洛   VaR = {var_monte_carlo(r, conf):.4f}")
        print(f"  Cornish-Fisher VaR = {var_cornish_fisher(r, conf):.4f}")
        print(f"  历史模拟   ES  = {es_historical(r, conf):.4f}")


if __name__ == "__main__":
    main()
