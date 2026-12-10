"""Kupiec / Christoffersen 回测（out-of-sample 滚动窗口）。

回测的例外数与统计检验。

方法：滚动窗口——每天用前 window 个交易日的收益估计 VaR，预测下一天，
      把「实际损失 > 预测 VaR」记为一次例外（exception），逐日累积例外序列，
      再做两类检验：

1. Kupiec POF（比例失败，Proportion of Failures）检验：
     例外频率是否等于理论值 p = 1 - conf
     LR_POF = -2 ln[ (1-p)^(T-N) p^N / ((1-N/T)^(T-N) (N/T)^N) ]  ~ χ²(1)

2. Christoffersen 检验（例外是否聚集，即独立性）：
     用 0/1 例外序列的一阶转移矩阵，检验「今天例外」是否预示「明天例外」。
     LR_ind ~ χ²(1)；LR_CC = LR_POF + LR_ind ~ χ²(2)（条件覆盖检验）

用法：python backtest.py   （需先 python fetch_data.py 生成 data/prices.csv）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

PRICES = "data/prices.csv"


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def rolling_var(r: np.ndarray, window: int, conf: float, method: str) -> np.ndarray:
    """滚动窗口 VaR 预测序列（长度 = len(r) - window）。

    method: "historical"（历史模拟）/ "parametric"（参数法，正态假设）
    """
    T = len(r)
    out = np.zeros(T - window)
    for t in range(window, T):
        w = r[t - window:t]
        if method == "historical":
            out[t - window] = -np.quantile(w, 1 - conf)
        elif method == "parametric":
            out[t - window] = norm.ppf(conf) * w.std() - w.mean()
        else:
            raise ValueError(method)
    return out


def exceptions(r: np.ndarray, var_pred: np.ndarray, window: int) -> np.ndarray:
    """0/1 例外序列：实际损失 > 预测 VaR 记为 1。"""
    actual = r[window:]
    return (actual < -var_pred).astype(int)


def kupiec_pof(N: int, T: int, p: float):
    """Kupiec POF 检验。返回 (LR, p值)。N=例外数，T=总天数，p=1-conf。"""
    if N == 0:
        LR = -2.0 * T * np.log(1 - p)
    else:
        p_hat = N / T
        LR = -2.0 * ((T - N) * np.log(1 - p) + N * np.log(p)
                     - (T - N) * np.log(1 - p_hat) - N * np.log(p_hat))
    return LR, float(1 - chi2.cdf(LR, 1))


def christoffersen(exc: np.ndarray):
    """Christoffersen 独立性检验。返回 (LR_ind, p_ind)。"""
    n00 = n01 = n10 = n11 = 0
    for t in range(1, len(exc)):
        prev, cur = int(exc[t - 1]), int(exc[t])
        if prev == 0 and cur == 0:
            n00 += 1
        elif prev == 0 and cur == 1:
            n01 += 1
        elif prev == 1 and cur == 0:
            n10 += 1
        else:
            n11 += 1

    n0 = n00 + n01
    n1 = n10 + n11
    n = n0 + n1
    if n == 0 or n0 == 0 or n1 == 0:
        # 例外太少或全在一个状态，独立性检验退化，返回 NaN
        return float("nan"), float("nan")

    pi = n1 / n
    pi0 = n01 / n0
    pi1 = n11 / n1

    def safe_log(x):
        return np.log(x) if x > 0 else 0.0

    # LR_ind = -2 * ln[ L(独立) / L(一阶马尔可夫) ]
    lr_ind = -2.0 * (
        (n00 + n10) * safe_log(1 - pi) + (n01 + n11) * safe_log(pi)
        - (n00 * safe_log(1 - pi0) + n01 * safe_log(pi0)
           + n10 * safe_log(1 - pi1) + n11 * safe_log(pi1))
    )
    return lr_ind, float(1 - chi2.cdf(lr_ind, 1))


def run_backtest(r: np.ndarray, window: int, conf: float, method: str):
    """完整回测一条龙。返回结果字典。"""
    p = 1 - conf
    var_pred = rolling_var(r, window, conf, method)
    exc = exceptions(r, var_pred, window)
    T = len(exc)
    N = int(exc.sum())

    lr_pof, pv_pof = kupiec_pof(N, T, p)
    lr_ind, pv_ind = christoffersen(exc)
    # 条件覆盖检验 = Kupiec（频率）+ Christoffersen（独立性），~ χ²(2)
    lr_cc = lr_pof + lr_ind if not np.isnan(lr_ind) else float("nan")
    pv_cc = float(1 - chi2.cdf(lr_cc, 2)) if not np.isnan(lr_cc) else float("nan")

    return {
        "method": method, "conf": conf, "window": window,
        "T": T, "N": N, "rate": N / T, "expected": p,
        "lr_pof": lr_pof, "pv_pof": pv_pof,
        "lr_ind": lr_ind, "pv_ind": pv_ind,
        "lr_cc": lr_cc, "pv_cc": pv_cc,
    }


def main() -> None:
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True, encoding="utf-8-sig")
    r = log_returns(prices).mean(axis=1).to_numpy()

    WINDOW = 250  # 巴塞尔回测标准窗口（过去 250 个交易日）

    print("=" * 78)
    print(f"滚动窗口回测 · window={WINDOW} · out-of-sample {len(r) - WINDOW} 天")
    print("=" * 78)

    for conf in (0.99, 0.975, 0.95):
        print(f"\n置信水平 {conf:.1%}（理论例外率 {1-conf:.1%}）：")
        for method in ("historical", "parametric"):
            res = run_backtest(r, WINDOW, conf, method)
            verdict = "通过" if res["pv_pof"] >= 0.05 else "拒绝"
            print(f"  [{method:11s}] 例外 {res['N']:2d}/{res['T']} "
                  f"({res['rate']:.2%})  "
                  f"Kupiec LR={res['lr_pof']:.2f} p={res['pv_pof']:.3f} → {verdict}")
            if not np.isnan(res["pv_ind"]):
                ind_v = "独立" if res["pv_ind"] >= 0.05 else "聚集"
                print(f"                Christoffersen 独立性 LR={res['lr_ind']:.2f} "
                      f"p={res['pv_ind']:.3f} → {ind_v}")
            if not np.isnan(res["pv_cc"]):
                cc_v = "通过" if res["pv_cc"] >= 0.05 else "拒绝"
                print(f"                条件覆盖(CC) LR={res['lr_cc']:.2f} "
                      f"p={res['pv_cc']:.3f} → {cc_v}")

    print("\n说明：")
    print("  Kupiec p < 0.05  → 例外频率显著偏离理论值（模型高估或低估风险）")
    print("  Christoffersen p < 0.05 → 例外在时间上聚集（市场连续危机时模型反应慢）")


if __name__ == "__main__":
    main()
