"""巴塞尔红黄绿灯三区（监管回测框架）。

对应 FRM 二级「市场风险」考点：监管回测、惩罚乘数。

规则（99% VaR，1 日持有期，回看过去 250 个交易日）：
| 例外数 | 区   | 惩罚乘数 k |
|--------|------|-----------|
| 0-4    | 绿区 | 3.0       |
| 5      | 黄区 | 3.4       |
| 6      | 黄区 | 3.5       |
| 7      | 黄区 | 3.65      |
| 8      | 黄区 | 3.75      |
| 9      | 黄区 | 3.85      |
| >=10   | 红区 | 4.0（并触发监管关注）|

用法：python basel_zones.py   （需先 python fetch_data.py 生成 data/prices.csv）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from backtest import rolling_var, exceptions

PRICES = "data/prices.csv"

# 巴塞尔 II 惩罚乘数表（黄区按例外数细分）
YELLOW_K = {5: 3.4, 6: 3.5, 7: 3.65, 8: 3.75, 9: 3.85}


def basel_zone(n_exc: int) -> tuple[str, float]:
    """例外数 -> (区, 惩罚乘数 k)。"""
    if n_exc <= 4:
        return "绿区", 3.0
    if 5 <= n_exc <= 9:
        return "黄区", YELLOW_K[n_exc]
    return "红区", 4.0


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def main() -> None:
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True, encoding="utf-8-sig")
    r_series = log_returns(prices).mean(axis=1)  # 带日期索引，用于展示例外日期
    r = r_series.to_numpy()

    # 让 out-of-sample 恰好 250 个交易日（巴塞尔标准回看窗口）
    window = len(r) - 250
    conf = 0.99

    print("=" * 70)
    print(f"巴塞尔回测三区 · 99% VaR · 回看 {250} 个交易日")
    print("=" * 70)

    for method in ("historical", "parametric"):
        var_pred = rolling_var(r, window, conf, method)
        exc = exceptions(r, var_pred, window)
        n_exc = int(exc.sum())
        zone, k = basel_zone(n_exc)
        print(f"\n[{method:11s}] 例外 {n_exc:2d} / 250  →  {zone}（惩罚乘数 k = {k}）")
        # 例外分布：给一个时间轴上的概览
        if n_exc > 0:
            days = r_series.index[window:][exc.astype(bool)]
            print(f"  例外日期：{', '.join(d.strftime('%Y-%m-%d') for d in days)}")

    print("\n" + "=" * 70)
    print("解读")
    print("=" * 70)
    print("  绿区：模型校准合格，用标准乘数 3.0")
    print("  黄区：例外偏多，乘数上调（模型可能低估风险）")
    print("  红区：例外 ≥10，乘数 4.0 且触发监管介入（模型严重失准）")


if __name__ == "__main__":
    main()
