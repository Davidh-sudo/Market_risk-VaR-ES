"""组合风险分解诊断：回答「为什么等权组合偏度 -1.94、峰度 18.97」。

用法：python analyze_portfolio.py
输出：
1. 组合日收益率四阶矩（与 var.py 对齐，含 fisher / 非 fisher 两种峰度口径）
2. 每只成分股的日收益统计量（偏度、峰度、最大单日跌幅、最差 3 日）
3. 组合最差的 10 个交易日，并定位当天是哪只股票砸盘
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PRICES = "data/prices.csv"


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def main() -> None:
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True, encoding="utf-8-sig")
    r = log_returns(prices)  # 每股日对数收益率

    # 等权组合：日收益 = 各股日收益的简单平均
    port = r.mean(axis=1)

    print("=" * 70)
    print(f"组合：{r.shape[1]} 只等权，{len(port)} 个交易日（{port.index.min().date()} ~ {port.index.max().date()}）")
    print("=" * 70)
    print(f"均值    {port.mean():.5f}")
    print(f"波动率  {port.std():.5f}   （年化 {port.std()*np.sqrt(252):.2%}）")
    print(f"偏度    {port.skew():.3f}")
    print(f"峰度    {port.kurt():.3f}   （fisher/超额，正态=0）")
    print(f"峰度    {port.kurt()+3:.3f}   （非 fisher，正态=3）")
    print(f"最大单日跌幅 {port.min():.2%}  发生在 {port.idxmin().date()}")
    print(f"最大单日涨幅 {port.max():.2%}  发生在 {port.idxmax().date()}")

    print("\n" + "=" * 70)
    print("成分股统计量（按峰度降序）")
    print("=" * 70)
    stats_rows = []
    for col in r.columns:
        s = r[col]
        stats_rows.append({
            "股票": col,
            "年化波动": s.std() * np.sqrt(252),
            "偏度": s.skew(),
            "峰度(超额)": s.kurt(),
            "最大单日跌幅": s.min(),
            "最差3日": ", ".join(f"{d.strftime('%m-%d')}:{v:.1%}" for d, v in s.nsmallest(3).items()),
        })
    df_stats = pd.DataFrame(stats_rows).sort_values("峰度(超额)", ascending=False)
    with pd.option_context("display.float_format", lambda x: f"{x:.3f}"):
        print(df_stats.to_string(index=False))

    print("\n" + "=" * 70)
    print("组合最差的 10 个交易日 —— 谁在砸盘")
    print("=" * 70)
    worst_days = port.nsmallest(10)
    for day, ret in worst_days.items():
        # 当天跌幅最深的成分股
        day_row = r.loc[day]
        culprit = day_row.idxmin()
        print(f"{day.date()}  组合 {ret:7.2%}  <- 领跌 {culprit}（{day_row.min():.2%}），"
              f"其次 {day_row.nsmallest(2).index[1]}（{day_row.nsmallest(2).iloc[1]:.2%}）")

    print("\n" + "=" * 70)
    print("尾部贡献：把组合收益分解到「哪些股票在极端日跌得最狠」")
    print("=" * 70)
    # 组合收益最低的 2.5%（约 12 个交易日）视为尾部，统计每只股票在这些天里的平均跌幅
    tail_threshold = port.quantile(0.025)
    tail_days = port[port <= tail_threshold].index
    tail_avg = r.loc[tail_days].mean().sort_values()
    print(f"尾部 2.5% 分位阈值 = {tail_threshold:.2%}，共 {len(tail_days)} 天")
    print("这些尾部交易日里，各股平均日收益（升序，最负 = 最大尾部推手）：")
    for col, v in tail_avg.items():
        print(f"  {col:8s} {v:8.2%}")

    # 简单等权风险贡献（波动率贡献，近似）
    print("\n" + "=" * 70)
    print("年化波动率最高的 3 只股票（组合波动的最大来源）")
    print("=" * 70)
    vol = (r.std() * np.sqrt(252)).sort_values(ascending=False)
    for col, v in vol.head(3).items():
        print(f"  {col:8s} {v:8.2%}")


if __name__ == "__main__":
    main()
