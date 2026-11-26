"""拉取港股历史行情（akshare，免费，无需 API key）。

用法：python fetch_data.py
生成：data/prices.csv —— 多只股票的收盘价矩阵（列 = 股票，行 = 交易日）

数据源策略（2026-09 实测）：
- 主力：新浪财经 ak.stock_hk_daily —— 对海外 IP 友好，实测可用；
- 回退：东方财富 ak.stock_hk_hist —— 大陆网络快，但会对部分海外出口直接断连
  （报 RemoteDisconnected: Remote end closed connection without response）；
- 启动时强制绕过系统代理：Windows 上 Python 会自动读注册表里的系统代理
  （Clash 等代理软件写入的），它跟系统走、不跟网络走——这就是
  "换手机热点也没用"的原因。这里清掉代理环境变量并置空 getproxies 强制直连。
"""
from __future__ import annotations

import os
import pathlib
import time

# ---- 必须在 import akshare 之前：禁用一切代理（环境变量 + Windows 注册表代理）----
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"

import urllib.request

urllib.request.getproxies = lambda: {}  # 强制绕过注册表里的系统代理

import akshare as ak
import pandas as pd

# 示例标的（先跑通 2 只，之后换成你审计过 / 估值过的 10 家，面试话术更强）
TICKERS = {
    "00700": "腾讯控股",
    "09988": "阿里巴巴",
    "03690": "美团",
    "01211": "比亚迪股份",
    "00005": "汇丰控股",
    "00941": "中国移动",
    "01398": "工商银行",
    "03988": "中国银行",
    "00883": "中国海洋石油",
    "01088": "中国神华",
}

START, END = "2024-09-01", "2026-09-01"


def _fetch_sina(symbol: str) -> pd.DataFrame:
    """新浪财经源（主力，对海外 IP 友好）。返回以日期为索引的收盘价。"""
    df = ak.stock_hk_daily(symbol=symbol, adjust="qfq")  # 前复权，消除除权跳空
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")[["close"]].sort_index()
    return df.loc[START:END]  # 新浪返回全量历史，这里裁剪出需要的区间


def _fetch_east(symbol: str) -> pd.DataFrame:
    """东方财富源（回退，仅当新浪源也失败时使用）。"""
    s, e = START.replace("-", ""), END.replace("-", "")
    df = ak.stock_hk_hist(symbol=symbol, period="daily",
                          start_date=s, end_date=e, adjust="qfq")
    df["日期"] = pd.to_datetime(df["日期"])
    return df.set_index("日期")[["收盘"]]


def fetch_one(symbol: str, retries: int = 2) -> pd.DataFrame:
    """先走新浪源（含重试），仍失败再试东财源。"""
    last_err = None
    for i in range(retries + 1):
        try:
            return _fetch_sina(symbol)
        except Exception as e:  # noqa: BLE001
            last_err = e
            if i < retries:
                time.sleep(1.5)
    try:
        return _fetch_east(symbol)
    except Exception:  # noqa: BLE001
        raise last_err


def main() -> None:
    frames = []
    for sym, name in TICKERS.items():
        try:
            f = fetch_one(sym)
            f.columns = [name]
            frames.append(f)
            print(f"  {sym} {name}: {len(f)} 行")
        except Exception as e:  # noqa: BLE001
            print(f"  {sym} {name}: 失败 {type(e).__name__}: {str(e)[:80]}")

    if not frames:
        print("\n没有拉到任何数据。请把上面的完整报错发给助手继续排查。")
        return

    prices = pd.concat(frames, axis=1).sort_index()
    prices = prices.dropna(how="all")
    out = pathlib.Path("data") / "prices.csv"
    out.parent.mkdir(exist_ok=True)
    # utf-8-sig（带 BOM）：中文 Excel 双击打开才不会乱码；pandas 读回也兼容
    prices.to_csv(out, encoding="utf-8-sig")
    print(f"\n已保存 {out}：{prices.shape[0]} 个交易日 × {prices.shape[1]} 只股票")


if __name__ == "__main__":
    main()
