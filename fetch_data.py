"""拉取港股历史行情（akshare，免费，无需 API key）。

用法：python fetch_data.py
运行后手动输入股票代码（5 位，多个用逗号分隔，如 00700,09988；也支持 0700 / 700 等省略前导零），
程序自动识别股票名称，并输出 data/prices.csv（表头 = 股票名称，行 = 交易日）。

数据源策略（2026-09 实测）：
- 主力：新浪财经 ak.stock_hk_daily —— 对海外 IP 友好，实测可用；
- 回退：东方财富 ak.stock_hk_hist —— 大陆网络快，但会对部分海外出口直接断连；
- 启动时强制绕过系统代理（Clash 等写入注册表的代理会干扰请求）。

股票名称识别顺序：
1. 内置常用港股映射（离线秒识别）；
2. 新浪实时行情接口 hq.sinajs.cn 单只查询（覆盖全量港股，自动取名）；
3. 都查不到时，才提示手动输入名称。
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

# 内置常用港股映射（离线 fallback，覆盖常见标的）
COMMON_NAMES = {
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
    "01810": "小米集团",
    "09999": "网易",
    "09618": "京东集团",
    "09888": "百度集团",
    "01024": "快手",
    "02318": "中国平安",
    "00388": "香港交易所",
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


def fetch_name_sina(code: str) -> str | None:
    """用新浪实时行情接口查单只港股名称（快、覆盖全量港股）。"""
    try:
        import requests
        url = f"https://hq.sinajs.cn/list=hk{code}"
        hdr = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=hdr, timeout=10)
        r.encoding = "gbk"  # 新浪返回 gbk 编码
        text = r.text
        if '="' in text:
            fields = text.split('="', 1)[1].rstrip('";\n').split(",")
            if len(fields) > 1 and fields[1].strip():
                return fields[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def parse_codes(raw: str) -> list[str]:
    """把用户输入解析成标准 5 位代码列表。支持 0700 / 700 / 00700 等写法。"""
    return [c.strip().zfill(5) for c in raw.replace("，", ",").split(",") if c.strip()]


def main() -> None:
    raw = input("请输入港股代码（5 位，多个用逗号分隔，如 00700,09988；直接回车用默认组合）：").strip()
    if not raw:
        raw = ",".join(COMMON_NAMES.keys())  # 回车则用内置常用组合

    codes = parse_codes(raw)
    print(f"将拉取 {len(codes)} 只：{', '.join(codes)}\n")

    frames = []
    for code in codes:
        # 名称识别：内置映射 → 新浪实时行情 → 手动输入
        name = COMMON_NAMES.get(code) or fetch_name_sina(code)
        if name is None:
            name = input(f"  未识别 {code} 的名称，请手动输入（直接回车用代码）：").strip() or code
        try:
            f = fetch_one(code)
            f.columns = [name]  # 表头用股票名称，而非代码
            frames.append(f)
            print(f"  {code} {name}: {len(f)} 行")
        except Exception as e:  # noqa: BLE001
            print(f"  {code} {name}: 失败 {type(e).__name__}: {str(e)[:80]}")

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
    print(f"表头（列名）= 股票名称：{list(prices.columns)}")


if __name__ == "__main__":
    main()
