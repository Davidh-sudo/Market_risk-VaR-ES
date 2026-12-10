
"""GARCH(1,1) 时变波动率 + 时变 VaR。

波动率聚集（volatility clustering）、时变波动率建模。

模型（递推式）：
    sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2
    - omega       长期波动率地板（截距）
    - alpha       对昨日冲击（news）的敏感度
    - beta        波动率持续性（persistence）
    - alpha + beta 越接近 1，波动率"记忆"越久

两个版本：
1. 固定参数版（教学 sanity check，omega/alpha/beta 手写）
2. MLE 版（scipy 极大似然估计，正态误差假设）

MLE 实现要点：
- 直接对 omega/alpha/beta 优化会因尺度差（收益率 1e-4、omega 1e-6）导致数值梯度失效；
- 改用参数变换：omega 取 log，alpha/beta 用 softmax（自动保证 alpha>=0、beta>=0、alpha+beta<1），
  再交给 L-BFGS-B 做无约束优化。

用法：python garch.py   （需先 python fetch_data.py 生成 data/prices.csv）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

PRICES = "data/prices.csv"


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def garch_sigma2(r: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    """GARCH(1,1) 条件方差序列。r 为（去均值后的）收益率序列，与 r 等长。"""
    n = len(r)
    sigma2 = np.zeros(n)
    sigma2[0] = float(np.var(r))  # 用无条件方差初始化
    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


def gjr_sigma2(r: np.ndarray, omega: float, alpha: float, gamma: float, beta: float) -> np.ndarray:
    """GJR-GARCH(1,1) 条件方差序列：对负冲击额外加 gamma 项（杠杆效应）。"""
    n = len(r)
    sigma2 = np.zeros(n)
    sigma2[0] = float(np.var(r))
    for t in range(1, n):
        neg = 1.0 if r[t - 1] < 0 else 0.0
        sigma2[t] = omega + (alpha + gamma * neg) * r[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


def _unpack(theta: np.ndarray) -> tuple[float, float, float]:
    """无约束参数 -> GARCH 参数。omega=exp(x0)，alpha/beta 用 softmax。"""
    log_omega, logit_a, logit_b = theta
    omega = float(np.exp(log_omega))
    e_a, e_b = float(np.exp(logit_a)), float(np.exp(logit_b))
    s = 1.0 + e_a + e_b
    return omega, e_a / s, e_b / s


def _negll(theta: np.ndarray, r: np.ndarray) -> float:
    omega, alpha, beta = _unpack(theta)
    sigma2 = garch_sigma2(r, omega, alpha, beta)
    if np.any(sigma2 <= 0):
        return 1e10
    return float(0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + r ** 2 / sigma2))


def fit_garch_mle(r: np.ndarray, init=(1e-6, 0.08, 0.90)):
    """极大似然估计 GARCH(1,1)。返回 (omega, alpha, beta, 优化结果)。"""
    omega0, alpha0, beta0 = init
    s0 = 1.0 - alpha0 - beta0
    theta0 = np.array([
        np.log(omega0),
        np.log(alpha0 / s0),
        np.log(beta0 / s0),
    ])
    res = minimize(_negll, theta0, args=(r,), method="L-BFGS-B")
    omega, alpha, beta = _unpack(res.x)
    return omega, alpha, beta, res


def _unpack_gjr(theta: np.ndarray) -> tuple[float, float, float, float]:
    """无约束参数 -> GJR 参数。omega=exp(x0)，alpha/gamma/beta 用 softmax。"""
    log_omega, logit_a, logit_g, logit_b = theta
    omega = float(np.exp(log_omega))
    e_a, e_g, e_b = float(np.exp(logit_a)), float(np.exp(logit_g)), float(np.exp(logit_b))
    s = 1.0 + e_a + e_g + e_b
    return omega, e_a / s, e_g / s, e_b / s


def _negll_gjr(theta: np.ndarray, r: np.ndarray) -> float:
    omega, alpha, gamma, beta = _unpack_gjr(theta)
    sigma2 = gjr_sigma2(r, omega, alpha, gamma, beta)
    if np.any(sigma2 <= 0):
        return 1e10
    return float(0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + r ** 2 / sigma2))


def fit_gjr_mle(r: np.ndarray, init=(1e-6, 0.08, 0.05, 0.90)):
    """极大似然估计 GJR-GARCH(1,1)。返回 (omega, alpha, gamma, beta, 优化结果)。"""
    omega0, alpha0, gamma0, beta0 = init
    s0 = 1.0 - alpha0 - gamma0 - beta0
    theta0 = np.array([
        np.log(omega0),
        np.log(alpha0 / s0),
        np.log(gamma0 / s0),
        np.log(beta0 / s0),
    ])
    res = minimize(_negll_gjr, theta0, args=(r,), method="L-BFGS-B")
    omega, alpha, gamma, beta = _unpack_gjr(res.x)
    return omega, alpha, gamma, beta, res


def var_parametric_garch(sigma: np.ndarray, mu: float, conf: float = 0.99) -> np.ndarray:
    """把条件波动率代入参数法 VaR，得到时变 VaR：VaR_t = z * sigma_t - mu。"""
    z = norm.ppf(conf)
    return z * sigma - mu


def main() -> None:
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True, encoding="utf-8-sig")
    r = log_returns(prices).mean(axis=1)          # 等权组合日收益
    mu = float(r.mean())
    r_demean = r.to_numpy() - mu                  # 去均值，标准 GARCH 输入

    print("=" * 70)
    print(f"GARCH(1,1) 时变波动率建模 · {len(r)} 个交易日")
    print("=" * 70)

    # ---- 1) 固定参数版（教学） ----
    omega0, alpha0, beta0 = 1e-6, 0.08, 0.90
    sig2_fixed = garch_sigma2(r_demean, omega0, alpha0, beta0)
    print(f"\n[固定参数版] omega={omega0}, alpha={alpha0}, beta={beta0}")
    print(f"  条件波动率均值 {np.sqrt(sig2_fixed).mean():.4f}（固定σ 为 {r.std():.4f}）")

    # ---- 2) MLE 拟合版（主结果） ----
    omega, alpha, beta, res = fit_garch_mle(r_demean)
    sig2_mle = garch_sigma2(r_demean, omega, alpha, beta)
    sigma_mle = np.sqrt(sig2_mle)
    uncond = np.sqrt(omega / (1 - alpha - beta)) if (alpha + beta) < 1 else np.nan

    print(f"\n[MLE 拟合版] 收敛={res.success}  logL={-res.fun:.1f}")
    print(f"  omega  = {omega:.3e}")
    print(f"  alpha  = {alpha:.4f}   （对昨日冲击的敏感度）")
    print(f"  beta   = {beta:.4f}   （波动率持续性）")
    print(f"  alpha+beta = {alpha + beta:.4f}   （越接近 1 = 波动率记忆越久）")
    print(f"  无条件波动率 = {uncond:.4f}   （样本波动率 {r.std():.4f}）")

    # ---- 2b) GJR-GARCH MLE（杠杆效应，与 GARCH 对比）----
    # 初始化：从 GARCH 的 alpha 里拆一部分给 gamma（保持 alpha+gamma+beta < 1，避免 log(负)）
    omega_g, alpha_g, gamma_g, beta_g, res_g = fit_gjr_mle(
        r_demean, init=(omega, alpha * 0.7, alpha * 0.3, beta))
    print(f"\n[GJR-GARCH MLE] 收敛={res_g.success}  logL={-res_g.fun:.1f}")
    print(f"  omega  = {omega_g:.3e}")
    print(f"  alpha  = {alpha_g:.4f}   （对称冲击项）")
    print(f"  gamma  = {gamma_g:.4f}   （杠杆项，显著>0 说明负冲击推更多波动率）")
    print(f"  beta   = {beta_g:.4f}")
    print(f"  alpha+gamma+beta = {alpha_g + gamma_g + beta_g:.4f}")

    print(f"\n[模型对比] GARCH logL={-res.fun:.1f} → GJR logL={-res_g.fun:.1f}"
          f"（提升 {-res_g.fun + res.fun:.1f}）")
    if gamma_g > 0.01:
        print(f"  → 存在杠杆效应：坏消息（负收益）比好消息推更高的波动率")
    else:
        print(f"  → 杠杆效应不显著，GARCH 对称假设基本够用")

    # ---- 3) 时变 VaR 对比 ----
    print("\n" + "=" * 70)
    print("时变 VaR vs 固定σ VaR（99%，1 日持有期）")
    print("=" * 70)
    fixed_var = norm.ppf(0.99) * r.std() - mu
    garch_var = var_parametric_garch(sigma_mle, mu, conf=0.99)
    print(f"  固定σ 参数法 VaR   = {fixed_var:.4f}")
    print(f"  GARCH 时变 VaR 均值 = {garch_var.mean():.4f}")
    print(f"  GARCH 时变 VaR 峰值 = {garch_var.max():.4f}   "
          f"（{r.index[garch_var.argmax()].date()}，当日条件σ={sigma_mle[garch_var.argmax()]:.4f}）")
    print(f"  GARCH 时变 VaR 谷值 = {garch_var.min():.4f}")
    print(f"  峰值/均值放大倍数   = {garch_var.max() / garch_var.mean():.2f}x")

    # 波动率聚集的直观证据：把条件σ的峰值日和组合实际跌幅对齐
    top_idx = np.argsort(sigma_mle)[-3:][::-1]
    print("\n  条件波动率最高的 3 天：")
    for i in top_idx:
        print(f"    {r.index[i].date()}  条件σ={sigma_mle[i]:.4f}  当日组合收益 {r.iloc[i]:+.2%}")


if __name__ == "__main__":
    main()
