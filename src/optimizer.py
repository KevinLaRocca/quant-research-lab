from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def load_returns(csv_path: str | Path, log_returns: bool = False) -> pd.DataFrame:
    prices = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    prices = prices.dropna(how="any")

    if log_returns:
        returns = np.log(prices / prices.shift(1))
    else:
        returns = prices.pct_change()

    return returns.dropna(how="any")


def portfolio_performance(weights: np.ndarray, mean_returns: np.ndarray, cov_matrix: np.ndarray, periods_per_year: int = 365,    risk_free_rate: float = 0.0,) -> tuple[float, float, float]:
    
    ann_return = float(np.dot(weights, mean_returns) * periods_per_year)
    ann_volatility = float(
        np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(periods_per_year)
    )
    sharpe = (ann_return - risk_free_rate) / ann_volatility if ann_volatility > 0 else 0.0
    return ann_return, ann_volatility, sharpe


def minimize_volatility(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    target_return: float | None = None,
    periods_per_year: int = 365,
) -> np.ndarray:
    n_assets = len(mean_returns)
    init_weights = np.repeat(1.0 / n_assets, n_assets)
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))

    constraints: list[dict] = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    ]

    if target_return is not None:
        constraints.append(
            {
                "type": "eq",
                "fun": lambda w: float(np.dot(w, mean_returns) * periods_per_year) - target_return,
            }
        )

    def objective(w: np.ndarray) -> float:
        return float(
            np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))) * np.sqrt(periods_per_year)
        )

    result = minimize(
        objective,
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )

    if not result.success:
        raise RuntimeError(f"Error optimizando volatilidad: {result.message}")

    return result.x


def maximize_sharpe(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    periods_per_year: int = 365,
    risk_free_rate: float = 0.0,
) -> np.ndarray:
    n_assets = len(mean_returns)
    init_weights = np.repeat(1.0 / n_assets, n_assets)
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w: np.ndarray) -> float:
        ann_ret, ann_vol, sharpe = portfolio_performance(
            w,
            mean_returns=mean_returns,
            cov_matrix=cov_matrix,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )
        return -sharpe

    result = minimize(
        neg_sharpe,
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )

    if not result.success:
        raise RuntimeError(f"Error optimizando Sharpe: {result.message}")

    return result.x


def efficient_frontier(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    n_points: int = 25,
    periods_per_year: int = 365,
) -> list[dict]:
    min_vol_w = minimize_volatility(mean_returns, cov_matrix, periods_per_year=periods_per_year)
    min_vol_ret, _, _ = portfolio_performance(
        min_vol_w, mean_returns, cov_matrix, periods_per_year=periods_per_year
    )

    max_single_ret = float(np.max(mean_returns) * periods_per_year)
    target_returns = np.linspace(min_vol_ret, max_single_ret * 0.98, n_points)

    frontier_points = []
    for target in target_returns:
        try:
            w = minimize_volatility(
                mean_returns,
                cov_matrix,
                target_return=float(target),
                periods_per_year=periods_per_year,
            )
            ret, vol, sharpe = portfolio_performance(
                w, mean_returns, cov_matrix, periods_per_year=periods_per_year
            )
            frontier_points.append(
                {
                    "return": round(ret, 4),
                    "volatility": round(vol, 4),
                    "sharpe": round(sharpe, 4),
                }
            )
        except RuntimeError:
            # Algunos retornos extremos pueden no ser alcanzables con restricciones estrictas
            continue

    return frontier_points


def main() -> None:
    returns = load_returns("data/raw/crypto_close_1d.csv", log_returns=False)
    assets = list(returns.columns)
    mean_returns = returns.mean().to_numpy()
    cov_matrix = returns.cov().to_numpy()

    min_vol_w = minimize_volatility(mean_returns, cov_matrix)
    max_sharpe_w = maximize_sharpe(mean_returns, cov_matrix)

    min_vol_perf = portfolio_performance(min_vol_w, mean_returns, cov_matrix)
    max_sharpe_perf = portfolio_performance(max_sharpe_w, mean_returns, cov_matrix)

    print("=== MINIMA VOLATILIDAD ===")
    for asset, weight in zip(assets, min_vol_w):
        print(f"  {asset}: {weight:.2%}")
    print(f"  Retorno anual: {min_vol_perf[0]:.2%} | Vol anual: {min_vol_perf[1]:.2%} | Sharpe: {min_vol_perf[2]:.2f}\n")

    print("=== MAXIMO SHARPE ===")
    for asset, weight in zip(assets, max_sharpe_w):
        print(f"  {asset}: {weight:.2%}")
    print(f"  Retorno anual: {max_sharpe_perf[0]:.2%} | Vol anual: {max_sharpe_perf[1]:.2%} | Sharpe: {max_sharpe_perf[2]:.2f}\n")

    frontier = efficient_frontier(mean_returns, cov_matrix, n_points=10)
    print(f"=== FRONTERA EFICIENTE ({len(frontier)} puntos) ===")
    for pt in frontier[:5]:
        print(" ", pt)


if __name__ == "__main__":
    main()