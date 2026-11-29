import matplotlib.pyplot as plt
from src.optimizer import (
    efficient_frontier,
    load_returns,
    maximize_sharpe,
    minimize_volatility,
    portfolio_performance,
)


def main() -> None:
    returns = load_returns("data/raw/crypto_close_1d.csv", log_returns=False)
    mean_returns = returns.mean().to_numpy()
    cov_matrix = returns.cov().to_numpy()

    frontier = efficient_frontier(mean_returns, cov_matrix, n_points=30)
    vols = [pt["volatility"] * 100 for pt in frontier]
    rets = [pt["return"] * 100 for pt in frontier]

    min_vol_w = minimize_volatility(mean_returns, cov_matrix)
    max_sharpe_w = maximize_sharpe(mean_returns, cov_matrix)

    min_vol_ret, min_vol_vol, _ = portfolio_performance(min_vol_w, mean_returns, cov_matrix)
    max_sharpe_ret, max_sharpe_vol, _ = portfolio_performance(max_sharpe_w, mean_returns, cov_matrix)

    plt.figure(figsize=(9, 5.5))
    plt.plot(vols, rets, marker="o", markersize=4, linewidth=2, label="Frontera Eficiente")
    plt.scatter(
        [min_vol_vol * 100],
        [min_vol_ret * 100],
        s=90,
        marker="s",
        label="Mínima Volatilidad",
    )
    plt.scatter(
        [max_sharpe_vol * 100],
        [max_sharpe_ret * 100],
        s=110,
        marker="*",
        label="Máximo Sharpe",
    )

    plt.title("Frontera Eficiente (Cripto 1D)")
    plt.xlabel("Volatilidad Anualizada (%)")
    plt.ylabel("Retorno Anualizado (%)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()