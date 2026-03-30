"""
Pairs Trading Strategy (Statistical Arbitrage)
================================================
A market-neutral quantitative trading strategy based on mean reversion.
When two historically correlated stocks diverge, we bet they'll converge.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.stattools import coint
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

try:
    import yfinance as yf
except ImportError:
    raise ImportError("Run: pip install yfinance")


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
PAIRS = [
    ("KO", "PEP"),    # Coca-Cola vs Pepsi
    ("JPM", "GS"),    # JPMorgan vs Goldman Sachs
    ("XOM", "CVX"),   # ExxonMobil vs Chevron
]

START_DATE = "2018-01-01"
END_DATE   = "2023-12-31"

ENTRY_Z    = 2.0   # Enter trade when |z-score| crosses this
EXIT_Z     = 0.5   # Exit trade when |z-score| falls below this
INITIAL_CAPITAL = 100_000


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
def fetch_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted closing prices for given tickers."""
    print(f"  Fetching: {', '.join(tickers)}")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"].dropna()
    return prices


# ─────────────────────────────────────────────
# COINTEGRATION TEST
# ─────────────────────────────────────────────
def test_cointegration(s1: pd.Series, s2: pd.Series) -> dict:
    """
    Run Engle-Granger cointegration test.
    Returns p-value and hedge ratio via OLS regression.
    """
    score, pvalue, _ = coint(s1, s2)

    # Hedge ratio: regress s1 on s2
    slope, intercept, r, p, se = stats.linregress(s2, s1)

    return {
        "pvalue":     round(pvalue, 4),
        "cointegrated": pvalue < 0.05,
        "hedge_ratio":  round(slope, 4),
        "intercept":    round(intercept, 4),
        "r_squared":    round(r**2, 4),
    }


# ─────────────────────────────────────────────
# SPREAD & Z-SCORE
# ─────────────────────────────────────────────
def compute_spread(s1: pd.Series, s2: pd.Series, hedge_ratio: float, intercept: float) -> pd.Series:
    """Spread = s1 - hedge_ratio * s2 - intercept"""
    return s1 - hedge_ratio * s2 - intercept


def compute_zscore(spread: pd.Series, window: int = 30) -> pd.Series:
    """Rolling z-score of the spread."""
    mean = spread.rolling(window).mean()
    std  = spread.rolling(window).std()
    return (spread - mean) / std


# ─────────────────────────────────────────────
# SIGNAL GENERATION
# ─────────────────────────────────────────────
def generate_signals(zscore: pd.Series, entry_z: float, exit_z: float) -> pd.DataFrame:
    """
    Signal logic:
      z > +entry  → SHORT the spread  (s1 overpriced vs s2)
      z < -entry  → LONG  the spread  (s1 underpriced vs s2)
      |z| < exit  → EXIT position
    """
    signals = pd.DataFrame(index=zscore.index)
    signals["zscore"]   = zscore
    signals["position"] = 0

    pos = 0
    for i in range(len(signals)):
        z = signals["zscore"].iloc[i]
        if np.isnan(z):
            signals["position"].iloc[i] = 0
            continue
        if pos == 0:
            if z > entry_z:
                pos = -1   # short spread
            elif z < -entry_z:
                pos = 1    # long spread
        elif pos == 1 and z > -exit_z:
            pos = 0
        elif pos == -1 and z < exit_z:
            pos = 0
        signals["position"].iloc[i] = pos

    return signals


# ─────────────────────────────────────────────
# BACKTESTER
# ─────────────────────────────────────────────
def backtest(s1: pd.Series, s2: pd.Series, signals: pd.DataFrame,
             hedge_ratio: float, capital: float) -> pd.DataFrame:
    """
    Simulate P&L.
    Position = 1 → long s1, short hedge_ratio*s2
    Position = -1 → short s1, long hedge_ratio*s2
    """
    bt = signals.copy()
    bt["s1"] = s1
    bt["s2"] = s2

    # Daily returns
    bt["ret_s1"] = s1.pct_change()
    bt["ret_s2"] = s2.pct_change()

    # Strategy return: position * (s1_return - hedge_ratio * s2_return)
    bt["strategy_ret"] = bt["position"].shift(1) * (
        bt["ret_s1"] - hedge_ratio * bt["ret_s2"]
    )

    bt["strategy_ret"] = bt["strategy_ret"].fillna(0)
    bt["equity"]       = capital * (1 + bt["strategy_ret"]).cumprod()
    bt["drawdown"]     = bt["equity"] / bt["equity"].cummax() - 1

    return bt


# ─────────────────────────────────────────────
# PERFORMANCE METRICS
# ─────────────────────────────────────────────
def performance_metrics(bt: pd.DataFrame) -> dict:
    rets = bt["strategy_ret"].dropna()
    total_return  = (bt["equity"].iloc[-1] / bt["equity"].iloc[0] - 1) * 100
    annual_return = ((1 + total_return / 100) ** (252 / len(rets)) - 1) * 100
    sharpe        = (rets.mean() / rets.std()) * np.sqrt(252) if rets.std() != 0 else 0
    max_dd        = bt["drawdown"].min() * 100
    num_trades    = (bt["position"].diff().abs() > 0).sum()

    return {
        "Total Return (%)":   round(total_return, 2),
        "Annual Return (%)":  round(annual_return, 2),
        "Sharpe Ratio":       round(sharpe, 3),
        "Max Drawdown (%)":   round(max_dd, 2),
        "Num Trades":         int(num_trades),
        "Final Equity ($)":   round(bt["equity"].iloc[-1], 2),
    }


# ─────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────
def plot_pair(ticker1: str, ticker2: str, bt: pd.DataFrame,
              coint_info: dict, metrics: dict, save_path: str = None):
    """4-panel dashboard for a single pair."""
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor("#0d1117")

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    axes = [ax1, ax2, ax3, ax4]
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e")
        ax.xaxis.label.set_color("#8b949e")
        ax.yaxis.label.set_color("#8b949e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    BLUE   = "#58a6ff"
    GREEN  = "#3fb950"
    RED    = "#f85149"
    YELLOW = "#e3b341"
    PURPLE = "#bc8cff"

    # — Panel 1: Normalised prices —
    s1_norm = bt["s1"] / bt["s1"].iloc[0] * 100
    s2_norm = bt["s2"] / bt["s2"].iloc[0] * 100
    ax1.plot(s1_norm.index, s1_norm, color=BLUE,   lw=1.5, label=ticker1)
    ax1.plot(s2_norm.index, s2_norm, color=PURPLE, lw=1.5, label=ticker2)
    ax1.set_title(f"Normalised Prices  (base=100)", color="white", fontsize=11, pad=8)
    ax1.legend(framealpha=0, labelcolor="white", fontsize=9)
    ax1.set_ylabel("Price Index")

    # — Panel 2: Z-Score with signals —
    z = bt["zscore"]
    ax2.plot(z.index, z, color=YELLOW, lw=1.2, label="Z-Score")
    ax2.axhline( ENTRY_Z, color=RED,   lw=1, ls="--", alpha=0.7, label=f"±{ENTRY_Z} Entry")
    ax2.axhline(-ENTRY_Z, color=RED,   lw=1, ls="--", alpha=0.7)
    ax2.axhline( EXIT_Z,  color=GREEN, lw=1, ls=":",  alpha=0.7, label=f"±{EXIT_Z} Exit")
    ax2.axhline(-EXIT_Z,  color=GREEN, lw=1, ls=":",  alpha=0.7)
    ax2.axhline(0, color="white", lw=0.5, alpha=0.3)

    long_mask  = bt["position"] ==  1
    short_mask = bt["position"] == -1
    ax2.fill_between(z.index, z, where=long_mask,  alpha=0.2, color=GREEN, label="Long")
    ax2.fill_between(z.index, z, where=short_mask, alpha=0.2, color=RED,   label="Short")
    ax2.set_title("Spread Z-Score & Signals", color="white", fontsize=11, pad=8)
    ax2.legend(framealpha=0, labelcolor="white", fontsize=8, ncol=2)
    ax2.set_ylabel("Z-Score")

    # — Panel 3: Equity curve —
    ax3.plot(bt.index, bt["equity"], color=GREEN, lw=2)
    ax3.fill_between(bt.index, INITIAL_CAPITAL, bt["equity"],
                     where=bt["equity"] >= INITIAL_CAPITAL, alpha=0.15, color=GREEN)
    ax3.fill_between(bt.index, INITIAL_CAPITAL, bt["equity"],
                     where=bt["equity"] <  INITIAL_CAPITAL, alpha=0.15, color=RED)
    ax3.axhline(INITIAL_CAPITAL, color="white", lw=0.8, ls="--", alpha=0.4)
    ax3.set_title("Portfolio Equity", color="white", fontsize=11, pad=8)
    ax3.set_ylabel("USD ($)")
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # — Panel 4: Metrics table —
    ax4.axis("off")
    rows = [
        ["Metric", "Value"],
        ["Cointegrated", "✅ Yes" if coint_info["cointegrated"] else "❌ No"],
        ["Coint. p-value",  str(coint_info["pvalue"])],
        ["Hedge Ratio",     str(coint_info["hedge_ratio"])],
        ["R²",              str(coint_info["r_squared"])],
        ["─────────────", "─────────"],
        ["Total Return",    f"{metrics['Total Return (%)']:+.2f}%"],
        ["Annual Return",   f"{metrics['Annual Return (%)']:+.2f}%"],
        ["Sharpe Ratio",    str(metrics["Sharpe Ratio"])],
        ["Max Drawdown",    f"{metrics['Max Drawdown (%)']:.2f}%"],
        ["Num Trades",      str(metrics["Num Trades"])],
        ["Final Equity",    f"${metrics['Final Equity ($)']:,.0f}"],
    ]
    table = ax4.table(cellText=rows[1:], colLabels=rows[0],
                      cellLoc="center", loc="center",
                      colWidths=[0.55, 0.45])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_facecolor("#0d1117" if r % 2 == 0 else "#161b22")
        cell.set_edgecolor("#30363d")
        cell.set_text_props(color="white")
        if r == 0:
            cell.set_facecolor("#1f6feb")

    ax4.set_title(f"Strategy Summary  {ticker1}/{ticker2}",
                  color="white", fontsize=11, pad=8)

    fig.suptitle(f"Pairs Trading  ·  {ticker1} / {ticker2}  ·  {START_DATE} → {END_DATE}",
                 color="white", fontsize=14, fontweight="bold", y=0.98)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  Chart saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run():
    print("\n" + "=" * 60)
    print("  PAIRS TRADING STRATEGY — STATISTICAL ARBITRAGE")
    print("=" * 60)

    all_tickers = list({t for pair in PAIRS for t in pair})
    prices = fetch_prices(all_tickers, START_DATE, END_DATE)

    results_summary = []

    for (t1, t2) in PAIRS:
        print(f"\n{'─'*50}")
        print(f"  Pair: {t1} / {t2}")
        print(f"{'─'*50}")

        s1 = prices[t1].dropna()
        s2 = prices[t2].dropna()
        s1, s2 = s1.align(s2, join="inner")

        # Cointegration
        coint_info = test_cointegration(s1, s2)
        print(f"  Cointegrated: {coint_info['cointegrated']}  (p={coint_info['pvalue']})")
        print(f"  Hedge ratio:  {coint_info['hedge_ratio']}")

        # Spread & z-score
        spread = compute_spread(s1, s2, coint_info["hedge_ratio"], coint_info["intercept"])
        zscore = compute_zscore(spread, window=30)

        # Signals
        signals = generate_signals(zscore, ENTRY_Z, EXIT_Z)

        # Backtest
        bt = backtest(s1, s2, signals, coint_info["hedge_ratio"], INITIAL_CAPITAL)

        # Metrics
        metrics = performance_metrics(bt)
        for k, v in metrics.items():
            print(f"  {k:<22} {v}")

        results_summary.append({
            "Pair": f"{t1}/{t2}",
            **metrics,
        })

        # Plot
        plot_pair(t1, t2, bt, coint_info, metrics,
                  save_path=f"results/{t1}_{t2}_strategy.png")

    # Summary CSV
    df_summary = pd.DataFrame(results_summary)
    df_summary.to_csv("results/summary.csv", index=False)
    print(f"\n{'='*60}")
    print("  All done! Results saved in /results/")
    print(f"{'='*60}\n")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    run()