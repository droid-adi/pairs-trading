# 📈 Pairs Trading Strategy — Statistical Arbitrage

A quantitative finance project implementing a **market-neutral pairs trading strategy** based on statistical cointegration and mean reversion.

> *"When two historically correlated stocks diverge — bet they'll converge."*

---

## 🧠 How It Works

```
1. Find two stocks that are cointegrated (their spread is stationary)
2. Compute the rolling z-score of their spread
3. LONG the spread when z < -2.0  (s1 is cheap relative to s2)
4. SHORT the spread when z > +2.0  (s1 is expensive relative to s2)
5. EXIT when |z| < 0.5
```

This is **market-neutral**: you're always long one stock and short the other, so broad market moves cancel out. You only profit when the *relationship* between the two stocks reverts to its historical norm.

---

## 📊 Pairs Analysed

| Pair | Sector |
|---|---|
| KO / PEP | Consumer Staples |
| JPM / GS | Financials |
| XOM / CVX | Energy |

---

## 🛠️ Tech Stack

- **Python 3.10+**
- `yfinance` — market data
- `statsmodels` — Engle-Granger cointegration test
- `pandas` / `numpy` — data manipulation
- `matplotlib` — visualisation
- `scipy` — OLS regression for hedge ratio

---

## 🚀 Quickstart

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/pairs-trading.git
cd pairs-trading

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the strategy
python src/pairs_trading.py
```

Results (charts + CSV) will be saved to `/results/`.

### Interactive Notebook

```bash
jupyter notebook notebooks/pairs_trading_walkthrough.ipynb
```

---

## 📁 Project Structure

```
pairs-trading/
├── src/
│   └── pairs_trading.py      # Core strategy implementation
├── notebooks/
│   └── pairs_trading_walkthrough.ipynb   # Step-by-step interactive notebook
├── results/                  # Generated charts & summary CSV (git-ignored)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📐 Key Concepts

### Cointegration (Engle-Granger Test)
Two non-stationary price series are cointegrated if a linear combination of them is stationary. This is the mathematical basis for why the spread will mean-revert.

### Hedge Ratio
Estimated via OLS regression: `s1 = β × s2 + α + ε`  
The hedge ratio β tells us how many shares of s2 to trade per share of s1.

### Spread & Z-Score
```
Spread = s1 - β × s2 - α
Z-Score = (Spread - Rolling Mean) / Rolling Std
```

### Signal Logic
```python
if z_score > +2.0:  SHORT spread  (expect it to fall)
if z_score < -2.0:  LONG  spread  (expect it to rise)
if |z_score| < 0.5: EXIT position
```

---

## 📈 Example Output

Each pair generates a 4-panel dashboard:
1. **Normalised Prices** — how the two stocks moved over time
2. **Z-Score + Signals** — entry/exit points highlighted
3. **Equity Curve** — simulated portfolio growth
4. **Performance Metrics** — Sharpe, drawdown, total return

---

## 🔧 Configuration

Edit `src/pairs_trading.py` to customise:

```python
PAIRS = [("KO", "PEP"), ("JPM", "GS"), ("XOM", "CVX")]
START_DATE = "2018-01-01"
END_DATE   = "2023-12-31"
ENTRY_Z    = 2.0     # z-score threshold to enter a trade
EXIT_Z     = 0.5     # z-score threshold to exit
INITIAL_CAPITAL = 100_000
```

---

## 💡 Ideas to Extend

- [ ] Kalman filter for dynamic hedge ratio
- [ ] Add transaction costs & slippage
- [ ] Walk-forward optimisation
- [ ] Scan entire S&P 500 for cointegrated pairs
- [ ] Live dashboard with Streamlit
- [ ] Stop-loss logic

---

## ⚠️ Disclaimer

This is a **educational project** only. Past backtested performance does not guarantee future results. Not financial advice.

---

## 📄 License

MIT License — free to use, modify, and distribute.
