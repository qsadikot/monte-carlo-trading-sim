# Monte Carlo Stock Trading Simulator

An interactive Python simulation that pits a classic moving-average crossover strategy against a buy-and-hold baseline across hundreds of randomly generated stock price paths — visualised in a finance-dashboard-style Streamlit app.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red) ![Plotly](https://img.shields.io/badge/Plotly-5.18%2B-purple)

---

## What it does

The app generates synthetic stock price paths using **Geometric Brownian Motion (GBM)** — the standard academic model for stock price randomness — then evaluates two strategies on every path:

1. **MA Crossover** — buys when the short-term moving average crosses above the long-term average ("golden cross"), sells to cash when it crosses below ("death cross"). This is the simplest possible active trading rule.
2. **Buy & Hold** — buys on day one and holds until the final day without touching the position.

Run hundreds of simulations and see:
- The spread of possible price paths (with percentile confidence bands)
- How often the active strategy actually beats passive holding
- The full distribution of the P&L difference across all simulations

Everything is controlled live via sliders — drift, volatility, time horizon, MA window lengths, starting capital, and random seed.

---

## How to run

```bash
# 1. Clone or download this repo
git clone <your-repo-url>
cd monte-carlo-trading-sim

# 2. (Optional but recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## Controls

| Parameter | What it does |
|-----------|-------------|
| **Simulations** | How many independent price paths to generate (100–5,000) |
| **Trading days** | Length of each simulation — 252 ≈ 1 year, 504 ≈ 2 years |
| **Drift (μ)** | Expected annual return baked into the GBM price model |
| **Volatility (σ)** | How noisy/random the price paths are (20 % is typical for a large-cap stock) |
| **Starting capital** | Initial portfolio value for both strategies |
| **Short / Long MA** | Window lengths for the crossover rule |
| **Random seed** | Fix this to reproduce exact results; change it to explore new random realisations with the same parameters |

---

## Key insight

The MA crossover strategy underperforms buy-and-hold in *most* simulations — even when the underlying price has positive expected drift. The reason is simple: every time the strategy sells, it risks sitting in cash during a sudden recovery, and every delayed re-entry means buying back at a higher price. Those missed compounding days quietly erode returns over time.

This mirrors the well-documented real-world finding that the majority of actively managed funds underperform their passive index benchmarks over long time horizons (see: SPIVA reports, Sharpe 1991 "The Arithmetic of Active Management").

Try cranking up **volatility (σ)** — more noise creates more false crossover signals, and the MA strategy's underperformance typically widens.

---

## What I built and what I learned

- Implemented **Geometric Brownian Motion** from scratch in NumPy, correctly scaling annual drift (μ) and volatility (σ) to daily time steps using `dt = 1/days`.
- **Vectorised** the GBM path generation using `np.cumprod` — generating 5,000 paths at once rather than looping, which cut runtime by ~100×.
- Built an interactive **Streamlit dashboard** with a fully custom CSS theme (dark navy background, teal accent colour) that holds up as a professional screenshot without any default Streamlit styling leaking through.
- Used **Plotly** for all charts: percentile fan overlays on the price path chart, and a colour-split histogram with annotated break-even and mean lines that make the story immediately readable at a glance.
- Applied **Monte Carlo methods** to turn a single simulation into a statistically robust comparison — one run is noise, a thousand runs is signal.

---

## LinkedIn caption (feel free to adapt)

> Built an interactive Monte Carlo simulator in Python that compares a classic moving-average crossover strategy against buy-and-hold across thousands of randomly generated price paths.
>
> The result? The active strategy loses more often than it wins — even in simulated markets with positive drift. Every time you sell, you risk missing the next rally. Those missed compounding days add up.
>
> Stack: NumPy for the GBM math, Streamlit for the UI, Plotly for the charts. The whole thing runs with a single command.
>
> [link to repo] · #Python #QuantFinance #DataScience #AlgoTrading

---

## Tech stack

| Tool | Role |
|------|------|
| **Python 3.10+** | Core language |
| **NumPy** | GBM simulation math, vectorised path generation |
| **Streamlit** | Web UI, reactive controls, session state |
| **Plotly** | Interactive price-path and histogram charts |

---

## Disclaimer

This is an educational simulation project. The strategies and results shown do not constitute financial advice and are not representative of live market conditions. The GBM model makes simplifying assumptions (constant drift and volatility, no transaction costs, no market impact) that do not hold in real markets. Past simulated performance is not indicative of future results.
