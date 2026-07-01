"""
Monte Carlo Stock Trading Simulator
=====================================
Interactive Streamlit app comparing a simple moving-average crossover strategy
against buy-and-hold across thousands of GBM-simulated price paths.

Run with:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy import stats

# ── Page config (must be the first Streamlit call) ─────────────────────────
st.set_page_config(
    page_title="Monte Carlo Trading Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour palette ──────────────────────────────────────────────────────────
C = {
    "bg":      "#1a1612",
    "surface": "#252017",
    "surf2":   "#33291e",
    "border":  "#3d3020",
    "gold":    "#c9933a",
    "gold_lt": "#e8c472",
    "g10":     "rgba(201,147,58,0.10)",
    "g20":     "rgba(201,147,58,0.22)",
    "g50":     "rgba(201,147,58,0.45)",
    "loss":    "#cc4b37",
    "gain":    "#3d7a4e",
    "text":    "#f0e8d8",
    "muted":   "#7a6e60",
}

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;500;600&display=swap');

/* ── Remove all default Streamlit chrome ── */
/*
   IMPORTANT: do NOT use display:none on stHeader or stToolbar.
   In Streamlit 1.32+, [data-testid="stExpandSidebarButton"] lives inside
   stToolbar > stHeader. Hiding either with display:none removes the expand
   button from the DOM, so a collapsed sidebar can never be re-opened.
   Instead: match the header bg to the app bg and hide only the elements
   we actually want gone (menu, deploy button, logo strip etc.).
*/
footer                             {{ visibility: hidden; }}
[data-testid="stDecoration"]       {{ display: none !important; }}

/* Header: blend into app background; do NOT use display:none */
header[data-testid="stHeader"] {{
    background-color: {C['bg']} !important;
    border-bottom: none !important;
    box-shadow: none !important;
    min-height: 0 !important;
}}
[data-testid="stToolbar"] {{
    background-color: transparent !important;
    padding-block: 2px !important;
    min-height: 0 !important;
}}
/* Hide non-essential header elements individually */
#MainMenu,
[data-testid="stMainMenuButton"],
[data-testid="stAppDeployButton"],
[data-testid="stHeaderActionElements"],
[data-testid="stHeaderLogo"],
[data-testid="stHeaderFill"],
[data-testid="stLogo"],
[data-testid="stToolbarActions"] {{
    display: none !important;
}}
/* Keep the sidebar expand button styled and accessible */
[data-testid="stExpandSidebarButton"] {{
    color: {C['gold']} !important;
    opacity: 0.75;
}}
[data-testid="stExpandSidebarButton"]:hover {{
    opacity: 1;
}}

/* ── Global background ── */
html, body,
[data-testid="stAppViewContainer"],
.stApp {{
    background-color: {C['bg']} !important;
    color: {C['text']};
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
}}

/* ── Reduce default top padding ── */
[data-testid="block-container"],
[data-testid="stAppViewBlockContainer"] {{
    padding-top: 0.75rem !important;
    padding-bottom: 1.5rem !important;
}}

/* ── Tighter column gaps ── */
[data-testid="stHorizontalBlock"] {{
    gap: 0.5rem !important;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background-color: {C['surface']} !important;
    border-right: 1px solid {C['border']};
}}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {{
    color: {C['text']} !important;
}}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    color: {C['gold']} !important;
    font-weight: 600 !important;
    margin-bottom: 4px !important;
}}
[data-testid="stSidebar"] hr {{
    border-color: {C['border']} !important;
    margin: 8px 0 !important;
}}

/* ── Run button ── */
[data-testid="stButton"] > button {{
    background: {C['gold']} !important;
    color: {C['bg']} !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 3px !important;
    width: 100% !important;
    padding: 0.65rem 1rem !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    transition: opacity 0.15s !important;
    margin-top: 6px !important;
}}
[data-testid="stButton"] > button:hover {{
    opacity: 0.82 !important;
    cursor: pointer !important;
}}

/* ── Number inputs ── */
[data-testid="stNumberInput"] input {{
    background-color: {C['surf2']} !important;
    color: {C['text']} !important;
    border-color: {C['border']} !important;
    border-radius: 3px !important;
    font-family: 'JetBrains Mono', monospace !important;
}}

/* ── Text inputs ── */
[data-testid="stTextInput"] input {{
    background-color: {C['surf2']} !important;
    color: {C['text']} !important;
    border-color: {C['border']} !important;
    border-radius: 3px !important;
    font-family: 'JetBrains Mono', monospace !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}}

/* ── Radio buttons ── */
[data-testid="stRadio"] label {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.04em !important;
}}

/* ── Expander ── */
[data-testid="stExpander"] {{
    background-color: {C['surface']} !important;
    border: 1px solid {C['border']} !important;
    border-radius: 3px !important;
}}
[data-testid="stExpander"] summary {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    color: {C['muted']} !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}}

/* ── Spinner ── */
[data-testid="stSpinner"] p {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.8rem !important;
    color: {C['muted']} !important;
}}

/* ── Page title ── */
.page-title {{
    font-family: 'DM Serif Display', serif;
    font-size: 2.1rem;
    color: {C['text']};
    margin: 0 0 3px 0;
    line-height: 1.15;
    font-weight: 400;
}}
.page-subtitle {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: {C['muted']};
    letter-spacing: 0.05em;
    margin-bottom: 14px;
    display: inline-block;
}}
/* Blinking cursor accent — one small line only, far from body text */
.page-subtitle::after {{
    content: '▮';
    animation: blink 1.1s step-end infinite;
    color: {C['gold']};
    margin-left: 4px;
    font-size: 0.80rem;
}}
@keyframes blink {{
    0%, 100% {{ opacity: 1; }}
    50%       {{ opacity: 0; }}
}}

/* ── Ticker strip ── */
.ticker-wrap {{
    width: 100%;
    overflow: hidden;
    background: {C['surface']};
    border-top: 1px solid {C['border']};
    border-bottom: 2px solid {C['gold']};
    padding: 5px 0;
    margin-bottom: 20px;
}}
.ticker-content {{
    display: inline-block;
    white-space: nowrap;
    animation: marquee 50s linear infinite;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.09em;
    color: {C['gold']};
    text-transform: uppercase;
}}
@keyframes marquee {{
    from {{ transform: translateX(0); }}
    to   {{ transform: translateX(-50%); }}
}}

/* ── Terminal-style intro panel ── */
.intro-wrap {{
    background: {C['surface']};
    border: 1px solid {C['border']};
    border-left: 3px solid {C['gold']};
    border-radius: 3px;
    margin-bottom: 20px;
    overflow: hidden;
}}
.intro-bar {{
    background: {C['surf2']};
    border-bottom: 1px solid {C['border']};
    padding: 5px 12px;
    display: flex;
    align-items: center;
}}
.intro-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: {C['muted']};
    opacity: 0.45;
    display: inline-block;
    margin-right: 5px;
}}
.intro-bar-label {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: {C['muted']};
    letter-spacing: 0.10em;
    text-transform: uppercase;
    margin-left: 8px;
}}
.intro-body {{
    padding: 14px 18px;
    color: {C['muted']};
    font-family: 'Inter', sans-serif;
    font-size: 0.89rem;
    line-height: 1.70;
}}
.intro-body b {{ color: {C['text']}; }}
.intro-body em {{ font-size: 0.83rem; }}

/* ── Historical data section header ── */
.section-label {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    color: {C['muted']};
    letter-spacing: 0.16em;
    text-transform: uppercase;
    border-top: 1px solid {C['border']};
    padding-top: 12px;
    margin-bottom: 10px;
}}
.section-label .section-accent {{
    color: {C['gold']};
    margin-right: 8px;
}}

/* ── Calibration badge ── */
.cal-badge {{
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    background: {C['surf2']};
    border: 1px solid {C['border']};
    border-left: 3px solid {C['gold']};
    border-radius: 2px;
    padding: 4px 10px;
    color: {C['gold']};
    margin-bottom: 6px;
}}
.cal-badge-name {{
    color: {C['text']};
    font-weight: 600;
}}

/* ── Primary metric card ── */
.m-card {{
    background: {C['surface']};
    border: 1px solid {C['border']};
    border-left: 4px solid {C['gold']};
    border-radius: 3px;
    padding: 1.5rem 1rem;
    text-align: center;
    height: 100%;
    box-sizing: border-box;
    position: relative;
}}

/* ── Secondary metric card ── */
.m-card-sm {{
    padding: 0.9rem 0.85rem;
    border-left: 2px solid {C['muted']};
}}
.m-card-sm .m-value {{
    font-size: 1.25rem;
    color: {C['muted']};
}}
.m-card-sm .m-label {{
    font-size: 0.58rem;
}}

/* ── Card label ── */
.m-label {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.60rem;
    color: {C['muted']};
    text-transform: uppercase;
    letter-spacing: 0.17em;
    margin-bottom: 8px;
}}

/* ── Card value — tabular figures so numbers don't jitter ── */
.m-value {{
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.85rem;
    font-weight: 700;
    color: {C['gold']};
    line-height: 1.1;
}}
.m-value.pos {{ color: {C['gain']}; }}
.m-value.neg {{ color: {C['loss']}; }}

/* ── Sub-text under value ── */
.m-sub {{
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.66rem;
    color: {C['muted']};
    margin-top: 5px;
    letter-spacing: 0.02em;
}}

/* ── Verdict line ── */
.m-verdict {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    margin-top: 6px;
    text-transform: uppercase;
    color: {C['muted']};
}}
.m-verdict.sig    {{ color: {C['gain']}; }}
.m-verdict.notsig {{ color: {C['muted']}; }}

/* ── Info icon + floating tooltip ── */
[data-testid="column"] {{ overflow: visible !important; }}
.m-info {{
    position: absolute;
    top: 8px;
    right: 10px;
    z-index: 50;
}}
.m-info summary {{
    list-style: none;
    cursor: pointer;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: {C['muted']};
    padding: 1px 4px;
    border-radius: 3px;
    transition: color 0.15s;
    user-select: none;
    outline: none;
}}
.m-info summary::-webkit-details-marker {{ display: none; }}
.m-info summary:hover {{ color: {C['gold']}; }}
.m-info[open] summary {{ color: {C['gold']}; }}
.m-tooltip {{
    position: absolute;
    right: -6px;
    top: 22px;
    width: 210px;
    background: {C['surf2']};
    border: 1px solid {C['border']};
    border-top: 2px solid {C['gold']};
    border-radius: 0 0 4px 4px;
    padding: 10px 12px;
    font-family: 'Inter', sans-serif;
    font-size: 0.75rem;
    color: {C['muted']};
    line-height: 1.55;
    box-shadow: 0 8px 28px rgba(0,0,0,0.65);
    z-index: 9999;
    text-align: left;
    font-weight: normal;
    letter-spacing: normal;
    text-transform: none;
}}

/* ── Empty state ── */
.empty-state {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: {C['muted']};
    padding: 2.5rem;
    text-align: center;
    border: 1px dashed {C['border']};
    border-radius: 3px;
    letter-spacing: 0.04em;
}}

hr {{ border-color: {C['border']} !important; margin: 12px 0 !important; }}

.footer {{
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.65rem;
    color: {C['muted']};
    text-align: center;
    padding-top: 10px;
    letter-spacing: 0.04em;
}}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# SIMULATION CORE
# ═══════════════════════════════════════════════════════════════════════════

def moving_average(prices: np.ndarray, window: int) -> float:
    return float(np.mean(prices[-window:] if len(prices) >= window else prices))


def generate_price_paths_batch(
    n: int,
    start_price: float = 100.0,
    days: int = 252,
    mu: float = 0.08,
    sigma: float = 0.20,
) -> np.ndarray:
    """
    Vectorised GBM: generate *n* price paths simultaneously.
    Returns shape (n, days + 1).
    """
    dt = 1.0 / days
    daily_returns = 1.0 + np.random.normal(mu * dt, sigma * np.sqrt(dt), size=(n, days))
    cum = np.cumprod(daily_returns, axis=1)
    return start_price * np.hstack([np.ones((n, 1)), cum])


def moving_average_strategy(
    prices: np.ndarray,
    short_window: int = 10,
    long_window: int = 30,
    starting_cash: float = 10_000.0,
    cost_rate: float = 0.0,
) -> tuple:
    """
    MA-crossover rule: buy on golden cross, sell to cash on death cross.
    Returns (final_value, num_trades, total_cost_paid).
    """
    cash, shares, in_market = starting_cash, 0.0, False
    num_trades = 0
    total_cost = 0.0

    for i in range(long_window, len(prices)):
        short_ma = float(np.mean(prices[i - short_window : i]))
        long_ma  = float(np.mean(prices[i - long_window  : i]))
        price    = prices[i]

        if short_ma > long_ma and not in_market:
            cost        = cost_rate * cash
            total_cost += cost
            shares      = (cash - cost) / price
            cash, in_market = 0.0, True
            num_trades += 1
        elif short_ma < long_ma and in_market:
            gross       = shares * price
            cost        = cost_rate * gross
            total_cost += cost
            cash        = gross - cost
            shares, in_market = 0.0, False
            num_trades += 1

    return cash + shares * prices[-1], num_trades, total_cost


def buy_and_hold(
    prices: np.ndarray,
    starting_cash: float = 10_000.0,
    cost_rate: float = 0.0,
) -> float:
    effective_cash = starting_cash * (1.0 - cost_rate)
    return (effective_cash / prices[0]) * prices[-1]


def run_monte_carlo(
    num_simulations: int = 500,
    days: int = 252,
    mu: float = 0.08,
    sigma: float = 0.20,
    starting_cash: float = 10_000.0,
    short_window: int = 10,
    long_window: int = 30,
    cost_rate: float = 0.0,
    start_price: float = 100.0,
    n_sample: int = 12,
    seed: int = 42,
) -> dict:
    """Run num_simulations GBM paths and evaluate both strategies on each."""
    np.random.seed(seed)

    all_paths = generate_price_paths_batch(
        n=num_simulations, start_price=start_price, days=days, mu=mu, sigma=sigma
    )

    holding = (starting_cash * (1.0 - cost_rate) / all_paths[:, 0]) * all_paths[:, -1]

    raw = [
        moving_average_strategy(all_paths[i], short_window, long_window, starting_cash, cost_rate)
        for i in range(num_simulations)
    ]
    trading      = np.array([r[0] for r in raw])
    trade_counts = np.array([r[1] for r in raw])
    trade_costs  = np.array([r[2] for r in raw])

    diffs = trading - holding

    bands = {
        pct: np.percentile(all_paths, q, axis=0)
        for pct, q in [("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90)]
    }

    return {
        "trading":      trading,
        "holding":      holding,
        "diffs":        diffs,
        "trade_counts": trade_counts,
        "trade_costs":  trade_costs,
        "sample_paths": [all_paths[i] for i in range(min(n_sample, num_simulations))],
        "bands":        bands,
        "wins":         int(np.sum(diffs > 0)),
        "n":            num_simulations,
        "start_price":  start_price,
    }


def compute_significance(diffs: np.ndarray) -> dict:
    """One-sample t-test on per-simulation differences against H₀: mean = 0."""
    n      = len(diffs)
    mean_d = float(np.mean(diffs))
    se     = float(np.std(diffs, ddof=1) / np.sqrt(n))

    t_stat, p_value = stats.ttest_1samp(diffs, popmean=0)
    ci_low, ci_high = stats.t.interval(0.95, df=n - 1, loc=mean_d, scale=se)

    p_label  = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    ci_label = f"95% CI: £{ci_low:+,.0f} to £{ci_high:+,.0f}"

    return {
        "t_stat":      float(t_stat),
        "p_value":     float(p_value),
        "ci_low":      float(ci_low),
        "ci_high":     float(ci_high),
        "significant": bool(p_value < 0.05),
        "p_label":     p_label,
        "ci_label":    ci_label,
    }


# ═══════════════════════════════════════════════════════════════════════════
# REAL DATA — yfinance fetch + calibration
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600)
def fetch_ticker_data(ticker: str) -> dict:
    """
    Pull 2 years of daily closing prices from Yahoo Finance.
    Returns dict with ok=True/False; cached for 1 hour per ticker.
    """
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="2y")
        if hist.empty or len(hist) < 30:
            return {
                "ok": False,
                "error": (
                    f"No data found for '{ticker}' — check the ticker symbol. "
                    f"US: AAPL, MSFT. UK/LSE: SHEL.L, BARC.L, VOD.L."
                ),
            }
        closes = hist["Close"].dropna()
        try:
            info     = t.info
            name     = info.get("longName") or info.get("shortName") or ticker.upper()
            currency = info.get("currency", "")
        except Exception:
            name, currency = ticker.upper(), ""
        return {
            "ok":       True,
            "name":     name,
            "ticker":   ticker.upper(),
            "closes":   closes,
            "currency": currency,
        }
    except Exception:
        return {
            "ok":    False,
            "error": (
                f"Couldn't load data for '{ticker}' — check your connection "
                f"or the ticker symbol."
            ),
        }


def calibrate_from_closes(closes: pd.Series) -> dict:
    """Annualised drift and volatility from a daily closing price series."""
    log_ret = np.log(closes / closes.shift(1)).dropna()
    return {
        "mu":          float(log_ret.mean()) * 252,
        "sigma":       float(log_ret.std()) * np.sqrt(252),
        "start_price": float(closes.iloc[-1]),
    }


# ═══════════════════════════════════════════════════════════════════════════
# CHART BUILDERS
# ═══════════════════════════════════════════════════════════════════════════

_BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=C["surface"],
    font=dict(color=C["text"], size=11, family="'JetBrains Mono', monospace"),
    xaxis=dict(gridcolor=C["border"], zerolinecolor=C["border"],
               showgrid=True, linecolor=C["border"]),
    yaxis=dict(gridcolor=C["border"], zerolinecolor=C["border"],
               showgrid=True, linecolor=C["border"]),
    margin=dict(l=10, r=10, t=46, b=10),
    title_font=dict(size=12, color=C["muted"], family="'Inter', sans-serif"),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        bordercolor=C["border"],
        borderwidth=1,
        font=dict(size=10, family="'JetBrains Mono', monospace"),
    ),
)


def chart_historical_prices(
    closes: pd.Series,
    name: str,
    ticker: str,
    currency: str,
) -> go.Figure:
    """Compact real historical closing price chart (2 years)."""
    price_label = f"Price ({currency})" if currency else "Price"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=closes.index,
        y=closes.values,
        mode="lines",
        line=dict(color=C["gold_lt"], width=1.5),
        name="Close",
        hovertemplate="%{x|%d %b %Y}<br>" + price_label + ": %{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(**{
        **_BASE_LAYOUT,
        "title":      f"{ticker} — {name}",
        "height":     220,
        "margin":     dict(l=10, r=10, t=40, b=10),
        "xaxis":      dict(**_BASE_LAYOUT["xaxis"], title=None),
        "yaxis":      dict(**_BASE_LAYOUT["yaxis"], title=price_label),
        "showlegend": False,
    })
    return fig


def chart_price_paths(
    bands: dict,
    sample_paths: list,
    start_price: float = 100.0,
) -> go.Figure:
    """Percentile fan chart overlaid with individual sample GBM paths."""
    days_arr = np.arange(len(bands["p50"]))
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=np.concatenate([days_arr, days_arr[::-1]]),
        y=np.concatenate([bands["p90"], bands["p10"][::-1]]),
        fill="toself", fillcolor=C["g10"],
        line=dict(color="rgba(0,0,0,0)"),
        name="10th–90th pct", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([days_arr, days_arr[::-1]]),
        y=np.concatenate([bands["p75"], bands["p25"][::-1]]),
        fill="toself", fillcolor=C["g20"],
        line=dict(color="rgba(0,0,0,0)"),
        name="25th–75th pct", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=days_arr, y=bands["p50"],
        mode="lines", line=dict(color=C["gold"], width=2.5),
        name="Median path",
        hovertemplate="Day %{x}<br>Median: %{y:.2f}<extra></extra>",
    ))
    for idx, path in enumerate(sample_paths):
        fig.add_trace(go.Scatter(
            x=np.arange(len(path)), y=path,
            mode="lines", line=dict(color=C["g50"], width=0.9),
            legendgroup="samples", showlegend=(idx == 0),
            name="Sample paths",
            hovertemplate="Day %{x}<br>%{y:.2f}<extra></extra>",
        ))

    fig.add_hline(
        y=start_price, line_dash="dot", line_color=C["muted"], line_width=1,
        annotation_text=f" Start {start_price:.0f}",
        annotation_font=dict(color=C["muted"], size=10),
    )
    fig.update_layout(**{
        **_BASE_LAYOUT,
        "title":     "Simulated Price Paths (GBM)",
        "xaxis":     dict(**_BASE_LAYOUT["xaxis"], title="Trading Day"),
        "yaxis":     dict(**_BASE_LAYOUT["yaxis"], title="Price"),
        "hovermode": "x",
    })
    return fig


def chart_histogram(diffs: np.ndarray) -> go.Figure:
    """Distribution of (MA strategy − buy & hold) outcome differences."""
    d_min = float(diffs.min())
    d_max = float(diffs.max())
    bin_size = max((d_max - d_min) / 55, 1.0)
    shared_bins = dict(start=d_min - bin_size, end=d_max + bin_size, size=bin_size)

    fig = go.Figure()
    neg = diffs[diffs <= 0]
    if len(neg):
        fig.add_trace(go.Histogram(
            x=neg, xbins=shared_bins,
            marker_color=C["loss"], opacity=0.80,
            name="Hold wins",
            hovertemplate="Diff: £%{x:,.0f}<br>Count: %{y}<extra></extra>",
        ))
    pos = diffs[diffs > 0]
    if len(pos):
        fig.add_trace(go.Histogram(
            x=pos, xbins=shared_bins,
            marker_color=C["gain"], opacity=0.80,
            name="MA wins",
            hovertemplate="Diff: £%{x:,.0f}<br>Count: %{y}<extra></extra>",
        ))

    fig.add_vline(x=0, line_color=C["text"], line_dash="dash", line_width=1.5)
    fig.add_annotation(
        x=0, yref="paper", y=0.97, text=" Break-even",
        font=dict(color=C["text"], size=10), showarrow=False, xanchor="left",
    )
    mean_d = float(np.mean(diffs))
    fig.add_vline(x=mean_d, line_color=C["gold"], line_dash="dot", line_width=1.5)
    fig.add_annotation(
        x=mean_d, yref="paper", y=0.86,
        text=f" Mean £{mean_d:+,.0f}",
        font=dict(color=C["gold"], size=10), showarrow=False,
        xanchor="left" if mean_d >= 0 else "right",
    )
    fig.add_annotation(
        x=d_min, yref="paper", y=1.04, text="← Hold wins",
        font=dict(color=C["loss"], size=10), showarrow=False, xanchor="left",
    )
    fig.add_annotation(
        x=d_max, yref="paper", y=1.04, text="MA wins →",
        font=dict(color=C["gain"], size=10), showarrow=False, xanchor="right",
    )
    fig.update_layout(**{
        **_BASE_LAYOUT,
        "barmode": "overlay",
        "title":   "Outcome Distribution: MA Strategy vs Buy & Hold",
        "xaxis":   dict(**_BASE_LAYOUT["xaxis"], title="P&L Difference vs Buy & Hold (£)", tickprefix="£"),
        "yaxis":   dict(**_BASE_LAYOUT["yaxis"], title="Number of Simulations"),
    })
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# UI HELPER
# ═══════════════════════════════════════════════════════════════════════════

def metric_card(
    label: str,
    value: str,
    sub: str = "",
    cls: str = "",
    secondary: bool = False,
    verdict: str = "",
    verdict_cls: str = "",
    tooltip: str = "",
) -> str:
    card_cls     = "m-card m-card-sm" if secondary else "m-card"
    verdict_html = f'<div class="m-verdict {verdict_cls}">{verdict}</div>' if verdict else ""
    sub_html     = f'<div class="m-sub">{sub}</div>' if sub else ""
    tooltip_html = (
        f'<details class="m-info">'
        f'<summary>ⓘ</summary>'
        f'<div class="m-tooltip">{tooltip}</div>'
        f'</details>'
    ) if tooltip else ""
    return (
        f'<div class="{card_cls}">'
        f'{tooltip_html}'
        f'<div class="m-label">{label}</div>'
        f'<div class="m-value {cls}">{value}</div>'
        f'{verdict_html}'
        f'{sub_html}</div>'
    )


# ═══════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# Must run before the sidebar so slider keys exist before widgets render.
# ═══════════════════════════════════════════════════════════════════════════

_defaults = {
    "mu_val":          0.08,
    "sigma_val":       0.20,
    "calibrated_for":  None,
    "ticker_data":     None,
    "start_price_cal": 100.0,
}
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### Simulation Controls")
    st.markdown("---")

    # ── Mode toggle ─────────────────────────────────────────────────────────
    st.markdown("#### Data Source")
    mode = st.radio(
        "Data source",
        ["Custom parameters", "Calibrate from real ticker"],
        label_visibility="collapsed",
    )

    # ── Real ticker section ──────────────────────────────────────────────────
    if mode == "Calibrate from real ticker":
        st.markdown("---")
        ticker_sym = st.text_input(
            "Ticker symbol",
            placeholder="AAPL  ·  SHEL.L  ·  MSFT",
            key="ticker_sym_input",
            help=(
                "Enter any Yahoo Finance ticker. "
                "US examples: AAPL, MSFT, TSLA. "
                "UK/LSE examples need a .L suffix: SHEL.L, BARC.L, VOD.L."
            ),
        )
        ticker_sym = (ticker_sym or "").strip().upper()

        load_btn = st.button("Load Ticker Data")

        st.caption(
            "Data via Yahoo Finance (unofficial), for educational use only "
            "— not for real trading decisions."
        )

        if load_btn and ticker_sym:
            with st.spinner(f"Fetching {ticker_sym}…"):
                td = fetch_ticker_data(ticker_sym)
            if not td["ok"]:
                st.error(td["error"])
            else:
                cal = calibrate_from_closes(td["closes"])
                # Clamp to slider range and note if clamped
                raw_mu    = round(cal["mu"],    2)
                raw_sigma = round(cal["sigma"], 2)
                mu_clamped    = float(np.clip(raw_mu,    -0.20, 0.40))
                sigma_clamped = float(np.clip(raw_sigma,  0.05, 0.60))

                # Set slider session state BEFORE the sliders render below
                st.session_state["mu_val"]          = mu_clamped
                st.session_state["sigma_val"]        = sigma_clamped
                st.session_state["calibrated_for"]   = ticker_sym
                st.session_state["ticker_data"]      = td
                st.session_state["start_price_cal"]  = cal["start_price"]

                if raw_mu != mu_clamped:
                    st.caption(f"Drift clamped to slider range (raw: {raw_mu:.1%})")
                if raw_sigma != sigma_clamped:
                    st.caption(f"Volatility clamped to slider range (raw: {raw_sigma:.1%})")

        # Show calibration status if a ticker is loaded
        if st.session_state["ticker_data"] and st.session_state["calibrated_for"]:
            td_loaded = st.session_state["ticker_data"]
            cal_loaded = calibrate_from_closes(td_loaded["closes"])
            st.success(
                f"Calibrated: **{td_loaded['name']}** ({st.session_state['calibrated_for']})"
            )
            c_a, c_b = st.columns(2)
            c_a.metric("μ (raw)", f"{cal_loaded['mu']:.1%}")
            c_b.metric("σ (raw)", f"{cal_loaded['sigma']:.1%}")

        st.markdown("---")

    # ── Simulation volume ────────────────────────────────────────────────────
    num_simulations = st.slider(
        "Simulations", 100, 5_000, 500, step=100,
        help="More paths = smoother statistics, slightly slower to compute.",
    )
    days = st.slider(
        "Trading days", 63, 504, 252, step=21,
        help="252 ≈ 1 year  |  504 ≈ 2 years  |  63 ≈ 1 quarter",
    )

    # ── Market parameters (keyed so calibration can update them) ────────────
    st.markdown("#### Market Parameters")
    mu = st.slider(
        "Annual drift (μ)", -0.20, 0.40, step=0.01, format="%.2f",
        key="mu_val",
        help=(
            "Expected annual return in the GBM model. "
            "In calibrate mode this is pre-set from the ticker's historical data "
            "but you can override it freely."
        ),
    )
    sigma = st.slider(
        "Annual volatility (σ)", 0.05, 0.60, step=0.01, format="%.2f",
        key="sigma_val",
        help=(
            "How noisy/random the price paths are. "
            "In calibrate mode this is pre-set from the ticker's historical data "
            "but you can override it freely."
        ),
    )

    # ── Strategy parameters ──────────────────────────────────────────────────
    st.markdown("#### Strategy Parameters")
    starting_cash = st.number_input(
        "Starting capital (£)", min_value=1_000, max_value=1_000_000,
        value=10_000, step=1_000,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        short_win = st.number_input("Short MA", min_value=3, max_value=50, value=10, step=1)
    with col_b:
        long_win  = st.number_input("Long MA",  min_value=10, max_value=200, value=30, step=5)

    ma_valid = int(short_win) < int(long_win)
    if not ma_valid:
        st.error("Short MA window must be smaller than Long MA window.")

    cost_rate_pct = st.slider(
        "Cost per trade (%)", 0.00, 1.00, 0.10, step=0.01, format="%.2f%%",
        help=(
            "The % cost charged on every buy and sell. "
            "Buy-and-hold pays this only once (the opening purchase)."
        ),
    )

    st.markdown("#### Advanced")
    seed = st.number_input(
        "Random seed", min_value=0, max_value=99_999, value=42, step=1,
        help="Change this to explore different random realisations with the same parameters.",
    )

    st.markdown("---")
    run_btn = st.button("Run Simulation", disabled=not ma_valid)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN PAGE
# ═══════════════════════════════════════════════════════════════════════════

# ── Determine whether we're in calibrate mode with a loaded ticker ──────────
calibrate_mode = (mode == "Calibrate from real ticker")
td_active      = st.session_state["ticker_data"] if calibrate_mode else None
start_price    = st.session_state["start_price_cal"] if (calibrate_mode and td_active) else 100.0

# ── Page title + subtitle ────────────────────────────────────────────────────
st.markdown(
    '<div class="page-title">Monte Carlo Trading Simulator</div>'
    '<div class="page-subtitle">'
    'MA Crossover vs Buy &amp; Hold &nbsp;·&nbsp; Geometric Brownian Motion &nbsp;·&nbsp; Built by Qasim Sadikot'
    '</div>',
    unsafe_allow_html=True,
)

# ── Ticker strip ─────────────────────────────────────────────────────────────
_pre = st.session_state.get("results")
if _pre is not None:
    _wr  = _pre["wins"] / _pre["n"] * 100
    _md  = float(np.mean(_pre["diffs"]))
    _sig = compute_significance(_pre["diffs"])
    _tkr = (
        f" &nbsp;·&nbsp; {st.session_state['calibrated_for']}"
        if (calibrate_mode and st.session_state.get("calibrated_for"))
        else ""
    )
    _seg = (
        f"MONTE CARLO{_tkr}"
        f" &nbsp;·&nbsp; {_pre['n']:,} PATHS"
        f" &nbsp;·&nbsp; WIN RATE {_wr:.1f}%"
        f" &nbsp;·&nbsp; MEAN DIFF £{_md:+,.0f}"
        f" &nbsp;·&nbsp; μ = {mu:.0%}"
        f" &nbsp;·&nbsp; σ = {sigma:.0%}"
        f" &nbsp;·&nbsp; MA {int(short_win)}×{int(long_win)}"
        f" &nbsp;·&nbsp; T = {_sig['t_stat']:.2f}"
        f" &nbsp;·&nbsp; {_sig['p_label'].upper()}"
        f" &nbsp;·&nbsp; COST/TRADE {cost_rate_pct:.2f}%"
        f" &nbsp;&nbsp;&nbsp;&nbsp;"
    )
else:
    _seg = (
        "MONTE CARLO TRADING SIMULATOR"
        " &nbsp;·&nbsp; MA CROSSOVER vs BUY &amp; HOLD"
        " &nbsp;·&nbsp; GEOMETRIC BROWNIAN MOTION"
        " &nbsp;·&nbsp; SET PARAMETERS IN SIDEBAR"
        " &nbsp;·&nbsp; RUN SIMULATION TO SEE RESULTS"
        " &nbsp;&nbsp;&nbsp;&nbsp;"
    )
st.markdown(
    f'<div class="ticker-wrap">'
    f'<div class="ticker-content">{_seg}{_seg}</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ── Intro panel ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="intro-wrap">
  <div class="intro-bar">
    <span class="intro-dot"></span>
    <span class="intro-dot"></span>
    <span class="intro-dot"></span>
    <span class="intro-bar-label">Simulation Notes</span>
  </div>
  <div class="intro-body">
<b>What's happening here?</b>&ensp;Each simulation generates a synthetic stock price path
using <b>Geometric Brownian Motion (GBM)</b> — the standard academic model for a random
walk with drift. A <b>moving-average crossover</b> rule then trades that path: buy when the
short-term average rises above the long-term average, sell to cash when it falls below.
We compare the final value against simply holding the stock the whole time, across hundreds
of paths.<br><br>
<b>Why does the MA strategy usually lose?</b>&ensp;Every time the strategy sells, it risks
sitting in cash during a sudden rally, and every re-entry means buying back at a higher
price. Those missed compounding days quietly erode returns — a classic illustration of why
even professional fund managers struggle to consistently beat a passive index.<br><br>
<b>Why do transaction costs make it worse?</b>&ensp;The MA strategy may trade dozens of times
over a year; buy-and-hold trades exactly once. Raise the <em>Cost per trade</em> slider to
watch this compound against the active strategy in real time.<br><br>
<b>Is the result statistically meaningful?</b>&ensp;A <b>one-sample t-test</b> on the
per-simulation differences tells us whether the average gap is larger than random noise
would predict. The <b>95% confidence interval</b> gives the range within which the true
average difference almost certainly falls.<br><br>
<em>Educational simulation only — not financial advice or a backtested live strategy.</em>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Historical data section (calibrate mode only) ─────────────────────────────
if calibrate_mode and td_active:
    cal_vals = calibrate_from_closes(td_active["closes"])
    st.markdown(
        f'<div class="section-label">'
        f'<span class="section-accent">▸</span>'
        f'Historical Data (Real) &nbsp;·&nbsp; {td_active["ticker"]} — {td_active["name"]}'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="cal-badge">'
        f'Calibrated to&nbsp; <span class="cal-badge-name">{td_active["name"]}'
        f' ({td_active["ticker"]})</span>'
        f'&emsp;μ = {cal_vals["mu"]:.1%}'
        f'&emsp;σ = {cal_vals["sigma"]:.1%}'
        f'&emsp;Last close = {cal_vals["start_price"]:,.2f} {td_active["currency"]}'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        chart_historical_prices(
            td_active["closes"],
            td_active["name"],
            td_active["ticker"],
            td_active["currency"],
        ),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.markdown(
        '<div class="section-label">'
        '<span class="section-accent">▸</span>'
        'Monte Carlo Simulation (Synthetic GBM Paths)'
        '</div>',
        unsafe_allow_html=True,
    )

# ── Persist results ───────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

if run_btn and ma_valid:
    with st.spinner(f"Running {num_simulations:,} simulations…"):
        st.session_state.results = run_monte_carlo(
            num_simulations=num_simulations,
            days=days,
            mu=mu,
            sigma=sigma,
            starting_cash=float(starting_cash),
            short_window=int(short_win),
            long_window=int(long_win),
            cost_rate=cost_rate_pct / 100,
            start_price=start_price,
            n_sample=12,
            seed=int(seed),
        )

res = st.session_state.results

if res is None:
    st.markdown(
        '<div class="empty-state">'
        'Set parameters in the sidebar and click <b>Run Simulation</b> to begin.'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

# ── Derived stats ─────────────────────────────────────────────────────────────
trading      = res["trading"]
holding      = res["holding"]
diffs        = res["diffs"]
trade_counts = res["trade_counts"]
trade_costs  = res["trade_costs"]
n            = res["n"]
wins         = res["wins"]
win_pct      = wins / n * 100
mean_diff    = float(np.mean(diffs))
sig          = compute_significance(diffs)

# ── Primary stat cards ────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)

stat_defs = [
    (
        c1, "Avg Trading Result", f"£{np.mean(trading):,.0f}", "", "",
        (f"The average final portfolio value across all {n:,} simulated scenarios "
         f"using the moving-average strategy."),
    ),
    (
        c2, "Avg Hold Result", f"£{np.mean(holding):,.0f}", "", "",
        (f"The average final value if you simply bought on day one and held until the "
         f"end, across all {n:,} simulated paths. The passive benchmark."),
    ),
    (
        c3, "Mean Difference", f"£{mean_diff:+,.0f}", "MA minus Hold",
        "pos" if mean_diff >= 0 else "neg",
        ("The average of (trading result minus holding result) across every simulation. "
         "Negative means buy-and-hold ended with more money on average."),
    ),
    (
        c4, "Win Rate", f"{win_pct:.1f}%", f"{wins:,} / {n:,} sims",
        "pos" if win_pct >= 50 else "neg",
        (f"In what percentage of the {n:,} simulated scenarios did the MA strategy "
         f"finish with more money than buy-and-hold? Below 50% means holding won more often."),
    ),
    (
        c5, "Max Outperformance", f"£{diffs.max():+,.0f}", f"worst: £{diffs.min():+,.0f}", "",
        ("The single best and worst outcome for the trading strategy relative to "
         "buy-and-hold. A large gap signals high sensitivity to luck in the path."),
    ),
]

for col, lbl, val, sub, cls, tip in stat_defs:
    with col:
        st.markdown(metric_card(lbl, val, sub, cls, tooltip=tip), unsafe_allow_html=True)

# ── Secondary stat cards ──────────────────────────────────────────────────────
st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
sc1, sc2, sc3, *_ = st.columns(5)

with sc1:
    st.markdown(
        metric_card(
            "Avg trades / simulation",
            f"{np.mean(trade_counts):.1f}",
            sub=f"range {int(trade_counts.min())}–{int(trade_counts.max())}",
            secondary=True,
            tooltip=(
                "One trade = one buy or one sell action. A full round-trip counts as two. "
                "More trades means more costs and more false signals."
            ),
        ),
        unsafe_allow_html=True,
    )
with sc2:
    st.markdown(
        metric_card(
            "Avg cost paid (MA strategy)",
            f"£{np.mean(trade_costs):,.0f}",
            sub=f"vs £{starting_cash * (cost_rate_pct / 100):,.0f} for hold",
            secondary=True,
            tooltip=(
                f"The average total transaction costs paid by the MA strategy. "
                f"Compare to buy-and-hold which pays just "
                f"£{starting_cash * (cost_rate_pct / 100):,.0f} once."
            ),
        ),
        unsafe_allow_html=True,
    )
with sc3:
    verdict_text = "Statistically significant" if sig["significant"] else "Not distinguishable from chance"
    verdict_cls  = "sig" if sig["significant"] else "notsig"
    st.markdown(
        metric_card(
            "Statistical Significance",
            sig["p_label"],
            verdict=verdict_text,
            verdict_cls=verdict_cls,
            sub=sig["ci_label"],
            secondary=True,
            tooltip=(
                "p < 0.05 means the average gap is unlikely to be a random fluke. "
                "The 95% CI gives the range we are 95% confident contains the true "
                "average difference — run more simulations to narrow it."
            ),
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

# ── Charts ────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns(2)

with left_col:
    st.plotly_chart(
        chart_price_paths(res["bands"], res["sample_paths"], start_price=res["start_price"]),
        use_container_width=True,
        config={"displayModeBar": False},
    )

with right_col:
    st.plotly_chart(
        chart_histogram(diffs),
        use_container_width=True,
        config={"displayModeBar": False},
    )

# ── How to read expander ──────────────────────────────────────────────────────
with st.expander("How to read these charts"):
    st.markdown(f"""
**Left — Price Paths:**
- The outer shaded band contains **80%** of all simulated outcomes (10th–90th percentile).
- The inner band contains the central **50%** (25th–75th percentile).
- The amber line is the **median** path across all {n:,} simulations.
- Thin lines show 12 individual randomly-selected paths.

**Right — Outcome Distribution:**
- Each bar counts how many simulations ended with that profit/loss vs. buy & hold.
- **Green** = MA strategy won that simulation.&emsp;**Red/orange** = buy & hold won.
- The dashed line is **break-even** (zero difference).
- The amber dotted line shows the **average outcome** across all simulations.

Try raising **volatility (σ)** — more noise gives the MA strategy more false signals. Try raising **Cost per trade** — even 0.3% per trade compounds against the active strategy over many round-trips.
    """)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
_ticker_note = (
    f"calibrated to {st.session_state['calibrated_for']} &nbsp;·&nbsp; "
    if (calibrate_mode and st.session_state.get("calibrated_for"))
    else ""
)
st.markdown(
    f'<div class="footer">'
    f"{_ticker_note}"
    f"{n:,} simulations &nbsp;·&nbsp; μ = {mu:.0%} &nbsp;·&nbsp; σ = {sigma:.0%}"
    f" &nbsp;·&nbsp; {days} trading days &nbsp;·&nbsp; MA({int(short_win)}/{int(long_win)})"
    f" &nbsp;·&nbsp; cost/trade = {cost_rate_pct:.2f}%"
    f" &nbsp;·&nbsp; seed = {int(seed)}"
    f" &nbsp;·&nbsp; Educational use only"
    f"</div>",
    unsafe_allow_html=True,
)
