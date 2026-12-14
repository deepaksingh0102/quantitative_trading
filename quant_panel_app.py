"""Single-symbol Market Structure V38 (Hybrid V37 + Cardwell RSI Regime + Ed Downs ATR Eighths Trail + WSC Smart Money Flow).
One selected US-listed stock/ETF at a time. Descriptive market observations & mechanical block tracking.
"""
import json
import os
import re
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import exchange_calendars as xc

ET = ZoneInfo("America/New_York")
ALPACA_BASE = "https://data.alpaca.markets/v2"
DEFAULT_SYMBOL = "QQQ"
LOAD_DAYS = 7


def _secrets() -> tuple[str, str, str]:
    def _get(name, default=""):
        try:
            v = st.secrets.get(name, default)
        except Exception:
            v = default
        return str(os.environ.get(name, v) or default)
    return (_get("APCA_API_KEY_ID"), _get("APCA_API_SECRET_KEY"),
            _get("ALPACA_FEED", "sip") or "sip")


@dataclass
class TradeRecord:
    trade_id: str
    timestamp: str
    symbol: str
    setup_name: str
    regime: str
    direction: str
    entry_price: float
    stop_price: float
    target_price: float
    position_size: int
    risk_dollars: float
    pnl: float = 0.0
    r_multiple: float = 0.0
    followed_signal: bool = True
    honored_stop: bool = True
    honored_size: bool = True
    notes: str = ""


@dataclass
class TradeBlock:
    block_key: str
    block_id: int
    symbol: str
    setup_name: str
    target_sample_size: int = 20
    locked_risk_per_trade: float = 100.0
    max_daily_loss_r: float = 5.0
    is_locked: bool = True
    trades: List[TradeRecord] = field(default_factory=list)

    @property
    def trades_completed(self) -> int:
        return len(self.trades)

    @property
    def is_complete(self) -> bool:
        return self.trades_completed >= self.target_sample_size

    @property
    def adherence_score(self) -> float:
        if not self.trades:
            return 100.0
        compliant = sum(
            1 for t in self.trades
            if t.followed_signal and t.honored_stop and t.honored_size
        )
        return round((compliant / len(self.trades)) * 100.0, 1)

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        wins = sum(1 for t in self.trades if t.r_multiple > 0)
        return round((wins / len(self.trades)) * 100.0, 1)

    @property
    def expectancy_r(self) -> float:
        if not self.trades:
            return 0.0
        return round(sum(t.r_multiple for t in self.trades) / len(self.trades), 3)

    @property
    def net_pnl(self) -> float:
        return round(sum(t.pnl for t in self.trades), 2)


class MultiTickerGuardrail:
    """Calibrated 20-Trade Block & Execution Adherence Engine (Douglas Framework)."""

    def __init__(self, state_file: str = "block_states.json"):
        self.state_file = state_file
        self.blocks: Dict[str, TradeBlock] = self._load()

    def _load(self) -> Dict[str, TradeBlock]:
        try:
            with open(self.state_file, "r") as f:
                raw = json.load(f)
            loaded = {}
            for key, bdata in raw.items():
                trades = [TradeRecord(**t) for t in bdata.pop("trades", [])]
                loaded[key] = TradeBlock(**bdata, trades=trades)
            return loaded
        except (FileNotFoundError, json.JSONDecodeError, TypeError):
            return {}

    def save(self):
        serializable = {k: asdict(v) for k, v in self.blocks.items()}
        with open(self.state_file, "w") as f:
            json.dump(serializable, f, indent=2)

    def get_or_create_block(
        self,
        symbol: str,
        setup_name: str,
        locked_risk: float = 100.0,
        max_daily_loss_r: float = 5.0
    ) -> TradeBlock:
        key = f"{symbol}_{setup_name}"
        if key not in self.blocks:
            self.blocks[key] = TradeBlock(
                block_key=key,
                block_id=1,
                symbol=symbol,
                setup_name=setup_name,
                locked_risk_per_trade=float(locked_risk),
                max_daily_loss_r=float(max_daily_loss_r)
            )
            self.save()
        return self.blocks[key]

    def calculate_locked_shares(self, block: TradeBlock, entry_price: float, stop_price: float) -> int:
        risk_per_share = abs(entry_price - stop_price)
        if risk_per_share <= 0:
            return 0
        return max(1, int(block.locked_risk_per_trade // risk_per_share))

    def check_pre_trade_clearance(
        self,
        symbol: str,
        setup_name: str,
        proposed_risk: float,
        has_valid_signal: bool,
        default_locked_risk: float = 100.0,
        max_daily_loss_r: float = 5.0
    ) -> tuple[bool, str]:
        block = self.get_or_create_block(
            symbol, setup_name,
            locked_risk=default_locked_risk,
            max_daily_loss_r=max_daily_loss_r
        )

        # 1. Sample Size Lock (Force post-block review at trade #20)
        if block.is_complete:
            return (
                False,
                f"BLOCK COMPLETE ({block.trades_completed}/{block.target_sample_size}) for {block.block_key}. "
                f"Expectancy: {block.expectancy_r:+.3f}R | Adherence: {block.adherence_score}%. "
                f"Review metrics before advancing to Block #{block.block_id + 1}."
            )

        # 2. Signal Purity Rule (No random / non-signal entries)
        if not has_valid_signal:
            return False, f"REJECTED [{symbol}]: No active system signal. Random variables prohibited."

        # 3. Euphoria Guardrail (Strict Position Size Lock)
        if proposed_risk > block.locked_risk_per_trade * 1.03:
            return (
                False,
                f"REJECTED [{symbol}]: Proposed risk (${proposed_risk:.2f}) exceeds locked "
                f"block risk (${block.locked_risk_per_trade:.2f})."
            )

        # 4. Daily Portfolio Tail Circuit Breaker (-5R default)
        today_str = datetime.now(ET).strftime("%Y-%m-%d")
        daily_r = sum(
            t.r_multiple for b in self.blocks.values()
            for t in b.trades if t.timestamp.startswith(today_str)
        )
        if daily_r <= -abs(block.max_daily_loss_r):
            return (
                False,
                f"CIRCUIT BREAKER: Daily loss limit ({daily_r:.2f}R <= -{block.max_daily_loss_r:.1f}R) reached."
            )

        return True, "CLEARED"

    def log_closed_trade(self, trade: TradeRecord):
        block = self.get_or_create_block(
            trade.symbol, trade.setup_name, locked_risk=trade.risk_dollars
        )
        block.trades.append(trade)
        self.save()

    def advance_to_next_block(
        self,
        symbol: str,
        setup_name: str,
        new_locked_risk: Optional[float] = None,
        max_daily_loss_r: Optional[float] = None
    ) -> TradeBlock:
        key = f"{symbol}_{setup_name}"
        old = self.blocks[key]
        next_risk = float(new_locked_risk) if new_locked_risk is not None else old.locked_risk_per_trade
        next_cap = float(max_daily_loss_r) if max_daily_loss_r is not None else old.max_daily_loss_r
        self.blocks[key] = TradeBlock(
            block_key=key,
            block_id=old.block_id + 1,
            symbol=symbol,
            setup_name=setup_name,
            locked_risk_per_trade=next_risk,
            max_daily_loss_r=next_cap
        )
        self.save()
        return self.blocks[key]



def alpaca_get(path: str, params: dict, tries: int = 4) -> dict:
    key, secret, _ = _secrets()
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    delay = 1.0
    for _ in range(tries):
        r = requests.get(f"{ALPACA_BASE}{path}", params=params,
                         headers=headers, timeout=30)
        if r.status_code == 429:
            time.sleep(delay)
            delay = min(delay * 2, 16.0)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return {}


def _bucket(live: bool, refresh_secs: int) -> int:
    base = int(time.time() // 60) if live and in_market_hours() else 0
    try:
        nonce = st.session_state.get("refresh_nonce", 0)
    except Exception:
        nonce = 0
    return base + nonce


@st.cache_data(show_spinner=False, ttl=20, max_entries=8)
def fetch_bars_1m(symbol: str, bucket: int = 0,
                  days: int = LOAD_DAYS) -> pd.DataFrame:
    """Last `days` calendar days of 1-minute bars, regular hours only (09:30-16:00 ET)."""
    _, _, feed = _secrets()
    start = (datetime.now(ET) - timedelta(days=days)).strftime(
        "%Y-%m-%dT00:00:00Z")
    rows, token = [], None
    while True:
        params = {"timeframe": "1Min", "start": start, "limit": 10000,
                  "feed": feed, "sort": "asc", "adjustment": "split"}
        if token:
            params["page_token"] = token
        data = alpaca_get(f"/stocks/{symbol}/bars", params)
        rows.extend(data.get("bars") or [])
        token = data.get("next_page_token")
        if not token:
            break
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).rename(columns={
        "t": "ts", "o": "Open", "h": "High", "l": "Low", "c": "Close",
        "v": "Volume"})
    df.index = pd.DatetimeIndex(
        pd.to_datetime(df["ts"], utc=True)).tz_convert(ET)
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    df = df.sort_index()
    mins = df.index.hour * 60 + df.index.minute
    df = df[(mins >= 570) & (mins < 960)]
    df = df[~df.index.duplicated(keep="last")]
    cal = xc.get_calendar('XNYS')
    parts = []
    for day, g in df.groupby(df.index.date):
        d = pd.Timestamp(day)
        if cal.is_session(d):
            parts.append(g[(g.index >= cal.session_open(d)) & (g.index < cal.session_close(d))])
    return pd.concat(parts) if parts else df.iloc[:0]


def session_vwap(df5: pd.DataFrame) -> pd.Series:
    tp = (df5["High"] + df5["Low"] + df5["Close"]) / 3.0
    dates = df5.index.date
    pv = (tp * df5["Volume"]).groupby(dates).cumsum()
    vv = df5["Volume"].groupby(dates).cumsum()
    return pv / vv.replace(0, np.nan)


def in_market_hours(now: datetime | None = None) -> bool:
    now = now or datetime.now(ET)
    if now.weekday() >= 5:
        return False
    mins = now.hour * 60 + now.minute
    if not 570 <= mins < 960:
        return False
    try:
        import exchange_calendars as xcals
        cal = xcals.get_calendar('XNYS')
        session = pd.Timestamp(now.date())
        if not cal.is_session(session):
            return False
        close_utc = cal.session_close(session)
        return pd.Timestamp(now).tz_convert('UTC') < close_utc
    except (ImportError, KeyError, ValueError, TypeError, AttributeError):
        return False


def completed_1m(df1: pd.DataFrame, asof=None) -> pd.DataFrame:
    if df1.empty:
        return df1.copy()
    now = pd.Timestamp(asof or datetime.now(ET))
    if now.tzinfo is None:
        now = now.tz_localize(ET)
    out = df1.sort_index().copy()
    out = out[out.index + pd.Timedelta(minutes=1) <= now]
    return out


def price_action_features(df5: pd.DataFrame, prev: pd.DataFrame | None = None,
                          opening_minutes: int = 15, bar_minutes: int = 5) -> pd.DataFrame:
    x = df5.copy()
    if x.empty:
        return x
    x['EMA9'] = x.Close.ewm(span=9, adjust=False).mean()
    x['EMA20'] = x.Close.ewm(span=20, adjust=False).mean()
    x['VWAP'] = session_vwap(x)
    x['RVOL20'] = x.Volume / x.Volume.shift(1).rolling(20, min_periods=10).mean().replace(0, np.nan)
    x['Range'] = x.High - x.Low
    x['Body'] = (x.Close - x.Open).abs()
    x['UpperWick'] = x.High - x[['Open', 'Close']].max(axis=1)
    x['LowerWick'] = x[['Open', 'Close']].min(axis=1) - x.Low
    x['Doji'] = (x.Range > 0) & (x.Body / x.Range.replace(0, np.nan) <= .15)
    x['BullEngulf'] = ((x.Close > x.Open) & (x.Close.shift(1) < x.Open.shift(1)) &
                       (x.Open <= x.Close.shift(1)) & (x.Close >= x.Open.shift(1)))
    x['BearEngulf'] = ((x.Close < x.Open) & (x.Close.shift(1) > x.Open.shift(1)) &
                       (x.Open >= x.Close.shift(1)) & (x.Close <= x.Open.shift(1)))
    x['HHHL'] = (x.High > x.High.shift(1)) & (x.Low > x.Low.shift(1))
    x['LLLH'] = (x.High < x.High.shift(1)) & (x.Low < x.Low.shift(1))
    x['BullReject'] = (x.Range > 0) & (x.LowerWick >= 2 * x.Body) & (x.Close >= x.Open)
    x['BearReject'] = (x.Range > 0) & (x.UpperWick >= 2 * x.Body) & (x.Close <= x.Open)
    n = max(1, opening_minutes // bar_minutes)
    x['ORHigh'] = np.nan
    x['ORLow'] = np.nan
    if len(x) >= n:
        x.loc[x.index[n - 1]:, 'ORHigh'] = float(x.High.iloc[:n].max())
        x.loc[x.index[n - 1]:, 'ORLow'] = float(x.Low.iloc[:n].min())
    x['ORBreakUp'] = (x.Close > x.ORHigh) & (x.Close.shift(1) <= x.ORHigh) & (x.index >= x.index[min(n, len(x) - 1)])
    x['ORBreakDown'] = (x.Close < x.ORLow) & (x.Close.shift(1) >= x.ORLow) & (x.index >= x.index[min(n, len(x) - 1)])
    x['VWAPCrossUp'] = (x.Close > x.VWAP) & (x.Close.shift(1) <= x.VWAP.shift(1))
    x['VWAPCrossDown'] = (x.Close < x.VWAP) & (x.Close.shift(1) >= x.VWAP.shift(1))
    # John Hayden / Andrew Cardwell RSI(14) Regime Filter (80/40 Bull Range vs 60/20 Bear Range)
    delta = x.Close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    x['RSI14'] = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))
    x['RSI30_Min'] = x['RSI14'].shift(1).rolling(30, min_periods=15).min()
    x['RSI30_Max'] = x['RSI14'].shift(1).rolling(30, min_periods=15).max()
    if prev is not None and not prev.empty:
        x.attrs['prior_levels'] = {'PDH': float(prev.High.max()),
                                   'PDL': float(prev.Low.min()),
                                   'PDC': float(prev.Close.iloc[-1])}
    return x



def render_block_hud(fig: go.Figure, block: TradeBlock) -> go.Figure:
    """Overlay the 20-Trade Mechanical Block & Execution Adherence HUD onto the Plotly chart."""
    color = "#10b981" if block.adherence_score >= 95 else ("#f59e0b" if block.adherence_score >= 85 else "#ef4444")
    state_tag = "LOCKED (REVIEW DUE)" if block.is_complete else "ACTIVE"
    hud_text = (
        f"<b>{block.symbol} | {block.setup_name} (Block #{block.block_id} • {state_tag})</b>  |  "
        f"Sample: <b>{block.trades_completed}/{block.target_sample_size}</b>  |  "
        f"Adherence: <span style='color:{color}'><b>{block.adherence_score}%</b></span>  |  "
        f"Win Rate: <b>{block.win_rate}%</b>  |  "
        f"Expectancy: <b>{block.expectancy_r:+.3f}R</b> (${block.net_pnl:+.2f})"
    )
    fig.add_annotation(
        xref="paper", yref="paper",
        x=0.0, y=1.065,
        text=hud_text,
        showarrow=False,
        font=dict(size=10.5, color="#f8fafc"),
        bgcolor="rgba(15, 23, 42, 0.90)",
        bordercolor=color,
        borderwidth=1.2,
        borderpad=6
    )
    return fig


def clean_price_chart(sym: str, x: pd.DataFrame, show_psych_levels: bool = False) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.78, 0.22], vertical_spacing=0.035)
    fig.add_trace(go.Candlestick(
        x=x.index, open=x.Open, high=x.High, low=x.Low, close=x.Close,
        name='Price', increasing_line_color='#16a34a',
        decreasing_line_color='#dc2626', showlegend=False), row=1, col=1)
    for col, color in [('EMA9', '#f59e0b'), ('EMA20', '#2563eb'), ('VWAP', '#7c3aed')]:
        fig.add_trace(go.Scatter(x=x.index, y=x[col], name=col,
                                 mode='lines', line=dict(color=color, width=1.7),
                                 hovertemplate=col + ': %{y:.2f}<extra></extra>', showlegend=False), row=1, col=1)
    up = x.Close >= x.Open
    fig.add_trace(go.Bar(x=x.index, y=x.Volume, name='Volume',
                         marker_color=np.where(up, 'rgba(22,163,74,.72)', 'rgba(220,38,38,.72)'),
                         hovertemplate='Volume: %{y:,.0f}<extra></extra>', showlegend=False), row=2, col=1)
    day = x.index[-1].date()
    tz = x.index.tz
    for start, end, label, color in [
        ('09:30', '10:30', 'Opening drive', 'rgba(37,99,235,.055)'),
        ('12:00', '12:30', 'Midday', 'rgba(100,116,139,.055)'),
        ('15:00', '16:00', 'Final hour', 'rgba(234,88,12,.055)')]:
        t0 = pd.Timestamp(f'{day} {start}', tz=tz)
        t1 = pd.Timestamp(f'{day} {end}', tz=tz)
        if t0 <= x.index[-1]:
            fig.add_vrect(x0=t0, x1=t1, fillcolor=color, opacity=1,
                          line_width=0, layer='below', row=1, col=1)
            fig.add_annotation(x=t0 + (t1 - t0) / 2, y=1.0, xref='x', yref='paper',
                               text=label, showarrow=False, font=dict(size=10, color='#64748b'), yanchor='top')
    low = float(x.Low.min())
    high = float(x.High.max())
    levels = dict(x.attrs.get('prior_levels', {}))
    if x.ORHigh.notna().any():
        levels['OR High'] = float(x.ORHigh.dropna().iloc[-1])
        levels['OR Low'] = float(x.ORLow.dropna().iloc[-1])
    level_colors = {'PDH': '#059669', 'PDL': '#dc2626', 'PDC': '#64748b',
                    'OR High': '#0d9488', 'OR Low': '#ea580c'}
    for label, price in levels.items():
        if not (low - (high - low) * .08 <= price <= high + (high - low) * .08):
            continue
        fig.add_hline(y=float(price), line_dash='dash', line_width=1,
                      line_color=level_colors.get(label, '#64748b'), opacity=.65,
                      row=1, col=1)
        fig.add_annotation(x=1.005, xref='paper', y=float(price), yref='y',
                           text=f'{label} {price:.2f}', showarrow=False, xanchor='left',
                           font=dict(size=9, color=level_colors.get(label, '#64748b')))

    if show_psych_levels:
        step = 0.5 if (high - low) <= 8.0 else 1.0
        p = np.ceil(low / step) * step
        while p <= high:
            is_whole = abs(p - round(p)) < 1e-6
            fig.add_hline(y=float(p), line_dash='dot', line_width=0.8,
                          line_color='rgba(100,116,139,0.45)' if not is_whole else 'rgba(71,85,105,0.65)',
                          row=1, col=1)
            p += step

    fig.update_layout(title=None, height=690,
                      margin=dict(l=42, r=115, t=42, b=30),
                      xaxis=dict(domain=[0, 1], rangeslider_visible=False, showgrid=False),
                      xaxis2=dict(domain=[0, 1], rangeslider_visible=False,
                                  tickformat='%H:%M', showgrid=False),
                      yaxis=dict(title=None, side='right', showgrid=True,
                                 gridcolor='rgba(125,125,125,.12)', tickformat='.2f'),
                      yaxis2=dict(title='Volume', showgrid=True,
                                  gridcolor='rgba(125,125,125,.08)', tickformat='~s'),
                      barmode='overlay', hovermode='x unified', dragmode='zoom',
                      showlegend=False, uirevision=f'{sym}-price-action-v37-smc')
    fig.update_xaxes(rangebreaks=[dict(bounds=['sat', 'mon']),
                                  dict(bounds=[16, 9.5], pattern='hour')])
    fig.update_yaxes(range=[low - max((high - low) * .06, high * .0005),
                            high + max((high - low) * .06, high * .0005)],
                     autorange=False, row=1, col=1)
    return fig


def htf_bias(day_1m: pd.DataFrame) -> str:
    """Multi-Timeframe (15-min) structure bias from Alpaca 1m bars."""
    df15 = day_1m.resample('15min').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()
    if len(df15) < 4:
        return "WARMING UP"
    ema9 = df15.Close.ewm(span=9, adjust=False).mean().iloc[-1]
    c = df15.Close.iloc[-1]
    prev_h = df15.High.iloc[-2]
    prev_l = df15.Low.iloc[-2]
    if c > ema9 and c > prev_h:
        return "15m BULLISH"
    elif c < ema9 and c < prev_l:
        return "15m BEARISH"
    return "15m NEUTRAL"


def v33_market_state(x):
    """4-Regime Market Filter (Bull/Bear x Volatile/Quiet) + Transition."""
    if len(x) < 30:
        return {'state': 'WARMING UP', 'detail': 'Need 30 completed candles', 'direction': 0, 'atr': 0.0, 'playbook': 'Wait for data'}
    r = x.iloc[-1]
    c = float(r.Close); e9 = float(r.EMA9); e20 = float(r.EMA20); vw = float(r.VWAP)
    rng = x.High - x.Low
    atr = float(rng.tail(14).mean())
    prev_atr = float(rng.iloc[-29:-15].mean()) if len(x) >= 30 else atr
    volatile = (atr / prev_atr) >= 1.0 if prev_atr > 0 else True
    vol_label = 'VOLATILE' if volatile else 'QUIET'
    slope = float(x.EMA20.iloc[-1] - x.EMA20.iloc[-6])
    high6 = float(x.High.iloc[-7:-1].max()); low6 = float(x.Low.iloc[-7:-1].min())
    bull = c > vw and e9 > e20 and slope > 0
    bear = c < vw and e9 < e20 and slope < 0
    if bull:
        state = f'BULL {vol_label}'
        playbook = 'Favor pullbacks & breakouts' if volatile else 'Favor supply/demand zones'
    elif bear:
        state = f'BEAR {vol_label}'
        playbook = 'Favor pullbacks & breakdowns' if volatile else 'Favor supply/demand zones'
    else:
        state = f'TRANSITION ({vol_label})'
        playbook = 'Sit out or trade range extremes'
    direction = 1 if bull else -1 if bear else 0
    detail = (f'Close ${c:.2f} | VWAP ${vw:.2f} | EMA9 ${e9:.2f} | EMA20 ${e20:.2f} | '
              f'Prior 6m high ${high6:.2f}, low ${low6:.2f} | 14-bar ATR ${atr:.2f}')
    return {'state': state, 'detail': detail, 'direction': direction, 'atr': atr, 'playbook': playbook}


def _evaluate_outcome(h: np.ndarray, l: np.ndarray, start_idx: int, side: int,
                      stop: float, target: float, trail_eighths: bool = False) -> tuple[str, float, float]:
    """Check subsequent bars to determine Status, active Trailing Stop, and Realized/Open R-multiple.
    When trail_eighths=True (Ed Downs ATR Eighths ratchet), once price clears +0.75R, the stop ratchets
    up/down in 0.25R increments (keeping a 0.50R trailing cushion) up to the target cap.
    """
    risk = abs((target - stop) / 2.0) if target != stop else 0.0
    # Infer entry cleanly from stop & target: entry + side * risk = entry -> infer via risk = abs(entry - stop)
    # Note: caller passes standard 1R stop and rr_target*R target, or we compute entry directly:
    cur_stop = float(stop)
    for m in range(start_idx + 1, len(h)):
        if side == 1:
            if l[m] <= cur_stop:
                return ('Profit Locked (Trail)' if cur_stop > stop else 'Stopped Out'), round(cur_stop, 2), 0.0
            if h[m] >= target:
                return 'Target Hit', round(cur_stop, 2), 0.0
            if trail_eighths:
                # Reconstruct entry from initial stop + 1R: target = entry + rr * risk; use half-distance fallback if needed
                init_risk = (target - stop) / 3.0 if (target - stop) > 0 else 0.0
                if init_risk > 0:
                    entry_est = stop + init_risk
                    gain = h[m] - entry_est
                    if gain >= 0.75 * init_risk:
                        steps = int(gain / (0.25 * init_risk))
                        cur_stop = max(cur_stop, entry_est + (steps - 2) * 0.25 * init_risk)
        else:
            if h[m] >= cur_stop:
                return ('Profit Locked (Trail)' if cur_stop < stop else 'Stopped Out'), round(cur_stop, 2), 0.0
            if l[m] <= target:
                return 'Target Hit', round(cur_stop, 2), 0.0
            if trail_eighths:
                init_risk = (stop - target) / 3.0 if (stop - target) > 0 else 0.0
                if init_risk > 0:
                    entry_est = stop - init_risk
                    gain = entry_est - l[m]
                    if gain >= 0.75 * init_risk:
                        steps = int(gain / (0.25 * init_risk))
                        cur_stop = min(cur_stop, entry_est - (steps - 2) * 0.25 * init_risk)
    return 'Open', round(cur_stop, 2), 0.0


def scalp_1m_setups(parts: list[pd.DataFrame], rr_target: float = 2.0,
                    min_rvol: float = 1.5, avoid_midday: bool = True,
                    use_cardwell_rsi: bool = True, use_downs_trail: bool = True,
                    cooldown: int = 4) -> pd.DataFrame:
    """Hybrid V38 1m Micro Pullback (Green Triangle):
    Front-side (Close > EMA20 & VWAP, MACD hist > 0) + RVOL/Midday filter
    + John Hayden / Cardwell RSI Bull Regime Gate (trailing 30m RSI14 >= 40)
    + Ed Downs ATR Eighths Trailing Stop Ratchet.
    """
    rows = []
    for x in parts:
        if len(x) < 30:
            continue
        o, h, l, c, e20, vw, rvol = [
            x[k].to_numpy() for k in ['Open', 'High', 'Low', 'Close', 'EMA20', 'VWAP', 'RVOL20']
        ]
        rsi_min = x['RSI30_Min'].to_numpy() if 'RSI30_Min' in x.columns else np.full(len(x), 50.0)
        rsi_now = x['RSI14'].to_numpy() if 'RSI14' in x.columns else np.full(len(x), 55.0)
        mac = x.EMA9 - x.EMA20
        hist = (mac - mac.ewm(span=9, adjust=False).mean()).to_numpy()
        idx = x.index
        atr = pd.Series(np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))).rolling(14).mean().to_numpy()

        last_sig = -999
        for i in range(25, len(x)):
            if i - last_sig < cooldown:
                continue
            mins = idx[i].hour * 60 + idx[i].minute
            if avoid_midday and (690 <= mins < 900):
                continue
            a = atr[i]
            rv = float(rvol[i]) if np.isfinite(rvol[i]) else 0.0
            if not np.isfinite(a) or a <= 0 or rv < min_rvol:
                continue
            front_side = c[i] > e20[i] and c[i] > vw[i] and hist[i] > 0
            if not front_side:
                continue
            r_cur = float(rsi_now[i]) if np.isfinite(rsi_now[i]) else 55.0
            if use_cardwell_rsi and r_cur <= 50.0:
                continue
            pullback = (c[i - 1] <= o[i - 1]) or (h[i - 1] < h[i - 2])
            new_high = c[i] > h[i - 1] and c[i] > o[i]
            if pullback and new_high:
                last_sig = i
                entry = float(c[i])
                stop_dist = min(0.15, a) if entry < 20.0 else a
                stop = entry - stop_dist
                eff_rr = max(rr_target, 3.0) if use_downs_trail else rr_target
                target = entry + eff_rr * stop_dist
                status, trail_stop, _ = _evaluate_outcome(
                    h, l, i, 1, stop, target, trail_eighths=use_downs_trail
                )
                r_now_val = round(float(rsi_now[i]), 1) if np.isfinite(rsi_now[i]) else 50.0
                rows.append({
                    'Time ET': idx[i] + pd.Timedelta(minutes=1),
                    'anchor': idx[i],
                    'Pattern': 'Hybrid V38 Micro Pullback' if use_cardwell_rsi else '1m Micro Pullback',
                    'RVOL': round(rv, 2),
                    'RSI14': r_now_val,
                    'Entry': round(entry, 2),
                    'Stop': round(stop, 2),
                    'Trail Stop': round(trail_stop, 2),
                    f'Target ({eff_rr:.1f}R)': round(target, 2),
                    'Status': status,
                })
    return pd.DataFrame(rows)


def wsc_smart_money_setups(parts: list[pd.DataFrame], rr_target: float = 2.0,
                           min_rvol: float = 1.2, cooldown: int = 15) -> pd.DataFrame:
    """Wall Street Courier Smart Money Flow (Late-Day Institutional Continuation/Reversal, 14:30–15:45 ET).
    Compares emotional opening 30-min retail direction (09:30–10:00 ET) against late-day institutional VWAP flow.
    Empirically strong on small-caps / high-beta ETFs (e.g. IWM +0.264R, PF 1.45).
    """
    rows = []
    for x in parts:
        if len(x) < 40:
            continue
        o, h, l, c, vw, rvol = [x[k].to_numpy() for k in ['Open', 'High', 'Low', 'Close', 'VWAP', 'RVOL20']]
        idx = x.index
        atr = pd.Series(np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))).rolling(14).mean().to_numpy()

        open_930 = float(o[0])
        idx_1000 = np.where((idx.hour == 10) & (idx.minute == 0))[0]
        if len(idx_1000) == 0:
            continue
        price_1000 = float(c[idx_1000[0]])
        am_move = price_1000 - open_930

        last_sig = -999
        for i in range(35, len(x)):
            if i - last_sig < cooldown:
                continue
            mins = idx[i].hour * 60 + idx[i].minute
            if not (870 <= mins < 945):  # 14:30 to 15:45 ET
                continue
            a = atr[i]
            rv = float(rvol[i]) if np.isfinite(rvol[i]) else 0.0
            if not np.isfinite(a) or a <= 0 or rv < min_rvol:
                continue
            pm_move = float(c[i]) - price_1000
            side = 0
            if am_move < 0 and pm_move > 0 and c[i] > vw[i] and c[i] > h[i - 1] and c[i] > o[i]:
                side = 1
            elif am_move > 0 and pm_move < 0 and c[i] < vw[i] and c[i] < l[i - 1] and c[i] < o[i]:
                side = -1
            if side != 0:
                last_sig = i
                entry = float(c[i])
                stop = entry - side * a
                target = entry + side * rr_target * a
                status, trail_stop, _ = _evaluate_outcome(h, l, i, side, stop, target, trail_eighths=False)
                rows.append({
                    'Time ET': idx[i] + pd.Timedelta(minutes=1),
                    'anchor': idx[i],
                    'Direction': 'LONG' if side == 1 else 'SHORT',
                    'Pattern': 'WSC Smart Money Flow (PM)',
                    'RVOL': round(rv, 2),
                    'Entry': round(entry, 2),
                    'Stop': round(stop, 2),
                    f'Target ({rr_target:.1f}R)': round(target, 2),
                    'Status': status,
                })
    return pd.DataFrame(rows)
                        
def bear_breakdown_setups(parts: list[pd.DataFrame], rr_target: float = 2.0,
                          min_rvol: float = 1.5, avoid_midday: bool = True,
                          use_cardwell_rsi: bool = True, use_downs_trail: bool = True,
                          cooldown: int = 4) -> pd.DataFrame:
    """Hybrid V38 Bear-Regime Short Engine (Red Triangle ▼):
    Bearish trend alignment (Close < EMA20 & VWAP, EMA9 < EMA20, MACD hist < 0)
    + Live RSI14 < 50 Bear Momentum Gate (avoids 30-bar morning lag)
    + High-RVOL Midday Trend Override (allows strong midday trend selloffs when RVOL >= max(min_rvol, 1.5))
    + Ed Downs ATR Eighths Trailing Stop Ratchet.
    """
    rows = []
    for x in parts:
        if len(x) < 25:
            continue
        o, h, l, c, e9, e20, vw, rvol = [
            x[k].to_numpy() for k in ['Open', 'High', 'Low', 'Close', 'EMA9', 'EMA20', 'VWAP', 'RVOL20']
        ]
        rsi_now = x['RSI14'].to_numpy() if 'RSI14' in x.columns else np.full(len(x), 45.0)
        mac = x.EMA9 - x.EMA20
        hist = (mac - mac.ewm(span=9, adjust=False).mean()).to_numpy()
        idx = x.index
        atr = pd.Series(
            np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))
        ).rolling(14).mean().to_numpy()

        last_sig = -999
        for i in range(20, len(x)):
            if i - last_sig < cooldown:
                continue
            a = atr[i]
            rv = float(rvol[i]) if np.isfinite(rvol[i]) else 0.0
            if not np.isfinite(a) or a <= 0 or rv < min_rvol:
                continue
            mins = idx[i].hour * 60 + idx[i].minute
            is_midday = 690 <= mins < 900
            # Allow midday signals ONLY when institutional RVOL >= 1.5 and trend is cleanly separated
            if avoid_midday and is_midday and rv < max(min_rvol, 1.5):
                continue
            if not (c[i] < vw[i] and c[i] < e20[i] and e9[i] < e20[i] and hist[i] < 0):
                continue
            r_cur = float(rsi_now[i]) if np.isfinite(rsi_now[i]) else 45.0
            if use_cardwell_rsi and r_cur >= 50.0:
                continue

            bounce = (c[i - 1] >= o[i - 1]) or (l[i - 1] > l[i - 2]) or (h[i - 1] >= e9[i - 1])
            breakdown = (c[i] < l[i - 1]) and (c[i] < o[i])
            if bounce and breakdown:
                last_sig = i
                entry = float(c[i])
                stop_dist = min(0.15, a) if entry < 20.0 else a
                stop = entry + stop_dist
                eff_rr = max(rr_target, 3.0) if use_downs_trail else rr_target
                target = entry - eff_rr * stop_dist
                status, trail_stop, _ = _evaluate_outcome(
                    h, l, i, -1, stop, target, trail_eighths=use_downs_trail
                )
                rows.append({
                    'Time ET': idx[i] + pd.Timedelta(minutes=1),
                    'anchor': idx[i],
                    'Pattern': 'Hybrid V38 Bear Breakdown',
                    'RVOL': round(rv, 2),
                    'RSI14': round(r_cur, 1),
                    'Entry': round(entry, 2),
                    'Stop': round(stop, 2),
                    'Trail Stop': round(trail_stop, 2),
                    f'Target ({eff_rr:.1f}R)': round(target, 2),
                    'Status': status,
                })
    return pd.DataFrame(rows)

def smc_market_mechanics(parts: list[pd.DataFrame]) -> dict:
    """Detect SMC concepts: BOS, CHoCH, Fair Value Gaps (FVG), Supply/Demand Zones (OB), and Liquidity Sweeps."""
    fvgs, zones, events = [], [], []
    for x in parts:
        if len(x) < 20:
            continue
        o, h, l, c = [x[k].to_numpy() for k in ['Open', 'High', 'Low', 'Close']]
        idx = x.index
        atr = pd.Series(np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))).rolling(14).mean().to_numpy()

        last_sh, last_sl = None, None
        trend = 0

        for i in range(2, len(x)):
            a = atr[i] if np.isfinite(atr[i]) and atr[i] > 0 else (h[i] - l[i])
            if a <= 0:
                continue

            if i >= 3:
                if h[i - 1] > h[i - 2] and h[i - 1] >= h[i]:
                    last_sh = (i - 1, h[i - 1])
                if l[i - 1] < l[i - 2] and l[i - 1] <= l[i]:
                    last_sl = (i - 1, l[i - 1])

            if last_sh and c[i] > last_sh[1]:
                label = 'BOS' if trend == 1 else 'CHoCH'
                events.append({'type': label, 'side': 1, 'time': idx[i], 'price': c[i], 'level': last_sh[1]})
                trend = 1
                last_sh = None
            elif last_sl and c[i] < last_sl[1]:
                label = 'BOS' if trend == -1 else 'CHoCH'
                events.append({'type': label, 'side': -1, 'time': idx[i], 'price': c[i], 'level': last_sl[1]})
                trend = -1
                last_sl = None

            if l[i] > h[i - 2] and (l[i] - h[i - 2]) >= 0.25 * a:
                fvgs.append({'side': 1, 't0': idx[i - 2], 't1': idx[-1], 'bottom': h[i - 2], 'top': l[i]})
            elif h[i] < l[i - 2] and (l[i - 2] - h[i]) >= 0.25 * a:
                fvgs.append({'side': -1, 't0': idx[i - 2], 't1': idx[-1], 'bottom': h[i], 'top': l[i - 2]})

            if (c[i] - o[i]) >= 1.5 * a and c[i - 1] < o[i - 1]:
                zones.append({'type': 'Demand', 'side': 1, 't0': idx[i - 1], 't1': idx[-1], 'bottom': l[i - 1], 'top': h[i - 1]})
            elif (o[i] - c[i]) >= 1.5 * a and c[i - 1] > o[i - 1]:
                zones.append({'type': 'Supply', 'side': -1, 't0': idx[i - 1], 't1': idx[-1], 'bottom': l[i - 1], 'top': h[i - 1]})

            if i >= 12:
                hi10 = np.max(h[i - 10:i])
                lo10 = np.min(l[i - 10:i])
                if h[i] > hi10 and c[i] < hi10:
                    events.append({'type': 'Liq Sweep', 'side': -1, 'time': idx[i], 'price': h[i], 'level': hi10})
                elif l[i] < lo10 and c[i] > lo10:
                    events.append({'type': 'Liq Sweep', 'side': 1, 'time': idx[i], 'price': l[i], 'level': lo10})

    return {'fvgs': fvgs, 'zones': zones, 'events': events}


def high_prob_setups(parts: list[pd.DataFrame], min_rvol: float = 1.5,
                     avoid_midday: bool = True, rr_target: float = 2.0,
                     trend_filter: bool = True) -> pd.DataFrame:
    """High-Probability Intraday Setups (Gold Star ★):
    1) Trend Liquidity Sweep + Structure Confirmation on RVOL >= min_rvol
    2) Opening Range (OR High/Low) Breakout/Breakdown + VWAP/EMA Alignment on RVOL >= min_rvol
    """
    setups = []
    for x in parts:
        if len(x) < 25:
            continue
        o, h, l, c, rvol, e9, e20, vw = [
            x[k].to_numpy() for k in ['Open', 'High', 'Low', 'Close', 'RVOL20', 'EMA9', 'EMA20', 'VWAP']
        ]
        or_hi = x['ORHigh'].to_numpy() if 'ORHigh' in x.columns else np.full(len(x), np.nan)
        or_lo = x['ORLow'].to_numpy() if 'ORLow' in x.columns else np.full(len(x), np.nan)
        idx = x.index
        atr = pd.Series(
            np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))
        ).rolling(14).mean().to_numpy()

        last_star = -999
        for i in range(15, len(x) - 1):
            if i - last_star < 6:
                continue
            mins = idx[i].hour * 60 + idx[i].minute
            a = atr[i]
            rv_now = float(rvol[i]) if np.isfinite(rvol[i]) else 0.0
            if not np.isfinite(a) or a <= 0:
                continue
            if avoid_midday and (690 <= mins < 900) and rv_now < max(min_rvol, 1.8):
                continue

            # Trigger A: Opening Range Breakout / Breakdown with RVOL surge
            if rv_now >= min_rvol and np.isfinite(or_hi[i]) and np.isfinite(or_lo[i]):
                or_side = 0
                if c[i] > or_hi[i] and c[i - 1] <= or_hi[i] and c[i] > vw[i] and e9[i] > e20[i]:
                    or_side = 1
                elif c[i] < or_lo[i] and c[i - 1] >= or_lo[i] and c[i] < vw[i] and e9[i] < e20[i]:
                    or_side = -1
                if or_side != 0:
                    last_star = i
                    entry = float(c[i])
                    stop = entry - or_side * a
                    target = entry + or_side * rr_target * a
                    status, _, _ = _evaluate_outcome(h, l, i, or_side, stop, target, trail_eighths=False)
                    setups.append({
                        'Time ET': idx[i] + pd.Timedelta(minutes=1),
                        'anchor': idx[i],
                        'Direction': 'LONG' if or_side == 1 else 'SHORT',
                        'Trigger': 'OR Breakout + RVOL' if or_side == 1 else 'OR Breakdown + RVOL',
                        'RVOL': round(rv_now, 2),
                        'Entry': round(entry, 2),
                        'Stop (1-ATR)': round(stop, 2),
                        f'Target ({rr_target:.1f}R)': round(target, 2),
                        'Status': status,
                        'side': or_side
                    })
                    continue

            # Trigger B: 10-Bar Liquidity Sweep + Structure Confirmation
            if i >= len(x) - 3:
                continue
            hi10 = np.max(h[i - 10:i])
            lo10 = np.min(l[i - 10:i])
            sweep_side = 0
            if l[i] < lo10 and c[i] > lo10:
                sweep_side = 1
            elif h[i] > hi10 and c[i] < hi10:
                sweep_side = -1
            if sweep_side == 0:
                continue

            for k in range(i + 1, min(i + 4, len(x))):
                rv = rvol[k] if np.isfinite(rvol[k]) else rvol[i]
                if not np.isfinite(rv) or rv < min_rvol:
                    continue
                confirmed = (sweep_side == 1 and c[k] > h[i]) or (sweep_side == -1 and c[k] < l[i])
                if not confirmed:
                    continue
                if trend_filter:
                    if sweep_side == 1 and not (c[k] > vw[k] and c[k] > e20[k] and e9[k] > e20[k]):
                        continue
                    if sweep_side == -1 and not (c[k] < vw[k] and c[k] < e20[k] and e9[k] < e20[k]):
                        continue

                last_star = k
                entry = float(c[k])
                stop = entry - sweep_side * a
                target = entry + sweep_side * rr_target * a
                status, _, _ = _evaluate_outcome(h, l, k, sweep_side, stop, target, trail_eighths=False)
                setups.append({
                    'Time ET': idx[k] + pd.Timedelta(minutes=1),
                    'anchor': idx[k],
                    'Direction': 'LONG' if sweep_side == 1 else 'SHORT',
                    'Trigger': 'Trend Sweep + RVOL',
                    'RVOL': round(float(rv), 2),
                    'Entry': round(entry, 2),
                    'Stop (1-ATR)': round(stop, 2),
                    f'Target ({rr_target:.1f}R)': round(target, 2),
                    'Status': status,
                    'side': sweep_side
                })
                break
    return pd.DataFrame(setups)


def draw_smc(fig: go.Figure, smc: dict, show_fvg: bool, show_zones: bool, show_bos: bool, show_sweeps: bool, limit: int = 6):
    if show_fvg:
        for f in smc['fvgs'][-limit:]:
            color = 'rgba(22, 163, 74, 0.14)' if f['side'] == 1 else 'rgba(220, 38, 38, 0.14)'
            fig.add_shape(type='rect', x0=f['t0'], x1=f['t1'], y0=f['bottom'], y1=f['top'],
                          fillcolor=color, line=dict(width=0), layer='below', row=1, col=1)
    if show_zones:
        for z in smc['zones'][-limit:]:
            color = 'rgba(13, 148, 136, 0.18)' if z['side'] == 1 else 'rgba(234, 88, 12, 0.18)'
            border = '#0d9488' if z['side'] == 1 else '#ea580c'
            fig.add_shape(type='rect', x0=z['t0'], x1=z['t1'], y0=z['bottom'], y1=z['top'],
                          fillcolor=color, line=dict(color=border, width=1, dash='dot'), layer='below', row=1, col=1)
    filtered_events = [
        e for e in smc['events']
        if (show_bos and e['type'] in ('BOS', 'CHoCH')) or (show_sweeps and e['type'] == 'Liq Sweep')
    ]
    for e in filtered_events[-limit * 2:]:
        color = '#059669' if e['side'] == 1 else '#dc2626'
        symbol = 'triangle-up' if e['side'] == 1 else 'triangle-down'
        if e['type'] == 'Liq Sweep':
            symbol = 'x'
        fig.add_trace(go.Scatter(
            x=[e['time']], y=[e['price']], mode='markers+text',
            marker=dict(symbol=symbol, size=8, color=color),
            text=[e['type']], textposition='top center' if e['side'] == 1 else 'bottom center',
            textfont=dict(size=8, color=color), showlegend=False,
            hovertemplate=f"{e['type']} @ {e['price']:.2f}<extra></extra>"
        ), row=1, col=1)


def fit(x, y):
    z = x - x.mean(); s = np.dot(z, y) / np.dot(z, z); return s, y.mean() - s * x.mean()


def geometry(a, atr):
    h, l, c = a[:, 1], a[:, 2], a[:, 3]; n = len(a); out = []
    if n < 12 or not np.isfinite(atr) or atr <= 0:
        return out
    x = np.arange(n); ph = np.where((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]))[0] + 1; pl = np.where((l[1:-1] < l[:-2]) & (l[1:-1] <= l[2:]))[0] + 1
    if len(ph) >= 2 and len(pl) >= 2:
        sh, ih = fit(ph, h[ph]); sl, il = fit(pl, l[pl])
        err = max(np.max(abs(h[ph] - (sh * ph + ih))), np.max(abs(l[pl] - (sl * pl + il))))
        w0 = ih - il; w1 = w0 + (sh - sl) * (n - 1)
        if err <= .65 * atr and w0 > 0 and w1 > 0:
            contract = w1 < .8 * w0
            if contract and abs(sh) <= .05 * atr and sl > .06 * atr: out.append(('ascending_triangle', 1))
            if contract and abs(sl) <= .05 * atr and sh < -.06 * atr: out.append(('descending_triangle', -1))
            if contract and sh > .03 * atr and sl > sh + .03 * atr: out.append(('rising_wedge', -1))
            if contract and sl < -.03 * atr and sh < sl - .03 * atr: out.append(('falling_wedge', 1))
    pole = c[4] - c[0]; xx = np.arange(7); sh = np.dot(xx - 3, h[5:]) / 28; sl = np.dot(xx - 3, l[5:]) / 28
    if abs(pole) >= 2 * atr and abs(sh - sl) < .15 * atr:
        if pole > 0 and sh < 0 and sl < 0 and c[4] - min(l[5:]) <= .65 * pole: out.append(('bull_flag', 1))
        if pole < 0 and sh > 0 and sl > 0 and max(h[5:]) - c[4] <= -.65 * pole: out.append(('bear_flag', -1))
    for piv, v, d, opp in [(ph, h, -1, l), (pl, l, 1, h)]:
        if len(piv) >= 2:
            p, q = piv[-2:]; depth = (v[p] - min(opp[p:q + 1])) if d == -1 else (max(opp[p:q + 1]) - v[p])
            if q - p >= 3 and abs(v[p] - v[q]) <= .4 * atr and depth >= 1.2 * atr: out.append(('double_top' if d == -1 else 'double_bottom', d))
        if len(piv) >= 3:
            p, q, r = piv[-3:]; prominence = d * (min(v[p], v[r]) - v[q]) if d == 1 else v[q] - max(v[p], v[r])
            if q - p >= 2 and r - q >= 2 and abs(v[p] - v[r]) <= .5 * atr and prominence >= .6 * atr: out.append(('head_shoulders' if d == -1 else 'inverse_head_shoulders', d))
    return out


def research_events(x, cost=4.0, rr_target=3.0, risk_pct=1.0, regime="UNKNOWN"):
    c, h, l, o, v = [x[k] for k in ['Close', 'High', 'Low', 'Open', 'Volume']]
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).rolling(14).mean().shift()
    mac = x.EMA9 - x.EMA20; hist = mac - mac.ewm(span=9, adjust=False).mean()
    align = pd.Series(np.where((x.EMA9 > x.EMA20) & (c > x.VWAP), 1, np.where((x.EMA9 < x.EMA20) & (c < x.VWAP), -1, 0)), index=x.index)
    age = align.groupby(align.ne(align.shift()).cumsum()).cumcount() + 1
    hi = h.shift().rolling(20).max(); lo = l.shift().rolling(20).min()
    eff = (c - c.shift(15)).abs() / c.diff().abs().rolling(15).sum()
    comp = atr / atr.shift(15); accel = v.rolling(3).mean() / v.shift(3).rolling(15).mean()
    a = x[['Open', 'High', 'Low', 'Close', 'Volume']].to_numpy(); rows = []
    for i in range(60, len(x)):
        at = atr.iloc[i]
        if not np.isfinite(at) or at <= 0:
            continue
        for d, lev in [(1, hi.iloc[i]), (-1, lo.iloc[i])]:
            if not (d * (c.iloc[i] - lev) >= .15 * at and d * (c.iloc[i - 1] - lev) < .15 * at):
                continue
            prior = age.iloc[i - 1] if align.iloc[i - 1] == d else 0
            dist = d * (c.iloc[i] - x.VWAP.iloc[i]) / at
            wick = (h.iloc[i] - max(o.iloc[i], c.iloc[i]) if d == 1 else min(o.iloc[i], c.iloc[i]) - l.iloc[i]) / max(h.iloc[i] - l.iloc[i], 1e-9)
            exhausted = prior >= 15 and dist >= 4 and (wick >= .35 or d * (hist.iloc[i] - hist.iloc[i - 3]) < 0)
            if not exhausted:
                continue
            side = -d; boundary = min(l.iloc[i - 5:i]) if d == 1 else max(h.iloc[i - 5:i]); j = None
            for k in range(i + 1, min(i + 16, len(x))):
                if side * (c.iloc[k] - boundary) > .15 * at:
                    j = k; break
            row = {
                'Detected ET': x.index[i] + pd.Timedelta(minutes=1),
                'Regime': regime,
                'Original trend': 'UP' if d == 1 else 'DOWN',
                'Reversal watch': 'DOWN' if d == 1 else 'UP',
                'Level': boundary, 'ATR': at,
                'Risk %': risk_pct, 'R:R Target': f'1:{rr_target:.1f}',
                'Status': 'Confirmed structure' if j is not None else ('Expired' if len(x) > i + 15 else 'Watching'),
                'Confirmed ET': x.index[j] + pd.Timedelta(minutes=1) if j is not None else pd.NaT,
                'Delay min': j - i if j is not None else np.nan,
                'Net bps': np.nan, 'Outcome': 'Not entered', 'Journal Prompt': 'Wait / No entry'
            }
            if j is not None and j + 1 < len(x):
                en = j + 1; entry = a[en, 0]; stop = entry - side * at; target = entry + side * rr_target * at
                row.update({'Entry ET': x.index[en], 'Entry': entry, 'Stop': stop, 'Target': target, 'Outcome': 'Pending'})
                for k in range(en, min(en + 30, len(x))):
                    op, hh, ll, cl, _ = a[k]; adverse = ll if side == 1 else hh; favorable = hh if side == 1 else ll
                    if side * (op - stop) <= 0: px = op; reason = 'Stop'
                    elif side * (op - target) >= 0: px = target; reason = 'Target'
                    elif side * (adverse - stop) <= 0: px = stop; reason = 'Stop'
                    elif side * (favorable - target) >= 0: px = target; reason = 'Target'
                    elif k == en + 29: px = cl; reason = 'Timeout'
                    else: continue
                    net_bps = side * (px - entry) / entry * 10000 - cost
                    prompt = 'Replicate setup' if net_bps > 0 else 'Review loss / prevent repeat'
                    row.update({'Outcome': reason, 'Net bps': net_bps, 'Exit ET': x.index[k] + pd.Timedelta(minutes=1), 'Journal Prompt': prompt})
                    break
            rows.append(row)
    return pd.DataFrame(rows), {'compression': comp.iloc[-1], 'acceleration': accel.iloc[-1], 'efficiency': eff.iloc[-1]}


def gap_segments(day, prev=None):
    groups = day.index.to_series().diff().ne(pd.Timedelta(minutes=1)).cumsum()
    parts = [price_action_features(g, prev, bar_minutes=1) for _, g in day.groupby(groups)]
    x = pd.concat(parts)
    x['VWAP'] = session_vwap(day)
    opening = pd.date_range(day.index[0].normalize() + pd.Timedelta(hours=9, minutes=30), periods=15, freq='min')
    x['ORHigh'] = np.nan; x['ORLow'] = np.nan
    if opening.isin(day.index).all():
        x.loc[x.index >= opening[-1], 'ORHigh'] = day.loc[opening, 'High'].max()
        x.loc[x.index >= opening[-1], 'ORLow'] = day.loc[opening, 'Low'].min()
    if prev is not None and not prev.empty:
        x.attrs['prior_levels'] = {'PDH': float(prev.High.max()), 'PDL': float(prev.Low.min()), 'PDC': float(prev.Close.iloc[-1])}
    return x, [x.loc[g.index].copy() for _, g in day.groupby(groups)]


def complete_five(bars):
    agg = bars.resample('5min').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'})
    counts = bars.Close.resample('5min').count()
    return agg.loc[counts.eq(5)].dropna()


def gap_research(parts, rr_target=3.0, risk_pct=1.0, regime="UNKNOWN"):
    frames = []; metrics = {}
    for i, part in enumerate(parts):
        events, metrics = research_events(part, rr_target=rr_target, risk_pct=risk_pct, regime=regime)
        if not events.empty:
            if i < len(parts) - 1:
                events.loc[events.Status.eq('Watching'), 'Status'] = 'Interrupted by gap'
                events.loc[events.Outcome.eq('Pending'), 'Outcome'] = 'Unknown (data gap)'
                events.loc[events.Status.eq('Confirmed structure') & events.Outcome.eq('Not entered'), 'Outcome'] = 'Unknown (data gap)'
            frames.append(events)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), metrics


def pattern_overlays(parts, minutes):
    rows = []
    for part in parts:
        bars = part[['Open', 'High', 'Low', 'Close', 'Volume']]
        if minutes == 5:
            bars = complete_five(bars)
        tr = pd.concat([bars.High - bars.Low, (bars.High - bars.Close.shift()).abs(), (bars.Low - bars.Close.shift()).abs()], axis=1).max(axis=1).rolling(14).mean()
        last = {}
        for i in range(13, len(bars)):
            w = bars.iloc[i - 11:i + 1]; a = w.to_numpy(); h, l = a[:, 1], a[:, 2]
            ph = np.where((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]))[0] + 1
            pl = np.where((l[1:-1] < l[:-2]) & (l[1:-1] <= l[2:]))[0] + 1
            for name, d in geometry(a, tr.iloc[i]):
                if i - last.get(name, -100) < 12:
                    continue
                last[name] = i; lines = []
                if name in ('bull_flag', 'bear_flag'):
                    for v in (h, l):
                        xx = np.arange(5, 12); m, b = fit(xx, v[5:]); lines.append((5, 11, m * 5 + b, m * 11 + b))
                elif name in ('double_top', 'double_bottom', 'head_shoulders', 'inverse_head_shoulders'):
                    piv = ph if d == -1 else pl; v = h if d == -1 else l; opp = l if d == -1 else h
                    pp = piv[-(3 if 'shoulders' in name else 2):]
                    for j, k in zip(pp[:-1], pp[1:]):
                        lines.append((j, k, v[j], v[k]))
                    valleys = [j + int(np.argmin(opp[j:k + 1]) if d == -1 else np.argmax(opp[j:k + 1])) for j, k in zip(pp[:-1], pp[1:])]
                    if len(valleys) == 1:
                        j = valleys[0]; lines.append((int(pp[0]), 11, opp[j], opp[j]))
                    else:
                        j, k = valleys; m = (opp[k] - opp[j]) / (k - j); lines.append((j, 11, opp[j], opp[j] + m * (11 - j)))
                else:
                    for piv, v in ((ph, h), (pl, l)):
                        m, b = fit(piv, v[piv]); lines.append((0, 11, b, m * 11 + b))
                rows.append(dict(name=name, side=d, minutes=minutes, detected=w.index[-1] + pd.Timedelta(minutes=minutes), anchor=w.index[-1], price=float(w.Close.iloc[-1]), lines=[(w.index[j], w.index[k], float(y), float(z)) for j, k, y, z in lines]))
    return rows


def draw_patterns(fig, rows, limit):
    for idx_p, r in enumerate(rows[-limit:]):
        color = '#059669' if r['side'] == 1 else '#dc2626'
        label = r['name'].replace('_', ' ').title() + f" ({r['minutes']}m) • {r.get('status', 'Forming')}"
        for j, k, y, z in r['lines']:
            fig.add_trace(go.Scatter(x=[j, k], y=[y, z], mode='lines', line=dict(color=color, width=1.6, dash='dash'), hovertemplate=label + ' | geometry only<extra></extra>', showlegend=False), row=1, col=1)
        step_offset = 24 + (idx_p % 3) * 16
        fig.add_annotation(
            x=r['anchor'], y=r['price'], text=label, showarrow=True, arrowhead=0,
            ax=28, ay=-step_offset if r['side'] == 1 else step_offset,
            font=dict(size=8.5, color=color), bgcolor='rgba(255,255,255,.88)',
            bordercolor=color, borderpad=2, row=1, col=1
        )


def book_observations(parts):
    rows = []
    for x in parts:
        h, l, c, o, v = [x[k].to_numpy() for k in ['High', 'Low', 'Close', 'Open', 'Volume']]
        atr = pd.Series(np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))).rolling(14).mean().to_numpy()
        mom = pd.Series(c).diff(5).to_numpy(); last = {}; highs = []; lows = []; pending = []; cycle = None; attempts = {1: 0, -1: 0}; pull = {1: False, -1: False}
        for i in range(1, len(x)):
            j = i - 1
            if j > 0:
                if h[j] > h[j - 1] and h[j] >= h[i]: highs.append(j)
                if l[j] < l[j - 1] and l[j] <= l[i]: lows.append(j)
            if i < 20 or not np.isfinite(atr[i]) or atr[i] <= 0:
                continue
            a = atr[i]; hi = max(h[i - 20:i]); lo = min(l[i - 20:i]); delta = c[i] - c[i - 15]; eff = abs(delta) / max(np.abs(np.diff(c[i - 15:i + 1])).sum(), 1e-9); side = 1 if delta > 0 else -1

            def emit(layer, name, d, level=None):
                if i - last.get(name, -100) < 8:
                    return
                last[name] = i; rows.append(dict(layer=layer, name=name, side=d, anchor=x.index[i], detected=x.index[i] + pd.Timedelta(minutes=1), price=c[i], level=level))

            up = c[i] > hi + .15 * a; dn = c[i] < lo - .15 * a
            state = ('Breakout' if up or dn else 'Tight channel' if eff >= .6 else 'Broad channel' if eff >= .35 else 'Trading range')
            if state != cycle:
                emit('Market cycles', state, 0 if state == 'Trading range' else (1 if up else -1 if dn else side)); cycle = state
            if up or dn:
                d = 1 if up else -1; level = hi if up else lo; pending.append((i, d, level, a)); emit('Measured moves', 'Measured move projection', d, level + d * (hi - lo))
            keep = []
            for k, d, b, aa in pending:
                if i == k:
                    keep.append((k, d, b, aa)); continue
                if i - k > 10:
                    continue
                if d * (c[i] - b) < -.15 * aa: emit('Failed breaks / retests', 'Failed breakout', -d, b)
                elif (l[i] <= b + .2 * aa if d == 1 else h[i] >= b - .2 * aa) and d * (c[i] - b) > .15 * aa: emit('Failed breaks / retests', 'Level flip / retest', d, b)
                else: keep.append((k, d, b, aa))
            pending = keep
            for d in (1, -1):
                aligned = d * (x.EMA9.iloc[i] - x.EMA20.iloc[i]) > 0 and d * (c[i] - x.VWAP.iloc[i]) > 0
                if not aligned:
                    attempts[d] = 0; pull[d] = False; continue
                if d * (c[i] - c[i - 1]) < 0:
                    pull[d] = True
                if pull[d] and (c[i] > h[i - 1] if d == 1 else c[i] < l[i - 1]):
                    attempts[d] += 1; pull[d] = False
                    if attempts[d] <= 2: emit('Second entries', ('High ' if d == 1 else 'Low ') + str(attempts[d]) + ' proxy', d)
                if h[i] > max(h[i - 10:i]) if d == 1 else l[i] < min(l[i - 10:i]):
                    attempts[d] = 0
            for piv, d, vals in [(highs, -1, h), (lows, 1, l)]:
                if len(piv) >= 2 and piv[-1] == j:
                    q, r = piv[-2:]
                    if d * (vals[r] - vals[q]) < -.15 * a and d * (mom[r] - mom[q]) > 0: emit('Momentum divergence', 'Bearish divergence' if d == -1 else 'Bullish divergence', d)
                if len(piv) >= 3 and piv[-1] == j:
                    q, r, t = piv[-3:]
                    if d * (vals[r] - vals[q]) < 0 and d * (vals[t] - vals[r]) < 0: emit('Trend exhaustion', 'Three-push candidate', d)
            nearlo = l[i] <= lo + .5 * a; nearhi = h[i] >= hi - .5 * a; body = abs(c[i] - o[i]); rng = h[i] - l[i]
            if rng > 0:
                if nearlo and min(c[i], o[i]) - l[i] >= 2 * max(body, .05 * a): emit('Candlesticks', 'Hammer candidate', 1)
                if nearhi and h[i] - max(c[i], o[i]) >= 2 * max(body, .05 * a): emit('Candlesticks', 'Shooting star candidate', -1)
                if nearlo and x.BullEngulf.iloc[i]: emit('Candlesticks', 'Bullish engulfing', 1)
                if nearhi and x.BearEngulf.iloc[i]: emit('Candlesticks', 'Bearish engulfing', -1)
                if (nearlo or nearhi) and body / rng <= .15: emit('Candlesticks', 'Doji at level', 0)
                if i >= 2 and abs(c[i - 1] - o[i - 1]) < .3 * a:
                    if nearlo and c[i - 2] < o[i - 2] and c[i] > o[i] and c[i] > (c[i - 2] + o[i - 2]) / 2: emit('Candlesticks', 'Morning star proxy', 1)
                    if nearhi and c[i - 2] > o[i - 2] and c[i] < o[i] and c[i] < (c[i - 2] + o[i - 2]) / 2: emit('Candlesticks', 'Evening star proxy', -1)
            if v[i] > 2 * np.mean(v[i - 20:i]) and abs(c[i] - x.VWAP.iloc[i]) > 3 * a: emit('Volume / volatility', 'Volume climax', 0)
            if i >= 29 and atr[i] < .8 * atr[i - 15]: emit('Volume / volatility', 'ATR compression', 0)
            if np.mean(v[i - 2:i + 1]) > 1.5 * np.mean(v[i - 17:i - 2]) and abs(c[i] - c[i - 3]) < .5 * a: emit('Volume / volatility', 'Volume-price divergence proxy', 0)
            if len(highs) >= 3 and len(lows) >= 3 and highs[-1] == j:
                if all(np.diff(h[highs[-3:]]) > 0) and all(np.diff(l[lows[-3:]]) > 0): emit('Market cycles', 'Rising staircase proxy', 1)
                if all(np.diff(h[highs[-3:]]) < 0) and all(np.diff(l[lows[-3:]]) < 0): emit('Market cycles', 'Falling staircase proxy', -1)
    return rows


def lifecycle(rows, parts):
    for r in rows:
        r['status'] = 'Forming'; r['confirmed'] = None; r['sustained'] = None
        part = next((p for p in parts if r['anchor'] in p.index), None)
        if part is None or not r['lines']:
            continue
        d = r['side']; lines = r['lines']; line = lines[-1] if ('double' in r['name'] or 'shoulders' in r['name']) else lines[0 if d == 1 else 1]
        t0, t1, y0, y1 = line; slope = (y1 - y0) / max((t1 - t0).total_seconds(), 60); boundary = y1 + slope * (r['detected'] - pd.Timedelta(minutes=r['minutes']) - t1).total_seconds(); r['boundary'] = boundary
        past = part.loc[part.index < r['detected']]; a = float((past.High - past.Low).tail(14).mean()); future = part.loc[part.index >= r['detected']].iloc[:45]; count = 0
        if not np.isfinite(a) or a <= 0:
            continue
        for t, b in future.iterrows():
            move = d * (b.Close - boundary)
            if r['confirmed'] is None:
                if move > .15 * a: r['confirmed'] = t + pd.Timedelta(minutes=1); r['status'] = 'Confirmed'
            elif move < -.15 * a: r['status'] = 'Failed'; break
            else:
                count = count + 1 if move > .25 * a else 0
                if count >= 3 and r['sustained'] is None: r['sustained'] = t + pd.Timedelta(minutes=1); r['status'] = 'Sustained'
        if len(future) == 45 and r['status'] == 'Forming': r['status'] = 'Expired'
        elif len(future) < 45 and part is not parts[-1] and r['status'] in ('Forming', 'Confirmed', 'Sustained'): r['status'] = 'Interrupted by gap'
    return rows


def draw_book(fig, rows, limit):
    for r in rows[-limit:]:
        color = '#16836c' if r['side'] == 1 else '#dc2626' if r['side'] == -1 else '#64748b'
        fig.add_trace(go.Scatter(x=[r['anchor']], y=[r['price']], mode='markers', marker=dict(size=8, color=color, symbol='circle-open'), text=[r['name']], hovertemplate='%{text}<extra></extra>', showlegend=False), row=1, col=1)
        fig.add_annotation(x=r['anchor'], y=r['price'], text=r['name'], showarrow=True, arrowhead=0, ax=0, ay=-25 if r['side'] >= 0 else 25, font=dict(size=8, color=color), bgcolor='rgba(255,255,255,0.75)', row=1, col=1)
        if r['level'] is not None:
            fig.add_trace(go.Scatter(x=[r['anchor'], r['anchor'] + pd.Timedelta(minutes=5)], y=[r['level']] * 2, mode='lines', line=dict(color=color, dash='dot'), showlegend=False), row=1, col=1)


def render_symbol(symbol):
    raw = fetch_bars_1m(symbol, _bucket(live, int(refresh_secs)))
    if raw.empty:
        st.error('No bars returned. Check ticker and Alpaca access.'); return
    dates = sorted(set(raw.index.date)); day = completed_1m(raw[raw.index.date == dates[-1]])
    if day.empty:
        st.info('Waiting for completed candles.'); return
    prev = raw[raw.index.date == dates[-2]] if len(dates) > 1 else None
    x, parts = gap_segments(day, prev); latest = parts[-1]; last = x.iloc[-1]; end = x.index[-1] + pd.Timedelta(minutes=1)
    opening = day.index[0].normalize() + pd.Timedelta(hours=9, minutes=30)
    missing = pd.date_range(opening, day.index[-1], freq="min").difference(day.index)
    incomplete = bool(len(missing))
    stale = in_market_hours() and (pd.Timestamp.now(tz=ET) - end).total_seconds() > 120

    mkt = v33_market_state(latest)
    bias_15m = htf_bias(day)
    rsi_val = float(last.RSI14) if 'RSI14' in x.columns and np.isfinite(last.RSI14) else 50.0
    rsi_min30 = float(last.RSI30_Min) if 'RSI30_Min' in x.columns and np.isfinite(last.RSI30_Min) else rsi_val
    cardwell_regime = "BULL (>=40)" if rsi_min30 >= 40.0 else ("BEAR (<=60)" if (float(last.RSI30_Max) if 'RSI30_Max' in x.columns and np.isfinite(last.RSI30_Max) else 50.0) <= 60.0 else "CHOP")
    front_side_now = "FRONT-SIDE (Longs OK)" if (last.Close > last.EMA20 and last.Close > last.VWAP and last.EMA9 > last.EMA20) else "BACK-SIDE (Sit Out)"

    a, b, c, d, e = st.columns(5)
    a.metric(symbol, f'${last.Close:.2f}')
    b.metric('4-Regime Filter (1m)', mkt['state'] + ('*' if incomplete else ''), help=mkt['playbook'])
    c.metric('HTF Bias (15m)', bias_15m)
    d.metric('Cardwell RSI(14)', f'{rsi_val:.1f} • {cardwell_regime}')
    e.metric('Scalp Trend', front_side_now)
    st.caption(f"Regime Playbook: {mkt['playbook']} | {mkt['detail']}")

    # Net Bias Summary Banner
    bias_score = (1 if last.Close > last.VWAP else -1) + (1 if last.EMA9 > last.EMA20 else -1) + mkt['direction'] + (1 if 'BULLISH' in bias_15m else -1 if 'BEARISH' in bias_15m else 0)
    if bias_score >= 2:
        st.success(f"**NET BIAS: BULLISH** — Price holding above VWAP & EMAs ({mkt['state']} | {bias_15m}). Favor long pullbacks.")
    elif bias_score <= -2:
        st.error(f"**NET BIAS: BEARISH** — Price below VWAP & EMAs ({mkt['state']} | {bias_15m}). Sit out long scalps; favor shorts or wait for VWAP/EMA20 reclaim.")
    else:
        st.warning(f"**NET BIAS: NEUTRAL / CHOP** — Mixed timeframe signals ({mkt['state']} | {bias_15m}). Wait for a clean breakout.")

    # Mechanical 1% Risk & Position Sizing Panel
    atr_val = mkt['atr']
    dollar_risk = account_size * (risk_pct / 100.0)
    shares = int(dollar_risk // atr_val) if atr_val > 0 else 0
    r1, r2, r3 = st.columns(3)
    r1.metric(f'{risk_pct:.2f}% Risk Budget', f'${dollar_risk:,.2f}')
    r2.metric('Suggested Size (1-ATR Stop)', f'{shares} shares')
    r3.metric(f'Target ({rr_target:.1f}R)', f'+${rr_target * atr_val:.2f}/sh' if atr_val > 0 else 'N/A')

    if stale:
        st.warning('Delayed data: research observations may be stale.')
    fig = clean_price_chart(symbol, x, show_psych_levels=show_psych_levels)
    events, metrics = gap_research(parts, rr_target=rr_target, risk_pct=risk_pct, regime=mkt['state'])
    if incomplete:
        st.caption(f'Data gaps: {len(missing)} minute(s). VWAP and trend context use available data only; details below.')
    if not events.empty:
        confirmed = events[events.Status == 'Confirmed structure']
        if not confirmed.empty:
            fig.add_trace(go.Scatter(x=confirmed['Confirmed ET'] - pd.Timedelta(minutes=1), y=confirmed.Level, mode='markers', marker=dict(symbol='diamond', size=9, color='#a855f7'), name='Research confirmation'), row=1, col=1)

    patterns = []
    if show_patterns:
        patterns = sorted([r for n in pattern_frames for r in pattern_overlays(parts, int(n))], key=lambda r: r['detected'])
        lifecycle(patterns, parts)
        draw_patterns(fig, patterns, pattern_limit)

    if any([show_fvg, show_zones, show_bos, show_sweeps]):
        smc = smc_market_mechanics(parts)
        draw_smc(fig, smc, show_fvg, show_zones, show_bos, show_sweeps, limit=smc_limit)

    setups_df = high_prob_setups(parts, min_rvol=min_rvol, avoid_midday=avoid_midday, rr_target=rr_target)
    if hide_stopped_setups and not setups_df.empty:
        setups_df = setups_df[setups_df['Status'] != 'Stopped Out']
    if not setups_df.empty:
        fig.add_trace(go.Scatter(
            x=setups_df['anchor'], y=setups_df['Entry'], mode='markers',
            marker=dict(symbol='star', size=13, color='#eab308', line=dict(color='#000000', width=1)),
            text=setups_df['Direction'] + ' (' + setups_df['Status'] + ') | RVOL ' + setups_df['RVOL'].astype(str),
            hovertemplate='%{text} @ %{y:.2f}<extra></extra>', showlegend=False
        ), row=1, col=1)

    scalps_df = pd.DataFrame()
    if show_scalps:
        scalps_df = scalp_1m_setups(
            parts,
            rr_target=rr_target,
            min_rvol=min_rvol,
            avoid_midday=avoid_midday,
            use_cardwell_rsi=use_cardwell_rsi,
            use_downs_trail=use_downs_trail,
        )
        if hide_stopped_setups and not scalps_df.empty:
            scalps_df = scalps_df[scalps_df['Status'] != 'Stopped Out']
        if not scalps_df.empty:
            fig.add_trace(go.Scatter(
                x=scalps_df['anchor'], y=scalps_df['Entry'], mode='markers',
                marker=dict(symbol='triangle-up', size=12, color='#10b981', line=dict(color='#064e3b', width=1)),
                text=scalps_df['Pattern'] + ' (' + scalps_df['Status'] + ') | RVOL ' + scalps_df['RVOL'].astype(str) + ' | RSI ' + scalps_df['RSI14'].astype(str),
                hovertemplate='%{text} @ %{y:.2f}<extra></extra>', showlegend=False
            ), row=1, col=1)

    wsc_df = pd.DataFrame()
    if show_wsc_flow:
        wsc_df = wsc_smart_money_setups(parts, rr_target=rr_target, min_rvol=max(1.2, min_rvol - 0.3))
        if hide_stopped_setups and not wsc_df.empty:
            wsc_df = wsc_df[wsc_df['Status'] != 'Stopped Out']
        if not wsc_df.empty:
            fig.add_trace(go.Scatter(
                x=wsc_df['anchor'], y=wsc_df['Entry'], mode='markers',
                marker=dict(symbol='diamond', size=11, color='#06b6d4', line=dict(color='#0e7490', width=1)),
                text=wsc_df['Pattern'] + ' ' + wsc_df['Direction'] + ' (' + wsc_df['Status'] + ') | RVOL ' + wsc_df['RVOL'].astype(str),
                hovertemplate='%{text} @ %{y:.2f}<extra></extra>', showlegend=False
            ), row=1, col=1)

    bear_df = pd.DataFrame()
    if show_bear_scalps:
        bear_df = bear_breakdown_setups(
            parts,
            rr_target=rr_target,
            min_rvol=min_rvol,
            avoid_midday=avoid_midday,
            use_cardwell_rsi=use_cardwell_rsi,
            use_downs_trail=use_downs_trail,
        )
        if hide_stopped_setups and not bear_df.empty:
            bear_df = bear_df[bear_df['Status'] != 'Stopped Out']
        if not bear_df.empty:
            fig.add_trace(go.Scatter(
                x=bear_df['anchor'], y=bear_df['Entry'], mode='markers',
                marker=dict(symbol='triangle-down', size=12, color='#ef4444', line=dict(color='#7f1d1d', width=1)),
                text=bear_df['Pattern'] + ' (' + bear_df['Status'] + ') | RVOL ' + bear_df['RVOL'].astype(str) + ' | RSI ' + bear_df['RSI14'].astype(str),
                hovertemplate='%{text} @ %{y:.2f}<extra></extra>', showlegend=False
            ), row=1, col=1)

    book_rows = book_observations(parts)
    selected = [r for r in book_rows if r["layer"] in book_layers]
    draw_book(fig, selected, book_limit)

    if not setups_df.empty:
        latest_star = setups_df['anchor'].iloc[-1]
        fig.add_vrect(
            x0=latest_star, x1=x.index[-1],
            fillcolor='rgba(234, 179, 8, 0.10)',  # Soft gold tint
            line_width=0, layer='below', row=1, col=1
        )

    if not scalps_df.empty:
        latest_tri = scalps_df['anchor'].iloc[-1]
        fig.add_vrect(
            x0=latest_tri, x1=x.index[-1],
            fillcolor='rgba(16, 185, 129, 0.10)',  # Soft green tint
            line_width=0, layer='below', row=1, col=1
        )

    if not bear_df.empty:
        latest_bear = bear_df['anchor'].iloc[-1]
        fig.add_vrect(
            x0=latest_bear, x1=x.index[-1],
            fillcolor='rgba(239, 68, 68, 0.10)',  # Soft red tint
            line_width=0, layer='below', row=1, col=1
        )

    guard = MultiTickerGuardrail("block_states.json")
    default_1r_dollars = round(account_size * (risk_pct / 100.0), 2)
    active_block = guard.get_or_create_block(
        symbol, active_setup_name,
        locked_risk=default_1r_dollars,
        max_daily_loss_r=max_daily_loss_r
    )
    if show_block_hud:
        render_block_hud(fig, active_block)

    st.plotly_chart(fig, use_container_width=True, key=f'chart_{symbol}', config={'scrollZoom': True, 'displaylogo': False})
    st.caption('EMA9: amber | EMA20: blue | VWAP: purple | ▲ Green: Hybrid Bull Pullback | ▼ Red: Hybrid Bear Breakdown | ◆ Cyan: WSC Flow (PM) | ★ Gold: SMC+RVOL')

    # 20-Trade Mechanical Block & Execution Adherence Module
    with st.expander(
        f"20-Trade Mechanical Block & Guardrail ({symbol} • {active_setup_name} — {active_block.trades_completed}/{active_block.target_sample_size})",
        expanded=True
    ):
        bm1, bm2, bm3, bm4, bm5 = st.columns(5)
        bm1.metric("Block Sample", f"{active_block.trades_completed} / {active_block.target_sample_size}",
                   delta="REVIEW DUE" if active_block.is_complete else "LOCKED PARAMS")
        bm2.metric("Adherence Score", f"{active_block.adherence_score:.1f}%")
        bm3.metric("Block Expectancy", f"{active_block.expectancy_r:+.3f}R")
        bm4.metric("Block Net P&L", f"${active_block.net_pnl:+.2f}")
        bm5.metric("Locked 1R Risk", f"${active_block.locked_risk_per_trade:,.2f}")

        # Determine if an active system signal is currently present for pre-trade clearance
        latest_sig_row = None
        if active_setup_name == "Hybrid_V38_Micro_Pullback" and not scalps_df.empty:
            latest_sig_row = scalps_df.iloc[-1]
        elif active_setup_name == "WSC_Smart_Money_PM" and not wsc_df.empty:
            latest_sig_row = wsc_df.iloc[-1]
        elif active_setup_name == "SMC_RVOL_GoldStar" and not setups_df.empty:
            latest_sig_row = setups_df.iloc[-1]
        elif active_setup_name == "Hybrid_V38_Bear_Breakdown" and not bear_df.empty:
            latest_sig_row = bear_df.iloc[-1]

        has_valid_sig = latest_sig_row is not None and str(latest_sig_row.get("Status", "")) == "Open"
        suggested_entry = float(latest_sig_row["Entry"]) if latest_sig_row is not None else float(last.Close)
        suggested_stop = float(latest_sig_row["Stop"] if "Stop" in latest_sig_row else latest_sig_row.get("Stop (1-ATR)", last.Close - max(atr_val, 0.05))) if latest_sig_row is not None else round(float(last.Close - max(atr_val, 0.05)), 2)
        target_col = next((c for c in (latest_sig_row.index if latest_sig_row is not None else []) if str(c).startswith("Target")), None)
        suggested_target = float(latest_sig_row[target_col]) if (latest_sig_row is not None and target_col) else round(float(last.Close + rr_target * max(atr_val, 0.05)), 2)
        locked_qty = guard.calculate_locked_shares(active_block, suggested_entry, suggested_stop)
        proposed_risk_amt = round(locked_qty * abs(suggested_entry - suggested_stop), 2)

        cleared, clearance_msg = guard.check_pre_trade_clearance(
            symbol=symbol,
            setup_name=active_setup_name,
            proposed_risk=proposed_risk_amt,
            has_valid_signal=has_valid_sig,
            default_locked_risk=default_1r_dollars,
            max_daily_loss_r=max_daily_loss_r
        )
        if cleared:
            st.success(f"**PRE-TRADE GATE CLEARED:** Active `{active_setup_name}` signal @ `${suggested_entry:.2f}` | Locked Size: `{locked_qty} sh` (`${proposed_risk_amt:.2f}` risk)")
        else:
            st.info(f"**PRE-TRADE GATE:** {clearance_msg}")

        if active_block.is_complete:
            st.warning(
                f"Block #{active_block.block_id} has reached {active_block.target_sample_size} trades. "
                "Review Adherence Score and Expectancy before unlocking the next 20-trade sample."
            )
            adv_c1, adv_c2 = st.columns([2, 1])
            next_risk_input = adv_c1.number_input(
                "Next Block Locked 1R Risk ($)",
                min_value=10.0,
                value=float(active_block.locked_risk_per_trade),
                step=25.0,
                key=f"next_risk_{symbol}_{active_setup_name}"
            )
            if adv_c2.button("Unlock Next 20-Trade Block", key=f"unlock_{symbol}_{active_setup_name}"):
                guard.advance_to_next_block(symbol, active_setup_name, new_locked_risk=next_risk_input, max_daily_loss_r=max_daily_loss_r)
                st.rerun()
        else:
            with st.form(key=f"log_trade_form_{symbol}_{active_setup_name}", clear_on_submit=True):
                st.caption("Log Executed Trade into Current 20-Trade Block")
                lc1, lc2, lc3, lc4 = st.columns(4)
                t_dir = lc1.selectbox("Direction", ["LONG", "SHORT"], index=0)
                t_entry = lc2.number_input("Entry ($)", min_value=0.01, value=round(suggested_entry, 2), step=0.01)
                t_stop = lc3.number_input("Stop ($)", min_value=0.01, value=round(suggested_stop, 2), step=0.01)
                t_exit = lc4.number_input("Exit ($)", min_value=0.01, value=round(suggested_target, 2), step=0.01)

                lc5, lc6, lc7, lc8 = st.columns(4)
                t_qty = lc5.number_input("Shares Executed", min_value=1, value=max(1, locked_qty), step=1)
                c_sig = lc6.checkbox("Followed Valid Signal", value=True)
                c_stp = lc7.checkbox("Honored Hard Stop", value=True)
                c_siz = lc8.checkbox("Honored Locked Size", value=True)

                t_notes = st.text_input("Execution Notes (optional)", value="")
                submitted = st.form_submit_button("Record Trade in 20-Trade Block")
                if submitted:
                    risk_per_sh = max(abs(t_entry - t_stop), 0.01)
                    risk_usd = round(risk_per_sh * t_qty, 2)
                    side_sign = 1 if t_dir == "LONG" else -1
                    pnl_usd = round((t_exit - t_entry) * side_sign * t_qty, 2)
                    r_mult = round(pnl_usd / active_block.locked_risk_per_trade, 3) if active_block.locked_risk_per_trade > 0 else 0.0
                    size_compliant = c_siz and (risk_usd <= active_block.locked_risk_per_trade * 1.03)
                    rec = TradeRecord(
                        trade_id=f"{symbol}-{active_block.block_id}-{active_block.trades_completed + 1}",
                        timestamp=datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S"),
                        symbol=symbol,
                        setup_name=active_setup_name,
                        regime=mkt["state"],
                        direction=t_dir,
                        entry_price=float(t_entry),
                        stop_price=float(t_stop),
                        target_price=float(t_exit),
                        position_size=int(t_qty),
                        risk_dollars=risk_usd,
                        pnl=pnl_usd,
                        r_multiple=r_mult,
                        followed_signal=bool(c_sig),
                        honored_stop=bool(c_stp),
                        honored_size=bool(size_compliant),
                        notes=t_notes.strip()
                    )
                    guard.log_closed_trade(rec)
                    st.rerun()

        if active_block.trades:
            block_df = pd.DataFrame([asdict(t) for t in active_block.trades])
            show_bcols = ["trade_id", "timestamp", "direction", "entry_price", "stop_price", "position_size", "r_multiple", "pnl", "followed_signal", "honored_stop", "honored_size", "notes"]
            st.dataframe(block_df[show_bcols].iloc[::-1], hide_index=True, use_container_width=True)
            st.download_button(
                f"Export {symbol} Block #{active_block.block_id} CSV",
                block_df.to_csv(index=False),
                f"{symbol}_{active_setup_name}_block{active_block.block_id}.csv",
                key=f"dl_{symbol}_{active_setup_name}_{active_block.block_id}"
            )

    if show_scalps:
        st.subheader('Hybrid V38 1-Minute Micro Pullback Scalps (Cardwell RSI + Downs ATR Eighths Trail)')
        if scalps_df.empty:
            st.write(f'No active/valid Hybrid V38 micro pullback setups (RVOL >= {min_rvol:.1f}).')
        else:
            eff_rr = max(rr_target, 3.0) if use_downs_trail else rr_target
            scols = ['Time ET', 'Pattern', 'RVOL', 'RSI14', 'Entry', 'Stop', 'Trail Stop', f'Target ({eff_rr:.1f}R)', 'Status']
            st.dataframe(scalps_df[scols].tail(10).iloc[::-1], hide_index=True, use_container_width=True)

    if show_bear_scalps:
        st.subheader('Hybrid V38 1-Minute Bear Breakdowns (RSI < 50 + Downs ATR Eighths Trail)')
        if bear_df.empty:
            st.write(f'No active/valid Hybrid V38 bear breakdowns (RVOL >= {min_rvol:.1f}, RSI < 50).')
        else:
            eff_rr = max(rr_target, 3.0) if use_downs_trail else rr_target
            bcols = ['Time ET', 'Pattern', 'RVOL', 'RSI14', 'Entry', 'Stop', 'Trail Stop', f'Target ({eff_rr:.1f}R)', 'Status']
            st.dataframe(bear_df[bcols].tail(10).iloc[::-1], hide_index=True, use_container_width=True)

    if show_wsc_flow:
        st.subheader('WSC Smart Money Flow Setups (Late-Day 14:30–15:45 ET Institutional Continuation)')
        if wsc_df.empty:
            st.write('No active/valid WSC Smart Money Flow setups in this session.')
        else:
            wcols = ['Time ET', 'Direction', 'Pattern', 'RVOL', 'Entry', 'Stop', f'Target ({rr_target:.1f}R)', 'Status']
            st.dataframe(wsc_df[wcols].tail(10).iloc[::-1], hide_index=True, use_container_width=True)

    st.subheader('High-Probability Intraday Setups (Time + RVOL Filtered)')
    if setups_df.empty:
        st.write(f'No active/valid setups met RVOL >= {min_rvol:.1f} and Time-of-Day criteria.')
    else:
        display_cols = ['Time ET', 'Direction', 'Trigger', 'RVOL', 'Entry', 'Stop (1-ATR)', f'Target ({rr_target:.1f}R)', 'Status']
        st.dataframe(setups_df[display_cols].iloc[::-1], hide_index=True, use_container_width=True)

    st.subheader('Reversal research & Trade Journal')
    if events.empty:
        st.write('No exhaustion candidate in this session.')
    else:
        st.dataframe(events.tail(8).iloc[::-1][['Detected ET', 'Regime', 'Original trend', 'Reversal watch', 'Status', 'Outcome', 'Net bps', 'Journal Prompt']], hide_index=True, use_container_width=True)
        st.download_button('Export Trade Journal CSV', events.to_csv(index=False), f'{symbol}_v37_journal.csv')

    with st.expander('Chart pattern history'):
        if patterns:
            table = pd.DataFrame([{'Detected ET': r['detected'], 'Pattern': r['name'].replace('_', ' ').title(), 'Timeframe': f"{r['minutes']}m", 'Status': r['status'], 'Confirmed ET': r['confirmed'], 'Sustained ET': r['sustained']} for r in patterns])
            st.dataframe(table.iloc[::-1], hide_index=True, use_container_width=True)
        else:
            st.caption('No qualifying patterns in selected timeframes, or overlays disabled.')
        st.caption('Historical geometry observations; dashed lines are fitted guides, not confirmed breakout levels or trade signals.')

    with st.expander('Book-inspired observations'):
        if selected:
            table = pd.DataFrame(selected); st.dataframe(table.iloc[::-1], hide_index=True, use_container_width=True)
            st.download_button('Export observations', table.to_csv(index=False), f'{symbol}_v37_observations.csv')

    with st.expander('Data quality'):
        st.write({'Missing minutes through last received bar': len(missing), 'Contiguous segments': len(parts), 'Latest uninterrupted candles': len(latest), 'Delayed data': bool(stale), 'VWAP incomplete': incomplete})
        if incomplete:
            st.write([t.strftime('%H:%M ET') for t in missing])
        st.caption('No synthetic candles. Rolling research restarts after gaps; 60 completed contiguous candles are required for exhaustion detection. VWAP uses observed session volume only.')

    with st.expander('Research measurements'):
        st.write({k: round(float(v), 3) for k, v in metrics.items()})
        st.caption(f'ATR ratio, recent volume acceleration and directional efficiency are descriptive only. Trade simulation uses 4 bps costs, 1 ATR stop, {rr_target:.1f}R target, 30-minute timeout; overlapping events are not independent.')


st.set_page_config(page_title="Stock Market Structure V38 (Hybrid Scalping)", layout="wide")
st.markdown(
    """
    <style>
    h1 {
        font-size: 1.55rem !important;
        padding-bottom: 0.25rem !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.05rem !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow-wrap: break-word !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Stock | Market Structure V38 (Hybrid Micro Pullback + Cardwell RSI + ATR Eighths Trail)")
symbol_input = st.text_input("US-listed stock or ETF ticker", value=DEFAULT_SYMBOL, max_chars=16,
                             help="Enter one ticker, e.g. QQQ, AAPL, NVDA, MSFT, BRK.B").strip().upper()
valid_symbol = bool(re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}", symbol_input))
if not valid_symbol:
    st.error("Enter one valid US-listed ticker symbol (letters, numbers, dot or hyphen).")

with st.expander('V38 Hybrid Scalping & Book-Validated Entry Filters', expanded=True):
    fc1, fc2, fc3, fc4 = st.columns(4)
    show_scalps = fc1.checkbox("Hybrid V38 Micro Pullback (▲)", value=True)
    use_cardwell_rsi = fc2.checkbox("RSI Momentum Gate (>50 / <50)", value=True, help="Requires RSI(14) > 50 for Long Pullbacks and RSI(14) < 50 for Bear Breakdowns")
    use_downs_trail = fc3.checkbox("Ed Downs ATR Eighths Trail", value=True, help="Ratchets stop in 0.25R increments after +0.75R up to 3.0R")
    show_wsc_flow = fc4.checkbox("WSC Smart Money Flow (PM ◆)", value=True, help="Late-day 14:30-15:45 ET institutional flow vs opening 30m retail move")

    fc5, fc6, fc7, fc8 = st.columns(4)
    min_rvol = fc5.number_input("Minimum RVOL20", min_value=1.0, max_value=5.0, value=1.5, step=0.1)
    avoid_midday = fc6.checkbox("Avoid Midday Chop (11:30–15:00 ET)", value=True)
    show_psych_levels = fc7.checkbox("Half/Whole $ Levels", value=False)
    hide_stopped_setups = fc8.checkbox("Hide Stopped-Out Setups", value=False)
    show_bear_scalps = st.checkbox("Hybrid V38 Bear Breakdowns (▼ — RSI < 50 + RVOL)", value=True)

with st.expander('Mechanical Risk & Position Sizing & 20-Trade Block', expanded=False):
    rc1, rc2, rc3, rc4, rc5, rc6 = st.columns(6)
    account_size = rc1.number_input("Account Size ($)", min_value=1000.0, value=100000.0, step=5000.0)
    risk_pct = rc2.number_input("Risk per Trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.25)
    rr_target = rc3.selectbox("Target R:R Ratio", [2.0, 3.0, 4.0], index=0)
    active_setup_name = rc4.selectbox("Tracked Block Setup", ["Hybrid_V38_Micro_Pullback", "Hybrid_V38_Bear_Breakdown", "WSC_Smart_Money_PM", "SMC_RVOL_GoldStar"], index=0)
    max_daily_loss_r = rc5.number_input("Daily Tail Cap (R)", min_value=2.0, max_value=15.0, value=5.0, step=0.5)
    show_block_hud = rc6.checkbox("Show Block HUD", value=True)

with st.expander('SMC & Market Mechanics Overlays', expanded=False):
    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    show_fvg = sc1.checkbox('Fair Value Gaps (FVG)', value=False)
    show_zones = sc2.checkbox('Supply & Demand Zones', value=False)
    show_bos = sc3.checkbox('BOS & CHoCH', value=True)
    show_sweeps = sc4.checkbox('Liquidity Sweeps', value=True)
    smc_limit = sc5.selectbox('Max SMC zones', [4, 6, 10], index=0)

show_patterns = st.toggle('Show chart patterns (Geometry overlays)', value=False)
pattern_frames = st.multiselect('Pattern timeframes (minutes)', [1, 5], default=[5]) if show_patterns else []
pattern_limit = st.selectbox('Maximum patterns on chart', [3, 5, 10], index=1) if show_patterns else 5

with st.expander('Price action layers'):
    book_layers = st.multiselect('Chart layers', ['Market cycles', 'Second entries', 'Failed breaks / retests', 'Candlesticks', 'Momentum divergence', 'Trend exhaustion', 'Volume / volatility', 'Measured moves'], default=[])
    book_limit = st.selectbox('Maximum price action labels', [3, 5, 10, 20], index=1)

live = st.toggle("Live updates", value=True)
refresh_secs = st.selectbox("Refresh interval (seconds)", [30, 60, 120], index=1)
if st.button("Refresh selected symbol now", disabled=not valid_symbol):
    st.session_state['refresh_nonce'] = st.session_state.get('refresh_nonce', 0) + 1
    fetch_bars_1m.clear()

market_is_open = in_market_hours()

@st.fragment(run_every=int(refresh_secs) if live and market_is_open else None)
def _show():
    if market_is_open and not in_market_hours():
        st.rerun(scope='app')
    if valid_symbol:
        try:
            render_symbol(symbol_input)
        except Exception as exc:
            st.error(f"Dashboard error: {exc}")

_show()
