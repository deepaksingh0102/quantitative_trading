"""Single-symbol Market Structure V34. One selected US-listed stock/ETF at a time.
Descriptive market observations only; no validated trade signals.
"""
import os
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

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
        import os
        return str(os.environ.get(name, v) or default)
    return (_get("APCA_API_KEY_ID"), _get("APCA_API_SECRET_KEY"),
            _get("ALPACA_FEED", "sip") or "sip")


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
    # New minute forces a fresh fetch; short TTL allows refresh within the minute.
    base = int(time.time() // 60) if live and in_market_hours() else 0
    try:
        nonce = st.session_state.get("refresh_nonce", 0)
    except Exception:
        nonce = 0
    return base + nonce


@st.cache_data(show_spinner=False, ttl=20, max_entries=8)
def fetch_bars_1m(symbol: str, bucket: int = 0,
                  days: int = LOAD_DAYS) -> pd.DataFrame:
    """Last `days` calendar days of 1-minute bars, regular hours only
    (09:30-16:00 ET), paginated. Same fetch as the price-action
    charting app."""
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
    df = df[(mins >= 570) & (mins < 960)]          # 09:30 <= t < 16:00 ET
    return df[~df.index.duplicated(keep="last")]


def session_vwap(df5: pd.DataFrame) -> pd.Series:
    """Session-anchored VWAP on 5-min bars (the resampled
    approximation, same as the charting app's add_indicators)."""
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
    # If available, respect NYSE holidays and early closes.
    try:
        import exchange_calendars as xcals
        cal = xcals.get_calendar('XNYS')
        session = pd.Timestamp(now.date())
        if not cal.is_session(session):
            return False
        close_utc = cal.session_close(session)
        return pd.Timestamp(now).tz_convert('UTC') < close_utc
    except (ImportError, KeyError, ValueError, TypeError, AttributeError):
        return True  # weekday 09:30-16:00 ET fallback if calendar unavailable


def completed_1m(df1: pd.DataFrame, asof=None) -> pd.DataFrame:
    """Use only completed 1-minute Alpaca candles, including in live mode."""
    if df1.empty:
        return df1.copy()
    now = pd.Timestamp(asof or datetime.now(ET))
    if now.tzinfo is None:
        now = now.tz_localize(ET)
    out = df1.sort_index().copy()
    if out.index[-1].date() == now.date():
        out = out[out.index + pd.Timedelta(minutes=1) <= now]
    return out


def price_action_features(df5: pd.DataFrame, prev: pd.DataFrame | None = None,
                          opening_minutes: int = 15, bar_minutes: int = 5) -> pd.DataFrame:
    """All indicators use only information known at each completed bar."""
    x = df5.copy()
    if x.empty:
        return x
    x['EMA9'] = x.Close.ewm(span=9, adjust=False).mean()
    x['EMA20'] = x.Close.ewm(span=20, adjust=False).mean()
    x['VWAP'] = session_vwap(x)
    # Previous completed five-minute bars only; never use future volume.
    x['RVOL20'] = x.Volume / x.Volume.shift(1).rolling(20, min_periods=10).mean().replace(0, np.nan)
    x['Range'] = x.High - x.Low
    x['Body'] = (x.Close - x.Open).abs()
    x['UpperWick'] = x.High - x[['Open','Close']].max(axis=1)
    x['LowerWick'] = x[['Open','Close']].min(axis=1) - x.Low
    x['Doji'] = (x.Range > 0) & (x.Body / x.Range.replace(0, np.nan) <= .15)
    x['BullEngulf'] = ((x.Close > x.Open) & (x.Close.shift(1) < x.Open.shift(1)) &
                       (x.Open <= x.Close.shift(1)) & (x.Close >= x.Open.shift(1)))
    x['BearEngulf'] = ((x.Close < x.Open) & (x.Close.shift(1) > x.Open.shift(1)) &
                       (x.Open >= x.Close.shift(1)) & (x.Close <= x.Open.shift(1)))
    x['HHHL'] = (x.High > x.High.shift(1)) & (x.Low > x.Low.shift(1))
    x['LLLH'] = (x.High < x.High.shift(1)) & (x.Low < x.Low.shift(1))
    x['BullReject'] = (x.Range > 0) & (x.LowerWick >= 2*x.Body) & (x.Close >= x.Open)
    x['BearReject'] = (x.Range > 0) & (x.UpperWick >= 2*x.Body) & (x.Close <= x.Open)
    n = max(1, opening_minutes // bar_minutes)
    x['ORHigh'] = np.nan
    x['ORLow'] = np.nan
    if len(x) >= n:
        # Opening range only becomes available after its last candle closes.
        x.loc[x.index[n-1]:, 'ORHigh'] = float(x.High.iloc[:n].max())
        x.loc[x.index[n-1]:, 'ORLow'] = float(x.Low.iloc[:n].min())
    x['ORBreakUp'] = (x.Close > x.ORHigh) & (x.Close.shift(1) <= x.ORHigh) & (x.index >= x.index[min(n,len(x)-1)])
    x['ORBreakDown'] = (x.Close < x.ORLow) & (x.Close.shift(1) >= x.ORLow) & (x.index >= x.index[min(n,len(x)-1)])
    x['VWAPCrossUp'] = (x.Close > x.VWAP) & (x.Close.shift(1) <= x.VWAP.shift(1))
    x['VWAPCrossDown'] = (x.Close < x.VWAP) & (x.Close.shift(1) >= x.VWAP.shift(1))
    if prev is not None and not prev.empty:
        x.attrs['prior_levels'] = {'PDH':float(prev.High.max()),
                                   'PDL':float(prev.Low.min()),
                                   'PDC':float(prev.Close.iloc[-1])}
    return x


def clean_price_chart(sym: str, x: pd.DataFrame) -> go.Figure:
    """Price-action style: readable candles, session shading, volume, profile.

    Profile is an approximate OHLC typical-price/volume histogram, NOT a
    trade-at-price volume profile. It uses only completed session candles.
    """
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.78, 0.22], vertical_spacing=0.035)
    fig.add_trace(go.Candlestick(
        x=x.index, open=x.Open, high=x.High, low=x.Low, close=x.Close,
        name='Price', increasing_line_color='#16a34a',
        decreasing_line_color='#dc2626', showlegend=False), row=1, col=1)
    for col, color in [('EMA9','#f59e0b'),('EMA20','#2563eb'),('VWAP','#7c3aed')]:
        fig.add_trace(go.Scatter(x=x.index, y=x[col], name=col,
            mode='lines', line=dict(color=color, width=1.7),
            hovertemplate=col+': %{y:.2f}<extra></extra>', showlegend=False),row=1,col=1)
    up=x.Close>=x.Open
    fig.add_trace(go.Bar(x=x.index,y=x.Volume,name='Volume',
        marker_color=np.where(up,'rgba(22,163,74,.72)','rgba(220,38,38,.72)'),
        hovertemplate='Volume: %{y:,.0f}<extra></extra>',showlegend=False),row=2,col=1)
    # Opening-drive / midday / final-hour shading mirrors the price-action app.
    day=x.index[-1].date()
    tz=x.index.tz
    for start,end,label,color in [
        ('09:30','10:30','Opening drive','rgba(37,99,235,.055)'),
        ('12:00','12:30','Midday','rgba(100,116,139,.055)'),
        ('15:00','16:00','Final hour','rgba(234,88,12,.055)')]:
        t0=pd.Timestamp(f'{day} {start}',tz=tz)
        t1=pd.Timestamp(f'{day} {end}',tz=tz)
        if t0 <= x.index[-1]:
            fig.add_vrect(x0=t0,x1=t1,fillcolor=color,opacity=1,
                          line_width=0,layer='below',row=1,col=1)
            fig.add_annotation(x=t0+(t1-t0)/2,y=1.0,xref='x',yref='paper',
                text=label,showarrow=False,font=dict(size=10,color='#64748b'),yanchor='top')
    # In-range previous-day/opening-range reference levels, with compact labels.
    low=float(x.Low.min()); high=float(x.High.max())
    levels=dict(x.attrs.get('prior_levels',{}))
    if x.ORHigh.notna().any():
        levels['OR High']=float(x.ORHigh.dropna().iloc[-1])
        levels['OR Low']=float(x.ORLow.dropna().iloc[-1])
    level_colors={'PDH':'#059669','PDL':'#dc2626','PDC':'#64748b',
                  'OR High':'#0d9488','OR Low':'#ea580c'}
    for label,price in levels.items():
        if not (low-(high-low)*.08 <= price <= high+(high-low)*.08):
            continue
        fig.add_hline(y=float(price),line_dash='dash',line_width=1,
                      line_color=level_colors.get(label,'#64748b'),opacity=.65,
                      row=1,col=1)
        fig.add_annotation(x=1.005,xref='paper',y=float(price),yref='y',
            text=f'{label} {price:.2f}',showarrow=False,xanchor='left',
            font=dict(size=9,color=level_colors.get(label,'#64748b')))
    # Approximate session volume-at-price, drawn in a reserved right strip.
    typical=(x.High+x.Low+x.Close)/3.0
    bins=np.linspace(low,high,25) if high>low else np.array([])
    if high>low:
        weights,_=np.histogram(typical.to_numpy(float),bins=bins,
                               weights=x.Volume.to_numpy(float))
        maxv=float(weights.max()) if len(weights) else 0
        if maxv>0:
            for i,v in enumerate(weights):
                if v<=0:continue
                width=.105*float(v)/maxv
                fig.add_shape(type='rect',xref='paper',yref='y',
                    x0=.885,x1=.885+width,y0=float(bins[i]),y1=float(bins[i+1]),
                    line_width=0,fillcolor='rgba(99,124,215,.30)',layer='below')
            poc=int(np.argmax(weights))
            fig.add_annotation(x=.89,xref='paper',y=float((bins[poc]+bins[poc+1])/2),
                yref='y',text='POC proxy',showarrow=False,xanchor='left',
                font=dict(size=9,color='#475569'))
    fig.update_layout(title=None,height=690,
        margin=dict(l=42,r=115,t=12,b=30),
        xaxis=dict(domain=[0,.86],rangeslider_visible=False,showgrid=False),
        xaxis2=dict(domain=[0,.86],rangeslider_visible=False,
                    tickformat='%H:%M',showgrid=False),
        yaxis=dict(title=None,side='right',showgrid=True,
                   gridcolor='rgba(125,125,125,.12)',tickformat='.2f'),
        yaxis2=dict(title='Volume',showgrid=True,
                    gridcolor='rgba(125,125,125,.08)',tickformat='~s'),
        barmode='overlay',hovermode='x unified',dragmode='zoom',
        showlegend=False, uirevision=f'{sym}-price-action-v23')
    fig.update_xaxes(rangebreaks=[dict(bounds=['sat','mon']),
                                  dict(bounds=[16,9.5],pattern='hour')])
    fig.update_yaxes(range=[low-max((high-low)*.06,high*.0005),
                             high+max((high-low)*.06,high*.0005)],
                     autorange=False,row=1,col=1)
    return fig


def v33_market_state(x):
    if len(x) < 25:
        return {'state':'WARMING UP','detail':'Need 25 completed candles','direction':0}
    r=x.iloc[-1]
    c=float(r.Close); e9=float(r.EMA9); e20=float(r.EMA20); vw=float(r.VWAP)
    atr=float((x.High-x.Low).tail(14).mean())
    slope=float(x.EMA20.iloc[-1]-x.EMA20.iloc[-6])
    high6=float(x.High.iloc[-7:-1].max()); low6=float(x.Low.iloc[-7:-1].min())
    bull=c>vw and e9>e20 and slope>0
    bear=c<vw and e9<e20 and slope<0
    state='UPTREND' if bull else 'DOWNTREND' if bear else 'TRANSITION / RANGE'
    direction=1 if bull else -1 if bear else 0
    detail=(f'Close ${c:.2f} | VWAP ${vw:.2f} | EMA9 ${e9:.2f} | EMA20 ${e20:.2f} | '
            f'Prior 6m high ${high6:.2f}, low ${low6:.2f} | mean 14-bar range ${atr:.2f}')
    return {'state':state,'detail':detail,'direction':direction}


def v35_events(x, cost_bps=4.0, cooldown=12, min_break_atr=0.20,
               confirm_bars=3, acceptance_bars=2):
    """Causal frozen-level breakout lifecycle. Detection never uses future bars.

    Later candles resolve a candidate, with confirmation timestamp recorded at
    the time confirmation becomes knowable. Forward outcomes are scored only
    when the requested number of consecutive same-session minutes exists.
    """
    columns = ['Detected ET','Event','Direction','Level','Detection price',
               'RVOL','Status','Resolved ET','Resolution price','Evidence',
               '5m bps','5m outcome','10m bps','10m outcome',
               '15m bps','15m outcome','MFE 15m bps','MAE 15m bps','Net 15m bps']
    if len(x) < 26:
        return pd.DataFrame(columns=columns)
    d=x.sort_index()
    close=d.Close.to_numpy(float); high=d.High.to_numpy(float)
    low=d.Low.to_numpy(float); vol=d.RVOL20.to_numpy(float)
    ema9=d.EMA9.to_numpy(float); ema20=d.EMA20.to_numpy(float)
    vwap=d.VWAP.to_numpy(float)
    rows=[]; last_candidate=-10000
    for i in range(25,len(d)):
        if i-last_candidate < cooldown: continue
        atr=max(float(np.mean(high[i-14:i]-low[i-14:i])),close[i]*0.00005)
        hi=float(max(high[i-12:i])); lo=float(min(low[i-12:i]))
        choices=[]
        # Breakout threshold uses levels frozen from candles BEFORE detection.
        if close[i]>hi+min_break_atr*atr and close[i-1]<=max(high[i-13:i-1]):
            choices.append(('Range breakout',1,hi))
        if close[i]<lo-min_break_atr*atr and close[i-1]>=min(low[i-13:i-1]):
            choices.append(('Range breakdown',-1,lo))
        if pd.notna(d.ORHigh.iloc[i]) and pd.notna(d.ORLow.iloc[i]):
            oh=float(d.ORHigh.iloc[i]); ol=float(d.ORLow.iloc[i])
            if close[i]>oh+min_break_atr*atr and close[i-1]<=oh:
                choices.insert(0,('Opening-range breakout',1,oh))
            if close[i]<ol-min_break_atr*atr and close[i-1]>=ol:
                choices.insert(0,('Opening-range breakdown',-1,ol))
        if not choices: continue
        name,side,level=choices[0]
        last_candidate=i
        aligned=(close[i]>vwap[i] and ema9[i]>ema20[i]) if side==1 else (close[i]<vwap[i] and ema9[i]<ema20[i])
        status='Candidate'; resolved=None; explanation=('Trend aligned' if aligned else 'Against EMA/VWAP trend')
        # Check at most N subsequent *completed* candles, never a future session.
        held=0
        for j in range(i+1,min(len(d),i+confirm_bars+1)):
            if d.index[j].date()!=d.index[i].date() or d.index[j]-d.index[j-1]!=pd.Timedelta(minutes=1):
                break
            if side*(close[j]-level) <= 0:
                status='Failed'; resolved=j; explanation='Close reclaimed broken level';break
            held+=1
            if held>=acceptance_bars:
                status='Confirmed';resolved=j;explanation=f'{held} subsequent closes held beyond level';break
        if resolved is None and len(d)>i+confirm_bars and d.index[i+confirm_bars].date()==d.index[i].date():
            status='Unresolved'; resolved=i+confirm_bars
            explanation='No confirmation within monitoring window'
        # A confirmed breakout may later fail. Track the FIRST reclaim within 15m.
        if status=='Confirmed':
            for j in range(resolved+1,min(len(d),i+16)):
                if d.index[j].date()!=d.index[i].date() or d.index[j]-d.index[j-1]!=pd.Timedelta(minutes=1): break
                if side*(close[j]-level)<=0:
                    status='Failed after confirmation';resolved=j
                    explanation='Later close reclaimed broken level';break
        row={'Detected ET':d.index[i].strftime('%Y-%m-%d %H:%M'),
             'Event':name,'Direction':'UP' if side==1 else 'DOWN',
             'Level':round(level,3),'Detection price':round(close[i],3),
             'RVOL':round(vol[i],2) if np.isfinite(vol[i]) else np.nan,
             'Status':status,
             'Resolved ET':d.index[resolved].strftime('%Y-%m-%d %H:%M') if resolved is not None else None,
             'Resolution price':round(close[resolved],3) if resolved is not None else np.nan,
             'Evidence':explanation}
        for m in (5,10,15):
            j=i+m
            valid=(j<len(d) and d.index[j].date()==d.index[i].date() and
                   d.index[j]-d.index[i]==pd.Timedelta(minutes=m))
            result=side*(close[j]/close[i]-1)*10000 if valid else np.nan
            row[f'{m}m bps']=round(result,2) if valid else np.nan
            row[f'{m}m outcome']=('Correct' if result>0 else 'Incorrect' if result<0 else 'Flat') if valid else 'Pending / unavailable'
        j=i+15
        valid=(j<len(d) and d.index[j].date()==d.index[i].date() and
               d.index[j]-d.index[i]==pd.Timedelta(minutes=15) and
               all(d.index[k]-d.index[k-1]==pd.Timedelta(minutes=1) for k in range(i+1,j+1)))
        if valid:
            fav=(high[i+1:j+1]/close[i]-1)*10000 if side==1 else (1-low[i+1:j+1]/close[i])*10000
            adv=(low[i+1:j+1]/close[i]-1)*10000 if side==1 else (1-high[i+1:j+1]/close[i])*10000
            row['MFE 15m bps']=round(max(0,float(fav.max())),2)
            row['MAE 15m bps']=round(min(0,float(adv.min())),2)
            row['Net 15m bps']=round(row['15m bps']-cost_bps,2)
        else:
            row['MFE 15m bps']=np.nan;row['MAE 15m bps']=np.nan;row['Net 15m bps']=np.nan
        rows.append(row)
    return pd.DataFrame(rows,columns=columns)


def render_symbol(symbol: str):
    try:
        raw = fetch_bars_1m(symbol, _bucket(live, int(refresh_secs)))
        if raw.empty:
            st.error(f"No {symbol} bars available. Check the ticker, Alpaca feed, or market-data access.")
            return
        dates = sorted(set(raw.index.date))
        day = raw[raw.index.date == dates[-1]]
        prev = raw[raw.index.date == dates[-2]] if len(dates) > 1 else None
        complete = completed_1m(day)
        if complete.empty:
            st.info(f"Waiting for the first completed {symbol} candle.")
            return
        x = price_action_features(complete, prev, bar_minutes=1)
        state = v33_market_state(x)
        last = x.iloc[-1]
        bar_end = x.index[-1] + pd.Timedelta(minutes=1)
        now = pd.Timestamp.now(tz=ET)
        if bar_end.date() == now.date() and in_market_hours(now) and (now-bar_end).total_seconds() > 120:
            st.warning(f"{symbol} data delayed: last completed candle ended {bar_end:%H:%M} ET.")
        a,b,c,d = st.columns(4)
        a.metric(symbol, f"${float(last.Close):.2f}")
        b.metric("Market state", state['state'])
        c.metric("Price vs VWAP", "ABOVE" if last.Close > last.VWAP else "BELOW")
        d.metric("Last completed", bar_end.strftime('%H:%M ET'))
        st.plotly_chart(clean_price_chart(symbol,x), use_container_width=True,
                        key=f"chart_{symbol}", config={"scrollZoom":True,"displaylogo":False})
        with st.expander("Event detection settings", expanded=False):
            cost=st.number_input("Assumed round-trip cost (bps)",0.0,30.0,4.0,0.5,key="qqq_cost")
            cooldown=st.slider("Minimum minutes between events",5,30,12,key="qqq_cooldown")
            buffer=st.slider("Breakout distance (ATR multiple)",0.0,0.8,0.20,0.05,key="qqq_buffer")
        # Chart accuracy: expose timestamp and indicator values from the latest CLOSED bar.
        with st.expander("Chart accuracy checks", expanded=False):
            st.write(f"Source: Alpaca 1-minute regular-session bars | Last closed: {bar_end:%Y-%m-%d %H:%M} ET")
            st.write(f"EMA9 ${last.EMA9:.3f} | EMA20 ${last.EMA20:.3f} | VWAP ${last.VWAP:.3f}")
            st.caption("VWAP uses typical price (H+L+C)/3 weighted by each bar's volume; it is an approximation, not trade-level VWAP. Prices may differ across data feeds.")
        # Trend detection: market state and its supporting evidence remain separate from signals.
        st.caption(f"Trend context: {state['detail']}")
        events=v35_events(x,cost,cooldown,buffer)
        st.subheader(f"{symbol} breakout lifecycle")
        if events.empty:
            st.write("No qualifying structural event yet.")
        else:
            counts=events["Status"].value_counts()
            a1,a2,a3=st.columns(3)
            a1.metric("Candidates",len(events))
            a2.metric("Confirmed",int(counts.get("Confirmed",0)))
            a3.metric("Failed / reversed",int(counts.get("Failed",0)+counts.get("Failed after confirmation",0)))
            recent=events.iloc[::-1].head(12)
            st.dataframe(recent,hide_index=True,use_container_width=True,
                         height=min(480,55+len(recent)*36))
            st.download_button(f"Export {symbol} events",events.to_csv(index=False).encode('utf-8'),
                               f'{symbol}_events.csv','text/csv',key=f'export_{symbol}')
            # Score only events with a full same-session forward horizon.
            with st.expander("Signal quality — observed forward outcomes", expanded=False):
                cols=st.columns(3)
                for col, minutes in zip(cols,(5,10,15)):
                    vals=pd.to_numeric(events[f'{minutes}m bps'],errors='coerce').dropna()
                    if len(vals):
                        col.metric(f'{minutes}m positive direction',f'{(vals>0).mean():.0%}')
                        col.caption(f'{len(vals)} observations | mean {vals.mean():+.1f} bps gross')
                    else:
                        col.metric(f'{minutes}m positive direction','N/A')
                scored=pd.to_numeric(events['Net 15m bps'],errors='coerce').dropna()
                if len(scored):
                    st.write(f"15m hypothetical net after {cost:.1f} bps cost: mean {scored.mean():+.1f} bps; positive {(scored>0).mean():.0%} (n={len(scored)}).")
                st.caption("These events can overlap and are not independent trades. Returns assume fills at the signal close and are not validated performance. Historical data is reconstructed, not a live event ledger.")
    except Exception as exc:
        st.error(f"{symbol} dashboard error: {exc}")

st.set_page_config(page_title="Stock Market Structure V35",layout="wide")
st.title("Stock | Market Structure V35")
symbol_input = st.text_input("US-listed stock or ETF ticker", value=DEFAULT_SYMBOL, max_chars=16,
                             help="Enter one ticker, e.g. QQQ, AAPL, NVDA, MSFT, BRK.B").strip().upper()
valid_symbol = bool(re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}", symbol_input))
if not valid_symbol:
    st.error("Enter one valid US-listed ticker symbol (letters, numbers, dot or hyphen).")
live=st.toggle("Live updates",value=True)
refresh_secs=st.selectbox("Refresh interval (seconds)",[30,60,120],index=1)
if st.button("Refresh selected symbol now", disabled=not valid_symbol):
    st.session_state['refresh_nonce']=st.session_state.get('refresh_nonce',0)+1
    fetch_bars_1m.clear()
market_is_open=in_market_hours()
@st.fragment(run_every=int(refresh_secs) if live and market_is_open else None)
def _show():
    if market_is_open and not in_market_hours():
        st.rerun(scope='app')
    if valid_symbol:
        render_symbol(symbol_input)
_show()
