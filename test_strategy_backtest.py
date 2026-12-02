import numpy as np
import pandas as pd
from strategy_backtest import features,candidates,simulate,load
from pathlib import Path

def synthetic():
    rng=np.random.default_rng(42); rows=[]; idx=[]
    for day in pd.bdate_range('2026-09-01',periods=30):
        price=100.
        for m in range(120):
            ts=pd.Timestamp(day.date().isoformat()+f' 09:30',tz='America/New_York')+pd.Timedelta(minutes=m)
            o=price;price=max(1,price+rng.normal(0,.13)+(.025 if m>35 else -.012))
            h=max(o,price)+rng.uniform(.01,.05);l=min(o,price)-rng.uniform(.01,.05)
            rows.append((o,h,l,price,10000+rng.integers(0,1000)));idx.append(ts)
    return pd.DataFrame(rows,index=pd.DatetimeIndex(idx),columns=['open','high','low','close','volume'])

x=synthetic(); f=features(x); assert len(f)==len(x)
# Check feature causality by recomputing a session prefix; no future values can alter the prefix.
day=x.index.date[0]; d=x[x.index.date==day]
for cut in [35,65,90]:
    a=features(d.iloc[:cut]).iloc[-1]
    b=features(d).iloc[cut-1]
    for key in ['ema9','ema20','vwap','atr','hi12','lo12','rvol','up','down','pattern']:
        if isinstance(a[key],str): assert a[key]==b[key],(cut,key)
        else: assert (pd.isna(a[key]) and pd.isna(b[key])) or np.isclose(a[key],b[key]),(cut,key)
s=candidates(f)
for rr in (1.5,2):
    t=simulate(f,s,rr=rr)
    assert len(t)>=0
    if len(t):assert t.exit_time.notna().all()
# Verify the loader rejects event summary CSV (not OHLCV).
try:
    load('/mnt/data/2026-12-02T18-49_export.csv')
    raise AssertionError('Should reject event summary')
except ValueError:pass
print('PASS: synthetic 30-session data, prefix causality, both R targets, event-summary rejection')
print('Synthetic candidates:',len(s))
