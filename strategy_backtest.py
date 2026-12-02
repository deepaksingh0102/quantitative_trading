#!/usr/bin/env python3
"""Causal intraday OHLCV research backtest. No orders, no claims of edge.
Run: python strategy_backtest.py --qqq QQQ_1min.csv --nvda NVDA_1min.csv --out results
Requires pandas, numpy. All timestamps interpreted as bar START in America/New_York.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
ET = 'America/New_York'


def load(path, naive_tz='America/New_York'):
    d = pd.read_csv(path, encoding='utf-8-sig')
    names = {str(c).strip().lower(): c for c in d.columns}
    ts_col = next((names[k] for k in ('timestamp','datetime','time','date','ts','minute') if k in names), None)
    cols = {k: names.get(k) for k in ('open','high','low','close','volume')}
    if ts_col is None or any(v is None for v in cols.values()):
        raise ValueError(f'{path}: need timestamp and open, high, low, close, volume. Found {list(d.columns)}')
    t = pd.to_datetime(d[ts_col], errors='raise')
    if t.dt.tz is None:
        t = t.dt.tz_localize(naive_tz, ambiguous='raise', nonexistent='raise')
    t = t.dt.tz_convert(ET)
    x = pd.DataFrame({k: pd.to_numeric(d[v], errors='coerce').to_numpy() for k,v in cols.items()},index=pd.DatetimeIndex(t))
    x = x.sort_index()
    if x.index.has_duplicates: raise ValueError('Duplicate timestamps; resolve data source before testing')
    x = x.dropna()
    mins = x.index.hour*60+x.index.minute
    x = x[(x.index.dayofweek < 5) & (mins>=570) & (mins<960)]
    if ((x[['open','high','low','close']]<=0).any().any() or (x.volume<0).any()
        or (x.high < x[['open','close','low']].max(axis=1)).any()
        or (x.low > x[['open','close','high']].min(axis=1)).any()):
        raise ValueError('Invalid OHLCV prices or volumes')
    if len(x)<100: raise ValueError('Not enough valid regular-session bars')
    return x


def features(x):
    # Per-session reset: no future values, no overnight EMA/ATR contamination.
    parts=[]
    for day,g in x.groupby(x.index.date):
        z=g.copy(); c=z.close; h=z.high; l=z.low; v=z.volume
        z['ema9']=c.ewm(span=9,adjust=False).mean()
        z['ema20']=c.ewm(span=20,adjust=False).mean()
        z['vwap']=(((h+l+c)/3*v).cumsum()/v.cumsum().replace(0,np.nan))
        tr=pd.concat([(h-l),(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
        z['atr']=tr.shift(1).rolling(14,min_periods=14).mean() # prior bars only
        z['hi12']=h.shift(1).rolling(12,min_periods=12).max()
        z['lo12']=l.shift(1).rolling(12,min_periods=12).min()
        z['rvol']=v/v.shift(1).rolling(20,min_periods=20).mean().replace(0,np.nan)
        z['up']=(c>z.vwap)&(z.ema9>z.ema20)&(z.ema20>z.ema20.shift(5))
        z['down']=(c<z.vwap)&(z.ema9<z.ema20)&(z.ema20<z.ema20.shift(5))
        # Geometry is a deliberately simple, frozen, causal proxy, NOT a canonical textbook classifier.
        # Uses 20 bars ending at signal candle; no centered pivots or forward extrema.
        geometry=[]
        for i in range(len(z)):
            if i<25: geometry.append('none'); continue
            w=z.iloc[i-19:i+1]; t=np.arange(20)
            sh=np.polyfit(t,w.high.to_numpy(),1)[0]
            sl=np.polyfit(t,w.low.to_numpy(),1)[0]
            a=float(z.atr.iloc[i]); first=float((w.high.iloc[:5]-w.low.iloc[:5]).mean())
            last=float((w.high.iloc[-5:]-w.low.iloc[-5:]).mean())
            contracting=last<first*.9
            if not np.isfinite(a) or a<=0: geometry.append('none')
            elif contracting and sh>0.025*a and sl>sh+0.02*a: geometry.append('rising_wedge')
            elif contracting and sl< -0.025*a and sh<sl-0.02*a: geometry.append('falling_wedge')
            elif contracting and sh< -0.03*a and sl>0.03*a: geometry.append('triangle')
            elif z.up.iloc[i-10] and c.iloc[i-10]>c.iloc[i-20] and abs(sh)<.08*a and abs(sl)<.08*a: geometry.append('bull_flag_proxy')
            elif z.down.iloc[i-10] and c.iloc[i-10]<c.iloc[i-20] and abs(sh)<.08*a and abs(sl)<.08*a: geometry.append('bear_flag_proxy')
            else: geometry.append('none')
        z['pattern']=geometry
        parts.append(z)
    return pd.concat(parts)


def candidates(z):
    """Signals known at the CLOSE of bar i. Fill at NEXT bar open, never same-bar close."""
    out=[]
    for day,g in z.groupby(z.index.date):
        n=len(g)
        if n<65:continue
        for i in range(35,n-2):
            r=g.iloc[i]; prev=g.iloc[i-1]; atr=r.atr
            if not np.isfinite(atr) or atr<=0:continue
            # 1) Pullback to EMA20 during preceding aligned trend, resume beyond prior high/low.
            # Pullback is already observable at prior candle; current candle confirms.
            for side,aligned in ((1,bool(prev.up)),(-1,bool(prev.down))):
                touched=(prev.low<=prev.ema20+0.20*atr if side==1 else prev.high>=prev.ema20-0.20*atr)
                resumed=(r.close>prev.high and r.close>r.ema9 if side==1 else r.close<prev.low and r.close<r.ema9)
                prior_move=side*(float(prev.close)-float(g.close.iloc[i-8]))
                if aligned and touched and resumed and prior_move>0.35*atr:
                    stop_ref=float(min(prev.low,g.low.iloc[i-5:i].min())) if side==1 else float(max(prev.high,g.high.iloc[i-5:i].max()))
                    out.append((day,i,'trend_pullback',side,stop_ref,r.pattern))
            # 2) Retest: breakout at k (within 2-8 bars), retest after k, confirmation NOW.
            # Frozen breakout level is the prior 12-bar high/low AT k.
            for side in (1,-1):
                for k in range(max(21,i-8),i-1):
                    b=g.iloc[k]; bp=g.iloc[k-1]
                    level=float(b.hi12 if side==1 else b.lo12)
                    if not np.isfinite(level):continue
                    first=(b.close>level+0.1*b.atr and bp.close<=level) if side==1 else (b.close<level-0.1*b.atr and bp.close>=level)
                    if not first:continue
                    mid=g.iloc[k+1:i]
                    if mid.empty:continue
                    touch=(mid.low<=level+0.20*atr).any() if side==1 else (mid.high>=level-0.20*atr).any()
                    holds=(mid.close>=level-0.25*atr).all() if side==1 else (mid.close<=level+0.25*atr).all()
                    confirms=(r.close>max(prev.high,level+0.1*atr)) if side==1 else (r.close<min(prev.low,level-0.1*atr))
                    if touch and holds and confirms:
                        stop_ref=float(min(mid.low.min(),level-0.5*atr)) if side==1 else float(max(mid.high.max(),level+0.5*atr))
                        out.append((day,i,'breakout_retest',side,stop_ref,r.pattern))
                        break
            # 3) Failed breakdown + reclaim: prior support break, reclaim on completed bar, confirmation.
            # Reclaim is bullish only, does not retroactively relabel original breakdown.
            for k in range(max(21,i-6),i-1):
                b=g.iloc[k]; level=float(b.lo12)
                if not np.isfinite(level) or not np.isfinite(b.atr):continue
                if b.close>=level-0.1*b.atr:continue
                if not (g.close.iloc[k+1:i]>level).any():continue
                if r.close>level+0.1*atr and r.close>prev.high:
                    stop_ref=float(min(g.low.iloc[k:i+1].min(),level-0.5*atr))
                    out.append((day,i,'failed_breakdown_reclaim',1,stop_ref,r.pattern))
                    break
    return out


def simulate(z, raw, rr=1.5, cost_bps=4., max_hold=30):
    """One position at a time per symbol, regardless of setup. Conservative same-bar stop priority.
    Next bar OPEN fill; stops/targets triggered by OHLC; end-of-day flat; no gap-fill optimism.
    """
    all_rows=[]
    for day,g in z.groupby(z.index.date):
        signals=[v for v in raw if v[0]==day]
        signals.sort(key=lambda a:(a[1],{'trend_pullback':0,'breakout_retest':1,'failed_breakdown_reclaim':2}[a[2]]))
        busy_until=-1
        for _,i,name,side,stop_ref,pattern in signals:
            if i<=busy_until or i+1>=len(g):continue
            entry=float(g.open.iloc[i+1]); atr=float(g.atr.iloc[i]);
            # Stop must be beyond fill; minimum 0.5 ATR risk, cap at 3 ATR to avoid pathological events.
            risk=max(side*(entry-stop_ref),0.5*atr)
            if not np.isfinite(risk) or risk>3*atr:continue
            stop=entry-side*risk; target=entry+side*rr*risk
            exit_i=min(len(g)-1,i+max_hold)
            outcome='timeout'; exit_price=float(g.close.iloc[exit_i]); ambig=False
            mfe=0.;mae=0.
            for j in range(i+1,exit_i+1):
                b=g.iloc[j]
                favorable=(float(b.high)-entry)*side if side==1 else (entry-float(b.low))
                adverse=(float(b.low)-entry)*side if side==1 else (entry-float(b.high))
                mfe=max(mfe,favorable);mae=min(mae,adverse)
                # Open beyond stop/target: execute at open, including adverse gap.
                op=float(b.open)
                if side*(op-stop)<=0:outcome='stop_gap';exit_price=op;exit_i=j;break
                if side*(op-target)>=0:outcome='target_gap';exit_price=op;exit_i=j;break
                hit_stop=(b.low<=stop if side==1 else b.high>=stop)
                hit_target=(b.high>=target if side==1 else b.low<=target)
                if hit_stop and hit_target:ambig=True
                if hit_stop:outcome='stop';exit_price=stop;exit_i=j;break
                if hit_target:outcome='target';exit_price=target;exit_i=j;break
            busy_until=exit_i
            gross=side*(exit_price/entry-1)*10000
            net=gross-cost_bps
            all_rows.append({'date':str(day),'time_et':str(g.index[i]),'setup':name,'side':side,
                'pattern':pattern,'pattern_present':pattern!='none','rr_target':rr,
                'signal_close':float(g.close.iloc[i]),'entry_time':str(g.index[i+1]),
                'entry':entry,'stop':stop,'target':target,'exit_time':str(g.index[exit_i]),
                'exit':exit_price,'exit_reason':outcome,'both_hit_same_bar':ambig,
                'gross_bps':gross,'net_bps':net,'net_R':net/(risk/entry*10000),
                'mfe_R':mfe/risk,'mae_R':mae/risk,'risk_dollars_per_share':risk})
    return pd.DataFrame(all_rows)


def metrics(trades):
    if trades.empty:return {'trades':0,'sessions':0,'mean_net_bps':np.nan,'mean_net_R':np.nan,'win_rate':np.nan,'target_first_rate':np.nan,'ambiguous':0}
    return {'trades':len(trades),'sessions':trades.date.nunique(),
        'mean_net_bps':trades.net_bps.mean(),'mean_net_R':trades.net_R.mean(),
        'win_rate':(trades.net_bps>0).mean(),
        'target_first_rate':trades.exit_reason.isin(['target','target_gap']).mean(),
        'ambiguous':int(trades.both_hit_same_bar.sum())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qqq');p.add_argument('--nvda');p.add_argument('--out',default='backtest_results')
    p.add_argument('--naive-tz',default=ET)
    p.add_argument('--cost-bps',type=float,default=4.)
    p.add_argument('--max-hold',type=int,default=30)
    args=p.parse_args()
    if not args.qqq and not args.nvda:p.error('Supply at least one OHLCV CSV using --qqq or --nvda')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for symbol,path in [('QQQ',args.qqq),('NVDA',args.nvda)]:
        if not path:continue
        x=load(path,args.naive_tz)
        z=features(x)
        signals=candidates(z)
        dates=sorted(set(z.index.date)); split=max(1,int(len(dates)*.7))
        if len(dates)<20:print(f'WARNING: {symbol}: only {len(dates)} sessions; results too small for generalization')
        split_date=dates[min(split,len(dates)-1)]
        # Parameters are fixed a priori; 70/30 is a chronological descriptive evaluation, not optimized walk-forward.
        for rr in (1.5,2.0):
            trades=simulate(z,signals,rr=rr,cost_bps=args.cost_bps,max_hold=args.max_hold)
            if trades.empty:continue
            trades['symbol']=symbol
            trades['split']=np.where(pd.to_datetime(trades.date).dt.date<split_date,'development','holdout')
            trades.to_csv(out/f'{symbol}_RR{rr:.1f}_trades.csv',index=False)
            for split_name,sub in [('development',trades[trades.split=='development']),('holdout',trades[trades.split=='holdout'])]:
                for setup in ['trend_pullback','breakout_retest','failed_breakdown_reclaim','ALL']:
                    ss=sub if setup=='ALL' else sub[sub.setup==setup]
                    summaries.append({'symbol':symbol,'rr':rr,'split':split_name,'setup':setup,'filter':'all',**metrics(ss)})
                    # Pattern filter evaluated as a conditional subset of SAME executed trades; not an independent strategy.
                    if setup!='ALL':
                        for flag in (True,False):
                            pp=ss[ss.pattern_present==flag]
                            summaries.append({'symbol':symbol,'rr':rr,'split':split_name,'setup':setup,
                                              'filter':'pattern_present' if flag else 'no_pattern',**metrics(pp)})
        print(f'{symbol}: {len(x)} candles, {len(dates)} sessions, {len(signals)} raw candidates; split {split_date}')
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'summary.csv',index=False)
    print(summary[summary['filter']=='all'].to_string(index=False))
    print('WARNING: Same-bar stop+target is assigned STOP. No bid/ask data; next-open fills and fixed costs are approximations.')
    print('Pattern tags are experimental geometry proxies; compare on matched samples before claiming incremental value.')

if __name__=='__main__':main()
