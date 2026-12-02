# QQQ / NVDA intraday strategy research — reproducible protocol

## Data status (2026-12-02)
No complete QQQ or NVDA 1-minute OHLCV candle CSV is mounted in this conversation. The December 2 exports are event-level summaries, not candles. The Library's `QQQ_orderflow_reconstructed_minutes.csv` includes minute, volume, delta, and close_trade but lacks open/high/low. It cannot establish whether a stop or target traded first. **No historical strategy win rate or profitability is reported.**

## Run
Requires Python 3.10+, pandas and numpy. Provide raw regular-session 1-minute candles with columns `timestamp,open,high,low,close,volume`. Timestamp denotes the START of each minute, with an explicit timezone offset preferred. Naive timestamps default to America/New_York; override using `--naive-tz UTC` if necessary.

```bash
pip install pandas numpy
python strategy_backtest.py --qqq QQQ_1min.csv --nvda NVDA_1min.csv --out backtest_results --cost-bps 4 --max-hold 30
python test_strategy_backtest.py
```

Outputs: `summary.csv`, and trade-level CSV for each symbol and reward:risk ratio. Both 1.5R and 2R are tested with **the same signal logic**, next-minute-open entry, and 30-minute maximum hold (or session close).

## Fixed rules (experimental; do not optimize after viewing holdout)

- **Trend + pullback**: prior completed bar aligned above/below VWAP and EMA9/EMA20 with EMA20 slope in the trend direction; prior bar approaches EMA20; latest completed candle closes beyond previous bar high/low with a positive prior directional move. Initial stop beyond prior swing or at least 0.5 prior ATR.
- **Breakout + retest**: completed close breaks the *then-frozen* prior 12-bar extreme by at least 0.1 prior ATR; subsequent bars touch/retest that level while maintaining price acceptance; confirmation closes beyond prior candle high/low. Stop beyond retest extreme.
- **Failed breakdown + reclaim**: completed close breaks below frozen 12-bar support by at least 0.1 ATR, later completed close reclaims the level, then confirmation closes beyond the previous candle high. Stop beyond the intervening low.
- **Classical patterns as added filter**: causal 20-bar geometric approximations of rising/falling wedges, triangle and flag-like consolidations. Pattern tags are NOT validated textbook definitions. Compare pattern-present vs no-pattern within the *same executed base setup*. This is descriptive conditioning, not proof of causal incremental benefit. For a more definitive comparison, use matched market-regime and time-of-day cohorts and separately freeze pattern definitions.

## Execution assumptions

- Signal at close of minute *i*, hypothetical fill at open of *i+1*. No same-bar fill assumption.
- Stops and targets are frozen at entry. If a candle reaches both stop and target, stop is assumed first (conservative). Opening gaps past stop/target execute at the next open.
- Exit at first stop, target, or 30-minute maximum holding time / end of available session.
- Fixed 4 bps round-trip cost (configurable); this is a sensitivity assumption, not measured bid/ask spreads. No leverage, borrowing cost, market impact, short-sale availability, or order routing constraints modeled.
- At most one position open per symbol; overlapping candidates suppressed. The order of setup priority is frozen: pullback, retest, reclaim.
- Market data with missing minute bars may misrepresent elapsed holding time. Verify source coverage and trading halts before interpreting results.
- OHLC MFE/MAE is an upper/lower envelope, not a realized fill. Target-before-stop rate includes both target and favorable gap events.

## Out-of-sample evaluation

- Sort by session date and split chronologically: first 70% development, last 30% holdout. Parameters are fixed in this script; the holdout is *not* used to fit or select them.
- Report number of sessions, trade count, win rate, target-first rate, mean net bps, mean net R, and ambiguous same-bar touches for each setup and 1.5R/2R target.
- Compare results across QQQ and NVDA separately. A strategy needs many independent sessions and a second untouched date range before any confidence claim. A single 70/30 split is **not repeated walk-forward validation**.
- The current simulator uses a single active position across strategies per symbol. For strict incremental comparisons, run each setup in isolation as well; otherwise earlier setups may suppress later candidates.
- Multiple tests and overlapping hypotheses raise false-discovery risk. Use session-block bootstrap uncertainty intervals and a fresh future evaluation period before promoting any filter to live use.

## Limitations and data requested

1. QQQ and NVDA full regular-session 1-minute OHLCV for at least 60–120 trading days, with explicit ET/UTC timestamps, corporate-action adjustments and consistent SIP/IEX feed.
2. Prefer bid/ask or trades/quotes for realistic fill and stop/target ordering. Minute OHLC cannot resolve a candle that touches both levels.
3. Data-quality checks for missing bars, halts, splits, early closes and exchange holidays.
4. Optional historical book-pattern labels with detection timestamps to test *actual* classical formations rather than these experimental geometric proxies.

**Do not treat this program's synthetic tests as trading-performance evidence.**
