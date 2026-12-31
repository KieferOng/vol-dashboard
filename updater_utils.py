import os
import time
from datetime import timedelta

import pandas as pd
import yfinance as yf
from botocore.exceptions import ClientError

LOOKBACK_DAYS = 10   # business days re-checked for gaps on every run
MIN_COVERAGE = 0.8   # some tickers have no usable options on some days, so don't require 100%


def get_dates_to_update(output_dir, tickers):
    """Return (dates, forced): recent days not yet saved, or just TARGET_DATE if it is set."""
    override = os.getenv("TARGET_DATE")
    if override:
        return [pd.Timestamp(override).normalize()], True

    saved = pd.Series(dtype=int)
    for ticker in tickers:
        path = f"{output_dir}/{ticker.lower()}.csv"
        if os.path.exists(path):
            saved = saved.add(pd.read_csv(path, usecols=["date"])["date"].value_counts(), fill_value=0)

    last_day = pd.Timestamp.today().normalize() - pd.tseries.offsets.BDay(1)
    days = pd.bdate_range(end=last_day, periods=LOOKBACK_DAYS)
    needed = MIN_COVERAGE * len(tickers)
    return [d for d in days if saved.get(d.strftime("%Y-%m-%d"), 0) < needed], False


def _history(symbol, start, end):
    for attempt in range(4):
        try:
            df = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=False)
            if not df.empty:
                df.index = df.index.tz_localize(None).normalize()
                return df
        except Exception as e:
            print(f"{symbol}: price download attempt {attempt + 1} failed ({e})")
        time.sleep(2 * (attempt + 1))
    return None


def fetch_market_data(tickers, dates):
    """Return (closes, rates) covering dates. Closes are the prices actually traded that day."""
    start = (min(dates) - timedelta(days=7)).strftime("%Y-%m-%d")
    end = (pd.Timestamp.today().normalize() + timedelta(days=1)).strftime("%Y-%m-%d")

    closes = {}
    for ticker in tickers:
        df = _history(ticker, start, end)
        if df is None:
            print(f"::warning::No Yahoo prices for {ticker}; it is skipped in this run")
            continue
        close = df["Close"].copy()
        # Yahoo restates prices before a split, but strikes on those days were not restated
        splits = df["Stock Splits"]
        for day, factor in splits[splits > 0].items():
            close[close.index < day] *= factor
        closes[ticker] = close
    if len(closes) < MIN_COVERAGE * len(tickers):
        raise RuntimeError(f"Yahoo returned prices for only {len(closes)} of {len(tickers)} tickers")

    irx = _history("^IRX", start, end)
    rates = irx["Close"].dropna() / 100.0 if irx is not None else pd.Series(dtype=float)
    return pd.DataFrame(closes), rates


def rate_on(rates, date):
    known = rates[rates.index <= date]
    if known.empty:
        print("::warning::No ^IRX rate available, using 4.5%")
        return 0.045
    return float(known.iloc[-1])


def download_day(s3, bucket, date, dest, is_trading_day):
    """Download one day's options file. False if it doesn't exist; other errors fail the run."""
    date_str = date.strftime("%Y-%m-%d")
    key = f"us_options_opra/day_aggs_v1/{date.year}/{date.month:02d}/{date_str}.csv.gz"
    try:
        s3.download_file(bucket, key, dest)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] not in ("404", "NoSuchKey"):
            raise
    if is_trading_day:
        print(f"::warning::Options file for {date_str} is not available yet; later runs will retry it")
    else:
        print(f"{date_str} is not a trading day, skipping.")
    return False
