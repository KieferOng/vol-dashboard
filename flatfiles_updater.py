import os
import gc
import boto3
import pandas as pd
import numpy as np
from botocore.config import Config
from scipy.stats import norm
from scipy.optimize import brentq
import warnings

from updater_utils import get_dates_to_update, fetch_market_data, rate_on, download_day

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

warnings.simplefilter(action='ignore')

S3_ID = os.getenv("MASSIVE_S3_ID")
S3_KEY = os.getenv("MASSIVE_S3_KEY")
S3_ENDPOINT = os.getenv("MASSIVE_S3_ENDPOINT")
S3_BUCKET = os.getenv("MASSIVE_S3_BUCKET")

OUTPUT_DIR = "massive_historical_options_data"
TEMP_FILE = "temp_opra_daily.csv.gz"

ETF_UNIVERSE = {
    "INDICES": ["SPY", "QQQ", "DIA", "IWM", "EFA", "VGK", "INDA", "FXI", "EWJ", "EWY", "EWZ", "EEM", "EWW"],
    "BONDS": ["IEF", "TLT", "LQD", "HYG"],
    "COMMODITIES": ["USO", "XOM", "GLD", "SLV", "FCX", "URA", "UNG", "ADM", "MOS", "GDX", "SIL"],
    "CYCLICALS": ["XLE", "XOP", "ITB", "XLF", "KRE", "XLI", "XLB", "XME", "XRT", "XLY", "XHB"],
    "TECH_INNOVATION": ["XLK", "SMH", "ARKK", "IBB", "ARKG"],
    "DEFENSIVES": ["XLU", "XLV", "XLP", "VNQ", "XLRE", "ITA"]
}
ALL_TICKERS = [ticker for sublist in ETF_UNIVERSE.values() for ticker in sublist]

class OptionsMath:
    @staticmethod
    def iv_solver(price, S, K, T, r, opt_type='call'):
        intrinsic = max(0.0, S - K) if opt_type == 'call' else max(0.0, K - S)
        if price <= intrinsic or T <= 0: return None 
        def diff(sigma):
            d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            if opt_type == 'call':
                v = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            else:
                v = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            return v - price
        try:
            return brentq(diff, 1e-4, 5.0)
        except Exception:
            return None

    @staticmethod
    def black_scholes_delta(S, K, T, r, sigma, opt_type='call'):
        if T <= 0.0001 or sigma <= 0.0001 or S <= 0: return 0.0
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        return norm.cdf(d1) if opt_type == 'call' else norm.cdf(d1) - 1.0

def run_daily_updater():
    print("Initializing Daily OPRA Updater...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dates, forced = get_dates_to_update(OUTPUT_DIR, ALL_TICKERS)
    if not dates:
        print("All recent trading days are already saved.")
        return
    print(f"Days to fill: {', '.join(d.strftime('%Y-%m-%d') for d in dates)}")

    session = boto3.Session(aws_access_key_id=S3_ID, aws_secret_access_key=S3_KEY)
    s3 = session.client('s3', endpoint_url=S3_ENDPOINT, config=Config(signature_version='s3v4'))
    spot_df, rates = fetch_market_data(ALL_TICKERS, dates)

    for target_date in dates:
        if download_day(s3, S3_BUCKET, target_date, TEMP_FILE, target_date in spot_df.index):
            try:
                update_day(target_date, spot_df, rate_on(rates, target_date), forced)
            finally:
                if os.path.exists(TEMP_FILE): os.remove(TEMP_FILE)

def update_day(target_date, spot_df, rfr, forced):
    date_str = target_date.strftime('%Y-%m-%d')
    if target_date not in spot_df.index:
        print(f"::warning::No Yahoo closes for {date_str} yet; later runs will retry it")
        return

    filtered_chunks = []
    for chunk in pd.read_csv(TEMP_FILE, chunksize=250000, compression='gzip'):
        chunk['underlying'] = chunk['ticker'].str.replace('O:', '', regex=False).str[:-15].str.strip()
        valid_universe = chunk[chunk['underlying'].isin(ALL_TICKERS)].copy()
        
        if not valid_universe.empty:
            s = valid_universe['ticker'].str.replace('O:', '', regex=False)
            valid_universe['expiry'] = pd.to_datetime(s.str[-15:-9], format='%y%m%d')
            valid_universe['type'] = s.str[-9].str.lower().map({'c': 'call', 'p': 'put'})
            valid_universe['strike'] = s.str[-8:].astype(float) / 1000.0
            filtered_chunks.append(valid_universe)

    if not filtered_chunks:
        print("No relevant ETF data found.")
        return

    daily_df = pd.concat(filtered_chunks, ignore_index=True)
    daily_df['dte'] = (daily_df['expiry'] - target_date).dt.days
    daily_df = daily_df[(daily_df['dte'] >= 15) & (daily_df['dte'] <= 45)]

    saved_count = 0
    
    for ticker in ALL_TICKERS:
        filename = f"{OUTPUT_DIR}/{ticker.lower()}.csv"
        existing_df = pd.read_csv(filename) if os.path.exists(filename) else pd.DataFrame()
        if not forced and not existing_df.empty and date_str in existing_df['date'].values: continue

        if ticker not in spot_df.columns: continue
        spot = float(spot_df.loc[target_date, ticker])
        if pd.isna(spot) or spot <= 0: continue
        
        t_df = daily_df[daily_df['underlying'] == ticker].copy()
        if t_df.empty: continue
        
        t_df = t_df[t_df['close'] > 0]
        vols = []
        
        for _, row in t_df.iterrows():
            iv = OptionsMath.iv_solver(row['close'], spot, row['strike'], row['dte']/365.0, rfr, row['type'])
            if iv and 0.01 < iv < 1.20:
                delta = OptionsMath.black_scholes_delta(spot, row['strike'], row['dte']/365.0, rfr, iv, row['type'])
                vols.append({'type': row['type'], 'delta': delta, 'iv': iv})
        
        if not vols: continue
        v_df = pd.DataFrame(vols)
        
        def get_closest_iv(target_delta, opt_type):
            f = v_df[v_df['type'] == opt_type]
            if f.empty: return None
            return f.iloc[(f['delta'] - target_delta).abs().argmin()]['iv']

        atm_iv = get_closest_iv(0.50, 'call')
        put_iv = get_closest_iv(-0.25, 'put')
        call_iv = get_closest_iv(0.25, 'call')
        
        if not atm_iv: continue
        
        skew = round((put_iv - call_iv) * 100, 2) if (put_iv and call_iv) else pd.NA
        new_row = pd.DataFrame([{
            "date": date_str,
            "Ticker": ticker,
            "IV30": round(atm_iv * 100, 2),
            "Skew_1M_25D": skew
        }])
        
        combined = pd.concat([existing_df, new_row], ignore_index=True)
        combined = combined.drop_duplicates(subset=['date'], keep='last').sort_values('date').tail(45)
        combined.to_csv(filename, index=False)
        saved_count += 1

    print(f"✅ Daily Update Complete. Updated {saved_count} tickers.")

if __name__ == "__main__":
    run_daily_updater()
