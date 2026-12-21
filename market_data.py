"""
دریافت داده‌ی قیمت (نوبیتکس با fallback به Yahoo Finance) — مشترک بین اپ و موتور فرمول‌یاب.
"""
from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import pandas as pd
import requests

NOBITEX_URL = "https://apiv2.nobitex.ir/market/udf/history"

# کلید تایم‌فریم → (resolution نوبیتکس, ثانیه در هر کندل)
RESOLUTION_SECONDS = {
    "1": 60, "5": 300, "15": 900, "30": 1800, "60": 3600,
    "240": 14400, "D": 86400, "W": 604800,
}
# اگر نوبیتکس رزولوشن را پشتیبانی نکرد، از رزولوشن کوچک‌تر ساخته می‌شود
RESAMPLE_FALLBACK = {"240": ("60", "4h"), "W": ("D", "7D")}
# رزولوشن → اینتروال yfinance و حداکثر روز مجاز
YF_INTERVAL = {
    "1": ("1m", 7), "5": ("5m", 59), "15": ("15m", 59), "30": ("30m", 59),
    "60": ("1h", 729), "240": ("1h", 729), "D": ("1d", 5000), "W": ("1wk", 5000),
}
OHLCV = ["open", "high", "low", "close", "volume"]


def _drop_incomplete(df: pd.DataFrame, bar_seconds: int) -> pd.DataFrame:
    """کندلی که هنوز بسته نشده حذف می‌شود (در غیر این صورت نتیجه ناپایدار است)."""
    if df.empty:
        return df
    last_open = df.index[-1].timestamp()
    if last_open + bar_seconds > time.time():
        return df.iloc[:-1]
    return df


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = df.resample(rule).agg({"open": "first", "high": "max", "low": "min",
                                 "close": "last", "volume": "sum"})
    return out.dropna(subset=["open", "close"])


def _fetch_nobitex_raw(symbol: str, resolution: str, days: int,
                       max_pages: int = 30) -> Optional[pd.DataFrame]:
    end_ts = int(time.time())
    start_ts = end_ts - days * 86400
    cur_to = end_ts
    frames = []
    for _ in range(max_pages):
        params = {"symbol": symbol, "resolution": resolution, "from": start_ts, "to": cur_to}
        try:
            r = requests.get(NOBITEX_URL, params=params,
                             headers={"User-Agent": "CryptoBacktester/3.0"}, timeout=15)
            if r.status_code != 200:
                break
            data = r.json()
        except (requests.RequestException, ValueError):
            break
        if data.get("s") != "ok" or not data.get("t"):
            break
        t = data["t"]
        frames.append(pd.DataFrame({
            "open": data["o"], "high": data["h"], "low": data["l"], "close": data["c"],
            "volume": data.get("v", [0] * len(t)),
        }, index=pd.to_datetime(t, unit="s")).astype(float))
        oldest = min(t)
        # صفحه‌ی بعد فقط وقتی لازم است که هنوز به ابتدای بازه نرسیده باشیم
        if oldest <= start_ts + RESOLUTION_SECONDS.get(resolution, 60):
            break
        if oldest - 1 >= cur_to:   # پیشرفتی نداشتیم؛ از حلقه‌ی بی‌نهایت جلوگیری می‌کنیم
            break
        cur_to = oldest - 1
        time.sleep(0.2)
    if not frames:
        return None
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df[OHLCV]


def _fetch_yfinance(coin: str, resolution: str, days: int) -> Optional[pd.DataFrame]:
    try:
        import yfinance as yf
    except ImportError:
        return None
    interval, max_days = YF_INTERVAL.get(resolution, ("1d", 5000))
    days = min(days, max_days)
    end = pd.Timestamp.now("UTC").tz_localize(None)
    start = end - pd.Timedelta(days=days)
    try:
        df = yf.Ticker(f"{coin}-USD").history(start=start.date().isoformat(), interval=interval)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low",
                            "Close": "close", "Volume": "volume"})[OHLCV].dropna()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    if resolution == "240":
        df = _resample(df, "4h")
    return df


_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()
CACHE_TTL = 300  # ثانیه


def fetch_ohlc(coin: str, resolution: str = "D", days: int = 365,
               source: str = "nobitex", use_cache: bool = True) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """کش ۵ دقیقه‌ای روی نتیجه (برای جستجوهای تکراری فرمول‌یاب)."""
    key = (coin, str(resolution), int(days), source)
    now = time.time()
    if use_cache:
        with _CACHE_LOCK:
            hit = _CACHE.get(key)
        if hit and now - hit[0] < CACHE_TTL:
            return hit[1].copy(), hit[2]
    df, src = _fetch_ohlc_uncached(coin, resolution, days, source)
    if use_cache and df is not None:
        with _CACHE_LOCK:
            if len(_CACHE) > 60:
                _CACHE.clear()
            _CACHE[key] = (now, df, src)
        return df.copy(), src
    return df, src


def _fetch_ohlc_uncached(coin: str, resolution: str = "D", days: int = 365,
                         source: str = "nobitex") -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    خروجی: (DataFrame با ستون‌های OHLCV و ایندکس زمانی UTC بدون tz, نام منبع) یا (None, None)
    source: "nobitex" (با fallback خودکار) یا "fallback" (مستقیم Yahoo)
    """
    resolution = str(resolution)
    bar_sec = RESOLUTION_SECONDS.get(resolution, 86400)
    symbol = f"{coin}USDT"

    if source == "nobitex":
        df = _fetch_nobitex_raw(symbol, resolution, days)
        if (df is None or len(df) < 40) and resolution in RESAMPLE_FALLBACK:
            base_res, rule = RESAMPLE_FALLBACK[resolution]
            base = _fetch_nobitex_raw(symbol, base_res, days)
            if base is not None and len(base) > 0:
                df = _resample(base, rule)
        if df is not None and len(df) >= 40:
            return _drop_incomplete(df, bar_sec), "nobitex"

    df = _fetch_yfinance(coin, resolution, days)
    if df is not None and len(df) >= 40:
        return _drop_incomplete(df, bar_sec), "yahoo"
    return None, None
