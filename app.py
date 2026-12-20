"""
Crypto Backtester Pro - نسخه کامل برای کاربران ایرانی
منبع داده: نوبیتکس (Nobitex) + fallback
سرمایه اولیه پیش‌فرض: ۲۰ دلار
۱۰ ارز دیجیتال محبوب
+ تاریخچه بک‌تست + ارسال به تلگرام
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from datetime import datetime, timedelta
import time
import json
import os
import warnings
warnings.filterwarnings("ignore")

# ==================== تنظیمات صفحه ====================
st.set_page_config(
    page_title="بک‌تستر ارز دیجیتال | نوبیتکس",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== استایل سفارشی ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Vazirmatn', sans-serif !important;
    }

    .stApp {
        background: linear-gradient(165deg, #0b0a1a 0%, #12122a 35%, #0f1c2e 70%, #0a1628 100%);
    }

    /* انیمیشن‌ها */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 8px rgba(0,212,255,0.25); }
        50% { box-shadow: 0 0 22px rgba(0,212,255,0.55); }
    }
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes spin {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    @keyframes shimmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }
    @keyframes blink {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.45; }
    }

    /* هدر */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d4ff, #7b2cbf, #ff6bcb, #00d4ff);
        background-size: 300% 100%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
        letter-spacing: -0.5px;
        animation: gradientShift 6s ease infinite, fadeInUp 0.6s ease;
    }

    /* تب‌ها */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(255,255,255,0.04);
        padding: 7px;
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,0.06);
        animation: fadeInUp 0.5s ease;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 10px;
        padding: 10px 18px;
        color: #9aa;
        font-weight: 600;
        transition: all 0.25s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #fff;
        background: rgba(255,255,255,0.06);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00d4ff22, #7b2cbf44) !important;
        color: #fff !important;
        box-shadow: 0 0 14px rgba(0,212,255,0.2);
    }

    /* متریک‌ها */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(255,255,255,0.05), rgba(255,255,255,0.02));
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        animation: fadeInUp 0.45s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 28px rgba(0,212,255,0.12);
    }
    div[data-testid="stMetric"] label {
        color: #9ab !important;
    }

    /* دکمه‌ها */
    .stButton > button {
        border-radius: 12px !important;
        font-weight: 700 !important;
        border: none !important;
        transition: all 0.22s ease !important;
        letter-spacing: 0.2px;
    }
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #00c6ff, #7b2cbf) !important;
        background-size: 200% 100% !important;
        color: white !important;
        box-shadow: 0 4px 18px rgba(0,198,255,0.3);
        animation: pulseGlow 2.8s ease-in-out infinite;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 22px rgba(0,212,255,0.4) !important;
    }
    .stButton > button[kind="secondary"] {
        background: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        color: #ddd !important;
    }

    /* سایدبار */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0b20, #12102a);
        border-left: 1px solid rgba(255,255,255,0.06);
    }

    /* جداکننده‌ها */
    hr, [data-testid="stDivider"] {
        border-color: rgba(255,255,255,0.08) !important;
        margin: 1.2rem 0 !important;
    }

    /* آلرت‌ها */
    .stAlert {
        border-radius: 12px !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        animation: fadeInUp 0.4s ease;
    }

    /* جدول‌ها */
    .stDataFrame {
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.07);
        animation: fadeInUp 0.5s ease;
    }

    /* نوار پیشرفت */
    .stProgress > div > div {
        background: linear-gradient(90deg, #00d4ff, #7b2cbf, #ff6bcb, #00d4ff) !important;
        background-size: 300% 100% !important;
        border-radius: 8px;
        animation: gradientShift 2.5s linear infinite;
    }
    .stProgress > div {
        background: rgba(255,255,255,0.08) !important;
        border-radius: 8px;
        height: 14px !important;
    }

    /* کارت وضعیت موتور */
    .engine-status-card {
        background: linear-gradient(145deg, rgba(0,212,255,0.08), rgba(123,44,191,0.08));
        border: 1px solid rgba(0,212,255,0.22);
        border-radius: 16px;
        padding: 18px 20px;
        margin: 12px 0 18px 0;
        box-shadow: 0 4px 24px rgba(0,0,0,0.25);
        animation: fadeInUp 0.4s ease, pulseGlow 3s ease-in-out infinite;
    }
    .engine-status-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #00d4ff;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .engine-status-detail {
        font-size: 0.94rem;
        color: #cde;
        line-height: 1.85;
    }
    .engine-eta {
        display: inline-block;
        background: rgba(0,212,255,0.15);
        color: #7eefff;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 8px;
    }
    .engine-badge {
        display: inline-block;
        background: rgba(123,44,191,0.25);
        color: #e0b0ff;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0 3px;
    }
    .spinner-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #00d4ff;
        animation: blink 1s ease-in-out infinite;
        margin-left: 6px;
    }
    .tech-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6px 16px;
        margin-top: 8px;
    }
    .tech-item {
        font-size: 0.88rem;
        color: #bcd;
    }
    .tech-item b {
        color: #fff;
    }
</style>
""", unsafe_allow_html=True)

# ==================== ثابت‌ها ====================
HISTORY_FILE = "backtest_history.json"

COINS = {
    "BTC": "BTCUSDT", "ETH": "ETHUSDT", "BNB": "BNBUSDT",
    "SOL": "SOLUSDT", "XRP": "XRPUSDT", "ADA": "ADAUSDT",
    "DOGE": "DOGEUSDT", "TRX": "TRXUSDT", "LINK": "LINKUSDT", "AVAX": "AVAXUSDT"
}

NOBITEX_SYMBOLS = COINS.copy()

RESOLUTIONS = {
    "۱ دقیقه": "1", "۵ دقیقه": "5", "۱۵ دقیقه": "15", "۳۰ دقیقه": "30",
    "۱ ساعته": "60", "۴ ساعته": "240", "روزانه": "D", "هفتگی": "W"
}

# ==================== تاریخچه بک‌تست ====================
def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return []
    return []


def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2, default=str)


def add_to_history(record: dict):
    history = load_history()
    history.insert(0, record)  # جدیدترین اول
    # فقط ۲۰۰ تای آخر نگه دار
    history = history[:200]
    save_history(history)
    return history


# ==================== ارسال به تلگرام ====================
def send_telegram(bot_token: str, chat_id: str, message: str) -> bool:
    """ارسال پیام به ربات تلگرام"""
    if not bot_token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        return resp.status_code == 200
    except Exception as e:
        st.warning(f"خطا در ارسال تلگرام: {e}")
        return False


def format_telegram_message(record: dict) -> str:
    """ساخت پیام زیبا برای تلگرام"""
    s = record.get("stats", {})
    pf = s.get("profit_factor", 0)
    pf_str = f"{pf:.2f}" if pf != float("inf") else "∞"

    msg = f"""
🚀 <b>نتیجه بک‌تست جدید</b>

📅 <b>تاریخ:</b> {record.get('timestamp', '-')}
🪙 <b>ارز:</b> {record.get('coin', '-')}
⏱ <b>تایم‌فریم:</b> {record.get('timeframe', '-')}
📊 <b>استراتژی:</b> {record.get('strategy', '-')}
📆 <b>بازه:</b> {record.get('days', '-')} روز

💰 <b>سرمایه اولیه:</b> ${s.get('initial_capital', 0):.2f}
💵 <b>سرمایه نهایی:</b> ${s.get('final_capital', 0):.2f}
📈 <b>بازدهی:</b> <b>{s.get('total_return_pct', 0):+.2f}%</b>
📉 <b>حداکثر افت:</b> {s.get('max_drawdown_pct', 0):.2f}%
🎯 <b>نرخ برد:</b> {s.get('winrate', 0):.1f}%
🔢 <b>تعداد ترید:</b> {int(s.get('total_trades', 0))}
⚖️ <b>Profit Factor:</b> {pf_str}
📐 <b>Sharpe:</b> {s.get('sharpe', 0):.2f}

⚙️ <b>تنظیمات:</b>
• SMA: {record.get('params', {}).get('sma_fast', '-')} / {record.get('params', {}).get('sma_slow', '-')}
• EMA: {record.get('params', {}).get('ema_fast', '-')} / {record.get('params', {}).get('ema_slow', '-')}
• RSI: {record.get('params', {}).get('rsi_period', '-')} (OS:{record.get('params', {}).get('rsi_oversold', '-')} OB:{record.get('params', {}).get('rsi_overbought', '-')})
• کارمزد: {record.get('fee_pct', 0):.2f}%
• سایز پوزیشن: {record.get('position_size', 100)}%
• استاپ‌لاس: {record.get('stop_loss', 'غیرفعال')}
• تیک‌پرافیت: {record.get('take_profit', 'غیرفعال')}
"""
    return msg.strip()


# ==================== توابع دریافت داده ====================
@st.cache_data(ttl=300, show_spinner=False)
def fetch_nobitex_ohlc(symbol: str, resolution: str, days: int = 365):
    base_url = "https://apiv2.nobitex.ir/market/udf/history"
    end_ts = int(time.time())
    start_ts = end_ts - (days * 86400)
    all_data = {"t": [], "o": [], "h": [], "l": [], "c": [], "v": []}
    current_to = end_ts
    max_pages = 20

    for _ in range(max_pages):
        params = {"symbol": symbol, "resolution": resolution, "from": start_ts, "to": current_to}
        try:
            headers = {"User-Agent": "CryptoBacktester/2.0"}
            resp = requests.get(base_url, params=params, headers=headers, timeout=15)
            if resp.status_code != 200:
                break
            data = resp.json()
            if data.get("s") != "ok" or not data.get("t"):
                break
            for key in ["t", "o", "h", "l", "c", "v"]:
                if key in data:
                    all_data[key] = data[key] + all_data[key]
            if len(data.get("t", [])) < 500:
                break
            current_to = min(data["t"]) - 1
            if current_to <= start_ts:
                break
            time.sleep(0.3)
        except Exception:
            break

    if not all_data["t"]:
        return None

    df = pd.DataFrame({
        "timestamp": all_data["t"],
        "open": [float(x) for x in all_data["o"]],
        "high": [float(x) for x in all_data["h"]],
        "low": [float(x) for x in all_data["l"]],
        "close": [float(x) for x in all_data["c"]],
        "volume": [float(x) for x in all_data.get("v", [0]*len(all_data["t"]))]
    })
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("datetime").reset_index(drop=True)
    df = df.set_index("datetime")
    return df[["open", "high", "low", "close", "volume"]]


@st.cache_data(ttl=600, show_spinner=False)
def fetch_fallback_data(symbol: str, days: int = 365):
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol.replace("USDT", "-USD"))
        df = ticker.history(period=f"{days}d", interval="1d")
        if df.empty:
            return None
        df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
        return df[["open", "high", "low", "close", "volume"]]
    except:
        return None


def get_data(coin: str, resolution: str, days: int, source: str = "nobitex"):
    symbol = NOBITEX_SYMBOLS.get(coin, coin + "USDT")
    if source == "nobitex":
        df = fetch_nobitex_ohlc(symbol, resolution, days)
        if df is not None and len(df) > 10:
            return df, "نوبیتکس"
    df = fetch_fallback_data(symbol, days)
    if df is not None:
        return df, "Fallback (Yahoo)"
    return None, None


# ==================== اندیکاتورها ====================
def add_indicators(df: pd.DataFrame, params: dict):
    df = df.copy()
    if params.get("sma_fast"):
        df["SMA_Fast"] = df["close"].rolling(params["sma_fast"]).mean()
    if params.get("sma_slow"):
        df["SMA_Slow"] = df["close"].rolling(params["sma_slow"]).mean()
    if params.get("ema_fast"):
        df["EMA_Fast"] = df["close"].ewm(span=params["ema_fast"], adjust=False).mean()
    if params.get("ema_slow"):
        df["EMA_Slow"] = df["close"].ewm(span=params["ema_slow"], adjust=False).mean()

    if params.get("rsi_period"):
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0).rolling(params["rsi_period"]).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(params["rsi_period"]).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))

    if params.get("macd_fast") and params.get("macd_slow"):
        ema_f = df["close"].ewm(span=params["macd_fast"], adjust=False).mean()
        ema_s = df["close"].ewm(span=params["macd_slow"], adjust=False).mean()
        df["MACD"] = ema_f - ema_s
        df["MACD_Signal"] = df["MACD"].ewm(span=params.get("macd_signal", 9), adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    if params.get("bb_period"):
        mid = df["close"].rolling(params["bb_period"]).mean()
        std = df["close"].rolling(params["bb_period"]).std()
        df["BB_Mid"] = mid
        df["BB_Upper"] = mid + params.get("bb_std", 2) * std
        df["BB_Lower"] = mid - params.get("bb_std", 2) * std

    if params.get("atr_period"):
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close = (df["low"] - df["close"].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["ATR"] = tr.rolling(params["atr_period"]).mean()

    if params.get("stoch_k"):
        low_min = df["low"].rolling(params["stoch_k"]).min()
        high_max = df["high"].rolling(params["stoch_k"]).max()
        df["Stoch_K"] = 100 * (df["close"] - low_min) / (high_max - low_min)
        df["Stoch_D"] = df["Stoch_K"].rolling(params.get("stoch_d", 3)).mean()

    if params.get("vol_ma"):
        df["Vol_MA"] = df["volume"].rolling(params["vol_ma"]).mean()
    return df


# ==================== موتور بک‌تست ====================
def run_backtest(df: pd.DataFrame, strategy: str, params: dict,
                 initial_capital: float = 20.0, fee: float = 0.002,
                 position_size_pct: float = 100.0, stop_loss: float = None,
                 take_profit: float = None):
    capital = initial_capital
    position = 0.0
    entry_price = 0.0
    trades = []
    equity = []
    df = df.dropna().copy()

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i-1]
        price = row["close"]
        date = df.index[i]
        signal = 0

        if strategy == "SMA Crossover":
            if prev["SMA_Fast"] <= prev["SMA_Slow"] and row["SMA_Fast"] > row["SMA_Slow"]:
                signal = 1
            elif prev["SMA_Fast"] >= prev["SMA_Slow"] and row["SMA_Fast"] < row["SMA_Slow"]:
                signal = -1
        elif strategy == "EMA Crossover":
            if prev["EMA_Fast"] <= prev["EMA_Slow"] and row["EMA_Fast"] > row["EMA_Slow"]:
                signal = 1
            elif prev["EMA_Fast"] >= prev["EMA_Slow"] and row["EMA_Fast"] < row["EMA_Slow"]:
                signal = -1
        elif strategy == "RSI":
            rsi_low = params.get("rsi_oversold", 30)
            rsi_high = params.get("rsi_overbought", 70)
            if prev["RSI"] < rsi_low and row["RSI"] >= rsi_low:
                signal = 1
            elif prev["RSI"] > rsi_high and row["RSI"] <= rsi_high:
                signal = -1
        elif strategy == "MACD":
            if prev["MACD"] <= prev["MACD_Signal"] and row["MACD"] > row["MACD_Signal"]:
                signal = 1
            elif prev["MACD"] >= prev["MACD_Signal"] and row["MACD"] < row["MACD_Signal"]:
                signal = -1
        elif strategy == "Bollinger":
            if prev["close"] > prev["BB_Lower"] and row["close"] <= row["BB_Lower"]:
                signal = 1
            elif prev["close"] < prev["BB_Upper"] and row["close"] >= row["BB_Upper"]:
                signal = -1
        elif strategy == "RSI + EMA":
            if row["EMA_Fast"] > row["EMA_Slow"] and prev["RSI"] < params.get("rsi_oversold", 35) and row["RSI"] >= params.get("rsi_oversold", 35):
                signal = 1
            elif row["EMA_Fast"] < row["EMA_Slow"] and prev["RSI"] > params.get("rsi_overbought", 65) and row["RSI"] <= params.get("rsi_overbought", 65):
                signal = -1

        if params.get("use_vol_filter") and "Vol_MA" in row:
            if row["volume"] < row["Vol_MA"] * params.get("vol_mult", 1.0):
                signal = 0

        if position > 0:
            pnl_pct = (price - entry_price) / entry_price
            if stop_loss and pnl_pct <= -stop_loss / 100:
                signal = -1
            if take_profit and pnl_pct >= take_profit / 100:
                signal = -1

        if signal == 1 and position == 0:
            size = capital * (position_size_pct / 100)
            cost = size * (1 + fee)
            if cost <= capital:
                position = size / price
                capital -= cost
                entry_price = price
                trades.append({"date": str(date), "type": "BUY", "price": price, "size": position, "capital": capital, "pnl": 0})

        elif signal == -1 and position > 0:
            proceeds = position * price * (1 - fee)
            pnl = proceeds - (position * entry_price)
            capital += proceeds
            trades.append({"date": str(date), "type": "SELL", "price": price, "size": position, "capital": capital, "pnl": pnl})
            position = 0
            entry_price = 0

        current_equity = capital + (position * price if position > 0 else 0)
        equity.append({"date": date, "equity": current_equity})

    if position > 0:
        price = df.iloc[-1]["close"]
        proceeds = position * price * (1 - fee)
        pnl = proceeds - (position * entry_price)
        capital += proceeds
        trades.append({"date": str(df.index[-1]), "type": "SELL (EOD)", "price": price, "size": position, "capital": capital, "pnl": pnl})
        equity.append({"date": df.index[-1], "equity": capital})

    equity_df = pd.DataFrame(equity).set_index("date")
    trades_df = pd.DataFrame(trades)
    stats = calculate_stats(equity_df, trades_df, initial_capital)
    return equity_df, trades_df, stats


def calculate_stats(equity_df, trades_df, initial_capital):
    if equity_df.empty:
        return {}
    final = equity_df["equity"].iloc[-1]
    total_return = (final - initial_capital) / initial_capital * 100
    peak = equity_df["equity"].cummax()
    dd = (equity_df["equity"] - peak) / peak * 100
    max_dd = dd.min()

    if not trades_df.empty and "pnl" in trades_df.columns:
        sells = trades_df[trades_df["type"].str.contains("SELL")]
        wins = sells[sells["pnl"] > 0]
        losses = sells[sells["pnl"] <= 0]
        winrate = len(wins) / len(sells) * 100 if len(sells) > 0 else 0
        avg_win = wins["pnl"].mean() if len(wins) > 0 else 0
        avg_loss = losses["pnl"].mean() if len(losses) > 0 else 0
        profit_factor = abs(wins["pnl"].sum() / losses["pnl"].sum()) if len(losses) > 0 and losses["pnl"].sum() != 0 else float("inf")
        total_trades = len(sells)
    else:
        winrate = avg_win = avg_loss = profit_factor = total_trades = 0

    returns = equity_df["equity"].pct_change().dropna()
    sharpe = (returns.mean() / returns.std() * np.sqrt(365)) if returns.std() > 0 else 0

    return {
        "initial_capital": initial_capital,
        "final_capital": round(final, 4),
        "total_return_pct": round(total_return, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "winrate": round(winrate, 1),
        "total_trades": int(total_trades),
        "avg_win": round(avg_win, 4),
        "avg_loss": round(avg_loss, 4),
        "profit_factor": profit_factor if profit_factor == float("inf") else round(profit_factor, 2),
        "sharpe": round(sharpe, 2)
    }


# ==================== رابط کاربری اصلی ====================
def main():
    st.markdown('<p class="main-header">📈 بک‌تستر حرفه‌ای ارز دیجیتال</p>', unsafe_allow_html=True)
    st.caption("منبع داده: نوبیتکس | سرمایه اولیه پیش‌فرض: ۲۰ دلار | تاریخچه + تلگرام")

    # ---------- سایدبار ----------
    with st.sidebar:
        st.header("⚙️ تنظیمات کلی")
        coin = st.selectbox("ارز دیجیتال", list(COINS.keys()), index=0)
        resolution_label = st.selectbox("تایم‌فریم", list(RESOLUTIONS.keys()), index=6)
        resolution = RESOLUTIONS[resolution_label]
        days = st.slider("بازه زمانی (روز)", 30, 1000, 365)
        source = st.radio("منبع داده", ["nobitex", "fallback"], index=0)

        st.divider()
        st.subheader("💰 مدیریت سرمایه")
        initial_capital = st.number_input("سرمایه اولیه (دلار)", min_value=1.0, value=20.0, step=1.0)
        position_size = st.slider("درصد سرمایه در هر ترید", 10, 100, 100)
        fee = st.number_input("کارمزد (درصد)", min_value=0.0, value=0.25, step=0.05) / 100

        st.divider()
        st.subheader("🛡️ مدیریت ریسک")
        use_sl = st.checkbox("استاپ لاس", value=True)
        stop_loss = st.number_input("استاپ لاس (%)", 0.5, 20.0, 3.0) if use_sl else None
        use_tp = st.checkbox("تیک پرافیت", value=False)
        take_profit = st.number_input("تیک پرافیت (%)", 1.0, 50.0, 6.0) if use_tp else None

        st.divider()
        st.subheader("📲 تنظیمات تلگرام")
        enable_telegram = st.checkbox("ارسال نتیجه به تلگرام", value=False)
        bot_token = ""
        chat_id = ""
        if enable_telegram:
            bot_token = st.text_input("Bot Token", type="password", help="از @BotFather بگیر")
            chat_id = st.text_input("Chat ID", help="از @userinfobot یا @getidsbot بگیر")
            if st.button("تست اتصال تلگرام"):
                ok = send_telegram(bot_token, chat_id, "✅ اتصال بک‌تستر به تلگرام موفقیت‌آمیز بود!")
                if ok:
                    st.success("پیام تست ارسال شد!")
                else:
                    st.error("خطا در ارسال. توکن و چت‌آیدی را چک کن.")

    # ---------- تب‌ها ----------
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📥 داده و نمودار",
        "📊 اندیکاتورها",
        "🧠 استراتژی و فیلتر",
        "📊 داشبورد کلی",
        "📜 تاریخچه",
        "🤖 موتور فرمول‌یاب"
    ])

    # ----- تب ۱: داده -----
    with tab1:
        st.subheader(f"داده {coin}")
        with st.spinner("در حال دریافت داده از نوبیتکس..."):
            df, src_name = get_data(coin, resolution, days, source)

        if df is None or len(df) < 20:
            st.error("داده دریافت نشد. منبع را به fallback تغییر دهید یا تایم‌فریم/بازه را عوض کنید.")
            st.info("نکته: نوبیتکس برای تایم‌فریم‌های دقیقه‌ای فقط ۷ روز اخیر را پشتیبانی می‌کند.")
            return

        st.success(f"✅ {len(df)} کندل از **{src_name}** دریافت شد | از {df.index[0].date()} تا {df.index[-1].date()}")

        fig = go.Figure(data=[go.Candlestick(
            x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=coin
        )])
        fig.update_layout(title=f"{coin} - {resolution_label}", yaxis_title="قیمت (USDT)",
                          xaxis_rangeslider_visible=False, height=500, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("مشاهده جدول داده"):
            st.dataframe(df.tail(100), use_container_width=True)

    # ----- تب ۲: اندیکاتورها -----
    with tab2:
        st.subheader("تنظیم اندیکاتورها")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**میانگین متحرک**")
            sma_fast = st.number_input("SMA سریع", 5, 100, 10, key="sma_f")
            sma_slow = st.number_input("SMA کند", 10, 300, 30, key="sma_s")
            ema_fast = st.number_input("EMA سریع", 5, 100, 12, key="ema_f")
            ema_slow = st.number_input("EMA کند", 10, 300, 26, key="ema_s")

        with col2:
            st.markdown("**RSI و Stochastic**")
            rsi_period = st.number_input("دوره RSI", 5, 50, 14, key="rsi_p")
            rsi_oversold = st.number_input("اشباع فروش RSI", 10, 40, 30, key="rsi_os")
            rsi_overbought = st.number_input("اشباع خرید RSI", 60, 90, 70, key="rsi_ob")
            stoch_k = st.number_input("Stoch %K", 5, 30, 14, key="stoch_k")

        with col3:
            st.markdown("**MACD و بولینگر**")
            macd_fast = st.number_input("MACD سریع", 5, 20, 12, key="macd_f")
            macd_slow = st.number_input("MACD کند", 15, 40, 26, key="macd_s")
            macd_signal = st.number_input("MACD سیگنال", 5, 15, 9, key="macd_sig")
            bb_period = st.number_input("دوره بولینگر", 10, 50, 20, key="bb_p")
            bb_std = st.number_input("انحراف معیار BB", 1.0, 3.0, 2.0, key="bb_std")

        st.markdown("**حجم و ATR**")
        c1, c2 = st.columns(2)
        with c1:
            vol_ma = st.number_input("میانگین حجم", 5, 50, 20, key="vol_ma")
            use_vol_filter = st.checkbox("فیلتر حجم فعال", value=False)
            vol_mult = st.slider("ضریب حجم", 0.5, 3.0, 1.2) if use_vol_filter else 1.0
        with c2:
            atr_period = st.number_input("دوره ATR", 5, 30, 14, key="atr_p")

        ind_params = {
            "sma_fast": sma_fast, "sma_slow": sma_slow,
            "ema_fast": ema_fast, "ema_slow": ema_slow,
            "rsi_period": rsi_period, "rsi_oversold": rsi_oversold, "rsi_overbought": rsi_overbought,
            "macd_fast": macd_fast, "macd_slow": macd_slow, "macd_signal": macd_signal,
            "bb_period": bb_period, "bb_std": bb_std,
            "stoch_k": stoch_k, "stoch_d": 3,
            "vol_ma": vol_ma, "use_vol_filter": use_vol_filter, "vol_mult": vol_mult,
            "atr_period": atr_period
        }

        df_ind = add_indicators(df, ind_params)

        fig2 = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                             row_heights=[0.5, 0.25, 0.25],
                             subplot_titles=(f"{coin} + اندیکاتورها", "RSI", "MACD"))
        fig2.add_trace(go.Candlestick(x=df_ind.index, open=df_ind["open"], high=df_ind["high"],
                                      low=df_ind["low"], close=df_ind["close"], name="Price"), row=1, col=1)
        if "SMA_Fast" in df_ind:
            fig2.add_trace(go.Scatter(x=df_ind.index, y=df_ind["SMA_Fast"], name="SMA Fast", line=dict(width=1)), row=1, col=1)
        if "SMA_Slow" in df_ind:
            fig2.add_trace(go.Scatter(x=df_ind.index, y=df_ind["SMA_Slow"], name="SMA Slow", line=dict(width=1)), row=1, col=1)
        if "BB_Upper" in df_ind:
            fig2.add_trace(go.Scatter(x=df_ind.index, y=df_ind["BB_Upper"], name="BB Upper", line=dict(width=1, dash="dot")), row=1, col=1)
            fig2.add_trace(go.Scatter(x=df_ind.index, y=df_ind["BB_Lower"], name="BB Lower", line=dict(width=1, dash="dot")), row=1, col=1)
        if "RSI" in df_ind:
            fig2.add_trace(go.Scatter(x=df_ind.index, y=df_ind["RSI"], name="RSI", line=dict(color="purple")), row=2, col=1)
            fig2.add_hline(y=rsi_overbought, line_dash="dash", line_color="red", row=2, col=1)
            fig2.add_hline(y=rsi_oversold, line_dash="dash", line_color="green", row=2, col=1)
        if "MACD" in df_ind:
            fig2.add_trace(go.Scatter(x=df_ind.index, y=df_ind["MACD"], name="MACD"), row=3, col=1)
            fig2.add_trace(go.Scatter(x=df_ind.index, y=df_ind["MACD_Signal"], name="Signal"), row=3, col=1)
            colors = ["green" if v >= 0 else "red" for v in df_ind["MACD_Hist"]]
            fig2.add_trace(go.Bar(x=df_ind.index, y=df_ind["MACD_Hist"], name="Hist", marker_color=colors), row=3, col=1)
        fig2.update_layout(height=800, template="plotly_dark", xaxis_rangeslider_visible=False)
        st.plotly_chart(fig2, use_container_width=True)

    # ----- تب ۳: استراتژی -----
    with tab3:
        st.subheader("انتخاب استراتژی و فیلترها")
        strategy = st.selectbox("استراتژی", [
            "SMA Crossover", "EMA Crossover", "RSI", "MACD", "Bollinger", "RSI + EMA"
        ])
        st.info("""
        **توضیح استراتژی‌ها:**
        - **SMA/EMA Crossover**: تقاطع میانگین سریع و کند
        - **RSI**: ورود در اشباع فروش، خروج در اشباع خرید
        - **MACD**: تقاطع خط MACD و سیگنال
        - **Bollinger**: لمس باند پایین = خرید، باند بالا = فروش
        - **RSI + EMA**: ترکیب روند (EMA) + مومنتوم (RSI)
        """)

    # ----- تب ۴: داشبورد کلی -----
    with tab4:
        st.subheader("📊 داشبورد کلی عملکرد")
        st.caption("خلاصه تمام تحلیل‌ها و فرمول‌هایی که تا الان بررسی شده‌اند")

        history = load_history()
        formula_cache = []
        if os.path.exists("formula_results.json"):
            try:
                with open("formula_results.json", "r", encoding="utf-8") as f:
                    fr = json.load(f)
                    formula_cache = fr.get("results", [])
            except Exception:
                formula_cache = []

        if not history and not formula_cache:
            st.info("هنوز داده‌ای برای نمایش وجود ندارد. اول از موتور فرمول‌یاب استفاده کن.")
        else:
            # ----- آمار کلی -----
            total_tests = len(history)
            returns = [h.get("stats", {}).get("total_return_pct", 0) or 0 for h in history]
            profitable = [r for r in returns if r > 0]
            losing = [r for r in returns if r <= 0]
            avg_ret = sum(returns) / len(returns) if returns else 0
            best_ret = max(returns) if returns else 0
            worst_ret = min(returns) if returns else 0
            total_trades = sum(h.get("stats", {}).get("total_trades", 0) or 0 for h in history)
            coins_tested = sorted(set(h.get("coin") for h in history if h.get("coin")))
            strategies_tested = sorted(set(str(h.get("strategy")) for h in history if h.get("strategy")))

            # از موتور فرمول
            eng_count = len(formula_cache)
            eng_best = 0
            if formula_cache:
                eng_best = max((r.get("avg_return") or r.get("test", {}).get("return") or 0) for r in formula_cache)

            st.markdown("""
            <div class="engine-status-card">
                <div class="engine-status-title">📈 خلاصه عملکرد کل سیستم</div>
            </div>
            """, unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("تعداد کل تست‌ها", f"{total_tests}")
            m2.metric("فرمول‌های موتور", f"{eng_count}")
            m3.metric("میانگین بازدهی", f"{avg_ret:+.2f}%")
            m4.metric("کل معاملات", f"{int(total_trades)}")

            m5, m6, m7, m8 = st.columns(4)
            m5.metric("تست‌های سودده", f"{len(profitable)}", f"{(len(profitable)/max(total_tests,1)*100):.0f}%")
            m6.metric("تست‌های ضررده", f"{len(losing)}")
            m7.metric("بهترین بازدهی", f"{best_ret:+.2f}%")
            m8.metric("بدترین بازدهی", f"{worst_ret:+.2f}%")

            st.divider()

            # ----- بهترین‌ها -----
            col_l, col_r = st.columns(2)
            with col_l:
                st.markdown("##### 🏆 بهترین نتایج تاریخچه")
                top_hist = sorted(history, key=lambda h: h.get("stats", {}).get("total_return_pct", -999) or -999, reverse=True)[:8]
                if top_hist:
                    rows = []
                    for i, h in enumerate(top_hist, 1):
                        s = h.get("stats", {})
                        rows.append({
                            "#": i,
                            "ارز": h.get("coin"),
                            "استراتژی": h.get("strategy"),
                            "تایم‌فریم": h.get("timeframe"),
                            "بازدهی %": round(s.get("total_return_pct", 0) or 0, 2),
                            "Winrate": round(s.get("winrate", 0) or 0, 1),
                            "ترید": s.get("total_trades", 0),
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("خالی")

            with col_r:
                st.markdown("##### 🔬 بهترین فرمول‌های موتور")
                if formula_cache:
                    top_eng = sorted(formula_cache, key=lambda r: r.get("robust_score", 0) or 0, reverse=True)[:8]
                    rows = []
                    for i, r in enumerate(top_eng, 1):
                        t = r.get("test") or {}
                        rows.append({
                            "#": i,
                            "ارز": r.get("coin"),
                            "TF": r.get("timeframe_label") or r.get("timeframe"),
                            "استراتژی": r.get("strategy"),
                            "بازدهی میانگین": r.get("avg_return", t.get("return")),
                            "ثبات": r.get("stability"),
                            "امتیاز": r.get("robust_score"),
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("هنوز موتور اجرا نشده")

            st.divider()

            # ----- توزیع بر اساس ارز -----
            st.markdown("##### 🪙 عملکرد به تفکیک ارز")
            if history:
                coin_stats = {}
                for h in history:
                    c = h.get("coin") or "?"
                    ret = h.get("stats", {}).get("total_return_pct", 0) or 0
                    if c not in coin_stats:
                        coin_stats[c] = {"count": 0, "sum_ret": 0, "best": -999, "wins": 0}
                    coin_stats[c]["count"] += 1
                    coin_stats[c]["sum_ret"] += ret
                    coin_stats[c]["best"] = max(coin_stats[c]["best"], ret)
                    if ret > 0:
                        coin_stats[c]["wins"] += 1
                crow = []
                for c, v in sorted(coin_stats.items(), key=lambda x: x[1]["sum_ret"]/max(x[1]["count"],1), reverse=True):
                    crow.append({
                        "ارز": c,
                        "تعداد تست": v["count"],
                        "میانگین بازدهی %": round(v["sum_ret"]/v["count"], 2),
                        "بهترین %": round(v["best"], 2),
                        "نرخ سودده %": round(v["wins"]/v["count"]*100, 1),
                    })
                st.dataframe(pd.DataFrame(crow), use_container_width=True, hide_index=True)

            # ----- نمودار ساده بازدهی‌ها -----
            if returns:
                st.markdown("##### 📉 توزیع بازدهی تست‌ها")
                import plotly.express as px
                fig = px.histogram(x=returns, nbins=30, labels={"x": "بازدهی %", "y": "تعداد"},
                                   title="توزیع بازدهی تمام تست‌ها")
                fig.update_layout(template="plotly_dark", height=320)
                fig.add_vline(x=0, line_dash="dash", line_color="#ff6bcb")
                st.plotly_chart(fig, use_container_width=True)

            st.markdown(f"""
            <div class="engine-status-card">
                <div class="engine-status-title">ℹ️ جزئیات پوشش</div>
                <div class="engine-status-detail">
                    <div class="tech-grid">
                        <div class="tech-item">ارزهای تست‌شده: <b>{'، '.join(coins_tested) if coins_tested else '-'}</b></div>
                        <div class="tech-item">تعداد ارز: <b>{len(coins_tested)}</b></div>
                        <div class="tech-item">استراتژی‌ها: <b>{'، '.join(strategies_tested[:8]) if strategies_tested else '-'}</b></div>
                        <div class="tech-item">بهترین موتور: <b>{eng_best:+.1f}%</b></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ----- تب ۵: تاریخچه -----
    with tab5:
        st.subheader("📜 تاریخچه تمام بک‌تست‌ها")

        history = load_history()

        if not history:
            st.info("هنوز هیچ بک‌تستی ذخیره نشده.")
        else:
            st.write(f"تعداد کل بک‌تست‌های ذخیره شده: **{len(history)}**")

            col_f1, col_f2, col_f3 = st.columns(3)
            with col_f1:
                filter_coin = st.selectbox("فیلتر ارز", ["همه"] + list(COINS.keys()), key="hist_coin")
            with col_f2:
                filter_strategy = st.selectbox("فیلتر استراتژی", ["همه"] + sorted(set(str(h.get("strategy")) for h in history)), key="hist_strat")
            with col_f3:
                min_return = st.number_input("حداقل بازدهی (%)", value=-100.0, key="hist_minret")

            filtered = history
            if filter_coin != "همه":
                filtered = [h for h in filtered if h.get("coin") == filter_coin]
            if filter_strategy != "همه":
                filtered = [h for h in filtered if h.get("strategy") == filter_strategy]
            filtered = [h for h in filtered if h.get("stats", {}).get("total_return_pct", -999) >= min_return]

            st.write(f"نمایش {len(filtered)} مورد")

            for i, rec in enumerate(filtered[:50]):
                s = rec.get("stats", {})
                with st.expander(
                    f"#{i+1} | {rec.get('timestamp')} | {rec.get('coin')} | {rec.get('strategy')} | "
                    f"بازدهی: {s.get('total_return_pct', 0):+.2f}% | Winrate: {s.get('winrate', 0):.1f}%"
                ):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("سرمایه نهایی", f"${s.get('final_capital', 0):.2f}")
                    c2.metric("بازدهی", f"{s.get('total_return_pct', 0):+.2f}%")
                    c3.metric("Max DD", f"{s.get('max_drawdown_pct', 0):.2f}%")
                    c4.metric("تعداد ترید", f"{s.get('total_trades', 0)}")

                    st.json({
                        "زمان": rec.get("timestamp"),
                        "ارز": rec.get("coin"),
                        "تایم‌فریم": rec.get("timeframe"),
                        "استراتژی": rec.get("strategy"),
                        "بازه (روز)": rec.get("days"),
                        "منبع": rec.get("source"),
                        "پارامترها": rec.get("params"),
                        "استاپ‌لاس": rec.get("stop_loss"),
                        "تیک‌پرافیت": rec.get("take_profit"),
                        "آمار کامل": s
                    })

                    if enable_telegram and bot_token and chat_id:
                        if st.button(f"ارسال مجدد به تلگرام", key=f"tg_{rec.get('id', i)}"):
                            msg = format_telegram_message(rec)
                            if send_telegram(bot_token, chat_id, msg):
                                st.success("ارسال شد!")
                            else:
                                st.error("خطا در ارسال")

            st.divider()
            history_json = json.dumps(history, ensure_ascii=False, indent=2, default=str)
            st.download_button(
                "دانلود کل تاریخچه (JSON)",
                history_json.encode("utf-8"),
                "backtest_history.json",
                "application/json"
            )

            if st.button("🗑 پاک کردن کل تاریخچه", type="secondary"):
                save_history([])
                st.success("تاریخچه پاک شد. صفحه را رفرش کنید.")
                st.rerun()

    # ----- تب ۶: موتور فرمول‌یاب -----
    # ----- تب ۷: موتور فرمول‌یاب -----
    with tab6:
        st.subheader("🤖 موتور پیدا کردن بهترین فرمول (نسخه ۳)")
        st.markdown("""
        این موتور روی **چند تایم‌فریم** و **چند بازه زمانی** جستجو می‌کند،  
        با روش **Walk-Forward چندپنجره‌ای** فرمول‌های پایدار را پیدا و رتبه‌بندی می‌کند.
        """)

        col_a, col_b = st.columns(2)
        with col_a:
            eng_coins = st.multiselect(
                "ارزها برای جستجو",
                list(COINS.keys()),
                default=["BTC", "ETH", "SOL"]
            )
            eng_timeframes = st.multiselect(
                "تایم‌فریم‌ها",
                options=["1h", "4h", "1d", "1w"],
                default=["4h", "1d"],
                format_func=lambda x: {"1h": "۱ ساعته", "4h": "۴ ساعته", "1d": "روزانه", "1w": "هفتگی"}.get(x, x),
                help="هر تایم‌فریم جداگانه بهینه‌سازی می‌شود"
            )
        with col_b:
            eng_periods = st.multiselect(
                "بازه‌های زمانی (روز)",
                options=[180, 270, 365, 500, 700],
                default=[365],
                help="موتور روی هر بازه جداگانه جستجو می‌کند"
            )
            eng_trials = st.slider("تعداد تلاش برای هر استراتژی", 8, 60, 20, key="eng_trials",
                                   help="هرچه بیشتر = دقیق‌تر ولی کندتر")
            eng_capital = st.number_input("سرمایه فرضی (دلار)", 10.0, 1000.0, 20.0, key="eng_cap")

        st.info("⏱ با چند تایم‌فریم و چند بازه، زمان اجرا بیشتر می‌شود. برای تست اول فقط یک تایم‌فریم و یک بازه انتخاب کن.")

        if st.button("🚀 شروع جستجوی فرمول", type="primary", use_container_width=True):
            if not eng_coins:
                st.error("حداقل یک ارز انتخاب کن.")
            elif not eng_timeframes:
                st.error("حداقل یک تایم‌فریم انتخاب کن.")
            elif not eng_periods:
                st.error("حداقل یک بازه زمانی انتخاب کن.")
            else:
                try:
                    from formula_engine import run_full_search, format_top_formulas, HAS_OPTUNA, TIMEFRAMES, STRATEGY_SPACES
                    import time as _time

                    n_strat = len(STRATEGY_SPACES)
                    total_jobs = len(eng_coins) * len(eng_timeframes) * len(eng_periods) * n_strat
                    # تخمین زمان تقریبی (ثانیه به ازای هر استراتژی)
                    sec_per_job = 2.5 if HAS_OPTUNA else 1.2
                    est_total_sec = int(total_jobs * sec_per_job * (eng_trials / 15))

                    tf_labels = {"1h": "۱ساعته", "4h": "۴ساعته", "1d": "روزانه", "1w": "هفتگی"}

                    st.markdown(f"""
                    <div class="engine-status-card">
                        <div class="engine-status-title">🔍 موتور فرمول‌یاب v3 آماده اجرا</div>
                        <div class="engine-status-detail">
                            <div class="tech-grid">
                                <div class="tech-item">موتور: <b>{'Optuna (Bayesian)' if HAS_OPTUNA else 'Random Search'}</b></div>
                                <div class="tech-item">نسخه: <b>v3.0 Multi-TF</b></div>
                                <div class="tech-item">ارزها: <b>{'، '.join(eng_coins)}</b></div>
                                <div class="tech-item">تعداد ارز: <b>{len(eng_coins)}</b></div>
                                <div class="tech-item">تایم‌فریم: <b>{'، '.join(tf_labels.get(t, t) for t in eng_timeframes)}</b></div>
                                <div class="tech-item">استراتژی‌ها: <b>{n_strat}</b></div>
                                <div class="tech-item">بازه‌ها: <b>{'، '.join(str(p)+'d' for p in eng_periods)}</b></div>
                                <div class="tech-item">تلاش/استراتژی: <b>{eng_trials}</b></div>
                                <div class="tech-item">کل Jobs: <b>{total_jobs}</b></div>
                                <div class="tech-item">سرمایه فرضی: <b>${eng_capital}</b></div>
                            </div>
                            <span class="engine-eta">⏱ تخمین زمان: حدود {est_total_sec // 60} دقیقه و {est_total_sec % 60} ثانیه</span>
                            <span class="engine-badge">Walk-Forward</span>
                            <span class="engine-badge">Multi-Window</span>
                            <span class="engine-badge">Robust Score</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    progress = st.progress(0)
                    status_box = st.empty()
                    detail_box = st.empty()
                    eta_box = st.empty()

                    done = [0]
                    start_ts = [_time.time()]
                    current_info = ["در حال آماده‌سازی..."]

                    def cb(coin, info):
                        done[0] += 1
                        pct = min(done[0] / max(total_jobs, 1), 1.0)
                        progress.progress(pct)

                        # پارس اطلاعات
                        info_str = str(info)
                        parts = info_str.split(":")
                        tf_part = parts[0] if parts else info_str
                        strat_part = parts[1] if len(parts) > 1 else info_str

                        tf_fa = tf_labels.get(tf_part, tf_part)
                        current_info[0] = f"{coin} | {tf_fa} | {strat_part}"

                        elapsed = _time.time() - start_ts[0]
                        if done[0] > 2:
                            avg_per = elapsed / done[0]
                            remaining = int(avg_per * (total_jobs - done[0]))
                            eta_txt = f"{remaining // 60} دقیقه و {remaining % 60} ثانیه"
                        else:
                            eta_txt = "در حال محاسبه..."

                        status_box.markdown(f"""
                        <div class="engine-status-card">
                            <div class="engine-status-title">⚙️ در حال بررسی<span class="spinner-dot"></span></div>
                            <div class="engine-status-detail">
                                <div class="tech-grid">
                                    <div class="tech-item">وضعیت فعلی: <b>{current_info[0]}</b></div>
                                    <div class="tech-item">پیشرفت: <b>{done[0]} / {total_jobs}</b> ({pct*100:.1f}%)</div>
                                    <div class="tech-item">زمان سپری‌شده: <b>{int(elapsed)//60}:{int(elapsed)%60:02d}</b></div>
                                    <div class="tech-item">سرعت: <b>{done[0]/max(elapsed,0.1):.2f} job/s</b></div>
                                </div>
                                <span class="engine-eta">⏳ باقی‌مانده تقریبی: {eta_txt}</span>
                                <span class="engine-badge">Live</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    with st.spinner(""):
                        output = run_full_search(
                            coins=eng_coins,
                            days=max(eng_periods),
                            periods=eng_periods,
                            timeframes=eng_timeframes,
                            n_trials=eng_trials,
                            capital=eng_capital,
                            progress_callback=cb
                        )

                    progress.progress(1.0)
                    elapsed_total = int(_time.time() - start_ts[0])
                    status_box.markdown(f"""
                    <div class="engine-status-card">
                        <div class="engine-status-title">✅ جستجو با موفقیت تمام شد</div>
                        <div class="engine-status-detail">
                            <div class="tech-grid">
                                <div class="tech-item">فرمول‌های پیدا شده: <b>{len(output.get('results', []))}</b></div>
                                <div class="tech-item">زمان کل: <b>{elapsed_total // 60} دقیقه و {elapsed_total % 60} ثانیه</b></div>
                                <div class="tech-item">Jobs انجام‌شده: <b>{total_jobs}</b></div>
                                <div class="tech-item">میانگین هر Job: <b>{elapsed_total/max(total_jobs,1):.1f}s</b></div>
                            </div>
                            <span class="engine-badge">Done</span>
                            <span class="engine-badge">Ready</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.session_state["formula_results"] = output

                    if enable_telegram and bot_token and chat_id and output.get("results"):
                        msg = format_top_formulas(output["results"], top_n=10)
                        send_telegram(bot_token, chat_id, msg)

                    st.success(f"✅ {len(output.get('results', []))} فرمول بررسی و رتبه‌بندی شد.")
                except Exception as e:
                    st.error(f"خطا: {e}")
                    st.info("اگر Optuna نصب نیست: pip install optuna")

        # نمایش نتایج
        if "formula_results" in st.session_state:
            output = st.session_state["formula_results"]
            results = output.get("results", [])
            if results:
                st.subheader("🏆 رتبه‌بندی بهترین فرمول‌ها (پایداری چندپنجره‌ای)")
                rows = []
                for i, r in enumerate(results[:40], 1):
                    t = r.get("test") or {}
                    rows.append({
                        "رتبه": i,
                        "ارز": r["coin"],
                        "تایم‌فریم": r.get("timeframe_label") or r.get("timeframe", "-"),
                        "استراتژی": r["strategy"],
                        "بازدهی میانگین %": r.get("avg_return", t.get("return")),
                        "Winrate %": r.get("avg_winrate", t.get("winrate")),
                        "Max DD %": r.get("avg_dd", t.get("max_dd")),
                        "ترید میانگین": r.get("avg_trades", t.get("trades")),
                        "ثبات": r.get("stability"),
                        "امتیاز پایداری": r.get("robust_score"),
                        "پارامترها": str(r.get("params")),
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, height=420)

                st.subheader("بهترین فرمول هر ارز + تایم‌فریم")
                best_keys = {}
                for r in results:
                    key = f"{r['coin']}_{r.get('timeframe', '1d')}"
                    if key not in best_keys:
                        best_keys[key] = r
                for key, r in best_keys.items():
                    t = r.get("test") or {}
                    st.markdown(
                        f"**{r['coin']}** ({r.get('timeframe_label', r.get('timeframe'))}) → `{r['strategy']}` | "
                        f"میانگین: **{r.get('avg_return', t.get('return', 0)):+.1f}%** | "
                        f"ثبات: {r.get('stability', 0)} | "
                        f"امتیاز: {r.get('robust_score', 0)} | "
                        f"`{r.get('params')}`"
                    )

                st.download_button(
                    "دانلود نتایج کامل (JSON)",
                    json.dumps(output, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                    "formula_results.json",
                    "application/json"
                )


if __name__ == "__main__":
    main()
