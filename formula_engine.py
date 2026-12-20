"""
Formula Engine v3 - موتور پیشرفته پیدا کردن بهترین فرمول معاملاتی
- چند تایم‌فریم (۱ساعته، ۴ساعته، روزانه، هفتگی)
- چند بازه زمانی (Walk-Forward چندپنجره‌ای)
- امتیازدهی پایدارتر (جریمه تعداد کم ترید + پاداش ثبات)
- Optuna + Random Search
- ذخیره تاریخچه + تلگرام
"""

import pandas as pd
import numpy as np
import requests
import time
import json
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Callable, Tuple
import warnings
warnings.filterwarnings("ignore")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


# ==================== ثابت‌ها ====================
HISTORY_FILE = "backtest_history.json"

RESULTS_FILE = "formula_results.json"
TESTED_FILE = "tested_formulas.json"


def _load_tested():
    if os.path.exists(TESTED_FILE):
        try:
            with open(TESTED_FILE, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def _save_tested(tested_set):
    try:
        with open(TESTED_FILE, "w", encoding="utf-8") as f:
            json.dump(sorted(list(tested_set)), f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _formula_key(coin, timeframe_key, strategy, params_full):
    """کلید یکتا برای جلوگیری از تست تکراری"""
    p = params_full or {}
    # فقط پارامترهای اصلی (بدون نویز)
    parts = [str(coin), str(timeframe_key), str(strategy)]
    for k in sorted(p.keys()):
        parts.append(f"{k}={p[k]}")
    return "|".join(parts)


COINS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "TRX", "LINK", "AVAX"]

# تایم‌فریم‌های پشتیبانی‌شده (کد نوبیتکس)
TIMEFRAMES = {
    "1h":  {"resolution": "60",  "label": "۱ ساعته",  "min_bars": 400, "yf_interval": "1h"},
    "4h":  {"resolution": "240", "label": "۴ ساعته",  "min_bars": 300, "yf_interval": "1h"},  # yf 4h نداره، از 1h می‌گیریم
    "1d":  {"resolution": "D",   "label": "روزانه",   "min_bars": 120, "yf_interval": "1d"},
    "1w":  {"resolution": "W",   "label": "هفتگی",    "min_bars": 60,  "yf_interval": "1wk"},
}

# بازه‌های زمانی پیش‌فرض برای جستجو (روز)
DEFAULT_PERIODS = [180, 365, 500]


def _num(v, default=None, as_int=False):
    if v is None:
        return default
    try:
        if hasattr(v, "item"):
            v = v.item()
        x = float(v)
        if as_int:
            return int(x)
        return x
    except Exception:
        return default


def _coerce_params(p: dict) -> dict:
    if not p:
        return {}
    out = {}
    int_keys = {
        "sma_fast", "sma_slow", "ema_fast", "ema_slow",
        "rsi_period", "rsi_os", "rsi_ob",
        "macd_fast", "macd_slow", "macd_signal",
        "bb_period", "stoch_k", "stoch_d", "atr_period", "vol_ma",
    }
    float_keys = {"bb_std", "sl", "tp"}
    for k, v in p.items():
        if k in int_keys:
            out[k] = _num(v, default=14, as_int=True)
        elif k in float_keys:
            out[k] = _num(v, default=None, as_int=False)
        else:
            out[k] = v
    return out


# ==================== تاریخچه ====================
def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2, default=str)


def add_to_history(record: dict):
    history = load_history()
    history.insert(0, record)
    history = history[:400]
    save_history(history)
    return history


def send_telegram(bot_token: str, chat_id: str, message: str) -> bool:
    if not bot_token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": str(chat_id).strip(),
        "text": message[:4000],
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        r = requests.post(url, json=payload, timeout=12)
        return r.status_code == 200
    except Exception:
        return False


# ==================== دریافت داده ====================
def fetch_data(coin: str, days: int = 400, resolution: str = "D",
               timeframe_key: str = "1d") -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    دریافت داده از نوبیتکس با fallback به yfinance
    resolution: کد نوبیتکس (60, 240, D, W)
    """
    symbol = f"{coin}USDT"
    base_url = "https://apiv2.nobitex.ir/market/udf/history"
    end_ts = int(time.time())
    start_ts = end_ts - (days * 86400)
    all_t, all_o, all_h, all_l, all_c, all_v = [], [], [], [], [], []
    current_to = end_ts

    for _ in range(15):
        params = {"symbol": symbol, "resolution": resolution, "from": start_ts, "to": current_to}
        try:
            r = requests.get(base_url, params=params, headers={"User-Agent": "FormulaEngine/3.0"}, timeout=12)
            if r.status_code != 200:
                break
            data = r.json()
            if data.get("s") != "ok" or not data.get("t"):
                break
            all_t = data["t"] + all_t
            all_o = data["o"] + all_o
            all_h = data["h"] + all_h
            all_l = data["l"] + all_l
            all_c = data["c"] + all_c
            all_v = data.get("v", [0] * len(data["t"])) + all_v
            if len(data["t"]) < 400:
                break
            current_to = min(data["t"]) - 1
            time.sleep(0.15)
        except Exception:
            break

    if all_t and len(all_t) > 40:
        df = pd.DataFrame({
            "open": [float(x) for x in all_o],
            "high": [float(x) for x in all_h],
            "low": [float(x) for x in all_l],
            "close": [float(x) for x in all_c],
            "volume": [float(x) for x in all_v],
        }, index=pd.to_datetime(all_t, unit="s"))
        df = df[~df.index.duplicated(keep="first")].sort_index()
        return df, "nobitex"

    # ---------- Fallback: yfinance ----------
    try:
        import yfinance as yf
        tf = TIMEFRAMES.get(timeframe_key, TIMEFRAMES["1d"])
        interval = tf.get("yf_interval", "1d")
        # yfinance محدودیت دارد
        if interval in ("1h", "60m"):
            period = f"{min(days, 730)}d"
        else:
            period = f"{min(days, 1825)}d"

        t = yf.Ticker(f"{coin}-USD")
        df = t.history(period=period, interval=interval)
        if df is None or df.empty or len(df) < 40:
            return None, None
        df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
        df = df[["open", "high", "low", "close", "volume"]].dropna()
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        # اگر ۴ ساعته خواسته شده، از ۱ ساعته resample کنیم
        if timeframe_key == "4h" and interval == "1h":
            df = df.resample("4h").agg({
                "open": "first", "high": "max", "low": "min",
                "close": "last", "volume": "sum"
            }).dropna()
        return df, "yfinance"
    except Exception:
        return None, None


# ==================== اندیکاتورها و بک‌تست ====================
def prepare(df, p):
    p = _coerce_params(p)
    d = df.copy()
    if "sma_fast" in p and "sma_slow" in p:
        d["sma_f"] = d["close"].rolling(p["sma_fast"]).mean()
        d["sma_s"] = d["close"].rolling(p["sma_slow"]).mean()
    if "ema_fast" in p and "ema_slow" in p:
        d["ema_f"] = d["close"].ewm(span=p["ema_fast"], adjust=False).mean()
        d["ema_s"] = d["close"].ewm(span=p["ema_slow"], adjust=False).mean()
    if "rsi_period" in p:
        delta = d["close"].diff()
        gain = delta.clip(lower=0).rolling(p["rsi_period"]).mean()
        loss = (-delta.clip(upper=0)).rolling(p["rsi_period"]).mean()
        rs = gain / loss.replace(0, np.nan)
        d["rsi"] = 100 - (100 / (1 + rs))
    if "macd_fast" in p and "macd_slow" in p:
        ef = d["close"].ewm(span=p["macd_fast"], adjust=False).mean()
        es = d["close"].ewm(span=p["macd_slow"], adjust=False).mean()
        d["macd"] = ef - es
        d["macd_sig"] = d["macd"].ewm(span=int(p.get("macd_signal", 9)), adjust=False).mean()
    if "bb_period" in p:
        mid = d["close"].rolling(p["bb_period"]).mean()
        std = d["close"].rolling(p["bb_period"]).std()
        bb_std = float(p.get("bb_std") or 2)
        d["bb_up"] = mid + bb_std * std
        d["bb_lo"] = mid - bb_std * std
    if "atr_period" in p:
        tr = pd.concat([
            d["high"] - d["low"],
            (d["high"] - d["close"].shift()).abs(),
            (d["low"] - d["close"].shift()).abs()
        ], axis=1).max(axis=1)
        d["atr"] = tr.rolling(p["atr_period"]).mean()
    if "vol_ma" in p:
        d["vol_ma"] = d["volume"].rolling(p["vol_ma"]).mean()
    return d.dropna()


def backtest(df, strategy, p, capital=20.0, fee=0.0025, sl=None, tp=None):
    p = _coerce_params(p)
    sl = _num(sl, default=None, as_int=False)
    tp = _num(tp, default=None, as_int=False)
    if strategy in ("rsi", "rsi_ema"):
        p.setdefault("rsi_os", 30)
        p.setdefault("rsi_ob", 70)
    try:
        d = prepare(df, p)
    except Exception:
        return None
    if len(d) < 40:
        return None

    cash = float(capital)
    pos = 0.0
    entry = 0.0
    equity = []
    wins = losses = 0
    pnls = []

    for i in range(1, len(d)):
        row, prev = d.iloc[i], d.iloc[i - 1]
        price = float(row["close"])
        sig = 0
        try:
            if strategy == "sma_cross":
                if prev["sma_f"] <= prev["sma_s"] and row["sma_f"] > row["sma_s"]:
                    sig = 1
                elif prev["sma_f"] >= prev["sma_s"] and row["sma_f"] < row["sma_s"]:
                    sig = -1
            elif strategy == "ema_cross":
                if prev["ema_f"] <= prev["ema_s"] and row["ema_f"] > row["ema_s"]:
                    sig = 1
                elif prev["ema_f"] >= prev["ema_s"] and row["ema_f"] < row["ema_s"]:
                    sig = -1
            elif strategy == "rsi":
                if prev["rsi"] < p["rsi_os"] and row["rsi"] >= p["rsi_os"]:
                    sig = 1
                elif prev["rsi"] > p["rsi_ob"] and row["rsi"] <= p["rsi_ob"]:
                    sig = -1
            elif strategy == "macd":
                if prev["macd"] <= prev["macd_sig"] and row["macd"] > row["macd_sig"]:
                    sig = 1
                elif prev["macd"] >= prev["macd_sig"] and row["macd"] < row["macd_sig"]:
                    sig = -1
            elif strategy == "bollinger":
                if prev["close"] > prev["bb_lo"] and row["close"] <= row["bb_lo"]:
                    sig = 1
                elif prev["close"] < prev["bb_up"] and row["close"] >= row["bb_up"]:
                    sig = -1
            elif strategy == "rsi_ema":
                if row["ema_f"] > row["ema_s"] and prev["rsi"] < p["rsi_os"] and row["rsi"] >= p["rsi_os"]:
                    sig = 1
                elif pos > 0 and (row["ema_f"] < row["ema_s"] or (prev["rsi"] > p["rsi_ob"] and row["rsi"] <= p["rsi_ob"])):
                    sig = -1
            elif strategy == "ema_atr":
                atr_ma = d["atr"].rolling(20).mean().iloc[i] if "atr" in d.columns else 0
                atr_ok = (row["atr"] > atr_ma * 0.75) if "atr" in row and atr_ma == atr_ma else True
                if prev["ema_f"] <= prev["ema_s"] and row["ema_f"] > row["ema_s"] and atr_ok:
                    sig = 1
                elif prev["ema_f"] >= prev["ema_s"] and row["ema_f"] < row["ema_s"]:
                    sig = -1
            elif strategy == "ema_vol":
                # EMA + فیلتر حجم
                vol_ok = True
                if "vol_ma" in d.columns:
                    vol_ok = row["volume"] > row["vol_ma"] * 0.8
                if prev["ema_f"] <= prev["ema_s"] and row["ema_f"] > row["ema_s"] and vol_ok:
                    sig = 1
                elif prev["ema_f"] >= prev["ema_s"] and row["ema_f"] < row["ema_s"]:
                    sig = -1
        except Exception:
            sig = 0

        if pos > 0 and entry > 0:
            pnl_pct = (price - entry) / entry
            if sl is not None and pnl_pct <= -float(sl) / 100:
                sig = -1
            if tp is not None and pnl_pct >= float(tp) / 100:
                sig = -1

        if sig == 1 and pos == 0 and cash > 0:
            pos = cash / price
            cash = 0.0
            entry = price
        elif sig == -1 and pos > 0:
            proceeds = pos * price * (1 - fee)
            pnl = proceeds - (pos * entry)
            pnls.append(pnl)
            if pnl > 0:
                wins += 1
            else:
                losses += 1
            cash = proceeds
            pos = 0.0
            entry = 0.0

        equity.append(cash + pos * price)

    if pos > 0:
        price = float(d.iloc[-1]["close"])
        proceeds = pos * price * (1 - fee)
        pnl = proceeds - (pos * entry)
        pnls.append(pnl)
        if pnl > 0:
            wins += 1
        else:
            losses += 1
        cash = proceeds

    final = cash
    ret = (final - capital) / capital * 100 if capital else 0
    eq = pd.Series(equity) if equity else pd.Series([capital])
    peak = eq.cummax()
    dd = float(((eq - peak) / peak * 100).min()) if len(eq) else 0
    total_trades = wins + losses
    winrate = wins / total_trades * 100 if total_trades else 0
    pos_pnl = sum(x for x in pnls if x > 0)
    neg_pnl = sum(x for x in pnls if x < 0)
    pf = abs(pos_pnl / neg_pnl) if neg_pnl != 0 else (999 if pos_pnl > 0 else 0)
    returns = eq.pct_change().dropna()
    # annualization تقریبی بر اساس تعداد کندل
    bars_per_year = max(len(d) / max((d.index[-1] - d.index[0]).days / 365.25, 0.1), 50)
    sharpe = float(returns.mean() / returns.std() * np.sqrt(bars_per_year)) if len(returns) > 5 and returns.std() > 0 else 0

    # ----- امتیاز بهبودیافته -----
    score = ret * 0.45 + sharpe * 7 - abs(dd) * 0.4 + (winrate - 50) * 0.12
    # جریمه سنگین برای تعداد کم ترید
    if total_trades < 5:
        score -= 30
    elif total_trades < 8:
        score -= 12
    elif total_trades < 12:
        score -= 4
    # جریمه ترید خیلی زیاد (احتمال overfit یا کارمزد)
    if total_trades > 120:
        score -= 10
    # پاداش profit factor خوب
    if pf > 1.5:
        score += 5
    if pf > 2.0:
        score += 4

    return {
        "return": round(float(ret), 2),
        "max_dd": round(float(dd), 2),
        "winrate": round(float(winrate), 1),
        "trades": int(total_trades),
        "profit_factor": round(float(pf), 2),
        "sharpe": round(float(sharpe), 2),
        "final_capital": round(float(final), 3),
        "score": round(float(score), 2),
    }


# ==================== فضای پارامترها ====================
STRATEGY_SPACES = {
    "sma_cross": {
        "sma_fast": [5, 8, 10, 12, 15, 20],
        "sma_slow": [25, 30, 40, 50, 60],
        "sl": [None, 2.5, 3.5, 5, 7],
        "tp": [None, 5, 8, 12, 15],
    },
    "ema_cross": {
        "ema_fast": [5, 8, 12, 15, 20],
        "ema_slow": [21, 26, 35, 50],
        "sl": [None, 2.5, 3.5, 5, 7],
        "tp": [None, 5, 8, 12, 15],
    },
    "rsi": {
        "rsi_period": [7, 10, 14, 21],
        "rsi_os": [20, 25, 30, 35],
        "rsi_ob": [65, 70, 75, 80],
        "sl": [None, 3, 4, 5],
        "tp": [None, 6, 9, 12],
    },
    "macd": {
        "macd_fast": [8, 12],
        "macd_slow": [21, 26],
        "macd_signal": [7, 9],
        "sl": [None, 3, 4, 5],
        "tp": [None, 6, 10, 12],
    },
    "bollinger": {
        "bb_period": [15, 20, 25],
        "bb_std": [1.5, 2.0, 2.5],
        "sl": [None, 3, 4, 5],
        "tp": [None, 5, 8, 10],
    },
    "rsi_ema": {
        "ema_fast": [8, 12, 15],
        "ema_slow": [26, 35],
        "rsi_period": [10, 14],
        "rsi_os": [25, 30, 35],
        "rsi_ob": [65, 70, 75],
        "sl": [None, 3, 4, 5],
        "tp": [None, 6, 10, 12],
    },
    "ema_atr": {
        "ema_fast": [8, 12, 15],
        "ema_slow": [26, 35, 50],
        "atr_period": [10, 14],
        "sl": [2.5, 3.5, 5, 7],
        "tp": [5, 8, 12, 15],
    },
    "ema_vol": {
        "ema_fast": [8, 12, 15],
        "ema_slow": [26, 35, 50],
        "vol_ma": [10, 20],
        "sl": [None, 3, 4, 5],
        "tp": [None, 6, 10, 12],
    },
}


def sample_params(strategy, trial=None):
    space = STRATEGY_SPACES[strategy]
    p = {}
    for k, vals in space.items():
        if k in ("sl", "tp"):
            continue
        if trial is not None and HAS_OPTUNA:
            p[k] = trial.suggest_categorical(k, list(vals))
        else:
            p[k] = vals[int(np.random.randint(0, len(vals)))]
    sl_opts = space.get("sl", [None])
    tp_opts = space.get("tp", [None])
    if trial is not None and HAS_OPTUNA:
        p["sl"] = trial.suggest_categorical("sl", list(sl_opts))
        p["tp"] = trial.suggest_categorical("tp", list(tp_opts))
    else:
        p["sl"] = sl_opts[int(np.random.randint(0, len(sl_opts)))]
        p["tp"] = tp_opts[int(np.random.randint(0, len(tp_opts)))]
    return _coerce_params(p)


def _clean_params(p):
    p = dict(p)
    sl = p.pop("sl", None)
    tp = p.pop("tp", None)
    return p, sl, tp


# ==================== Walk-Forward چندپنجره‌ای ====================
def multi_window_score(df: pd.DataFrame, strategy: str, params_full: dict,
                       capital: float = 20.0, n_windows: int = 3) -> Dict:
    """
    داده را به چند پنجره تقسیم می‌کند و میانگین امتیاز + ثبات را محاسبه می‌کند.
    """
    p, sl, tp = _clean_params(_coerce_params(params_full))
    n = len(df)
    if n < 100:
        res = backtest(df, strategy, p, capital=capital, sl=sl, tp=tp)
        if not res:
            return None
        return {
            "avg_return": res["return"],
            "avg_score": res["score"],
            "avg_trades": res["trades"],
            "avg_dd": res["max_dd"],
            "avg_winrate": res["winrate"],
            "avg_sharpe": res["sharpe"],
            "stability": 0.5,
            "windows": [res],
            "final_test": res,
        }

    window_size = n // (n_windows + 1)
    if window_size < 50:
        window_size = max(50, n // 3)
        n_windows = max(1, n // window_size - 1)

    results = []
    for i in range(n_windows):
        start = i * window_size
        end = start + window_size * 2  # train+test تقریبی
        if end > n:
            end = n
        if end - start < 60:
            continue
        # داخل هر پنجره: ۷۰٪ اول train-like، ۳۰٪ آخر test-like
        split = start + int((end - start) * 0.7)
        test_df = df.iloc[split:end]
        if len(test_df) < 25:
            continue
        res = backtest(test_df, strategy, p, capital=capital, sl=sl, tp=tp)
        if res:
            results.append(res)

    if not results:
        res = backtest(df.iloc[int(n*0.7):], strategy, p, capital=capital, sl=sl, tp=tp)
        if not res:
            return None
        results = [res]

    returns = [r["return"] for r in results]
    scores = [r["score"] for r in results]
    trades = [r["trades"] for r in results]
    dds = [r["max_dd"] for r in results]
    wrs = [r["winrate"] for r in results]
    sharpes = [r["sharpe"] for r in results]

    avg_ret = float(np.mean(returns))
    avg_score = float(np.mean(scores))
    # ثبات: هرچه انحراف معیار بازدهی کمتر باشد بهتر
    std_ret = float(np.std(returns)) if len(returns) > 1 else 0
    stability = max(0.0, 1.0 - (std_ret / (abs(avg_ret) + 15)))

    # امتیاز نهایی با در نظر گرفتن ثبات
    robust = avg_score * 0.65 + (stability * 25) + (min(np.mean(trades), 30) * 0.15)
    if avg_ret < 0:
        robust -= 8

    return {
        "avg_return": round(avg_ret, 2),
        "avg_score": round(avg_score, 2),
        "avg_trades": round(float(np.mean(trades)), 1),
        "avg_dd": round(float(np.mean(dds)), 2),
        "avg_winrate": round(float(np.mean(wrs)), 1),
        "avg_sharpe": round(float(np.mean(sharpes)), 2),
        "stability": round(stability, 3),
        "robust_score": round(robust, 2),
        "windows": results,
        "final_test": results[-1] if results else None,
    }


# ==================== بهینه‌سازی یک ارز + یک تایم‌فریم ====================
def optimize_coin_tf(coin: str, timeframe_key: str = "1d", days: int = 400,
                     n_trials: int = 25, capital: float = 20.0,
                     strategies: Optional[List[str]] = None,
                     bot_token: str = None, chat_id: str = None,
                     progress_callback: Callable = None) -> List[Dict]:
    """
    بهینه‌سازی روی یک ارز و یک تایم‌فریم خاص
    """
    tf = TIMEFRAMES.get(timeframe_key, TIMEFRAMES["1d"])
    resolution = tf["resolution"]
    min_bars = tf["min_bars"]

    df, src = fetch_data(coin, days=days, resolution=resolution, timeframe_key=timeframe_key)
    if df is None or len(df) < min_bars:
        if progress_callback:
            progress_callback(coin, f"{timeframe_key}:no_data")
        return []

    if strategies is None:
        strategies = list(STRATEGY_SPACES.keys())

    results = []
    for strat in strategies:
        best_params_full = None
        best_train_score = -99999

        try:
            # تقسیم ساده برای بهینه‌سازی
            split = int(len(df) * 0.65)
            train_df = df.iloc[:split]

            if HAS_OPTUNA:
                def objective(trial):
                    raw = sample_params(strat, trial)
                    p, sl, tp = _clean_params(raw)
                    res = backtest(train_df, strat, p, capital=capital, sl=sl, tp=tp)
                    return res["score"] if res else -999

                study = optuna.create_study(direction="maximize")
                study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
                raw_best = dict(study.best_params)
                best_params_full = raw_best
            else:
                for _ in range(n_trials):
                    raw = sample_params(strat)
                    p, sl, tp = _clean_params(raw)
                    res = backtest(train_df, strat, p, capital=capital, sl=sl, tp=tp)
                    if res and res["score"] > best_train_score:
                        best_train_score = res["score"]
                        best_params_full = {**p, "sl": sl, "tp": tp}

            if not best_params_full:
                continue

            # جلوگیری از تست تکراری همان فرمول
            tested = _load_tested()
            fkey = _formula_key(coin, timeframe_key, strat, best_params_full)
            if fkey in tested:
                if progress_callback:
                    progress_callback(coin, f"{timeframe_key}:{strat}:skipped")
                continue

            # ارزیابی چندپنجره‌ای روی کل داده
            mw = multi_window_score(df, strat, best_params_full, capital=capital, n_windows=3)
            if not mw or not mw.get("final_test"):
                continue

            test_res = mw["final_test"]
            if test_res.get("trades", 0) < 2 and mw["avg_trades"] < 2:
                continue

            item = {
                "coin": coin,
                "strategy": strat,
                "timeframe": timeframe_key,
                "timeframe_label": tf["label"],
                "days": days,
                "params": best_params_full,
                "source": src,
                "test": test_res,
                "avg_return": mw["avg_return"],
                "avg_trades": mw["avg_trades"],
                "avg_dd": mw["avg_dd"],
                "avg_winrate": mw["avg_winrate"],
                "stability": mw["stability"],
                "robust_score": mw["robust_score"],
            }
            results.append(item)

            # علامت‌گذاری فرمول به عنوان تست‌شده
            tested = _load_tested()
            tested.add(_formula_key(coin, timeframe_key, strat, best_params_full))
            _save_tested(tested)

            # ذخیره در تاریخچه
            record = {
                "id": datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{coin}_{timeframe_key}_{strat}",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "coin": coin,
                "timeframe": tf["label"],
                "timeframe_key": timeframe_key,
                "days": days,
                "strategy": strat,
                "source": src or "unknown",
                "fee_pct": 0.25,
                "params": best_params_full,
                "stats": {
                    "initial_capital": capital,
                    "final_capital": test_res["final_capital"],
                    "total_return_pct": test_res["return"],
                    "max_drawdown_pct": test_res["max_dd"],
                    "winrate": test_res["winrate"],
                    "total_trades": test_res["trades"],
                    "profit_factor": test_res["profit_factor"],
                    "sharpe": test_res["sharpe"],
                },
                "avg_return": mw["avg_return"],
                "stability": mw["stability"],
                "robust_score": mw["robust_score"],
                "from_engine": True,
            }
            add_to_history(record)

            if bot_token and chat_id:
                msg = (
                    f"🔬 <b>موتور فرمول v3</b> | {coin} | {tf['label']} | {strat}\n"
                    f"بازدهی میانگین: <b>{mw['avg_return']:+.1f}%</b>\n"
                    f"آخرین پنجره: {test_res['return']:+.1f}% | DD: {test_res['max_dd']}%\n"
                    f"Winrate: {mw['avg_winrate']}% | ترید میانگین: {mw['avg_trades']}\n"
                    f"ثبات: {mw['stability']} | امتیاز: {mw['robust_score']}\n"
                    f"<code>{best_params_full}</code>"
                )
                send_telegram(bot_token, chat_id, msg)

        except Exception:
            if progress_callback:
                progress_callback(coin, f"error:{timeframe_key}:{strat}")
            continue

        if progress_callback:
            progress_callback(coin, f"{timeframe_key}:{strat}")

    results.sort(key=lambda x: x["robust_score"], reverse=True)
    return results


# ==================== جستجوی کامل ====================
def run_full_search(coins=None, days=365, n_trials=20, capital=20.0,
                    timeframes=None, periods=None,
                    strategies=None,
                    bot_token=None, chat_id=None,
                    progress_callback=None):
    """
    جستجوی کامل روی چند ارز × چند تایم‌فریم × (اختیاری چند بازه)

    پارامترها:
        coins: لیست ارزها
        days: بازه اصلی داده (اگر periods داده نشود)
        timeframes: لیست کلید تایم‌فریم مثل ["1h", "4h", "1d"]
        periods: لیست بازه‌های روز مثل [180, 365, 500] — اگر None باشد فقط از days استفاده می‌شود
        n_trials: تعداد تلاش Optuna برای هر استراتژی
    """
    if coins is None:
        coins = COINS
    if timeframes is None:
        timeframes = ["1d"]          # پیش‌فرض فقط روزانه (سازگاری با نسخه قبل)
    if periods is None:
        periods = [days]

    all_results = []
    total_jobs = len(coins) * len(timeframes) * len(periods)
    done_jobs = [0]

    for coin in coins:
        for tf_key in timeframes:
            if tf_key not in TIMEFRAMES:
                continue
            for period in periods:
                try:
                    res = optimize_coin_tf(
                        coin=coin,
                        timeframe_key=tf_key,
                        days=period,
                        n_trials=n_trials,
                        capital=capital,
                        strategies=strategies,
                        bot_token=bot_token,
                        chat_id=chat_id,
                        progress_callback=progress_callback,
                    )
                    if res:
                        all_results.extend(res)
                except Exception:
                    if progress_callback:
                        progress_callback(coin, f"failed:{tf_key}:{period}")
                done_jobs[0] += 1
                if progress_callback:
                    progress_callback(coin, f"progress:{done_jobs[0]}/{total_jobs}")

    all_results.sort(key=lambda x: x["robust_score"], reverse=True)

    output = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine_version": "3.0",
        "settings": {
            "days": days,
            "periods": periods,
            "n_trials": n_trials,
            "capital": capital,
            "optuna": HAS_OPTUNA,
            "coins": coins,
            "timeframes": timeframes,
            "strategies": strategies or list(STRATEGY_SPACES.keys()),
        },
        "results": all_results,
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)

    if bot_token and chat_id and all_results:
        msg = format_top_formulas(all_results, top_n=12)
        send_telegram(bot_token, chat_id, msg)

    return output


def format_top_formulas(results, top_n=10):
    lines = ["🏆 <b>بهترین فرمول‌های پیدا شده (موتور v3)</b>\n"]
    for i, r in enumerate(results[:top_n], 1):
        t = r.get("test") or {}
        tf_label = r.get("timeframe_label") or r.get("timeframe", "?")
        lines.append(
            f"{i}. <b>{r['coin']}</b> | {tf_label} | {r['strategy']}\n"
            f"   بازدهی میانگین: <b>{r.get('avg_return', t.get('return', 0)):+.1f}%</b> | "
            f"WR: {r.get('avg_winrate', t.get('winrate', 0))}% | "
            f"DD: {r.get('avg_dd', t.get('max_dd', 0))}% | "
            f"ترید: {r.get('avg_trades', t.get('trades', 0))}\n"
            f"   ثبات: {r.get('stability', 0)} | امتیاز: {r.get('robust_score', 0)}\n"
            f"   <code>{r['params']}</code>\n"
        )
    return "\n".join(lines)


# سازگاری با نسخه قبلی
def optimize_coin(coin, days=365, n_trials=20, capital=20.0,
                  bot_token=None, chat_id=None, progress_callback=None):
    """رابط قدیمی — فقط تایم‌فریم روزانه"""
    return optimize_coin_tf(
        coin=coin, timeframe_key="1d", days=days, n_trials=n_trials,
        capital=capital, bot_token=bot_token, chat_id=chat_id,
        progress_callback=progress_callback
    )


if __name__ == "__main__":
    print("Formula Engine v3 | Optuna:", HAS_OPTUNA)
    print("Timeframes:", list(TIMEFRAMES.keys()))
    out = run_full_search(
        coins=["BTC", "SOL"],
        timeframes=["1d", "4h"],
        periods=[300],
        n_trials=12,
        capital=20.0
    )
    print(format_top_formulas(out["results"], 10))
    print("Total:", len(out["results"]))
    print("Saved to", RESULTS_FILE)
