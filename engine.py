"""
موتور مشترک بک‌تست (هم اپ Streamlit و هم موتور فرمول‌یاب از همین فایل استفاده می‌کنند)

قواعد اجرا (برای جلوگیری از نتایج خوش‌بینانه):
  * سیگنال با «کلوز» کندل i محاسبه می‌شود و معامله روی «open» کندل i+1 انجام می‌شود (بدون look-ahead).
  * کارمزد هم موقع خرید و هم موقع فروش کم می‌شود.
  * اسلیپیج (slippage) به ضرر شما روی سفارش‌های مارکت (ورود، خروج با سیگنال، استاپ‌لاس، پایان بازه) اعمال می‌شود؛
    تیک‌پرافیت سفارش لیمیت است و اسلیپیج ندارد.
  * استاپ‌لاس / تیک‌پرافیت با high و low کندل بررسی می‌شود و روی قیمت خود استاپ
    (یا روی open اگر گپ خورده باشد) اجرا می‌شود. اگر در یک کندل هر دو لمس شوند، استاپ اول فرض می‌شود.
  * اندیکاتورها فقط از داده‌ی گذشته استفاده می‌کنند، پس می‌توان روی کل داده محاسبه و بعد برش زد.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

STRATEGIES = ["sma_cross", "ema_cross", "rsi", "macd", "bollinger", "rsi_ema", "ema_atr", "ema_vol"]

STRATEGY_LABELS = {
    "sma_cross": "SMA Crossover",
    "ema_cross": "EMA Crossover",
    "rsi": "RSI",
    "macd": "MACD",
    "bollinger": "Bollinger",
    "rsi_ema": "RSI + EMA",
    "ema_atr": "EMA + ATR",
    "ema_vol": "EMA + Volume",
}
LABEL_TO_KEY = {v: k for k, v in STRATEGY_LABELS.items()}

# پارامترهای لازم برای هر استراتژی (برای محاسبه‌ی فقط اندیکاتورهای مورد نیاز)
REQUIRED_PARAMS = {
    "sma_cross": ["sma_fast", "sma_slow"],
    "ema_cross": ["ema_fast", "ema_slow"],
    "rsi": ["rsi_period", "rsi_os", "rsi_ob"],
    "macd": ["macd_fast", "macd_slow", "macd_signal"],
    "bollinger": ["bb_period", "bb_std"],
    "rsi_ema": ["ema_fast", "ema_slow", "rsi_period", "rsi_os", "rsi_ob"],
    "ema_atr": ["ema_fast", "ema_slow", "atr_period"],
    "ema_vol": ["ema_fast", "ema_slow", "vol_ma"],
}

DEFAULTS = {
    "sma_fast": 10, "sma_slow": 30, "ema_fast": 12, "ema_slow": 26,
    "rsi_period": 14, "rsi_os": 30, "rsi_ob": 70,
    "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
    "bb_period": 20, "bb_std": 2.0, "atr_period": 14, "vol_ma": 20,
}

PF_CAP = 999.0  # سقف profit factor وقتی ضرری وجود ندارد (JSON-safe)


# ------------------------------------------------------------------ پارامترها
def normalize_params(strategy: str, p: Optional[dict]) -> dict:
    """نام‌های قدیمی (rsi_oversold/overbought) را یکسان و پیش‌فرض‌ها را پر می‌کند."""
    p = dict(p or {})
    if "rsi_oversold" in p and "rsi_os" not in p:
        p["rsi_os"] = p["rsi_oversold"]
    if "rsi_overbought" in p and "rsi_ob" not in p:
        p["rsi_ob"] = p["rsi_overbought"]
    out = {}
    for k in REQUIRED_PARAMS[strategy]:
        v = p.get(k)
        if v is None:
            v = DEFAULTS[k]
        out[k] = float(v) if k == "bb_std" else int(v)
    return out


# ------------------------------------------------------------------ اندیکاتورها
def rsi_wilder(close: pd.Series, period: int) -> pd.Series:
    """RSI استاندارد (هموارسازی Wilder)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    # اگر ضرر صفر بود RSI=100 (نه NaN)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    return rsi


def atr(df: pd.DataFrame, period: int) -> pd.Series:
    prev_close = df["close"].shift()
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_indicators(df: pd.DataFrame, strategy: str, p: dict) -> pd.DataFrame:
    """اندیکاتورهای لازم برای استراتژی را روی کل df حساب می‌کند (NaN در ابتدا حفظ می‌شود)."""
    p = normalize_params(strategy, p)
    d = df.copy()
    c = d["close"]
    if strategy == "sma_cross":
        d["sma_f"] = c.rolling(p["sma_fast"]).mean()
        d["sma_s"] = c.rolling(p["sma_slow"]).mean()
    if strategy in ("ema_cross", "rsi_ema", "ema_atr", "ema_vol"):
        d["ema_f"] = c.ewm(span=p["ema_fast"], adjust=False).mean()
        d["ema_s"] = c.ewm(span=p["ema_slow"], adjust=False).mean()
        # EMA در چند کندل اول ناپایدار است؛ آن‌ها را نامعتبر می‌کنیم
        warm = p["ema_slow"]
        d.iloc[:warm, d.columns.get_indexer(["ema_f", "ema_s"])] = np.nan
    if strategy in ("rsi", "rsi_ema"):
        d["rsi"] = rsi_wilder(c, p["rsi_period"])
    if strategy == "macd":
        ef = c.ewm(span=p["macd_fast"], adjust=False).mean()
        es = c.ewm(span=p["macd_slow"], adjust=False).mean()
        d["macd"] = ef - es
        d["macd_sig"] = d["macd"].ewm(span=p["macd_signal"], adjust=False).mean()
        warm = p["macd_slow"] + p["macd_signal"]
        d.iloc[:warm, d.columns.get_indexer(["macd", "macd_sig"])] = np.nan
    if strategy == "bollinger":
        mid = c.rolling(p["bb_period"]).mean()
        sd = c.rolling(p["bb_period"]).std()
        d["bb_up"] = mid + p["bb_std"] * sd
        d["bb_lo"] = mid - p["bb_std"] * sd
    if strategy == "ema_atr":
        d["atr"] = atr(d, p["atr_period"])
        d["atr_ma"] = d["atr"].rolling(20).mean()
    if strategy == "ema_vol":
        d["vol_ma"] = d["volume"].rolling(p["vol_ma"]).mean()
    return d


def _cross_up(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a.shift(1) <= b.shift(1)) & (a > b)


def _cross_down(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a.shift(1) >= b.shift(1)) & (a < b)


def generate_signals(d: pd.DataFrame, strategy: str, p: dict,
                     vol_filter: Optional[Tuple[int, float]] = None) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    خروجی: (entry, exit, first_valid_index)
    entry/exit آرایه‌ی bool هستند که با کلوز همان کندل مشخص شده‌اند.
    vol_filter=(دوره, ضریب): فقط ورود را فیلتر می‌کند (خروج هرگز مسدود نمی‌شود).
    """
    p = normalize_params(strategy, p)
    if strategy == "sma_cross":
        entry, exit_ = _cross_up(d["sma_f"], d["sma_s"]), _cross_down(d["sma_f"], d["sma_s"])
        cols = ["sma_f", "sma_s"]
    elif strategy == "ema_cross":
        entry, exit_ = _cross_up(d["ema_f"], d["ema_s"]), _cross_down(d["ema_f"], d["ema_s"])
        cols = ["ema_f", "ema_s"]
    elif strategy == "rsi":
        r = d["rsi"]
        entry = (r.shift(1) < p["rsi_os"]) & (r >= p["rsi_os"])
        exit_ = (r.shift(1) > p["rsi_ob"]) & (r <= p["rsi_ob"])
        cols = ["rsi"]
    elif strategy == "macd":
        entry, exit_ = _cross_up(d["macd"], d["macd_sig"]), _cross_down(d["macd"], d["macd_sig"])
        cols = ["macd", "macd_sig"]
    elif strategy == "bollinger":
        cl = d["close"]
        entry = (cl.shift(1) > d["bb_lo"].shift(1)) & (cl <= d["bb_lo"])
        exit_ = (cl.shift(1) < d["bb_up"].shift(1)) & (cl >= d["bb_up"])
        cols = ["bb_up", "bb_lo"]
    elif strategy == "rsi_ema":
        r = d["rsi"]
        up_trend = d["ema_f"] > d["ema_s"]
        entry = up_trend & (r.shift(1) < p["rsi_os"]) & (r >= p["rsi_os"])
        exit_ = (d["ema_f"] < d["ema_s"]) | ((r.shift(1) > p["rsi_ob"]) & (r <= p["rsi_ob"]))
        cols = ["ema_f", "ema_s", "rsi"]
    elif strategy == "ema_atr":
        atr_ok = d["atr"] > d["atr_ma"] * 0.75
        entry = _cross_up(d["ema_f"], d["ema_s"]) & atr_ok
        exit_ = _cross_down(d["ema_f"], d["ema_s"])
        cols = ["ema_f", "ema_s", "atr", "atr_ma"]
    elif strategy == "ema_vol":
        vol_ok = d["volume"] > d["vol_ma"] * 0.8
        entry = _cross_up(d["ema_f"], d["ema_s"]) & vol_ok
        exit_ = _cross_down(d["ema_f"], d["ema_s"])
        cols = ["ema_f", "ema_s", "vol_ma"]
    else:
        raise ValueError(f"استراتژی نامعتبر: {strategy}")

    if vol_filter:
        period, mult = vol_filter
        vma = d["volume"].rolling(int(period)).mean()
        entry = entry & (d["volume"] >= vma * float(mult))

    valid = d[cols].notna().all(axis=1).to_numpy()
    first_valid = int(np.argmax(valid)) if valid.any() else len(d)
    # +1 چون سیگنال‌های کراس به کندل قبلی هم نیاز دارند
    first_valid = min(first_valid + 1, len(d))
    return entry.fillna(False).to_numpy(bool), exit_.fillna(False).to_numpy(bool), first_valid


# ------------------------------------------------------------------ شبیه‌ساز
def simulate(df: pd.DataFrame, entry: np.ndarray, exit_: np.ndarray,
             start: int, end: int, capital: float = 20.0, fee: float = 0.0025,
             size_pct: float = 100.0, sl: Optional[float] = None, tp: Optional[float] = None,
             slippage: float = 0.0):
    """
    اجرای معاملات روی بازه‌ی [start, end). خروجی: (equity: np.ndarray, trades: list[dict])
    equity برای هر کندل بازه ثبت می‌شود (به قیمت close).
    """
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    idx = df.index

    sl = float(sl) if sl else None
    tp = float(tp) if tp else None
    frac = max(min(float(size_pct), 100.0), 0.0) / 100.0
    slip = max(float(slippage or 0.0), 0.0)

    cash = float(capital)
    units = 0.0
    alloc = 0.0          # مبلغی که برای پوزیشن فعلی خرج شده (شامل کارمزد خرید)
    entry_px = 0.0
    entry_i = -1
    pend_entry = pend_exit = False
    equity = np.empty(max(end - start, 0))
    trades: List[dict] = []

    def close_pos(i, px, reason, market=True):
        nonlocal cash, units, alloc, entry_px, entry_i
        if market:
            px = px * (1 - slip)      # سفارش مارکت: قیمت بدتر از قیمت مرجع
        proceeds = units * px * (1 - fee)
        pnl = proceeds - alloc
        cash += proceeds
        trades.append({
            "entry_time": idx[entry_i], "exit_time": idx[i],
            "entry_price": entry_px, "exit_price": px, "units": units,
            "pnl": pnl, "pnl_pct": pnl / alloc * 100 if alloc else 0.0,
            "bars": i - entry_i, "reason": reason,
        })
        units = alloc = entry_px = 0.0
        entry_i = -1

    for i in range(start, end):
        # ---- ۱) سفارش‌های معلق از سیگنال کندل قبل: اجرا روی open کندل فعلی
        if units > 0 and pend_exit:
            close_pos(i, o[i], "signal")
        elif units == 0 and pend_entry and cash > 0:
            alloc = cash * frac
            if alloc > 0:
                fill = o[i] * (1 + slip)
                units = alloc / (fill * (1 + fee))
                cash -= alloc
                entry_px, entry_i = fill, i
        pend_entry = pend_exit = False

        # ---- ۲) استاپ‌لاس / تیک‌پرافیت با high/low (استاپ اول)
        if units > 0:
            if sl is not None:
                sl_px = entry_px * (1 - sl / 100)
                if o[i] <= sl_px and entry_i != i:
                    close_pos(i, o[i], "SL(gap)")
                elif lo[i] <= sl_px:
                    close_pos(i, sl_px, "SL")
            if units > 0 and tp is not None:
                tp_px = entry_px * (1 + tp / 100)
                if o[i] >= tp_px and entry_i != i:
                    close_pos(i, o[i], "TP(gap)", market=False)
                elif h[i] >= tp_px:
                    close_pos(i, tp_px, "TP", market=False)

        # ---- ۳) سیگنال این کندل → سفارش برای open کندل بعد
        if i < end - 1:
            if units > 0 and exit_[i]:
                pend_exit = True
            elif units == 0 and entry[i]:
                pend_entry = True

        equity[i - start] = cash + units * c[i]

    # بستن پوزیشن باز در انتهای بازه (با کارمزد)
    if units > 0 and end > start:
        close_pos(end - 1, c[end - 1], "EOD")
        equity[-1] = cash
    return equity, trades


# ------------------------------------------------------------------ آمار
def bars_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 3:
        return 365.0
    secs = float(np.median(np.diff(index.values).astype("timedelta64[s]").astype(float)))
    if secs <= 0:
        return 365.0
    return 365.25 * 86400 / secs  # بازار کریپتو ۲۴/۷


def compute_stats(equity: np.ndarray, trades: List[dict], capital: float,
                  index: pd.DatetimeIndex, close: np.ndarray) -> dict:
    eq = pd.Series(equity, dtype=float)
    final = float(eq.iloc[-1]) if len(eq) else float(capital)
    ret = (final - capital) / capital * 100 if capital else 0.0
    peak = eq.cummax() if len(eq) else eq
    max_dd = float(((eq - peak) / peak * 100).min()) if len(eq) else 0.0

    pnls = [t["pnl"] for t in trades]
    wins = [x for x in pnls if x > 0]
    losses = [x for x in pnls if x <= 0]
    n = len(pnls)
    gross_win, gross_loss = sum(wins), -sum(losses)
    if gross_loss > 0:
        pf = gross_win / gross_loss
    else:
        pf = PF_CAP if gross_win > 0 else 0.0
    pf = min(pf, PF_CAP)

    rets = eq.pct_change().dropna()
    sharpe = 0.0
    if len(rets) > 5 and rets.std() > 0:
        sharpe = float(rets.mean() / rets.std() * math.sqrt(bars_per_year(index)))

    bh = (close[-1] / close[0] - 1) * 100 if len(close) > 1 and close[0] > 0 else 0.0
    bars_in = sum(t["bars"] for t in trades)
    return {
        "initial_capital": float(capital),
        "final_capital": round(final, 4),
        "total_return_pct": round(float(ret), 2),
        "max_drawdown_pct": round(max_dd, 2),
        "winrate": round(len(wins) / n * 100, 1) if n else 0.0,
        "total_trades": int(n),
        "avg_win": round(float(np.mean(wins)), 4) if wins else 0.0,
        "avg_loss": round(float(np.mean(losses)), 4) if losses else 0.0,
        "profit_factor": round(float(pf), 2),
        "sharpe": round(sharpe, 2),
        "buy_hold_return_pct": round(float(bh), 2),
        "exposure_pct": round(bars_in / max(len(eq), 1) * 100, 1),
    }


def score_stats(s: dict) -> float:
    """امتیاز ترکیبی برای رتبه‌بندی (روی داده‌ی آموزش استفاده می‌شود)."""
    trades = s["total_trades"]
    score = (s["total_return_pct"] * 0.45 + s["sharpe"] * 7
             - abs(s["max_drawdown_pct"]) * 0.4 + (s["winrate"] - 50) * 0.12)
    if trades < 5:
        score -= 30
    elif trades < 8:
        score -= 12
    elif trades < 12:
        score -= 4
    if trades > 120:
        score -= 10
    if s["profit_factor"] > 1.5:
        score += 5
    if s["profit_factor"] > 2.0:
        score += 4
    return round(score, 2)


# ------------------------------------------------------------------ API اصلی
def run_backtest(df: pd.DataFrame, strategy: str, params: Optional[dict] = None,
                 capital: float = 20.0, fee: float = 0.0025, size_pct: float = 100.0,
                 sl: Optional[float] = None, tp: Optional[float] = None,
                 vol_filter: Optional[Tuple[int, float]] = None,
                 start: int = 0, end: Optional[int] = None,
                 prepared: Optional[pd.DataFrame] = None, slippage: float = 0.0):
    """
    بک‌تست کامل. اگر start/end داده شود فقط همان بازه معامله می‌شود ولی اندیکاتورها روی
    کل df (با warm-up) حساب شده‌اند.
    خروجی: dict شامل equity (Series)، trades (DataFrame)، stats، df (داده‌ی همراه اندیکاتورها) یا None.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"استراتژی نامعتبر: {strategy}")
    d = prepared if prepared is not None else compute_indicators(df, strategy, params)
    entry, exit_, first_valid = generate_signals(d, strategy, params, vol_filter)
    n = len(d)
    end = n if end is None else min(end, n)
    start = max(start, first_valid)
    if end - start < 5:
        return None
    equity, trades = simulate(d, entry, exit_, start, end, capital, fee, size_pct, sl, tp, slippage)
    idx = d.index[start:end]
    stats = compute_stats(equity, trades, capital, idx, d["close"].to_numpy(float)[start:end])
    return {
        "equity": pd.Series(equity, index=idx, name="equity"),
        "trades": pd.DataFrame(trades),
        "stats": stats,
        "df": d,
        "start": start,
        "end": end,
    }
