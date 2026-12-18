"""
Formula Engine - موتور پیدا کردن بهترین فرمول معاملاتی
از Optuna برای بهینه‌سازی بیزی استفاده می‌کند.
اگر Optuna نصب نباشد، Grid Search ساده اجرا می‌شود.
"""

import pandas as pd
import numpy as np
import requests
import time
import json
import os
from datetime import datetime
from itertools import product
import warnings
warnings.filterwarnings("ignore")

# تلاش برای وارد کردن Optuna
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

HISTORY_FILE = "backtest_history.json"
RESULTS_FILE = "formula_results.json"

COINS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "TRX", "LINK", "AVAX"]

# ==================== داده ====================
def fetch_data(coin: str, days: int = 400, resolution: str = "D"):
    symbol = f"{coin}USDT"
    base_url = "https://apiv2.nobitex.ir/market/udf/history"
    end_ts = int(time.time())
    start_ts = end_ts - (days * 86400)
    all_t, all_o, all_h, all_l, all_c, all_v = [], [], [], [], [], []
    current_to = end_ts

    for _ in range(15):
        params = {"symbol": symbol, "resolution": resolution, "from": start_ts, "to": current_to}
        try:
            r = requests.get(base_url, params=params, headers={"User-Agent": "FormulaEngine/1.0"}, timeout=12)
            data = r.json()
            if data.get("s") != "ok" or not data.get("t"):
                break
            all_t = data["t"] + all_t
            all_o = data["o"] + all_o
            all_h = data["h"] + all_h
            all_l = data["l"] + all_l
            all_c = data["c"] + all_c
            all_v = data.get("v", [0]*len(data["t"])) + all_v
            if len(data["t"]) < 500:
                break
            current_to = min(data["t"]) - 1
            time.sleep(0.25)
        except:
            break

    if not all_t:
        # fallback yfinance
        try:
            import yfinance as yf
            df = yf.Ticker(f"{coin}-USD").history(period=f"{days}d", interval="1d")
            if df.empty:
                return None
            df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
            return df[["open", "high", "low", "close", "volume"]]
        except:
            return None

    df = pd.DataFrame({
        "open": [float(x) for x in all_o],
        "high": [float(x) for x in all_h],
        "low": [float(x) for x in all_l],
        "close": [float(x) for x in all_c],
        "volume": [float(x) for x in all_v],
    }, index=pd.to_datetime(all_t, unit="s"))
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


# ==================== اندیکاتور + سیگنال ====================
def prepare(df, p):
    d = df.copy()
    if "sma_fast" in p:
        d["sma_f"] = d["close"].rolling(p["sma_fast"]).mean()
        d["sma_s"] = d["close"].rolling(p["sma_slow"]).mean()
    if "ema_fast" in p:
        d["ema_f"] = d["close"].ewm(span=p["ema_fast"], adjust=False).mean()
        d["ema_s"] = d["close"].ewm(span=p["ema_slow"], adjust=False).mean()
    if "rsi_period" in p:
        delta = d["close"].diff()
        gain = delta.clip(lower=0).rolling(p["rsi_period"]).mean()
        loss = (-delta.clip(upper=0)).rolling(p["rsi_period"]).mean()
        d["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    if "macd_fast" in p:
        ef = d["close"].ewm(span=p["macd_fast"], adjust=False).mean()
        es = d["close"].ewm(span=p["macd_slow"], adjust=False).mean()
        d["macd"] = ef - es
        d["macd_sig"] = d["macd"].ewm(span=p.get("macd_signal", 9), adjust=False).mean()
    if "bb_period" in p:
        mid = d["close"].rolling(p["bb_period"]).mean()
        std = d["close"].rolling(p["bb_period"]).std()
        d["bb_up"] = mid + p.get("bb_std", 2) * std
        d["bb_lo"] = mid - p.get("bb_std", 2) * std
    if "atr_period" in p:
        tr = pd.concat([
            d["high"] - d["low"],
            (d["high"] - d["close"].shift()).abs(),
            (d["low"] - d["close"].shift()).abs()
        ], axis=1).max(axis=1)
        d["atr"] = tr.rolling(p["atr_period"]).mean()
    return d.dropna()


def backtest(df, strategy, p, capital=20.0, fee=0.0025, sl=None, tp=None):
    d = prepare(df, p)
    if len(d) < 50:
        return None

    cash = capital
    pos = 0.0
    entry = 0.0
    equity = []
    wins = losses = 0
    pnls = []

    for i in range(1, len(d)):
        row, prev = d.iloc[i], d.iloc[i-1]
        price = row["close"]
        sig = 0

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
            elif (row["ema_f"] < row["ema_s"] or prev["rsi"] > p["rsi_ob"]) and row["rsi"] <= p["rsi_ob"] and pos > 0:
                sig = -1
        elif strategy == "ema_atr":
            # ورود با کراس EMA + فیلتر ATR (نوسان کافی)
            atr_ok = row["atr"] > d["atr"].rolling(20).mean().iloc[i] * 0.8 if "atr" in row else True
            if prev["ema_f"] <= prev["ema_s"] and row["ema_f"] > row["ema_s"] and atr_ok:
                sig = 1
            elif prev["ema_f"] >= prev["ema_s"] and row["ema_f"] < row["ema_s"]:
                sig = -1

        # ریسک
        if pos > 0:
            pnl_pct = (price - entry) / entry
            if sl and pnl_pct <= -sl / 100:
                sig = -1
            if tp and pnl_pct >= tp / 100:
                sig = -1

        if sig == 1 and pos == 0:
            cost = cash * (1 + fee)
            if cost <= cash * 1.001:
                pos = cash / price
                cash = 0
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
            pos = 0
            entry = 0

        equity.append(cash + pos * price)

    if pos > 0:
        proceeds = pos * d.iloc[-1]["close"] * (1 - fee)
        pnl = proceeds - (pos * entry)
        pnls.append(pnl)
        if pnl > 0:
            wins += 1
        else:
            losses += 1
        cash = proceeds

    final = cash
    ret = (final - capital) / capital * 100
    eq = pd.Series(equity)
    peak = eq.cummax()
    dd = ((eq - peak) / peak * 100).min() if len(eq) else 0
    total_trades = wins + losses
    winrate = wins / total_trades * 100 if total_trades else 0
    pf = abs(sum(p for p in pnls if p > 0) / sum(p for p in pnls if p < 0)) if any(p < 0 for p in pnls) else (float("inf") if any(p > 0 for p in pnls) else 0)
    returns = eq.pct_change().dropna()
    sharpe = (returns.mean() / returns.std() * np.sqrt(365)) if len(returns) > 5 and returns.std() > 0 else 0

    # امتیاز ترکیبی (برای بهینه‌سازی)
    score = ret * 0.5 + sharpe * 10 - abs(dd) * 0.3 + (winrate - 50) * 0.2
    if total_trades < 5:
        score -= 30  # جریمه ترید خیلی کم
    if total_trades > 80:
        score -= 10  # جریمه ترید بیش از حد

    return {
        "return": round(ret, 2),
        "max_dd": round(dd, 2),
        "winrate": round(winrate, 1),
        "trades": total_trades,
        "profit_factor": round(pf, 2) if pf != float("inf") else 999,
        "sharpe": round(sharpe, 2),
        "final_capital": round(final, 3),
        "score": round(score, 2)
    }


# ==================== تعریف فضای جستجو ====================
STRATEGY_SPACES = {
    "sma_cross": {
        "sma_fast": [5, 8, 10, 12, 15, 20],
        "sma_slow": [20, 30, 40, 50, 60, 80],
        "sl": [None, 2, 3, 4, 5],
        "tp": [None, 4, 6, 8, 10],
    },
    "ema_cross": {
        "ema_fast": [5, 8, 12, 15, 20],
        "ema_slow": [20, 26, 30, 40, 50],
        "sl": [None, 2, 3, 4, 5],
        "tp": [None, 4, 6, 8, 12],
    },
    "rsi": {
        "rsi_period": [7, 10, 14, 21],
        "rsi_os": [20, 25, 30, 35],
        "rsi_ob": [65, 70, 75, 80],
        "sl": [None, 3, 4, 5],
        "tp": [None, 5, 8, 10],
    },
    "macd": {
        "macd_fast": [8, 12, 16],
        "macd_slow": [21, 26, 30],
        "macd_signal": [7, 9, 12],
        "sl": [None, 3, 4, 5],
        "tp": [None, 6, 8, 12],
    },
    "bollinger": {
        "bb_period": [15, 20, 25],
        "bb_std": [1.5, 2.0, 2.5],
        "sl": [None, 3, 4],
        "tp": [None, 5, 8],
    },
    "rsi_ema": {
        "ema_fast": [8, 12, 15],
        "ema_slow": [26, 30, 40],
        "rsi_period": [10, 14],
        "rsi_os": [25, 30, 35],
        "rsi_ob": [65, 70, 75],
        "sl": [None, 3, 4, 5],
        "tp": [None, 6, 8, 10],
    },
    "ema_atr": {
        "ema_fast": [8, 12, 15],
        "ema_slow": [26, 30, 40],
        "atr_period": [10, 14],
        "sl": [2, 3, 4, 5],
        "tp": [5, 8, 10, 12],
    },
}


def sample_params(strategy, trial=None):
    space = STRATEGY_SPACES[strategy]
    p = {}
    for k, vals in space.items():
        if k in ("sl", "tp"):
            continue
        if trial and HAS_OPTUNA:
            p[k] = trial.suggest_categorical(k, vals)
        else:
            p[k] = np.random.choice(vals)
    # sl / tp
    sl_opts = space.get("sl", [None])
    tp_opts = space.get("tp", [None])
    if trial and HAS_OPTUNA:
        p["sl"] = trial.suggest_categorical("sl", sl_opts)
        p["tp"] = trial.suggest_categorical("tp", tp_opts)
    else:
        p["sl"] = np.random.choice(sl_opts)
        p["tp"] = np.random.choice(tp_opts)
    return p


# ==================== بهینه‌سازی یک ارز ====================
def optimize_coin(coin, days=400, n_trials=40, capital=20.0, progress_callback=None):
    df = fetch_data(coin, days=days)
    if df is None or len(df) < 100:
        return None

    # تقسیم داده برای Walk-Forward (۷۰٪ train / ۳۰٪ test)
    split = int(len(df) * 0.7)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]

    results = []

    for strat in STRATEGY_SPACES.keys():
        best_score = -9999
        best_params = None
        best_train = None

        if HAS_OPTUNA:
            def objective(trial):
                p = sample_params(strat, trial)
                sl, tp = p.pop("sl", None), p.pop("tp", None)
                res = backtest(train_df, strat, p, capital=capital, sl=sl, tp=tp)
                if res is None:
                    return -999
                return res["score"]

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
            best_params = study.best_params
            # جدا کردن sl/tp
            sl = best_params.pop("sl", None)
            tp = best_params.pop("tp", None)
            best_train = backtest(train_df, strat, best_params, capital=capital, sl=sl, tp=tp)
        else:
            # Grid / Random search ساده
            for _ in range(n_trials):
                p = sample_params(strat)
                sl, tp = p.pop("sl", None), p.pop("tp", None)
                res = backtest(train_df, strat, p, capital=capital, sl=sl, tp=tp)
                if res and res["score"] > best_score:
                    best_score = res["score"]
                    best_params = p.copy()
                    best_params["sl"] = sl
                    best_params["tp"] = tp
                    best_train = res

            if best_params:
                sl = best_params.pop("sl", None)
                tp = best_params.pop("tp", None)

        if best_train is None or best_params is None:
            continue

        # تست روی داده دیده نشده (Walk-Forward)
        test_res = backtest(test_df, strat, best_params, capital=capital, sl=sl, tp=tp)
        if test_res is None:
            continue

        results.append({
            "coin": coin,
            "strategy": strat,
            "params": {**best_params, "sl": sl, "tp": tp},
            "train": best_train,
            "test": test_res,
            "robust_score": round(test_res["score"] * 0.7 + best_train["score"] * 0.3, 2)
        })

        if progress_callback:
            progress_callback(coin, strat)

    if not results:
        return None

    # بهترین استراتژی برای این ارز (بر اساس robust_score)
    results.sort(key=lambda x: x["robust_score"], reverse=True)
    return results


# ==================== اجرای کامل ====================
def run_full_search(coins=None, days=400, n_trials=30, capital=20.0, progress_callback=None):
    if coins is None:
        coins = COINS
    all_results = []
    for coin in coins:
        print(f"🔍 در حال بهینه‌سازی {coin} ...")
        res = optimize_coin(coin, days=days, n_trials=n_trials, capital=capital, progress_callback=progress_callback)
        if res:
            all_results.extend(res)
            best = res[0]
            print(f"   ✅ بهترین: {best['strategy']} | Test Return: {best['test']['return']}% | Score: {best['robust_score']}")

    all_results.sort(key=lambda x: x["robust_score"], reverse=True)

    # ذخیره
    output = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "settings": {"days": days, "n_trials": n_trials, "capital": capital, "optuna": HAS_OPTUNA},
        "results": all_results
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)

    return output


def format_top_formulas(results, top_n=10):
    lines = ["🏆 <b>بهترین فرمول‌های پیدا شده</b>\n"]
    for i, r in enumerate(results[:top_n], 1):
        t = r["test"]
        lines.append(
            f"{i}. <b>{r['coin']}</b> | {r['strategy']}\n"
            f"   بازدهی تست: <b>{t['return']:+.1f}%</b> | Winrate: {t['winrate']}% | "
            f"DD: {t['max_dd']}% | ترید: {t['trades']}\n"
            f"   پارامترها: <code>{r['params']}</code>\n"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print("=" * 50)
    print("موتور فرمول‌یاب | Formula Engine")
    print(f"Optuna: {'فعال ✅' if HAS_OPTUNA else 'غیرفعال (Grid Search)'}")
    print("=" * 50)
    out = run_full_search(n_trials=25, days=365)
    print("\n" + format_top_formulas(out["results"], 15))
    print(f"\nنتایج در {RESULTS_FILE} ذخیره شد.")
