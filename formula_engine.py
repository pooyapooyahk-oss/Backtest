"""
Formula Engine - موتور پیدا کردن بهترین فرمول معاملاتی
Optuna + Walk-Forward + ذخیره تاریخچه + تلگرام
"""

import pandas as pd
import numpy as np
import requests
import time
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


def _num(v, default=None, as_int=False):
    """تبدیل امن به عدد (رشته/numpy هم قبول می‌کند)"""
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
    """همه پارامترهای شناخته‌شده را به نوع درست تبدیل می‌کند"""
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


HISTORY_FILE = "backtest_history.json"
RESULTS_FILE = "formula_results.json"

COINS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "TRX", "LINK", "AVAX"]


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
    history = history[:300]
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


def fetch_data(coin: str, days: int = 400, resolution: str = "D"):
    symbol = f"{coin}USDT"
    base_url = "https://apiv2.nobitex.ir/market/udf/history"
    end_ts = int(time.time())
    start_ts = end_ts - (days * 86400)
    all_t, all_o, all_h, all_l, all_c, all_v = [], [], [], [], [], []
    current_to = end_ts

    for _ in range(12):
        params = {"symbol": symbol, "resolution": resolution, "from": start_ts, "to": current_to}
        try:
            r = requests.get(base_url, params=params, headers={"User-Agent": "FormulaEngine/2.0"}, timeout=10)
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
            if len(data["t"]) < 500:
                break
            current_to = min(data["t"]) - 1
            time.sleep(0.2)
        except Exception:
            break

    if all_t and len(all_t) > 30:
        df = pd.DataFrame({
            "open": [float(x) for x in all_o],
            "high": [float(x) for x in all_h],
            "low": [float(x) for x in all_l],
            "close": [float(x) for x in all_c],
            "volume": [float(x) for x in all_v],
        }, index=pd.to_datetime(all_t, unit="s"))
        df = df[~df.index.duplicated(keep="first")].sort_index()
        return df, "nobitex"

    try:
        import yfinance as yf
        t = yf.Ticker(f"{coin}-USD")
        df = t.history(period=f"{min(days, 730)}d", interval="1d")
        if df is None or df.empty or len(df) < 30:
            return None, None
        df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
        df = df[["open", "high", "low", "close", "volume"]].dropna()
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        return df, "yfinance"
    except Exception:
        return None, None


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
    return d.dropna()


def backtest(df, strategy, p, capital=20.0, fee=0.0025, sl=None, tp=None):
    p = _coerce_params(p)
    sl = _num(sl, default=None, as_int=False)
    tp = _num(tp, default=None, as_int=False)
    # اگر rsi_os/ob نبود مقدار پیش‌فرض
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
    sharpe = float(returns.mean() / returns.std() * np.sqrt(365)) if len(returns) > 5 and returns.std() > 0 else 0

    score = ret * 0.5 + sharpe * 8 - abs(dd) * 0.35 + (winrate - 50) * 0.15
    if total_trades < 4:
        score -= 25
    if total_trades > 100:
        score -= 8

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


STRATEGY_SPACES = {
    "sma_cross": {
        "sma_fast": [5, 8, 10, 12, 15, 20],
        "sma_slow": [25, 30, 40, 50, 60],
        "sl": [None, 2.5, 3.5, 5],
        "tp": [None, 5, 8, 12],
    },
    "ema_cross": {
        "ema_fast": [5, 8, 12, 15],
        "ema_slow": [21, 26, 35, 50],
        "sl": [None, 2.5, 3.5, 5],
        "tp": [None, 5, 8, 12],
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
        "sl": [None, 3, 4],
        "tp": [None, 6, 10],
    },
    "bollinger": {
        "bb_period": [15, 20, 25],
        "bb_std": [1.5, 2.0, 2.5],
        "sl": [None, 3, 4],
        "tp": [None, 5, 8],
    },
    "rsi_ema": {
        "ema_fast": [8, 12],
        "ema_slow": [26, 35],
        "rsi_period": [10, 14],
        "rsi_os": [25, 30, 35],
        "rsi_ob": [65, 70, 75],
        "sl": [None, 3, 4],
        "tp": [None, 6, 10],
    },
    "ema_atr": {
        "ema_fast": [8, 12],
        "ema_slow": [26, 35],
        "atr_period": [10, 14],
        "sl": [2.5, 3.5, 5],
        "tp": [5, 8, 12],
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


def optimize_coin(coin, days=365, n_trials=20, capital=20.0,
                  bot_token=None, chat_id=None, progress_callback=None):
    df, src = fetch_data(coin, days=days)
    if df is None or len(df) < 80:
        if progress_callback:
            progress_callback(coin, "no_data")
        return []

    split = int(len(df) * 0.7)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]
    results = []

    for strat in STRATEGY_SPACES.keys():
        best_score = -99999
        best_params_full = None
        best_train = None

        try:
            if HAS_OPTUNA:
                def objective(trial):
                    raw = sample_params(strat, trial)
                    p, sl, tp = _clean_params(raw)
                    res = backtest(train_df, strat, p, capital=capital, sl=sl, tp=tp)
                    return res["score"] if res else -999

                study = optuna.create_study(direction="maximize")
                study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
                raw_best = dict(study.best_params)
                p, sl, tp = _clean_params(raw_best)
                best_train = backtest(train_df, strat, p, capital=capital, sl=sl, tp=tp)
                best_params_full = {**p, "sl": sl, "tp": tp}
            else:
                for _ in range(n_trials):
                    raw = sample_params(strat)
                    p, sl, tp = _clean_params(raw)
                    res = backtest(train_df, strat, p, capital=capital, sl=sl, tp=tp)
                    if res and res["score"] > best_score:
                        best_score = res["score"]
                        best_train = res
                        best_params_full = {**p, "sl": sl, "tp": tp}

            if not best_train or not best_params_full:
                continue

            p, sl, tp = _clean_params(_coerce_params(best_params_full))
            test_res = backtest(test_df, strat, p, capital=capital, sl=sl, tp=tp)
            if not test_res:
                continue
            # نتایج بدون ترید را رد کن (سیگنال تولید نشده)
            if test_res.get("trades", 0) < 1 and best_train.get("trades", 0) < 1:
                continue

            item = {
                "coin": coin,
                "strategy": strat,
                "params": best_params_full,
                "source": src,
                "train": best_train,
                "test": test_res,
                "robust_score": round(test_res["score"] * 0.7 + best_train["score"] * 0.3, 2),
            }
            results.append(item)

            record = {
                "id": datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{coin}_{strat}",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "coin": coin,
                "timeframe": "روزانه",
                "days": days,
                "strategy": strat,
                "source": src or "unknown",
                "fee_pct": 0.25,
                "position_size": 100,
                "stop_loss": str(best_params_full.get("sl")),
                "take_profit": str(best_params_full.get("tp")),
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
                    "avg_win": 0,
                    "avg_loss": 0,
                },
                "train_return": best_train["return"],
                "test_return": test_res["return"],
                "robust_score": item["robust_score"],
                "from_engine": True,
            }
            add_to_history(record)

            if bot_token and chat_id:
                msg = (
                    f"🔬 <b>موتور فرمول</b> | {coin} | {strat}\n"
                    f"بازدهی تست: <b>{test_res['return']:+.1f}%</b>\n"
                    f"Train: {best_train['return']:+.1f}% | DD: {test_res['max_dd']}%\n"
                    f"Winrate: {test_res['winrate']}% | ترید: {test_res['trades']}\n"
                    f"امتیاز پایداری: {item['robust_score']}\n"
                    f"پارامتر: <code>{best_params_full}</code>"
                )
                send_telegram(bot_token, chat_id, msg)

        except Exception:
            if progress_callback:
                progress_callback(coin, f"error:{strat}")
            continue

        if progress_callback:
            progress_callback(coin, strat)

    results.sort(key=lambda x: x["robust_score"], reverse=True)
    return results


def run_full_search(coins=None, days=365, n_trials=20, capital=20.0,
                    bot_token=None, chat_id=None, progress_callback=None):
    if coins is None:
        coins = COINS
    all_results = []

    for coin in coins:
        try:
            res = optimize_coin(
                coin, days=days, n_trials=n_trials, capital=capital,
                bot_token=bot_token, chat_id=chat_id,
                progress_callback=progress_callback,
            )
            if res:
                all_results.extend(res)
        except Exception:
            if progress_callback:
                progress_callback(coin, "failed")
            continue

    all_results.sort(key=lambda x: x["robust_score"], reverse=True)

    output = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "settings": {
            "days": days, "n_trials": n_trials, "capital": capital,
            "optuna": HAS_OPTUNA, "coins": coins,
        },
        "results": all_results,
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)

    if bot_token and chat_id and all_results:
        msg = format_top_formulas(all_results, top_n=10)
        send_telegram(bot_token, chat_id, msg)

    return output


def format_top_formulas(results, top_n=10):
    lines = ["🏆 <b>بهترین فرمول‌های پیدا شده</b>\n"]
    for i, r in enumerate(results[:top_n], 1):
        t = r["test"]
        lines.append(
            f"{i}. <b>{r['coin']}</b> | {r['strategy']}\n"
            f"   بازدهی تست: <b>{t['return']:+.1f}%</b> | WR: {t['winrate']}% | "
            f"DD: {t['max_dd']}% | ترید: {t['trades']}\n"
            f"   <code>{r['params']}</code>\n"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print("Formula Engine | Optuna:", HAS_OPTUNA)
    out = run_full_search(coins=["BTC", "ETH"], n_trials=12, days=300)
    print(format_top_formulas(out["results"], 10))
    print("Saved to", RESULTS_FILE)
