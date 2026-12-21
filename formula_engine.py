"""
موتور فرمول‌یاب v4 (Walk-Forward واقعی)

روش:
  1. داده به دو بخش تقسیم می‌شود: ۶۰٪ اول = آموزش، ۴۰٪ آخر = تست (out-of-sample).
  2. پارامترها «فقط» روی بخش آموزش بهینه می‌شوند.
  3. بهترین پارامتر روی بخش تست که هیچ‌وقت دیده نشده ارزیابی می‌شود (در ۲ پنجره‌ی پشت‌سرهم برای سنجش ثبات).
  4. نتیجه با «خرید و نگهداری» در همان بازه مقایسه می‌شود.

هشدار: اگر روی ده‌ها ارز/استراتژی/تایم‌فریم جستجو کنید و بهترین نتیجه‌ی تست را انتخاب کنید، باز هم
مقداری انتخاب‌گرایی (selection bias) وجود دارد. نتیجه را قبل از استفاده‌ی واقعی روی داده‌ی تازه بسنجید.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Callable, Dict, List, Optional

import numpy as np

import engine
import storage
from market_data import RESOLUTION_SECONDS, fetch_ohlc

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:  # pragma: no cover
    HAS_OPTUNA = False

HISTORY_FILE = storage.HISTORY_FILE
RESULTS_FILE = storage.RESULTS_FILE
load_history, save_history, add_to_history = storage.load_history, storage.save_history, storage.add_to_history
send_telegram = storage.send_telegram

COINS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "TRX", "LINK", "AVAX"]

# min_bars: حداقل کندل لازم برای اینکه آموزش و تست هر دو معنی‌دار باشند
TIMEFRAMES = {
    "1h": {"resolution": "60",  "label": "۱ ساعته", "min_bars": 600},
    "4h": {"resolution": "240", "label": "۴ ساعته", "min_bars": 400},
    "1d": {"resolution": "D",   "label": "روزانه",  "min_bars": 250},
    "1w": {"resolution": "W",   "label": "هفتگی",   "min_bars": 100},
}
DEFAULT_PERIODS = [180, 365, 500]

TRAIN_FRAC = 0.60
N_TEST_WINDOWS = 2
FEE = 0.0025  # کارمزد هر طرف معامله (۰.۲۵٪)

STRATEGY_SPACES = {
    "sma_cross": {"sma_fast": [5, 8, 10, 12, 15, 20], "sma_slow": [25, 30, 40, 50, 60],
                  "sl": [None, 2.5, 3.5, 5, 7], "tp": [None, 5, 8, 12, 15]},
    "ema_cross": {"ema_fast": [5, 8, 12, 15, 20], "ema_slow": [21, 26, 35, 50],
                  "sl": [None, 2.5, 3.5, 5, 7], "tp": [None, 5, 8, 12, 15]},
    "rsi": {"rsi_period": [7, 10, 14, 21], "rsi_os": [20, 25, 30, 35], "rsi_ob": [65, 70, 75, 80],
            "sl": [None, 3, 4, 5], "tp": [None, 6, 9, 12]},
    "macd": {"macd_fast": [8, 12], "macd_slow": [21, 26], "macd_signal": [7, 9],
             "sl": [None, 3, 4, 5], "tp": [None, 6, 10, 12]},
    "bollinger": {"bb_period": [15, 20, 25], "bb_std": [1.5, 2.0, 2.5],
                  "sl": [None, 3, 4, 5], "tp": [None, 5, 8, 10]},
    "rsi_ema": {"ema_fast": [8, 12, 15], "ema_slow": [26, 35], "rsi_period": [10, 14],
                "rsi_os": [25, 30, 35], "rsi_ob": [65, 70, 75],
                "sl": [None, 3, 4, 5], "tp": [None, 6, 10, 12]},
    "ema_atr": {"ema_fast": [8, 12, 15], "ema_slow": [26, 35, 50], "atr_period": [10, 14],
                "sl": [2.5, 3.5, 5, 7], "tp": [5, 8, 12, 15]},
    "ema_vol": {"ema_fast": [8, 12, 15], "ema_slow": [26, 35, 50], "vol_ma": [10, 20],
                "sl": [None, 3, 4, 5], "tp": [None, 6, 10, 12]},
}


# ---------------------------------------------------------------- پارامترها
def sample_params(strategy: str, trial=None, rng: Optional[np.random.Generator] = None) -> dict:
    space = STRATEGY_SPACES[strategy]
    p = {}
    for k, vals in space.items():
        if trial is not None:
            p[k] = trial.suggest_categorical(k, list(vals))
        else:
            rng = rng or np.random.default_rng()
            p[k] = vals[int(rng.integers(0, len(vals)))]
    return p


def split_params(p: dict):
    p = dict(p)
    sl = p.pop("sl", None)
    tp = p.pop("tp", None)
    return p, sl, tp


def _score(res: Optional[dict]) -> float:
    return engine.score_stats(res["stats"]) if res else -999.0


# ---------------------------------------------------------------- ارزیابی out-of-sample
def walk_forward_eval(df, strategy: str, params_full: dict, capital: float = 20.0,
                      fee: float = FEE, train_frac: float = TRAIN_FRAC,
                      n_windows: int = N_TEST_WINDOWS) -> Optional[dict]:
    """بهترین پارامتر را فقط روی بخش تست (بعد از train_frac) ارزیابی می‌کند."""
    p, sl, tp = split_params(params_full)
    d = engine.compute_indicators(df, strategy, p)   # اندیکاتورها فقط به گذشته نگاه می‌کنند
    n = len(d)
    split = int(n * train_frac)

    train = engine.run_backtest(df, strategy, p, capital, fee, 100.0, sl, tp, start=0, end=split, prepared=d)
    test = engine.run_backtest(df, strategy, p, capital, fee, 100.0, sl, tp, start=split, end=n, prepared=d)
    if not test:
        return None

    # پنجره‌های پشت‌سرهم داخل بخش تست (برای ثبات)
    edges = np.linspace(split, n, n_windows + 1).astype(int)
    windows = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a >= 20:
            w = engine.run_backtest(df, strategy, p, capital, fee, 100.0, sl, tp, start=a, end=b, prepared=d)
            if w:
                windows.append(w["stats"])
    win_rets = [w["total_return_pct"] for w in windows] or [test["stats"]["total_return_pct"]]

    t = test["stats"]
    avg_ret = float(np.mean(win_rets))
    std_ret = float(np.std(win_rets)) if len(win_rets) > 1 else 0.0
    stability = max(0.0, 1.0 - std_ret / (abs(avg_ret) + 15))
    alpha = t["total_return_pct"] - t["buy_hold_return_pct"]

    robust = engine.score_stats(t) * 0.65 + stability * 25 + min(t["total_trades"], 30) * 0.15
    robust += max(-10.0, min(10.0, alpha * 0.1))
    if t["total_return_pct"] < 0:
        robust -= 8

    return {
        "test": t,
        "train": train["stats"] if train else None,
        "windows": windows,
        "avg_return": round(avg_ret, 2),
        "stability": round(stability, 3),
        "alpha_vs_buy_hold": round(alpha, 2),
        "robust_score": round(robust, 2),
        "train_end": str(d.index[split - 1]) if split > 0 else None,
        "test_start": str(d.index[split]) if split < n else None,
    }


# ---------------------------------------------------------------- بهینه‌سازی یک ارز/تایم‌فریم
def _fetch_days_for(tf_key: str, days: int) -> int:
    tf = TIMEFRAMES[tf_key]
    bar_days = RESOLUTION_SECONDS[tf["resolution"]] / 86400
    return int(max(days, math.ceil(tf["min_bars"] * bar_days * 1.15)))


def optimize_coin_tf(coin: str, timeframe_key: str = "1d", days: int = 400,
                     n_trials: int = 25, capital: float = 20.0,
                     strategies: Optional[List[str]] = None,
                     bot_token: str = None, chat_id: str = None,
                     progress_callback: Optional[Callable] = None,
                     fee: float = FEE, seed: Optional[int] = 42,
                     source: str = "nobitex", _df=None) -> List[Dict]:
    """progress_callback(coin, tf_key, strategy, status) بعد از هر استراتژی صدا زده می‌شود."""
    tf = TIMEFRAMES.get(timeframe_key, TIMEFRAMES["1d"])
    strategies = strategies or list(STRATEGY_SPACES)

    def tick(strat, status):
        if progress_callback:
            progress_callback(coin, timeframe_key, strat, status)

    fetch_days = _fetch_days_for(timeframe_key, days)
    if _df is not None:
        df, src = _df, "custom"
    else:
        df, src = fetch_ohlc(coin, tf["resolution"], fetch_days, source)
    if df is None or len(df) < tf["min_bars"]:
        for s in strategies:
            tick(s, "no_data")
        return []

    split = int(len(df) * TRAIN_FRAC)
    results = []
    for strat in strategies:
        try:
            rng = np.random.default_rng(seed)
            best_p, best_score = None, -1e9

            def evaluate_train(p_full):
                p, sl, tp = split_params(p_full)
                r = engine.run_backtest(df, strat, p, capital, fee, 100.0, sl, tp, start=0, end=split)
                return _score(r)

            if HAS_OPTUNA:
                sampler = optuna.samplers.TPESampler(seed=seed)
                study = optuna.create_study(direction="maximize", sampler=sampler)
                study.optimize(lambda tr: evaluate_train(sample_params(strat, tr)),
                               n_trials=n_trials, show_progress_bar=False)
                best_p, best_score = dict(study.best_params), study.best_value
            else:
                for _ in range(n_trials):
                    cand = sample_params(strat, rng=rng)
                    sc = evaluate_train(cand)
                    if sc > best_score:
                        best_p, best_score = cand, sc

            if not best_p or best_score <= -900:
                tick(strat, "no_valid_params")
                continue

            ev = walk_forward_eval(df, strat, best_p, capital, fee)
            if not ev or ev["test"]["total_trades"] < 2:
                tick(strat, "too_few_trades")
                continue

            t = ev["test"]
            item = {
                "coin": coin, "strategy": strat,
                "timeframe": timeframe_key, "timeframe_label": tf["label"],
                "days": fetch_days, "params": best_p, "source": src,
                "test": {"return": t["total_return_pct"], "max_dd": t["max_drawdown_pct"],
                         "winrate": t["winrate"], "trades": t["total_trades"],
                         "profit_factor": t["profit_factor"], "sharpe": t["sharpe"],
                         "final_capital": t["final_capital"]},
                "train_return": (ev["train"] or {}).get("total_return_pct"),
                "buy_hold_return": t["buy_hold_return_pct"],
                "alpha_vs_buy_hold": ev["alpha_vs_buy_hold"],
                "beats_buy_hold": ev["alpha_vs_buy_hold"] > 0,
                "avg_return": ev["avg_return"],
                "avg_trades": t["total_trades"],
                "avg_dd": t["max_drawdown_pct"],
                "avg_winrate": t["winrate"],
                "stability": ev["stability"],
                "robust_score": ev["robust_score"],
                "train_end": ev["train_end"], "test_start": ev["test_start"],
            }
            results.append(item)

            key = f"{coin}|{timeframe_key}|{strat}|{sorted(best_p.items(), key=lambda kv: kv[0])}|{df.index[-1]}"
            if not any(h.get("key") == key for h in storage.load_history()[:100]):
                storage.add_to_history({
                    "id": datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{coin}_{timeframe_key}_{strat}",
                    "key": key,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "coin": coin, "timeframe": tf["label"], "timeframe_key": timeframe_key,
                    "days": fetch_days, "strategy": engine.STRATEGY_LABELS.get(strat, strat), "source": src,
                    "fee_pct": fee * 100, "params": best_p,
                    "stats": {k: v for k, v in t.items()},
                    "avg_return": ev["avg_return"], "stability": ev["stability"],
                    "robust_score": ev["robust_score"], "from_engine": True,
                    "out_of_sample": True,
                })
            tick(strat, "ok")
        except Exception as e:  # خطا در یک استراتژی نباید کل جستجو را متوقف کند
            storage.log.warning("خطا در %s/%s/%s: %s", coin, timeframe_key, strat, repr(e)[:200])
            tick(strat, f"error:{type(e).__name__}")

    results.sort(key=lambda x: x["robust_score"], reverse=True)
    return results


# ---------------------------------------------------------------- جستجوی کامل
def run_full_search(coins=None, days=365, n_trials=20, capital=20.0,
                    timeframes=None, periods=None, strategies=None,
                    bot_token=None, chat_id=None,
                    progress_callback: Optional[Callable] = None,
                    fee: float = FEE, seed: Optional[int] = 42, source: str = "nobitex"):
    """
    progress_callback(done, total, coin, tf_key, strategy, status)
    """
    coins = coins or COINS
    timeframes = timeframes or ["1d"]
    periods = periods or [days]
    strat_list = strategies or list(STRATEGY_SPACES)
    total = len(coins) * len([t for t in timeframes if t in TIMEFRAMES]) * len(periods) * len(strat_list)
    done = [0]

    def on_step(coin, tf_key, strat, status):
        done[0] += 1
        if progress_callback:
            progress_callback(done[0], total, coin, tf_key, strat, status)

    all_results = []
    for coin in coins:
        for tf_key in timeframes:
            if tf_key not in TIMEFRAMES:
                continue
            for period in periods:
                try:
                    all_results.extend(optimize_coin_tf(
                        coin, tf_key, period, n_trials, capital, strat_list,
                        progress_callback=on_step, fee=fee, seed=seed, source=source))
                except Exception as e:
                    storage.log.warning("job failed %s/%s/%s: %s", coin, tf_key, period, repr(e)[:200])

    all_results.sort(key=lambda x: x["robust_score"], reverse=True)
    output = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine_version": "4.0",
        "method": f"train {int(TRAIN_FRAC*100)}% / out-of-sample test {int((1-TRAIN_FRAC)*100)}%",
        "settings": {"days": days, "periods": periods, "n_trials": n_trials, "capital": capital,
                     "fee_per_side": fee, "optuna": HAS_OPTUNA, "coins": coins,
                     "timeframes": timeframes, "strategies": strat_list, "seed": seed},
        "results": all_results,
    }
    storage.save_results(output)
    if bot_token and chat_id and all_results:
        storage.send_telegram(bot_token, chat_id, format_top_formulas(all_results, top_n=10))
    return output


def format_top_formulas(results, top_n=10):
    lines = ["🏆 <b>بهترین فرمول‌ها (نتیجه‌ی out-of-sample)</b>\n"]
    for i, r in enumerate(results[:top_n], 1):
        t = r.get("test") or {}
        flag = "✅" if r.get("beats_buy_hold") else "⚠️"
        lines.append(
            f"{i}. <b>{storage.esc(r['coin'])}</b> | {storage.esc(r.get('timeframe_label', r.get('timeframe', '?')))}"
            f" | {storage.esc(r['strategy'])}\n"
            f"   تست: <b>{t.get('return', 0):+.1f}%</b> | خرید‌ونگهداری: {r.get('buy_hold_return', 0):+.1f}% {flag}\n"
            f"   WR: {t.get('winrate', 0)}% | DD: {t.get('max_dd', 0)}% | ترید: {t.get('trades', 0)}\n"
            f"   ثبات: {r.get('stability', 0)} | امتیاز: {r.get('robust_score', 0)}\n"
            f"   <code>{storage.esc(r['params'])}</code>\n")
    return "\n".join(lines)


def optimize_coin(coin, days=365, n_trials=20, capital=20.0,
                  bot_token=None, chat_id=None, progress_callback=None):
    """رابط قدیمی — فقط تایم‌فریم روزانه."""
    return optimize_coin_tf(coin, "1d", days, n_trials, capital, None, bot_token, chat_id, progress_callback)


if __name__ == "__main__":
    print("Formula Engine v4 | Optuna:", HAS_OPTUNA)
    out = run_full_search(coins=["BTC", "SOL"], timeframes=["1d"], periods=[500], n_trials=12)
    print(format_top_formulas(out["results"], 10))
