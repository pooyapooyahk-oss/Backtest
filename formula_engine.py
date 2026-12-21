"""
موتور فرمول‌یاب v5 — Walk-Forward چندمرحله‌ای (Expanding) با انتخاب پارامتر پایدار

روش:
  * ۴۰٪ اول داده فقط آموزش اولیه است. ۶۰٪ باقی‌مانده به N بخش (fold) تقسیم می‌شود.
  * برای هر fold، پارامتر فقط با داده‌ی «قبل از آن fold» انتخاب می‌شود و روی همان fold تست می‌شود
    (روی همه‌ی داده‌ی تست، نه یک تقسیم تکی). بازدهی نهایی = زنجیره‌ی بازدهی fold ها.
  * انتخاب پارامتر: از میان بهترین کاندیداها، آنی که «همسایه‌هایش» (یک پله کمتر/بیشتر در هر پارامتر)
    هم خوب‌اند انتخاب می‌شود، نه تیزترین قله (قله‌ی تیز معمولاً شانس است).
  * پارامتر پیشنهادی نهایی با همین روش روی کل داده انتخاب می‌شود (`params`).
    آمار out-of-sample مربوط به «روش» (انتخاب مجدد در هر fold) است، نه عدد دقیق این پارامتر.
  * هر نتیجه با «خرید و نگهداری» در همان بازه مقایسه می‌شود.

هشدار: انتخاب بهترین نتیجه از میان ده‌ها ارز/استراتژی/تایم‌فریم هنوز مقداری انتخاب‌گرایی دارد.
"""
from __future__ import annotations

import json
import math
import time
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

# min_bars: حداقل کندل لازم تا آموزش اولیه (۴۰٪) و foldها معنی‌دار باشند
TIMEFRAMES = {
    "1h": {"resolution": "60",  "label": "۱ ساعته", "min_bars": 600},
    "4h": {"resolution": "240", "label": "۴ ساعته", "min_bars": 400},
    "1d": {"resolution": "D",   "label": "روزانه",  "min_bars": 250},
    "1w": {"resolution": "W",   "label": "هفتگی",   "min_bars": 150},
}
DEFAULT_PERIODS = [180, 365, 500]

INITIAL_TRAIN_FRAC = 0.40
N_FOLDS = 3
MIN_OOS_TRADES = 6        # حداقل کل معاملات out-of-sample
TOP_CANDIDATES = 5        # تعداد کاندیدهای برتر برای بررسی همسایه‌ها
FEE = 0.0025              # کارمزد هر طرف
SLIPPAGE = 0.0005         # اسلیپیج هر طرف (۰.۰۵٪)
SCORE_FLOOR = -60.0       # برای جلوگیری از اثر ارزش‌های نامعتبر روی میانگین همسایه‌ها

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


class SearchStopped(Exception):
    """درخواست توقف (کاربر یا محدودیت زمان)."""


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


def param_neighbors(strategy: str, p_full: dict) -> List[dict]:
    """همسایه‌ها: هر بار فقط یک پارامتر یک پله در فضای جستجو بالا یا پایین می‌رود."""
    space = STRATEGY_SPACES[strategy]
    out = []
    for k, vals in space.items():
        vals = list(vals)
        if p_full.get(k) not in vals:
            continue
        i = vals.index(p_full[k])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                q = dict(p_full)
                q[k] = vals[j]
                out.append(q)
    return out


def _pkey(p: dict) -> str:
    return json.dumps(p, sort_keys=True, default=str)


# ---------------------------------------------------------------- تقسیم‌بندی زمانی
def fold_edges(n: int, n_folds: int = N_FOLDS, init_frac: float = INITIAL_TRAIN_FRAC) -> List[int]:
    """مرزها: edges[0]=شروع تست اول، edges[-1]=n. fold k: آموزش [0, edges[k]) و تست [edges[k], edges[k+1])."""
    t0 = int(n * init_frac)
    return [int(x) for x in np.linspace(t0, n, n_folds + 1)]


# ---------------------------------------------------------------- انتخاب پارامتر
def fit_params(df, strategy: str, train_end: int, capital: float, fee: float, slippage: float,
               n_trials: int, seed: Optional[int], should_stop: Optional[Callable[[], bool]] = None) -> Optional[dict]:
    """
    فقط با داده‌ی [0, train_end) بهترین پارامتر پایدار را پیدا می‌کند.
    خروجی: {"params", "train_score", "robustness", "train_stats"} یا None
    """
    cache: Dict[str, tuple] = {}   # کلید پارامتر → (score, p_full)

    def evaluate(p_full: dict) -> float:
        k = _pkey(p_full)
        if k in cache:
            return cache[k][0]
        if should_stop and should_stop():
            raise SearchStopped()
        p, sl, tp = split_params(p_full)
        r = engine.run_backtest(df, strategy, p, capital, fee, 100.0, sl, tp,
                                start=0, end=train_end, slippage=slippage)
        sc = engine.score_stats(r["stats"]) if r else -999.0
        cache[k] = (sc, dict(p_full))
        return sc

    if HAS_OPTUNA:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(lambda tr: evaluate(sample_params(strategy, tr)),
                       n_trials=n_trials, show_progress_bar=False)
    else:
        rng = np.random.default_rng(seed)
        for _ in range(n_trials):
            evaluate(sample_params(strategy, rng=rng))

    valid = [(sc, p) for sc, p in cache.values() if sc > -900]
    if not valid:
        return None
    valid.sort(key=lambda x: x[0], reverse=True)

    best = None
    for sc, p in valid[:TOP_CANDIDATES]:
        neigh = [max(evaluate(q), SCORE_FLOOR) for q in param_neighbors(strategy, p)]
        n_mean = float(np.mean(neigh)) if neigh else sc
        smoothed = 0.5 * sc + 0.5 * n_mean
        robustness = max(0.0, min(1.0, 1.0 - max(0.0, sc - n_mean) / (abs(sc) + 10)))
        if best is None or smoothed > best["smoothed"]:
            best = {"params": p, "train_score": sc, "smoothed": smoothed, "robustness": robustness}

    p, sl, tp = split_params(best["params"])
    train = engine.run_backtest(df, strategy, p, capital, fee, 100.0, sl, tp,
                                start=0, end=train_end, slippage=slippage)
    best["train_stats"] = train["stats"] if train else None
    return best


def _scale(ret_pct: float, from_bars: int, to_bars: int) -> float:
    """بازدهی را به طول بازه‌ی دیگر هم‌مقیاس می‌کند (برای مقایسه‌ی آموزش و تست)."""
    if from_bars <= 0 or to_bars <= 0:
        return 0.0
    g = 1 + ret_pct / 100
    if g <= 0:
        return -100.0
    return round((g ** (to_bars / from_bars) - 1) * 100, 2)


# ---------------------------------------------------------------- Walk-Forward کامل
def walk_forward(df, strategy: str, capital: float = 20.0, fee: float = FEE, slippage: float = SLIPPAGE,
                 n_folds: int = N_FOLDS, n_trials: int = 20, seed: Optional[int] = 42,
                 should_stop: Optional[Callable[[], bool]] = None) -> Optional[dict]:
    n = len(df)
    edges = fold_edges(n, n_folds)
    folds = []
    for k in range(n_folds):
        tr_end, te_start, te_end = edges[k], edges[k], edges[k + 1]
        if te_end - te_start < 15:
            continue
        fit = fit_params(df, strategy, tr_end, capital, fee, slippage, n_trials, seed, should_stop)
        if fit is None:
            return None
        p, sl, tp = split_params(fit["params"])
        test = engine.run_backtest(df, strategy, p, capital, fee, 100.0, sl, tp,
                                   start=te_start, end=te_end, slippage=slippage)
        if test is None:
            return None
        tr = fit["train_stats"]
        folds.append({
            "train_end": str(df.index[tr_end - 1]), "test_start": str(df.index[te_start]),
            "test_end": str(df.index[te_end - 1]), "params": fit["params"],
            "robustness": round(fit["robustness"], 3), "test": test["stats"],
            "train_return_scaled": _scale(tr["total_return_pct"], tr_end, te_end - te_start) if tr else None,
        })
    if not folds:
        return None

    rets = [f["test"]["total_return_pct"] for f in folds]
    total_ret = (float(np.prod([1 + r / 100 for r in rets])) - 1) * 100
    trades = sum(f["test"]["total_trades"] for f in folds)
    wins = sum(f["test"]["winrate"] / 100 * f["test"]["total_trades"] for f in folds)
    close = df["close"].to_numpy(float)
    t0 = edges[0]
    bh = (close[-1] / close[t0 - 1] - 1) * 100 if t0 > 0 and close[t0 - 1] > 0 else 0.0
    mean_ret = float(np.mean(rets))
    std_ret = float(np.std(rets)) if len(rets) > 1 else 0.0
    stability = max(0.0, 1.0 - std_ret / (abs(mean_ret) + 15))
    folds_pos = sum(1 for r in rets if r > 0) / len(rets)
    robustness = float(np.mean([f["robustness"] for f in folds]))
    pseudo = {
        "total_return_pct": round(total_ret, 2),
        "max_drawdown_pct": min(f["test"]["max_drawdown_pct"] for f in folds),
        "winrate": round(wins / trades * 100, 1) if trades else 0.0,
        "total_trades": int(trades),
        "profit_factor": round(float(np.mean([min(f["test"]["profit_factor"], 10.0) for f in folds])), 2),  # سقف ۱۰ تا یک fold بدون ضرر میانگین را خراب نکند
        "sharpe": round(float(np.mean([f["test"]["sharpe"] for f in folds])), 2),
    }
    alpha = total_ret - bh
    robust = engine.score_stats(pseudo) * 0.65 + stability * 25 + folds_pos * 10 + robustness * 10
    robust += max(-10.0, min(10.0, alpha * 0.1)) + min(trades, 30) * 0.15
    if total_ret < 0:
        robust -= 8

    # پارامتر پیشنهادی نهایی: با تمام داده و همان روش
    final = fit_params(df, strategy, n, capital, fee, slippage, n_trials, seed, should_stop)

    train_scaled = [f["train_return_scaled"] for f in folds if f["train_return_scaled"] is not None]
    return {
        "folds": folds, "pseudo": pseudo, "alpha": round(alpha, 2), "buy_hold": round(bh, 2),
        "avg_fold_return": round(mean_ret, 2), "stability": round(stability, 3),
        "folds_positive": f"{sum(1 for r in rets if r > 0)}/{len(rets)}",
        "robustness": round(robustness, 3), "robust_score": round(robust, 2),
        "train_return": round(float(np.mean(train_scaled)), 2) if train_scaled else None,
        "final_params": final["params"] if final else folds[-1]["params"],
        "oos_start": folds[0]["test_start"], "oos_end": folds[-1]["test_end"],
    }


# ---------------------------------------------------------------- یک ارز/تایم‌فریم
def _fetch_days_for(tf_key: str, days: int) -> int:
    tf = TIMEFRAMES[tf_key]
    bar_days = RESOLUTION_SECONDS[tf["resolution"]] / 86400
    return int(max(days, math.ceil(tf["min_bars"] * bar_days * 1.15)))


def optimize_coin_tf(coin: str, timeframe_key: str = "1d", days: int = 400,
                     n_trials: int = 20, capital: float = 20.0,
                     strategies: Optional[List[str]] = None,
                     bot_token: str = None, chat_id: str = None,
                     progress_callback: Optional[Callable] = None,
                     fee: float = FEE, slippage: float = SLIPPAGE, seed: Optional[int] = 42,
                     source: str = "nobitex", n_folds: int = N_FOLDS,
                     min_trades: int = MIN_OOS_TRADES,
                     should_stop: Optional[Callable[[], bool]] = None, _df=None) -> List[Dict]:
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

    results = []
    for strat in strategies:
        if should_stop and should_stop():
            break
        try:
            wf = walk_forward(df, strat, capital, fee, slippage, n_folds, n_trials, seed, should_stop)
            if wf is None:
                tick(strat, "no_valid_params")
                continue
            ps = wf["pseudo"]
            if ps["total_trades"] < min_trades:
                tick(strat, "too_few_trades")
                continue

            item = {
                "coin": coin, "strategy": strat,
                "timeframe": timeframe_key, "timeframe_label": tf["label"],
                "days": fetch_days, "params": wf["final_params"], "source": src,
                "test": {"return": ps["total_return_pct"], "max_dd": ps["max_drawdown_pct"],
                         "winrate": ps["winrate"], "trades": ps["total_trades"],
                         "profit_factor": ps["profit_factor"], "sharpe": ps["sharpe"],
                         "final_capital": round(capital * (1 + ps["total_return_pct"] / 100), 4)},
                "train_return": wf["train_return"],
                "buy_hold_return": wf["buy_hold"],
                "alpha_vs_buy_hold": wf["alpha"],
                "beats_buy_hold": wf["alpha"] > 0,
                "avg_return": wf["avg_fold_return"],
                "avg_trades": ps["total_trades"], "avg_dd": ps["max_drawdown_pct"],
                "avg_winrate": ps["winrate"],
                "stability": wf["stability"], "folds_positive": wf["folds_positive"],
                "param_robustness": wf["robustness"], "robust_score": wf["robust_score"],
                "fold_params": [f["params"] for f in wf["folds"]],
                "fold_returns": [f["test"]["total_return_pct"] for f in wf["folds"]],
                "oos_start": wf["oos_start"], "oos_end": wf["oos_end"],
            }
            results.append(item)

            key = f"{coin}|{timeframe_key}|{strat}|{_pkey(wf['final_params'])}|{df.index[-1]}|{n_folds}"
            if not any(h.get("key") == key for h in storage.load_history()[:100]):
                storage.add_to_history({
                    "id": datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{coin}_{timeframe_key}_{strat}",
                    "key": key, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "coin": coin, "timeframe": tf["label"], "timeframe_key": timeframe_key,
                    "days": fetch_days, "strategy": engine.STRATEGY_LABELS.get(strat, strat), "source": src,
                    "fee_pct": fee * 100, "slippage_pct": slippage * 100, "params": wf["final_params"],
                    "stats": {
                        "initial_capital": capital, "final_capital": item["test"]["final_capital"],
                        "total_return_pct": ps["total_return_pct"], "max_drawdown_pct": ps["max_drawdown_pct"],
                        "winrate": ps["winrate"], "total_trades": ps["total_trades"],
                        "profit_factor": ps["profit_factor"], "sharpe": ps["sharpe"],
                        "buy_hold_return_pct": wf["buy_hold"],
                    },
                    "avg_return": wf["avg_fold_return"], "stability": wf["stability"],
                    "robust_score": wf["robust_score"], "from_engine": True, "out_of_sample": True,
                })
            tick(strat, "ok")
        except SearchStopped:
            break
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
                    fee: float = FEE, slippage: float = SLIPPAGE, seed: Optional[int] = 42,
                    source: str = "nobitex", n_folds: int = N_FOLDS, min_trades: int = MIN_OOS_TRADES,
                    should_stop: Optional[Callable[[], bool]] = None,
                    max_seconds: Optional[float] = None):
    """
    progress_callback(done, total, coin, tf_key, strategy, status)
    should_stop(): اگر True برگرداند جستجو متوقف و نتایج تا اینجا ذخیره می‌شود.
    max_seconds: سقف زمان اجرا.
    """
    coins = coins or COINS
    timeframes = timeframes or ["1d"]
    periods = periods or [days]
    strat_list = strategies or list(STRATEGY_SPACES)
    valid_tfs = [t for t in timeframes if t in TIMEFRAMES]
    total = len(coins) * len(valid_tfs) * len(periods) * len(strat_list)
    done = [0]
    started = time.time()
    reason = [None]

    def stop_now() -> bool:
        if reason[0]:
            return True
        if should_stop and should_stop():
            reason[0] = "user"
        elif max_seconds and time.time() - started > max_seconds:
            reason[0] = "time"
        return reason[0] is not None

    def on_step(coin, tf_key, strat, status):
        done[0] += 1
        if progress_callback:
            progress_callback(done[0], total, coin, tf_key, strat, status)

    if progress_callback:
        progress_callback(0, total, "", "", "", "start")   # جمع کل از همان ابتدا مشخص شود

    all_results = []
    for coin in coins:
        for tf_key in valid_tfs:
            for period in periods:
                if stop_now():
                    break
                try:
                    all_results.extend(optimize_coin_tf(
                        coin, tf_key, period, n_trials, capital, strat_list,
                        progress_callback=on_step, fee=fee, slippage=slippage, seed=seed, source=source,
                        n_folds=n_folds, min_trades=min_trades, should_stop=stop_now))
                except Exception as e:
                    storage.log.warning("job failed %s/%s/%s: %s", coin, tf_key, period, repr(e)[:200])
            if reason[0]:
                break
        if reason[0]:
            break

    all_results.sort(key=lambda x: x["robust_score"], reverse=True)
    output = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine_version": "5.0",
        "method": (f"expanding walk-forward: initial train {int(INITIAL_TRAIN_FRAC*100)}%, "
                   f"{n_folds} OOS folds, neighbor-smoothed parameter choice"),
        "stopped": reason[0], "completed_steps": done[0], "total_steps": total,
        "settings": {"days": days, "periods": periods, "n_trials": n_trials, "capital": capital,
                     "fee_per_side": fee, "slippage_per_side": slippage, "n_folds": n_folds,
                     "min_trades": min_trades, "optuna": HAS_OPTUNA, "coins": coins,
                     "timeframes": timeframes, "strategies": strat_list, "seed": seed},
        "results": all_results,
    }
    storage.save_results(output)
    if bot_token and chat_id and all_results:
        storage.send_telegram(bot_token, chat_id, format_top_formulas(all_results, top_n=10))
    return output


def format_top_formulas(results, top_n=10):
    lines = ["🏆 <b>بهترین فرمول‌ها (Walk-Forward، out-of-sample)</b>\n"]
    for i, r in enumerate(results[:top_n], 1):
        t = r.get("test") or {}
        flag = "✅" if r.get("beats_buy_hold") else "⚠️"
        lines.append(
            f"{i}. <b>{storage.esc(r['coin'])}</b> | {storage.esc(r.get('timeframe_label', r.get('timeframe', '?')))}"
            f" | {storage.esc(r['strategy'])}\n"
            f"   تست: <b>{t.get('return', 0):+.1f}%</b> | خرید‌ونگهداری: {r.get('buy_hold_return', 0):+.1f}% {flag}\n"
            f"   فولد مثبت: {r.get('folds_positive', '-')} | ترید: {t.get('trades', 0)} | DD: {t.get('max_dd', 0)}%\n"
            f"   ثبات: {r.get('stability', 0)} | پایداری پارامتر: {r.get('param_robustness', 0)} | امتیاز: {r.get('robust_score', 0)}\n"
            f"   <code>{storage.esc(r['params'])}</code>\n")
    return "\n".join(lines)


def optimize_coin(coin, days=365, n_trials=20, capital=20.0,
                  bot_token=None, chat_id=None, progress_callback=None):
    """رابط قدیمی — فقط تایم‌فریم روزانه."""
    return optimize_coin_tf(coin, "1d", days, n_trials, capital, None, bot_token, chat_id, progress_callback)


if __name__ == "__main__":
    print("Formula Engine v5 | Optuna:", HAS_OPTUNA)
    out = run_full_search(coins=["BTC", "SOL"], timeframes=["1d"], periods=[500], n_trials=12, max_seconds=600)
    print(format_top_formulas(out["results"], 10))
