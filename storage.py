"""
ذخیره‌ی تاریخچه / نتایج و ارسال تلگرام.
فایل‌ها در پوشه‌ی data/ کنار برنامه ذخیره می‌شوند (قابل تغییر با متغیر محیطی BACKTEST_DATA_DIR).
"""
from __future__ import annotations

import html
import json
import logging
import os
import tempfile
from typing import List

import requests

log = logging.getLogger("backtester")

DATA_DIR = os.environ.get("BACKTEST_DATA_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
HISTORY_FILE = os.path.join(DATA_DIR, "backtest_history.json")
RESULTS_FILE = os.path.join(DATA_DIR, "formula_results.json")
MAX_HISTORY = 500


def _atomic_write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _read_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        log.warning("خواندن %s ناموفق بود: %s", path, type(e).__name__)
        return default


# ---------------- تاریخچه
def load_history() -> List[dict]:
    data = _read_json(HISTORY_FILE, [])
    return data if isinstance(data, list) else []


def save_history(history: List[dict]) -> None:
    _atomic_write_json(HISTORY_FILE, history)


def add_to_history(record: dict) -> List[dict]:
    history = load_history()
    history.insert(0, record)
    history = history[:MAX_HISTORY]
    save_history(history)
    return history


# ---------------- نتایج موتور فرمول
def load_results() -> dict:
    data = _read_json(RESULTS_FILE, {})
    return data if isinstance(data, dict) else {}


def save_results(output: dict) -> None:
    _atomic_write_json(RESULTS_FILE, output)


# ---------------- تلگرام
def _chunks(text: str, limit: int = 3800) -> List[str]:
    """تقسیم پیام در مرز خط‌ها (تا تگ‌های HTML نصفه نشوند)."""
    out, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > limit and cur:
            out.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        out.append(cur)
    return out


def send_telegram(bot_token: str, chat_id: str, message: str) -> bool:
    """پیام HTML می‌فرستد. متن‌های داینامیک باید قبلاً با html.escape امن شده باشند."""
    if not bot_token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token.strip()}/sendMessage"
    ok_all = True
    for part in _chunks(message):
        payload = {"chat_id": str(chat_id).strip(), "text": part,
                   "parse_mode": "HTML", "disable_web_page_preview": True}
        try:
            r = requests.post(url, json=payload, timeout=12)
            ok_all = ok_all and r.status_code == 200
        except requests.RequestException as e:
            # متن خطای requests ممکن است شامل URL (و توکن) باشد؛ فقط نوع خطا لاگ می‌شود
            log.warning("ارسال تلگرام ناموفق: %s", type(e).__name__)
            return False
    return ok_all


def esc(x) -> str:
    return html.escape(str(x), quote=False)


def _pf(pf) -> str:
    return "∞" if pf is None or pf >= 999 else f"{pf:.2f}"


def format_telegram_message(record: dict) -> str:
    s = record.get("stats", {}) or {}
    p = record.get("params", {}) or {}
    lines = [
        "🚀 <b>نتیجه بک‌تست جدید</b>", "",
        f"📅 <b>تاریخ:</b> {esc(record.get('timestamp', '-'))}",
        f"🪙 <b>ارز:</b> {esc(record.get('coin', '-'))}",
        f"⏱ <b>تایم‌فریم:</b> {esc(record.get('timeframe', '-'))}",
        f"📊 <b>استراتژی:</b> {esc(record.get('strategy', '-'))}",
        f"📆 <b>بازه:</b> {esc(record.get('days', '-'))} روز", "",
        f"💰 <b>سرمایه اولیه:</b> ${s.get('initial_capital', 0):.2f}",
        f"💵 <b>سرمایه نهایی:</b> ${s.get('final_capital', 0):.2f}",
        f"📈 <b>بازدهی:</b> <b>{s.get('total_return_pct', 0):+.2f}%</b>"
        f" (خرید و نگهداری: {s.get('buy_hold_return_pct', 0):+.2f}%)",
        f"📉 <b>حداکثر افت:</b> {s.get('max_drawdown_pct', 0):.2f}%",
        f"🎯 <b>نرخ برد:</b> {s.get('winrate', 0):.1f}%",
        f"🔢 <b>تعداد ترید:</b> {int(s.get('total_trades', 0))}",
        f"⚖️ <b>Profit Factor:</b> {_pf(s.get('profit_factor', 0))}",
        f"📐 <b>Sharpe:</b> {s.get('sharpe', 0):.2f}", "",
        "⚙️ <b>تنظیمات:</b>",
        f"• پارامترها: <code>{esc(p)}</code>",
        f"• کارمزد (هر طرف): {record.get('fee_pct', 0):.2f}%",
        f"• اسلیپیج (هر طرف): {record.get('slippage_pct', 0):.2f}%",
        f"• سایز پوزیشن: {esc(record.get('position_size', 100))}%",
        f"• استاپ‌لاس: {esc(record.get('stop_loss', 'غیرفعال'))}",
        f"• تیک‌پرافیت: {esc(record.get('take_profit', 'غیرفعال'))}",
    ]
    return "\n".join(lines)
