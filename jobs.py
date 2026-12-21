"""
اجرای جستجوی فرمول در یک ترد پس‌زمینه تا UI قفل نشود، با دکمه‌ی توقف و سقف زمان.
نکته: داخل ترد هیچ‌وقت تابع streamlit صدا زده نمی‌شود؛ UI فقط وضعیت این شیء را می‌خواند.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Optional

import formula_engine

MAX_CONCURRENT = int(os.environ.get("BACKTEST_MAX_JOBS", "1"))
_lock = threading.Lock()
_active = 0


class JobBusy(RuntimeError):
    """تعداد جستجوهای هم‌زمان از سقف مجاز بیشتر شد."""


def active_jobs() -> int:
    return _active


class SearchJob:
    def __init__(self, max_seconds: float = 900, **search_kwargs):
        self.kwargs = search_kwargs
        self.max_seconds = max_seconds
        self._stop = threading.Event()
        self.state = "pending"      # pending | running | done | stopped | error
        self.stop_reason: Optional[str] = None   # user | time
        self.done = 0
        self.total = 0
        self.last = ""
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.consumed = False
        self.thread: Optional[threading.Thread] = None

    # ---- کنترل
    def start(self):
        global _active
        with _lock:
            if _active >= MAX_CONCURRENT:
                raise JobBusy(f"در حال حاضر {_active} جستجو در حال اجراست")
            _active += 1
        self.state = "running"
        self.started_at = time.time()
        self.thread = threading.Thread(target=self._run, daemon=True, name="formula-search")
        self.thread.start()

    def stop(self):
        self._stop.set()

    # ---- وضعیت
    @property
    def running(self) -> bool:
        return self.state in ("pending", "running")

    @property
    def elapsed(self) -> float:
        if not self.started_at:
            return 0.0
        return (self.finished_at or time.time()) - self.started_at

    @property
    def fraction(self) -> float:
        return min(self.done / self.total, 1.0) if self.total else 0.0

    @property
    def eta_seconds(self) -> Optional[float]:
        if not self.done or not self.total:
            return None
        return self.elapsed / self.done * (self.total - self.done)

    # ---- داخلی
    def _cb(self, done, total, coin, tf_key, strat, status):
        self.done, self.total = done, total
        self.last = "در حال شروع..." if status == "start" else f"{coin} | {tf_key} | {strat} ({status})"

    def _run(self):
        global _active
        try:
            out = formula_engine.run_full_search(
                progress_callback=self._cb, should_stop=self._stop.is_set,
                max_seconds=self.max_seconds, **self.kwargs)
            self.result = out
            self.stop_reason = out.get("stopped")
            self.state = "stopped" if self.stop_reason else "done"
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.state = "error"
        finally:
            self.finished_at = time.time()
            with _lock:
                _active -= 1
