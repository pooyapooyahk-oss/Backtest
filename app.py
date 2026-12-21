"""
Crypto Backtester Pro - نسخه کامل برای کاربران ایرانی
منبع داده: نوبیتکس (Nobitex) + fallback به Yahoo
موتور بک‌تست مشترک: engine.py  |  فرمول‌یاب Walk-Forward: formula_engine.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import json
import time as _time

import engine
import jobs
import storage
from market_data import fetch_ohlc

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

import inspect


def _stretch(fn) -> dict:
    """عرض کامل: نسخه‌های جدید Streamlit width="stretch" و نسخه‌های قدیمی use_container_width می‌خواهند."""
    try:
        p = inspect.signature(fn).parameters.get("width")
        if p is not None and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


# ==================== ثابت‌ها ====================
COINS = {
    "BTC": "BTCUSDT", "ETH": "ETHUSDT", "BNB": "BNBUSDT",
    "SOL": "SOLUSDT", "XRP": "XRPUSDT", "ADA": "ADAUSDT",
    "DOGE": "DOGEUSDT", "TRX": "TRXUSDT", "LINK": "LINKUSDT", "AVAX": "AVAXUSDT"
}

RESOLUTIONS = {
    "۱ دقیقه": "1", "۵ دقیقه": "5", "۱۵ دقیقه": "15", "۳۰ دقیقه": "30",
    "۱ ساعته": "60", "۴ ساعته": "240", "روزانه": "D", "هفتگی": "W"
}

# ==================== تاریخچه و تلگرام (در storage.py) ====================
load_history = storage.load_history
save_history = storage.save_history
add_to_history = storage.add_to_history
send_telegram = storage.send_telegram
format_telegram_message = storage.format_telegram_message


# ==================== دریافت داده ====================
@st.cache_data(ttl=300, show_spinner=False)
def _cached_fetch(coin: str, resolution: str, days: int, source: str):
    return fetch_ohlc(coin, resolution, days, source)


def get_data(coin: str, resolution: str, days: int, source: str = "nobitex"):
    df, src = _cached_fetch(coin, resolution, days, source)
    if df is None:
        return None, None
    names = {"nobitex": "نوبیتکس", "yahoo": "Yahoo Finance"}
    label = names.get(src, src)
    if source == "nobitex" and src != "nobitex":
        label += " (fallback)"
    return df, label


# ==================== اندیکاتورها (فقط برای نمودار) ====================
def add_indicators(df: pd.DataFrame, params: dict):
    """اندیکاتورهای نمایشی برای تب نمودار. بک‌تست از engine.compute_indicators استفاده می‌کند."""
    df = df.copy()
    if params.get("sma_fast"):
        df["SMA_Fast"] = df["close"].rolling(int(params["sma_fast"])).mean()
    if params.get("sma_slow"):
        df["SMA_Slow"] = df["close"].rolling(int(params["sma_slow"])).mean()
    if params.get("ema_fast"):
        df["EMA_Fast"] = df["close"].ewm(span=int(params["ema_fast"]), adjust=False).mean()
    if params.get("ema_slow"):
        df["EMA_Slow"] = df["close"].ewm(span=int(params["ema_slow"]), adjust=False).mean()
    if params.get("rsi_period"):
        df["RSI"] = engine.rsi_wilder(df["close"], int(params["rsi_period"]))
    if params.get("macd_fast") and params.get("macd_slow"):
        ef = df["close"].ewm(span=int(params["macd_fast"]), adjust=False).mean()
        es = df["close"].ewm(span=int(params["macd_slow"]), adjust=False).mean()
        df["MACD"] = ef - es
        df["MACD_Signal"] = df["MACD"].ewm(span=int(params.get("macd_signal", 9)), adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    if params.get("bb_period"):
        mid = df["close"].rolling(int(params["bb_period"])).mean()
        sd = df["close"].rolling(int(params["bb_period"])).std()
        k = float(params.get("bb_std", 2))
        df["BB_Mid"], df["BB_Upper"], df["BB_Lower"] = mid, mid + k * sd, mid - k * sd
    if params.get("atr_period"):
        df["ATR"] = engine.atr(df, int(params["atr_period"]))
    if params.get("stoch_k"):
        lo = df["low"].rolling(int(params["stoch_k"])).min()
        hi = df["high"].rolling(int(params["stoch_k"])).max()
        df["Stoch_K"] = 100 * (df["close"] - lo) / (hi - lo)
        df["Stoch_D"] = df["Stoch_K"].rolling(int(params.get("stoch_d", 3))).mean()
    if params.get("vol_ma"):
        df["Vol_MA"] = df["volume"].rolling(int(params["vol_ma"])).mean()
    return df


def _disable_browser_translate():
    """
    ترجمه‌ی خودکار مرورگر (Chrome/Google Translate) DOM را تغییر می‌دهد و باعث خطای
    «NotFoundError: removeChild» در Streamlit می‌شود. صفحه را «بدون ترجمه» و فارسی علامت می‌زنیم.
    """
    try:
        import streamlit.components.v1 as components
        components.html("""<script>
        try {
          const d = window.parent.document;
          d.documentElement.setAttribute('translate', 'no');
          d.documentElement.classList.add('notranslate');
          d.documentElement.setAttribute('lang', 'fa');
          if (!d.querySelector('meta[name="google"]')) {
            const m = d.createElement('meta');
            m.name = 'google'; m.content = 'notranslate';
            d.head.appendChild(m);
          }
        } catch (e) {}
        </script>""", height=0)
    except Exception:
        pass


# ==================== رابط کاربری اصلی ====================
def main():
    _disable_browser_translate()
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
        fee = st.number_input("کارمزد هر طرف معامله (درصد)", min_value=0.0, value=0.25, step=0.05,
                              help="کارمزد هم موقع خرید و هم موقع فروش کم می‌شود") / 100
        slippage = st.number_input("اسلیپیج هر طرف (درصد)", min_value=0.0, max_value=2.0, value=0.05, step=0.01,
                                   help="تفاوت قیمت اجرای واقعی با قیمت مرجع (به ضرر شما). روی سفارش‌های مارکت اعمال می‌شود. "
                                        "برای ارزهای کم‌نقدشونده یا کندل‌های کوتاه بیشتر بگذار.") / 100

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
    tab1, tab2, tab3, tab_run, tab_res, tab4, tab5, tab6 = st.tabs([
        "📥 داده و نمودار",
        "📊 اندیکاتورها",
        "🧠 استراتژی و فیلتر",
        "🚀 اجرای بک‌تست",
        "📈 نتایج",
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
        st.plotly_chart(fig, **_stretch(st.plotly_chart))

        with st.expander("مشاهده جدول داده"):
            st.dataframe(df.tail(100), **_stretch(st.dataframe))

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
        st.plotly_chart(fig2, **_stretch(st.plotly_chart))

    # ----- تب ۳: استراتژی -----
    with tab3:
        st.subheader("انتخاب استراتژی و فیلترها")
        strategy = st.selectbox("استراتژی", list(engine.LABEL_TO_KEY.keys()))
        st.info("""
        **توضیح استراتژی‌ها:**
        - **SMA/EMA Crossover**: تقاطع میانگین سریع و کند
        - **RSI**: ورود در اشباع فروش، خروج در اشباع خرید
        - **MACD**: تقاطع خط MACD و سیگنال
        - **Bollinger**: لمس باند پایین = خرید، باند بالا = فروش
        - **RSI + EMA**: ترکیب روند (EMA) + مومنتوم (RSI)
        - **EMA + ATR**: تقاطع EMA وقتی نوسان کافی است
        - **EMA + Volume**: تقاطع EMA وقتی حجم کافی است

        **قواعد اجرا:** سیگنال با کلوز کندل شناسایی می‌شود و معامله روی **open کندل بعد** انجام می‌شود.
        کارمزد در خرید و فروش هر دو اعمال می‌شود. استاپ‌لاس و تیک‌پرافیت با high/low کندل بررسی می‌شوند
        و اگر هر دو در یک کندل لمس شوند، استاپ اول فرض می‌شود.
        فیلتر حجم (تب اندیکاتورها) فقط ورود را مسدود می‌کند، خروج هیچ‌وقت مسدود نمی‌شود.
        """)

    # ----- تب: اجرای بک‌تست -----
    with tab_run:
        st.subheader("اجرای بک‌تست")
        st.caption(f"کارمزد هر طرف: {fee*100:.2f}% | اسلیپیج: {slippage*100:.2f}% | سایز پوزیشن: {position_size}% | "
                   f"استاپ‌لاس: {stop_loss if stop_loss else 'غیرفعال'} | تیک‌پرافیت: {take_profit if take_profit else 'غیرفعال'}")

        if st.button("🚀 شروع بک‌تست", type="primary", **_stretch(st.button)):
            key = engine.LABEL_TO_KEY[strategy]
            vol_filter = (int(vol_ma), float(vol_mult)) if use_vol_filter else None
            with st.spinner("در حال اجرای بک‌تست..."):
                res = engine.run_backtest(
                    df, key, ind_params, capital=initial_capital, fee=fee,
                    size_pct=position_size, sl=stop_loss, tp=take_profit, vol_filter=vol_filter,
                    slippage=slippage)

            if res is None:
                st.error("داده برای این پارامترها کافی نیست. بازه را بلندتر یا دوره‌ی اندیکاتورها را کوتاه‌تر کن.")
            else:
                stats = res["stats"]
                st.session_state["bt_result"] = res
                st.session_state["bt_initial"] = initial_capital
                record = {
                    "id": datetime.now().strftime("%Y%m%d_%H%M%S"),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "coin": coin, "timeframe": resolution_label, "days": days,
                    "strategy": strategy, "source": src_name,
                    "fee_pct": fee * 100, "slippage_pct": slippage * 100, "position_size": position_size,
                    "stop_loss": f"{stop_loss}%" if stop_loss else "غیرفعال",
                    "take_profit": f"{take_profit}%" if take_profit else "غیرفعال",
                    "params": engine.normalize_params(key, ind_params),
                    "stats": stats,
                    "trades_count": int(stats["total_trades"]),
                }
                add_to_history(record)
                st.session_state["last_record"] = record

                if enable_telegram and bot_token and chat_id:
                    if send_telegram(bot_token, chat_id, format_telegram_message(record)):
                        st.success("✅ نتیجه در تاریخچه ذخیره و به تلگرام ارسال شد. نتیجه را در تب «نتایج» ببین.")
                    else:
                        st.warning("تاریخچه ذخیره شد ولی ارسال تلگرام ناموفق بود (توکن و چت‌آیدی را چک کن).")
                else:
                    st.success("✅ بک‌تست انجام و ذخیره شد. نتیجه را در تب «نتایج» ببین.")

    # ----- تب: نتایج -----
    with tab_res:
        st.subheader("نتایج بک‌تست")
        res = st.session_state.get("bt_result")
        if res is None:
            st.warning("هنوز بک‌تستی اجرا نشده. به تب «اجرای بک‌تست» برو.")
        else:
            stats = res["stats"]
            equity = res["equity"]
            trades_df = res["trades"]
            cap0 = stats["initial_capital"]
            pf = stats["profit_factor"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("سرمایه نهایی", f"${stats['final_capital']:.2f}", f"{stats['total_return_pct']:+.2f}%")
            c2.metric("خرید و نگهداری", f"{stats['buy_hold_return_pct']:+.2f}%",
                      f"{stats['total_return_pct'] - stats['buy_hold_return_pct']:+.2f}% نسبت به استراتژی",
                      delta_color="off")
            c3.metric("حداکثر افت سرمایه", f"{stats['max_drawdown_pct']:.2f}%")
            c4.metric("تعداد ترید", f"{int(stats['total_trades'])}")

            c5, c6, c7, c8 = st.columns(4)
            c5.metric("نرخ برد", f"{stats['winrate']:.1f}%")
            c6.metric("Profit Factor", "∞" if pf >= 999 else f"{pf:.2f}")
            c7.metric("Sharpe", f"{stats['sharpe']:.2f}")
            c8.metric("زمان در بازار", f"{stats['exposure_pct']:.0f}%")

            close = res["df"]["close"].iloc[res["start"]:res["end"]]
            bh_curve = cap0 * close / close.iloc[0]
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(x=equity.index, y=equity.values, name="استراتژی", line=dict(color="#00d4ff")))
            fig_eq.add_trace(go.Scatter(x=bh_curve.index, y=bh_curve.values, name="خرید و نگهداری",
                                        line=dict(color="#ffb347", dash="dot")))
            fig_eq.add_hline(y=cap0, line_dash="dash", line_color="gray", annotation_text="سرمایه اولیه")
            fig_eq.update_layout(title="منحنی سرمایه (Equity Curve)", yaxis_title="دلار",
                                 template="plotly_dark", height=400)
            st.plotly_chart(fig_eq, **_stretch(st.plotly_chart))

            if trades_df is not None and not trades_df.empty:
                st.subheader("لیست معاملات")
                st.dataframe(trades_df, **_stretch(st.dataframe))
                csv = trades_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button("دانلود لیست معاملات (CSV)", csv, "trades.csv", "text/csv")
            else:
                st.info("در این بازه معامله‌ای انجام نشد.")

    # ----- تب ۴: داشبورد کلی -----
    with tab4:
        st.subheader("📊 داشبورد کلی عملکرد")
        st.caption("خلاصه تمام تحلیل‌ها و فرمول‌هایی که تا الان بررسی شده‌اند")

        history = load_history()
        formula_cache = storage.load_results().get("results", [])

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
                    st.dataframe(pd.DataFrame(rows), **_stretch(st.dataframe), hide_index=True)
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
                    st.dataframe(pd.DataFrame(rows), **_stretch(st.dataframe), hide_index=True)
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
                st.dataframe(pd.DataFrame(crow), **_stretch(st.dataframe), hide_index=True)

            # ----- نمودار ساده بازدهی‌ها -----
            if returns:
                st.markdown("##### 📉 توزیع بازدهی تست‌ها")
                import plotly.express as px
                fig = px.histogram(x=returns, nbins=30, labels={"x": "بازدهی %", "y": "تعداد"},
                                   title="توزیع بازدهی تمام تست‌ها")
                fig.update_layout(template="plotly_dark", height=320)
                fig.add_vline(x=0, line_dash="dash", line_color="#ff6bcb")
                st.plotly_chart(fig, **_stretch(st.plotly_chart))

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

    # ----- تب: موتور فرمول‌یاب -----
    with tab6:
        st.subheader("🤖 موتور فرمول‌یاب (نسخه ۵ — Walk-Forward چندمرحله‌ای)")
        st.markdown("""
        ۴۰٪ اول داده فقط آموزش اولیه است و ۶۰٪ بعدی به چند **فولد** تقسیم می‌شود. برای هر فولد،
        پارامتر فقط با داده‌ی **قبل از آن فولد** انتخاب و روی همان فولد تست می‌شود. بازدهی نهایی از زنجیره‌ی فولدها می‌آید.
        پارامتر انتخابی باید «همسایه‌های خوب» هم داشته باشد (قله‌ی تیز = احتمالاً شانس). نتیجه با خرید و نگهداری مقایسه می‌شود.
        """)
        st.warning("اگر روی ارزها و استراتژی‌های زیاد جستجو کنی و فقط بهترین را برداری، باز هم مقداری شانس هست. "
                   "قبل از پول واقعی روی داده‌ی تازه (فوروارد) بسنج.")

        job = st.session_state.get("search_job")
        job_running = bool(job and job.running)

        col_a, col_b = st.columns(2)
        with col_a:
            eng_coins = st.multiselect("ارزها برای جستجو", list(COINS.keys()), default=["BTC", "ETH", "SOL"],
                                       disabled=job_running)
            eng_timeframes = st.multiselect(
                "تایم‌فریم‌ها", options=["1h", "4h", "1d", "1w"], default=["4h", "1d"], disabled=job_running,
                format_func=lambda x: {"1h": "۱ ساعته", "4h": "۴ ساعته", "1d": "روزانه", "1w": "هفتگی"}.get(x, x),
                help="۱ ساعته سنگین‌ترین است. اگر بازه کوتاه باشد، موتور خودش بازه را تا حداقل لازم بلندتر می‌کند.")
            eng_periods = st.multiselect("بازه‌های زمانی (روز)", options=[180, 270, 365, 500, 700, 1000],
                                         default=[500], disabled=job_running)
        with col_b:
            eng_trials = st.slider("تعداد تلاش برای هر استراتژی در هر فولد", 8, 60, 20, key="eng_trials",
                                   disabled=job_running)
            eng_folds = st.slider("تعداد فولد تست (out-of-sample)", 2, 5, 3, key="eng_folds", disabled=job_running,
                                  help="بیشتر = ارزیابی قابل‌اعتمادتر ولی کندتر و هر فولد کوتاه‌تر")
            eng_min_trades = st.slider("حداقل کل معاملات در بخش تست", 2, 30, 6, key="eng_mint", disabled=job_running,
                                       help="فرمولی که کمتر از این تعداد ترید داشته باشد رد می‌شود (آمارش معنی‌دار نیست)")
            eng_max_min = st.number_input("حداکثر زمان اجرا (دقیقه)", 1, 120, 15, key="eng_maxmin", disabled=job_running)
            eng_capital = st.number_input("سرمایه فرضی (دلار)", 10.0, 1000.0, 20.0, key="eng_cap", disabled=job_running)

        n_strat = len(engine.STRATEGIES)
        n_jobs = len(eng_coins) * len(eng_timeframes) * len(eng_periods) * n_strat
        work = n_jobs * (eng_folds + 1) * eng_trials
        heavy = work > 25000 or ("1h" in eng_timeframes and work > 8000)
        st.caption(f"تعداد کار: {n_jobs} (ارز×تایم‌فریم×بازه×استراتژی) | کارمزد {fee*100:.2f}% + اسلیپیج {slippage*100:.2f}% هر طرف")
        if heavy:
            st.info("این جستجو سنگین است و ممکن است طولانی شود. هر لحظه می‌توانی متوقفش کنی؛ نتایج تا آن لحظه ذخیره می‌شود.")

        c_start, c_stop = st.columns(2)
        start_clicked = c_start.button("🚀 شروع جستجو", type="primary", disabled=job_running, **_stretch(st.button))
        stop_clicked = c_stop.button("⏹ توقف", disabled=not job_running, **_stretch(st.button))

        if stop_clicked and job_running:
            job.stop()

        if start_clicked:
            if not eng_coins or not eng_timeframes or not eng_periods:
                st.error("حداقل یک ارز، یک تایم‌فریم و یک بازه انتخاب کن.")
            else:
                new_job = jobs.SearchJob(
                    max_seconds=eng_max_min * 60,
                    coins=eng_coins, days=max(eng_periods), periods=eng_periods, timeframes=eng_timeframes,
                    n_trials=eng_trials, capital=eng_capital, fee=fee, slippage=slippage, source=source,
                    n_folds=eng_folds, min_trades=eng_min_trades)
                try:
                    new_job.start()
                    st.session_state["search_job"] = new_job
                    job = new_job
                    job_running = True
                except jobs.JobBusy as e:
                    st.warning(f"{e}. صبر کن تا تمام شود (این سرور هم‌زمان فقط {jobs.MAX_CONCURRENT} جستجو اجرا می‌کند).")

        def _render_job(j):
            frac = j.fraction
            st.progress(frac)
            eta = j.eta_seconds
            el = int(j.elapsed)
            st.caption(f"⏱ {el//60}:{el%60:02d}" + (f" | باقی‌مانده تقریبی: {int(eta)//60}m {int(eta)%60}s" if eta else "")
                       + f" | {j.done}/{j.total}")
            if j.last:
                st.caption(f"⚙️ {j.last}")

        if job is not None:
            if job.running:
                # با fragment فقط همین بخش هر ۲ ثانیه تازه می‌شود (بدون رندر مجدد کل صفحه)
                if hasattr(st, "fragment"):
                    @st.fragment(run_every=2)
                    def _live():
                        if job.running:
                            _render_job(job)
                        else:
                            st.rerun()
                    _live()
                else:
                    _render_job(job)
                    _time.sleep(2)
                    st.rerun()
            else:
                _render_job(job)
                if job.state == "error":
                    st.error(f"جستجو با خطا متوقف شد: {job.error}")
                elif job.state == "stopped":
                    why = "به درخواست شما" if job.stop_reason == "user" else "به خاطر رسیدن به سقف زمان"
                    st.warning(f"جستجو {why} متوقف شد؛ نتایج بخش انجام‌شده نمایش داده می‌شود.")
                elif job.state == "done":
                    st.success("✅ جستجو کامل شد.")
                if job.result is not None and not job.consumed:
                    job.consumed = True
                    st.session_state["formula_results"] = job.result
                    if enable_telegram and bot_token and chat_id and job.result.get("results"):
                        from formula_engine import format_top_formulas
                        send_telegram(bot_token, chat_id, format_top_formulas(job.result["results"], top_n=10))
                    if not job.result.get("results"):
                        st.warning("هیچ فرمولی با حداقل شرایط (داده‌ی کافی و حداقل تعداد ترید تست) پیدا نشد. "
                                   "بازه یا تایم‌فریم را عوض کن یا حداقل ترید را کم کن.")

        if "formula_results" in st.session_state:
            output = st.session_state["formula_results"]
            results = output.get("results", [])
            if results:
                st.subheader("🏆 رتبه‌بندی بر اساس عملکرد out-of-sample")
                rows = []
                for i, r in enumerate(results[:40], 1):
                    t = r.get("test") or {}
                    rows.append({
                        "رتبه": i, "ارز": r["coin"],
                        "تایم‌فریم": r.get("timeframe_label") or r.get("timeframe", "-"),
                        "استراتژی": r["strategy"],
                        "آموزش (هم‌مقیاس) %": r.get("train_return"),
                        "تست OOS %": t.get("return"),
                        "خرید و نگهداری %": r.get("buy_hold_return"),
                        "بهتر از B&H": "✅" if r.get("beats_buy_hold") else "❌",
                        "فولد مثبت": r.get("folds_positive"),
                        "Winrate %": t.get("winrate"), "Max DD %": t.get("max_dd"),
                        "ترید": t.get("trades"), "ثبات": r.get("stability"),
                        "پایداری پارامتر": r.get("param_robustness"),
                        "امتیاز": r.get("robust_score"), "پارامتر پیشنهادی": str(r.get("params")),
                    })
                st.dataframe(pd.DataFrame(rows), height=420, **_stretch(st.dataframe))
                st.caption("«آموزش (هم‌مقیاس)» سود دوره‌ی آموزش است که به طول یک فولد تست رسانده شده. "
                           "اگر خیلی بیشتر از «تست OOS» باشد، فرمول اوورفیت شده است. «پارامتر پیشنهادی» با کل داده انتخاب شده؛ "
                           "آمار OOS مربوط به «روش» انتخاب مجدد در هر فولد است.")

                st.subheader("بهترین فرمول هر ارز + تایم‌فریم")
                best_keys = {}
                for r in results:
                    best_keys.setdefault(f"{r['coin']}_{r.get('timeframe', '1d')}", r)
                for r in best_keys.values():
                    t = r.get("test") or {}
                    st.markdown(
                        f"**{r['coin']}** ({r.get('timeframe_label', r.get('timeframe'))}) → `{r['strategy']}` | "
                        f"تست: **{t.get('return', 0):+.1f}%** vs خرید‌ونگهداری {r.get('buy_hold_return', 0):+.1f}% | "
                        f"فولد مثبت {r.get('folds_positive')} | پایداری پارامتر {r.get('param_robustness')} | `{r.get('params')}`")

                st.download_button(
                    "دانلود نتایج کامل (JSON)",
                    json.dumps(output, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                    "formula_results.json", "application/json")


if __name__ == "__main__":
    main()
