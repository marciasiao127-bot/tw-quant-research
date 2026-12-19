import os
import math
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="投資學量化選股與六大金融模型研究站",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

def find_csv_path(filename: str) -> str:
    for folder in ("data", "."):
        p = os.path.join(folder, filename)
        if os.path.exists(p):
            return p
    return os.path.join("data", filename)

@st.cache_data
def safe_read_csv(filename: str) -> pd.DataFrame:
    path = find_csv_path(filename)
    if not os.path.exists(path):
        return pd.DataFrame()
    for enc in ("utf-8-sig", "utf-8", "cp950"):
        try:
            df = pd.read_csv(path, encoding=enc)
            for col in ("stock_id", "stock_code", "股票代號", "代號"):
                if col in df.columns:
                    df[col] = df[col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            return df
        except Exception:
            continue
    return pd.DataFrame()

df_50 = safe_read_csv("01_50檔研究樣本主檔.csv")
df_abcd = safe_read_csv("02_ABCD正式100筆持股權重_原始保留.csv")
df_m1_10 = safe_read_csv("03_固定10檔M1成果_原始保留.csv")

def get_tw_tick_size(price: float) -> float:
    if price < 10:
        return 0.01
    elif price < 50:
        return 0.05
    elif price < 100:
        return 0.1
    elif price < 500:
        return 0.5
    elif price < 1000:
        return 1.0
    return 5.0

def calc_official_limit_prices(ref_price: float, limit_pct: float = 0.10):
    if ref_price is None or not np.isfinite(ref_price) or ref_price <= 0:
        return np.nan, np.nan
    raw_up = ref_price * (1 + limit_pct)
    tick_up = get_tw_tick_size(raw_up)
    up_limit = math.floor(raw_up / tick_up + 1e-9) * tick_up

    raw_down = ref_price * (1 - limit_pct)
    tick_down = get_tw_tick_size(raw_down)
    down_limit = math.ceil(raw_down / tick_down - 1e-9) * tick_down
    return round(up_limit, 2), round(down_limit, 2)

def check_limit_status(close_price: float, ref_price: float) -> str:
    up_p, down_p = calc_official_limit_prices(ref_price)
    if np.isnan(close_price) or np.isnan(up_p):
        return "資料不足"
    if abs(close_price - up_p) < 1e-6:
        return "漲停"
    if abs(close_price - down_p) < 1e-6:
        return "跌停"
    return "正常交易"

@st.cache_data(ttl=1800)
def fetch_price_series(ticker: str):
    import yfinance as yf
    df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
    if df.empty:
        return pd.Series(dtype=float)
    s = df["Close"].squeeze().dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s

def plot_stock_history(stock_code_name: str, period: str = "YTD", normalize: bool = True):
    code = str(stock_code_name).split(" ")[0].strip() if stock_code_name else ""
    fig = go.Figure()
    if not code:
        fig.update_layout(title="請先選擇股票代號", template="plotly_white", height=430)
        return fig

    try:
        s_close = fetch_price_series(f"{code}.TW")
        if s_close.empty:
            s_close = fetch_price_series(f"{code}.TWO")
        b_close = fetch_price_series("^TWII")
    except Exception:
        s_close, b_close = pd.Series(dtype=float), pd.Series(dtype=float)

    if s_close.empty:
        fig.update_layout(title=f"{stock_code_name}｜目前無法取得線上歷史股價", template="plotly_white", height=430)
        return fig

    end_dt = s_close.index.max()
    delta_map = {"1W": 7, "1M": 30, "3M": 90, "6M": 180, "1Y": 365}
    if period in delta_map:
        start_dt = end_dt - pd.Timedelta(days=delta_map[period])
    elif period == "YTD":
        start_dt = pd.Timestamp(year=end_dt.year, month=1, day=1)
    else:
        start_dt = s_close.index.min()

    sub = s_close[s_close.index >= start_dt]
    if sub.empty:
        sub = s_close

    if normalize:
        y_s = (sub / sub.iloc[0] - 1) * 100
        fig.add_trace(go.Scatter(x=sub.index, y=y_s, mode="lines", name=f"{stock_code_name} 累積報酬(%)", line=dict(width=2.5, color="#0f766e")))
        if not b_close.empty:
            b_sub = b_close[b_close.index >= start_dt]
            if not b_sub.empty:
                y_b = (b_sub / b_sub.iloc[0] - 1) * 100
                fig.add_trace(go.Scatter(x=b_sub.index, y=y_b, mode="lines", name="加權指數 (^TWII)", line=dict(width=1.8, dash="dash", color="#64748b")))
        y_title = "區間累積報酬率 (%)"
    else:
        fig.add_trace(go.Scatter(x=sub.index, y=sub.values, mode="lines", name=f"{stock_code_name} 收盤價(元)", line=dict(width=2.5, color="#0f766e")))
        y_title = "調整後收盤價（元）"

    latest_p = float(sub.iloc[-1])
    latest_d = sub.index[-1].strftime("%Y-%m-%d")
    fig.update_layout(
        title=f"{stock_code_name}｜{period} 走勢（最新收盤：{latest_p:,.2f} 元／{latest_d}）",
        xaxis_title="交易日期", yaxis_title=y_title,
        hovermode="x unified", template="plotly_white", height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig

st.title("📈 投資學量化選股與六大金融模型互動研究站")
st.caption("雙軌選股架構（QMLR-41 ＋ 五維度固定 10 檔 ＝ 50 檔研究聯集）｜M1～M6 實證模型｜台股法定升降單位漲跌停核驗")

col_k1, col_k2, col_k3, col_k4 = st.columns(4)
col_k1.metric("研究聯集樣本", f"{len(df_50)} 檔" if not df_50.empty else "50 檔")
col_k2.metric("QMLR 去重樣本", "41 檔")
col_k3.metric("五維度固定樣本", "10 檔")
col_k4.metric("兩組重疊標的", "1817 凱撒衛")

tab1, tab2, tab3, tab4 = st.tabs([
    "頁面 1｜QMLR 量化選股",
    "頁面 2｜五維度安全選股",
    "頁面 3｜3＋4＋3 與六大金融模型",
    "頁面 4｜50 檔總覽 ＆ 漲跌停核驗",
])

with tab1:
    strategy = st.radio("選擇 QMLR 方案", ["A", "B", "C", "D"], index=1, horizontal=True)
    if not df_abcd.empty:
        sub = df_abcd[df_abcd["模型"] == strategy].copy()
        fig = px.bar(
            sub.sort_values("綜合分數", ascending=True),
            x="綜合分數",
            y=sub["股票代號"].astype(str) + " " + sub["公司名稱"].astype(str),
            orientation="h",
            title=f"QMLR-25 方案 {strategy}｜綜合分數分佈",
            color="綜合分數",
            color_continuous_scale="Teal",
        )
        fig.update_layout(height=580, template="plotly_white", yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sub, use_container_width=True, hide_index=True)
    else:
        st.warning("找不到 `02_ABCD正式100筆持股權重_原始保留.csv`。")

with tab2:
    with st.expander("方法論檢討：設計重疊揭露", expanded=True):
        st.markdown("`FCF > 0` 同時作為硬性安全門檻與評分項目，使 453 檔候選池內該條件失去區辨力；V2 建議改採連續型指標。")
    if not df_50.empty:
        f10 = df_50[df_50["in_fixed10"] == True].copy()
        st.dataframe(f10, use_container_width=True, hide_index=True)

with tab3:
    model_name = st.selectbox(
        "切換研究模型",
        ["M1：SML 證券市場線與 CAPM 定價", "M2：多因子動態加權（QMLR 四因子）", "M3", "M4", "M5", "M6"],
    )
    if model_name.startswith("M1") and not df_m1_10.empty:
        fig = px.scatter(
            df_m1_10, x="CAPM_AdjR2", y="FF5_AdjR2",
            text=df_m1_10["stock_id"].astype(str) + " " + df_m1_10["公司"].astype(str),
            color="AIC最佳模型", size="共同月份",
            title="M1：固定 10 檔 CAPM vs. FF5 調整後 R² 對比",
        )
        fig.update_traces(textposition="top center")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_m1_10, use_container_width=True, hide_index=True)
    elif model_name.startswith("M2") and not df_abcd.empty:
        sub = df_abcd[df_abcd["模型"] == "B"].copy()
        fig = px.scatter(
            sub, x="120日低波百分位", y="120日動能百分位", size="綜合分數",
            text=sub["股票代號"].astype(str) + " " + sub["公司名稱"].astype(str),
            title="M2：QMLR 方案 B｜低波動 vs. 動能因子分佈",
        )
        fig.update_traces(textposition="top center")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sub, use_container_width=True, hide_index=True)
    else:
        st.info(f"{model_name} 預留區（可擴充載入對應圖表與明細表）。")

with tab4:
    keyword = st.text_input("搜尋股票代號或名稱", placeholder="例如：1817 或 凱撒衛")
    if not df_50.empty:
        d = df_50.copy()
        if keyword.strip():
            kw = keyword.strip()
            d = d[d["stock_id"].astype(str).str.contains(kw, case=False) | d["stock_name"].astype(str).str.contains(kw, case=False)]
        st.dataframe(d, use_container_width=True, hide_index=True)

    st.divider()
    stock_choices = [f"{r['stock_id']} {r['stock_name']}" for _, r in df_50.iterrows()] if not df_50.empty else []
    hc1, hc2, hc3 = st.columns([2, 2, 2])
    stk_sel = hc1.selectbox("選擇要查詢的股票", stock_choices)
    period_sel = hc2.radio("時間區間", ["1W", "1M", "3M", "6M", "YTD", "1Y", "ALL"], index=4, horizontal=True)
    norm_chk = hc3.checkbox("以累積報酬率(%)顯示並疊加加權指數", value=True)
    if stk_sel:
        st.plotly_chart(plot_stock_history(stk_sel, period_sel, norm_chk), use_container_width=True)

    st.divider()
    st.subheader("台股法定漲跌停價核驗小工具")
    lc1, lc2, lc3 = st.columns([2, 2, 1])
    ref_in = lc1.number_input("昨日收盤價／參考價（元）", value=100.0, step=0.5, min_value=0.01)
    close_in = lc2.number_input("當日收盤價（元）", value=110.0, step=0.5, min_value=0.01)
    if lc3.button("立即核驗", type="primary", use_container_width=True):
        up_p, down_p = calc_official_limit_prices(ref_in)
        status = check_limit_status(close_in, ref_in)
        st.success(f"法定漲停價：**{up_p} 元** ｜ 法定跌停價：**{down_p} 元** ｜ 判定狀態：**【{status}】**")
