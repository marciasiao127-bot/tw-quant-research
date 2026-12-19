import os
from decimal import Decimal, ROUND_FLOOR, ROUND_CEIL
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import gradio as gr

# 自動判斷 CSV 放在 data/ 資料夾還是根目錄（避免路徑錯誤）
def find_csv_path(filename: str) -> str:
    for folder in ("data", "."):
        p = os.path.join(folder, filename)
        if os.path.exists(p):
            return p
    return os.path.join("data", filename)

# ==========================================
# 1. 台股法定升降單位 (Tick Size) 與正式漲跌停計算
# ==========================================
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
    else:
        return 5.0

def calc_official_limit_prices(ref_price: float, limit_pct: float = 0.10):
    if ref_price is None or not np.isfinite(ref_price) or ref_price <= 0:
        return np.nan, np.nan
    raw_up = ref_price * (1 + limit_pct)
    tick_up = get_tw_tick_size(raw_up)
    up_limit = float((Decimal(str(raw_up)) / Decimal(str(tick_up))).to_integral_value(rounding=ROUND_FLOOR) * Decimal(str(tick_up)))

    raw_down = ref_price * (1 - limit_pct)
    tick_down = get_tw_tick_size(raw_down)
    down_limit = float((Decimal(str(raw_down)) / Decimal(str(tick_down))).to_integral_value(rounding=ROUND_CEIL) * Decimal(str(tick_down)))
    return round(up_limit, 2), round(down_limit, 2)

def check_limit_status(close_price: float, ref_price: float) -> str:
    up_p, down_p = calc_official_limit_prices(ref_price)
    if np.isnan(close_price) or np.isnan(up_p):
        return "資料不足"
    if abs(close_price - up_p) < 1e-6:
        return "漲停"
    elif abs(close_price - down_p) < 1e-6:
        return "跌停"
    return "正常交易"

# ==========================================
# 2. 安全讀取 CSV 工具函式
# ==========================================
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

# ==========================================
# 3. 繪圖函式：歷史股價（可依時間區間切換）
# ==========================================
def plot_stock_history(stock_code_name: str, period: str = "YTD", normalize: bool = True):
    code = str(stock_code_name).split(" ")[0].strip() if stock_code_name else ""
    fig = go.Figure()
    if not code:
        fig.update_layout(title="請先選擇股票代號", template="plotly_white", height=420)
        return fig

    try:
        import yfinance as yf
        df_s = yf.download(f"{code}.TW", period="2y", auto_adjust=True, progress=False)
        if df_s.empty:
            df_s = yf.download(f"{code}.TWO", period="2y", auto_adjust=True, progress=False)
        df_b = yf.download("^TWII", period="2y", auto_adjust=True, progress=False)
    except Exception:
        df_s, df_b = pd.DataFrame(), pd.DataFrame()

    if df_s.empty:
        fig.update_layout(title=f"{stock_code_name}｜目前無法取得線上歷史股價（請確認網路或改放本地 CSV）", template="plotly_white", height=420)
        return fig

    s_close = df_s["Close"].squeeze().dropna()
    s_close.index = pd.to_datetime(s_close.index).tz_localize(None)
    end_dt = s_close.index.max()

    if period == "1W":
        start_dt = end_dt - pd.Timedelta(days=7)
    elif period == "1M":
        start_dt = end_dt - pd.Timedelta(days=30)
    elif period == "3M":
        start_dt = end_dt - pd.Timedelta(days=90)
    elif period == "6M":
        start_dt = end_dt - pd.Timedelta(days=180)
    elif period == "YTD":
        start_dt = pd.Timestamp(year=end_dt.year, month=1, day=1)
    elif period == "1Y":
        start_dt = end_dt - pd.Timedelta(days=365)
    else:
        start_dt = s_close.index.min()

    sub = s_close[s_close.index >= start_dt]
    if sub.empty:
        sub = s_close

    if normalize:
        y_s = (sub / sub.iloc[0] - 1) * 100
        fig.add_trace(go.Scatter(x=sub.index, y=y_s, mode="lines", name=f"{stock_code_name} 累積報酬(%)", line=dict(width=2.5, color="#0f766e")))
        if not df_b.empty:
            b_close = df_b["Close"].squeeze().dropna()
            b_close.index = pd.to_datetime(b_close.index).tz_localize(None)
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
        hovermode="x unified", template="plotly_white", height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

# ==========================================
# 4. 各頁面互動查詢函式
# ==========================================
def filter_qmlr(strategy: str):
    if df_abcd.empty:
        return pd.DataFrame(), go.Figure()
    sub = df_abcd[df_abcd["模型"] == strategy].copy()
    cols = [c for c in ["組內排名", "股票代號", "公司名稱", "綜合分數", "ROE百分位", "120日動能百分位", "120日低波百分位", "月營收年增百分位", "投資權重%", "最新收盤價", "流動性合格", "選股日期"] if c in sub.columns]
    fig = px.bar(
        sub.sort_values("綜合分數", ascending=True),
        x="綜合分數", y=sub["股票代號"].astype(str) + " " + sub["公司名稱"].astype(str),
        orientation="h", title=f"QMLR-25 方案 {strategy}｜綜合分數分佈",
        color="綜合分數", color_continuous_scale="Teal"
    )
    fig.update_layout(height=580, template="plotly_white", yaxis_title="", coloraxis_showscale=False)
    return sub[cols], fig

def filter_50_overview(keyword: str, group_filter: str):
    if df_50.empty:
        return pd.DataFrame()
    d = df_50.copy()
    if group_filter != "全部 50 檔":
        if group_filter == "QMLR-41":
            d = d[d["in_ABCD"] == True]
        elif group_filter == "五維度固定 10 檔":
            d = d[d["in_fixed10"] == True]
        elif group_filter == "重疊股 (1817)":
            d = d[d["sample_group"] == "ABCD+固定10"]
    if keyword and keyword.strip():
        kw = keyword.strip()
        d = d[d["stock_id"].astype(str).str.contains(kw, case=False) | d["stock_name"].astype(str).str.contains(kw, case=False)]
    cols = [c for c in ["stock_id", "stock_name", "sample_group", "A_member", "B_member", "C_member", "D_member", "in_fixed10", "M1_common_months", "formation_date"] if c in d.columns]
    return d[cols]

def render_model_view(model_name: str):
    if model_name.startswith("M1"):
        badge = "**本模型使用樣本**：`固定 10 檔 (3+4+3)` ／ **完成度**：`✅ 已完成`"
        desc = "檢驗個股在 CAPM、FF3 與 FF5 三種資產定價模型下的調整後 R² 與 Alpha 表現。"
        if not df_m1_10.empty:
            fig = px.scatter(
                df_m1_10, x="CAPM_AdjR2", y="FF5_AdjR2", text=df_m1_10["stock_id"].astype(str) + " " + df_m1_10["公司"].astype(str),
                color="AIC最佳模型", size="共同月份",
                title="M1：固定 10 檔 CAPM vs. FF5 調整後 R² 對比",
                labels={"CAPM_AdjR2": "CAPM Adj. R²", "FF5_AdjR2": "FF5 Adj. R²"}
            )
            fig.update_traces(textposition="top center")
            fig.add_shape(type="line", x0=-0.1, y0=-0.1, x1=0.4, y1=0.4, line=dict(dash="dash", color="gray"))
            fig.update_layout(height=480, template="plotly_white")
            cols = [c for c in ["stock_id", "公司", "共同月份", "CAPM_AdjR2", "FF3_AdjR2", "FF5_AdjR2", "AIC最佳模型", "CAPM_Alpha月百分比", "FF5_Alpha月百分比"] if c in df_m1_10.columns]
            return f"{badge}\n\n{desc}", fig, df_m1_10[cols]
        return f"{badge}\n\n{desc}", go.Figure(), pd.DataFrame()

    elif model_name.startswith("M2"):
        badge = "**本模型使用樣本**：`QMLR-41` ／ **完成度**：`✅ 已完成`"
        desc = "檢視四因子（ROE、120日動能、120日低波、月營收年增率）在 A/B/C/D 方案中的權重配置。"
        if not df_abcd.empty:
            sub = df_abcd[df_abcd["模型"] == "B"].copy()
            fig = px.scatter(
                sub, x="120日低波百分位", y="120日動能百分位", size="綜合分數",
                text=sub["股票代號"].astype(str) + " " + sub["公司名稱"].astype(str),
                title="M2：QMLR 方案 B｜低波動 vs. 動能因子分佈"
            )
            fig.update_traces(textposition="top center")
            fig.update_layout(height=480, template="plotly_white")
            return f"{badge}\n\n{desc}", fig, sub[["股票代號", "公司名稱", "綜合分數", "ROE百分位", "120日動能百分位", "120日低波百分位", "月營收年增百分位", "投資權重%", "最新收盤價"]]
        return f"{badge}\n\n{desc}", go.Figure(), pd.DataFrame()

    else:
        badge = f"**本模型**：`{model_name}` ／ **完成度**：`📊 預留區（可擴充載入對應圖表與明細表）`"
        desc = "本區塊保留標準版型：上方 1 張主圖＋下方客製化股票明細表。"
        fig = go.Figure()
        fig.update_layout(title=f"{model_name}｜主圖預留區", template="plotly_white", height=400)
        return f"{badge}\n\n{desc}", fig, pd.DataFrame()

# ==========================================
# 5. 自訂 CSS 與 Gradio 介面組裝
# ==========================================
CUSTOM_CSS = """
.qmlr-card { background: linear-gradient(135deg, #0f766e 0%, #115e59 100%); color: white; padding: 16px; border-radius: 12px; margin-bottom: 12px; }
.slate-card { background: linear-gradient(135deg, #334155 0%, #1e293b 100%); color: white; padding: 16px; border-radius: 12px; margin-bottom: 12px; }
.bar-bg { background: rgba(255,255,255,0.22); border-radius: 6px; height: 10px; margin: 4px 0 10px 0; overflow: hidden; }
.bar-fill { background: #5eead4; height: 10px; border-radius: 6px; }
.bar-fill-slate { background: #93c5fd; height: 10px; border-radius: 6px; }
.limit-box { background: #fef2f2; border-left: 5px solid #dc2626; padding: 12px 16px; border-radius: 8px; }
"""

stock_choices = [f"{r['stock_id']} {r['stock_name']}" for _, r in df_50.iterrows()] if not df_50.empty else []

with gr.Blocks(title="投資學量化選股與六大金融模型研究站", css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 投資學量化選股與六大金融模型互動研究站\n**雙軌選股架構（QMLR-41 ＋ 五維度固定 10 檔 ＝ 50 檔研究聯集）｜M1～M6 實證模型｜官方漲跌停價核驗**")

    with gr.Tabs():
        with gr.Tab("頁面 1｜QMLR 量化選股"):
            gr.HTML("""
            <div class="qmlr-card">
                <h3 style="margin:0 0 8px 0; color:white;">QMLR 四因子權重架構（全有效池 1,603 檔 ／ 流動性合格池 813 檔 → 去重聯集 41 檔）</h3>
                <div>ROE 獲利品質 (20%)</div><div class="bar-bg"><div class="bar-fill" style="width:20%"></div></div>
                <div>120日價格動能 (20%)</div><div class="bar-bg"><div class="bar-fill" style="width:20%"></div></div>
                <div>120日低波動防禦 (40%)</div><div class="bar-bg"><div class="bar-fill" style="width:40%"></div></div>
                <div>月營收年增率 (20%)</div><div class="bar-bg"><div class="bar-fill" style="width:20%"></div></div>
            </div>
            """)
            strat_sel = gr.Radio(["A", "B", "C", "D"], value="B", label="選擇 QMLR 方案（A/C: 全有效池；B/D: 流動性合格池；C/D: 分數三次方加權）")
            qmlr_plot = gr.Plot(label="QMLR 綜合分數分佈")
            qmlr_table = gr.Dataframe(label="QMLR 方案持股與最新收盤明細表")
            strat_sel.change(filter_qmlr, inputs=[strat_sel], outputs=[qmlr_table, qmlr_plot])
            demo.load(filter_qmlr, inputs=[strat_sel], outputs=[qmlr_table, qmlr_plot])

        with gr.Tab("頁面 2｜五維度安全選股"):
            gr.HTML("""
            <div class="slate-card">
                <h3 style="margin:0 0 8px 0; color:white;">五維度長期持股模型（母體 1,902 檔 → 三大硬門檻 → 453 檔安全候選池 → 前 20 名 / 10 檔研究樣本）</h3>
                <div>ROE 穩定度 (25%)</div><div class="bar-bg"><div class="bar-fill-slate" style="width:25%"></div></div>
                <div>EPS 成長力 (20%)</div><div class="bar-bg"><div class="bar-fill-slate" style="width:20%"></div></div>
                <div>現金流品質 FCF (20%)</div><div class="bar-bg"><div class="bar-fill-slate" style="width:20%"></div></div>
                <div>股利殖利率 (15%)</div><div class="bar-bg"><div class="bar-fill-slate" style="width:15%"></div></div>
                <div>估值安全邊際 (20%)</div><div class="bar-bg"><div class="bar-fill-slate" style="width:20%"></div></div>
            </div>
            """)
            with gr.Accordion("方法論檢討：設計重疊揭露（點擊展開）", open=False):
                gr.Markdown("""
                * **指標重疊盲點**：`FCF > 0` 同時作為「三大硬性安全門檻」之一與「現金流品質」評分項目，導致通過篩選的 **453 檔安全候選池內所有公司皆為 `FCF > 0`**，該條件在池內失去區辨力（實質變為 10 分底分）。
                * **後續改進建議（V2）**：改採連續型指標（如 FCF/市值比率、OCF/淨利轉換率之百分位排名），讓候選池內部的現金流品質仍具區辨力。
                """)

        with gr.Tab("頁面 3｜3＋4＋3 個案與六大金融模型"):
            model_sel = gr.Dropdown(
                choices=[
                    "M1：SML 證券市場線與 CAPM 定價",
                    "M2：多因子動態加權（QMLR 四因子）",
                    "M3：CAN SLIM × Piotroski F-Score（固定 10 檔）",
                    "M4：Markowitz 效率前緣與 CAL 資本配置線",
                    "M5：VIX 恐慌情境壓力測試",
                    "M6：台美 AI 與資安跨市場風險"
                ],
                value="M1：SML 證券市場線與 CAPM 定價",
                label="切換研究模型（固定版型：1 張主圖＋圖下客製化明細表）"
            )
            model_info = gr.Markdown()
            model_plot = gr.Plot()
            model_table = gr.Dataframe(label="本模型選中股票明細表")
            model_sel.change(render_model_view, inputs=[model_sel], outputs=[model_info, model_plot, model_table])
            demo.load(render_model_view, inputs=[model_sel], outputs=[model_info, model_plot, model_table])

        with gr.Tab("頁面 4｜研究股票總覽 ＆ 漲跌停核驗"):
            gr.HTML("""
            <div class="limit-box">
                <strong>2026/12/17 正式漲跌停核驗亮點：</strong>共 4 檔漲停（<code>5490 同亨</code>、<code>7765 中華資安</code>、<code>6614 資拓宏宇</code>、<code>9921 巨大</code>），<strong>全數來自五維度 10 檔研究樣本</strong>（其中 3 檔為未過安全門檻對照組，0 檔在前 20 名），凸顯「短期爆發力」與「長期安全篩選」的本質差異。
            </div>
            """)
            with gr.Row():
                kw_in = gr.Textbox(label="搜尋股票代號或名稱", placeholder="例如：1817 或 凱撒衛")
                grp_in = gr.Radio(["全部 50 檔", "QMLR-41", "五維度固定 10 檔", "重疊股 (1817)"], value="全部 50 檔", label="來源篩選")
            table_50 = gr.Dataframe(label="50 檔研究聯集主檔（僅供查詢比較，不視為單一投資組合）")
            kw_in.change(filter_50_overview, inputs=[kw_in, grp_in], outputs=[table_50])
            grp_in.change(filter_50_overview, inputs=[kw_in, grp_in], outputs=[table_50])
            demo.load(filter_50_overview, inputs=[kw_in, grp_in], outputs=[table_50])

            gr.Markdown("---\n### 個股歷史股價走勢（可依時間區間切換並疊加大盤基準）")
            with gr.Row():
                stk_sel = gr.Dropdown(choices=stock_choices, value=stock_choices[0] if stock_choices else None, label="選擇要查詢的股票")
                period_sel = gr.Radio(["1W", "1M", "3M", "6M", "YTD", "1Y", "ALL"], value="YTD", label="歷史股價時間區間")
                norm_chk = gr.Checkbox(value=True, label="以累積報酬率(%)顯示並疊加加權指數")
            hist_plot = gr.Plot(label="歷史股價／累積報酬走勢圖")
            stk_sel.change(plot_stock_history, inputs=[stk_sel, period_sel, norm_chk], outputs=[hist_plot])
            period_sel.change(plot_stock_history, inputs=[stk_sel, period_sel, norm_chk], outputs=[hist_plot])
            norm_chk.change(plot_stock_history, inputs=[stk_sel, period_sel, norm_chk], outputs=[hist_plot])

            gr.Markdown("---\n### 台股法定漲跌停價核驗小工具（依升降單位 Tick Size）")
            with gr.Row():
                ref_in = gr.Number(label="昨日收盤價／除權息參考價（元）", value=100.0)
                close_in = gr.Number(label="當日收盤價（元）", value=110.0)
                chk_btn = gr.Button("核驗是否觸及官方漲跌停", variant="primary")
            chk_out = gr.Textbox(label="核驗結果", interactive=False)
            def run_limit_check(ref_p, cls_p):
                up_p, down_p = calc_official_limit_prices(ref_p)
                st = check_limit_status(cls_p, ref_p)
                return f"法定漲停價：{up_p} 元｜法定跌停價：{down_p} 元｜判定狀態：【{st}】"
            chk_btn.click(run_limit_check, inputs=[ref_in, close_in], outputs=[chk_out])

if __name__ == "__main__":
    demo.launch()
