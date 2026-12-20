# -*- coding: utf-8 -*-
"""投資學：QMLR、五維度與六模型研究展示｜Hugging Face Gradio Spaces.

本應用保留已核對的研究樣本；正式ABCD名單需另外匯入原始CSV。
舊版Six_Models_Charts為封存探索性圖表，非最新ABCD或正式樣本外績效。
"""
from __future__ import annotations

from pathlib import Path
import html
import re
import numpy as np
import pandas as pd
import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    import yfinance as yf
except ImportError:
    yf = None

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
ASSETS = BASE / 'assets'

CSS = r'''
.gradio-container {max-width: 1450px!important; font-family: "Noto Sans TC", "Microsoft JhengHei", system-ui, sans-serif!important;}
.hero {background:linear-gradient(115deg,#075251,#098b85); border-radius:16px; padding:23px 28px; color:#fff;}
.hero h1 {color:#fff!important; font-size:27px; font-weight:800; margin:0 0 6px;}
.hero p {color:#d7f7f3!important; font-size:14px; margin:0;}
.metric-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:12px 0;}
.metric {background:#f1faf8; border:1px solid #d1e9e6; padding:14px 16px; border-radius:12px;}
.metric strong {display:block;color:#075e5a;font-size:25px;line-height:1.2;}
.metric small {font-size:12px;color:#456865;}
.qmlr-card {background:#fff; border:1px solid #d9ebe8; border-radius:14px; padding:18px 22px; margin:12px 0;}
.qmlr-title {font-size:16px; font-weight:700; color:#1f2937; margin-bottom:12px;}
.qmlr-row {margin-bottom:10px;}
.qmlr-head {display:flex; justify-content:space-between; font-size:13.5px; color:#374151; margin-bottom:4px;}
.qmlr-bar-bg {background:#eef2f2; border-radius:999px; height:8px; overflow:hidden;}
.qmlr-bar-fill {background:#0e8d85; height:100%; border-radius:999px;}
.qmlr-note {font-size:12px; color:#6b7280; margin-top:10px;}
@media(max-width:660px){.hero{padding:17px}.hero h1{font-size:22px}.qmlr-card{padding:13px}}
'''

CARD = r'''<section class="qmlr-card"><div class="qmlr-title">QMLR四因子綜合評分</div>
<div class="qmlr-row"><div class="qmlr-head"><span>ROE（股東權益報酬率）</span><strong>20%</strong></div><div class="qmlr-bar-bg"><div class="qmlr-bar-fill" style="width:20%"></div></div></div>
<div class="qmlr-row"><div class="qmlr-head"><span>120交易日動能</span><strong>20%</strong></div><div class="qmlr-bar-bg"><div class="qmlr-bar-fill" style="width:20%"></div></div></div>
<div class="qmlr-row"><div class="qmlr-head"><span>120交易日低波動</span><strong>40%</strong></div><div class="qmlr-bar-bg"><div class="qmlr-bar-fill" style="width:40%"></div></div></div>
<div class="qmlr-row"><div class="qmlr-head"><span>月營收年增率</span><strong>20%</strong></div><div class="qmlr-bar-bg"><div class="qmlr-bar-fill" style="width:20%"></div></div></div>
<div class="qmlr-note">先計算各因子橫斷面百分位，再依20／20／40／20加權。長條代表「模型權重」，不是單一股票得分。</div></section>'''


def read_csv(name):
    p = DATA / name
    if not p.is_file():
        return pd.DataFrame()
    for enc in ('utf-8-sig','utf-8','cp950'):
        try:
            return pd.read_csv(p, encoding=enc, dtype={'股票代號':'string'}, low_memory=False)
        except UnicodeDecodeError:
            continue
        except Exception:
            break
    return pd.DataFrame()


FIXED = read_csv('fixed_10.csv')
TOP20 = read_csv('five_dimension_top20.csv')
RAW_ABCD = read_csv('abcd_100.csv')
RAW_50 = read_csv('stocks_50.csv')
if not FIXED.empty:
    FIXED['股票代號'] = FIXED['股票代號'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


def validate_abcd(frame):
    if frame.empty:
        return pd.DataFrame(), '尚未匯入正式 `data/abcd_100.csv`；不顯示假股票或模擬排名。'
    must = {'模型','股票代號','公司名稱','組內排名','投資權重','綜合分數'}
    missing = must - set(frame.columns)
    if missing:
        return pd.DataFrame(), 'ABCD檔案缺少欄位：'+'、'.join(sorted(missing))
    d = frame.copy()
    d['模型'] = d['模型'].astype(str).str.strip()
    d['股票代號'] = d['股票代號'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
    if len(d)!=100 or d['股票代號'].nunique()!=41 or set(d['模型'])!=set('ABCD'):
        return pd.DataFrame(), 'ABCD驗收未通過：需100筆、41檔不同股票及A/B/C/D四方案。'
    for m in 'ABCD':
        part=d[d['模型']==m]
        if len(part)!=25 or part['股票代號'].duplicated().any():
            return pd.DataFrame(), f'{m}方案非25檔或存在重複股票。'
        weights = pd.to_numeric(part['投資權重'], errors='coerce')
        if weights.isna().any() or not np.isclose(weights.sum(),1.0,rtol=0,atol=1e-4):
            return pd.DataFrame(), f'{m}方案權重加總不等於100%。'
    if set(d[d['模型']=='A']['股票代號']) != set(d[d['模型']=='C']['股票代號']):
        return pd.DataFrame(), 'A與C股票名單不同，請核實正式輸出。'
    if set(d[d['模型']=='B']['股票代號']) != set(d[d['模型']=='D']['股票代號']):
        return pd.DataFrame(), 'B與D股票名單不同，請核實正式輸出。'
    if not FIXED.empty:
        u = set(d['股票代號']) | set(FIXED['股票代號'])
        shared = set(d['股票代號']) & set(FIXED['股票代號'])
        if len(u)!=50 or shared!={'1817'}:
            return pd.DataFrame(), 'ABCD與固定10檔交集驗收未通過：預期僅1817重複、聯集50檔。'
    for col in ('組內排名','綜合分數','投資權重','投資權重%','最新收盤價'):
        if col in d.columns:
            d[col]=pd.to_numeric(d[col], errors='coerce')
    return d, '已驗收：ABCD四方案各25檔、100筆紀錄、41檔聯集、權重各100%。'

ABCD, ABCD_STATUS = validate_abcd(RAW_ABCD)


def validate_index50(frame):
    if frame.empty:
        return pd.DataFrame(), '沒有 `data/stocks_50.csv`；先顯示已核對固定10檔。'
    required = {'股票代號','公司名稱','在ABCD聯集','在固定10檔'}
    if not required.issubset(frame.columns):
        return pd.DataFrame(), '50檔主表缺少必要欄位。'
    d=frame.copy()
    d['股票代號']=d['股票代號'].astype(str).str.strip().str.replace(r'\.0$', '',regex=True)
    if len(d)!=50 or d['股票代號'].nunique()!=50:
        return pd.DataFrame(), '50檔主表未通過筆數或重複代號驗收。'
    for c in ('在ABCD聯集','在固定10檔'):
        d[c]=d[c].astype(str).str.strip().str.lower().eq('true')
    if int(d['在ABCD聯集'].sum())!=41 or int(d['在固定10檔'].sum())!=10:
        return pd.DataFrame(), '50檔主表的ABCD及固定10檔旗標筆數不正確。'
    joined = d[d['在ABCD聯集'] & d['在固定10檔']]['股票代號'].tolist()
    if joined!=['1817']:
        return pd.DataFrame(), '50檔主表交集不符合1817凱撒衛。'
    if not ABCD.empty and set(d[d['在ABCD聯集']]['股票代號'])!=set(ABCD['股票代號']):
        return pd.DataFrame(), '50檔主表與正式ABCD股票代碼不一致。'
    return d, '已驗收50檔研究聯集（41＋10－1）。'

INDEX50, INDEX50_STATUS = validate_index50(RAW_50)


def make_qmlr(method):
    if ABCD.empty:
        return pd.DataFrame(columns=['組內排名','股票代號','公司名稱','綜合分數','最新收盤價','投資權重%','選股日期']), None, f'**資料狀態：** {ABCD_STATUS}\n\n正式資料應從 Stage6B 匯出；不要使用示範代號1001、1002等測試檔。'
    d=ABCD[ABCD['模型']==method].sort_values('組內排名').copy()
    if '投資權重%' not in d:
        d['投資權重%']=d['投資權重']*100
    shown=[c for c in ['組內排名','股票代號','公司名稱','綜合分數','最新收盤價','投資權重%','選股日期'] if c in d]
    fig=go.Figure(go.Bar(x=d['股票代號'].astype(str),y=d['投資權重%'],marker_color='#0e8d85',customdata=d[['公司名稱']].to_numpy(),hovertemplate='%{x} %{customdata[0]}<br>權重 %{y:.2f}%<extra></extra>'))
    fig.update_layout(title=f'{method}方案｜25檔股票權重',template='plotly_white',height=365,margin=dict(l=35,r=16,t=55,b=45),xaxis_title='股票代號',yaxis_title='權重（%）',xaxis_type='category')
    notes = {'A':'有效資料股票池前25檔，等權重4%。', 'B':'流動性合格股票池前25檔，等權重4%。', 'C':'與A相同25檔，以QMLR分數立方正規化加權。', 'D':'與B相同25檔，以QMLR分數立方正規化加權。'}
    return d[shown].reset_index(drop=True),fig, f'**{method}方案：** {notes[method]}　資料日期：'+('、'.join(d['選股日期'].dropna().astype(str).unique()) if '選股日期' in d else '待補')+'。此為研究快照，不構成事前PIT回測。'


def get_universe(group,keyword):
    if not INDEX50.empty:
        d=INDEX50.copy()
        if group=='QMLR聯集41檔':d=d[d['在ABCD聯集']]
        elif group=='固定10檔':d=d[d['在固定10檔']]
        s=INDEX50_STATUS
    else:
        d=FIXED[['股票代號','公司名稱','研究組別']].copy()
        s=INDEX50_STATUS
        if group=='QMLR聯集41檔':d=d.iloc[:0]
    keyword=(keyword or '').strip()
    if keyword and not d.empty:
        d=d[d['股票代號'].astype(str).str.contains(keyword,regex=False,case=False,na=False) | d['公司名稱'].astype(str).str.contains(keyword,regex=False,case=False,na=False)]
    return d.reset_index(drop=True),s


FIN = read_csv('LongTerm_Holding_Model_All.csv')


def find_financial(code):
    if FIN.empty:
        return '財報指標：尚未匯入經授權的 `data/LongTerm_Holding_Model_All.csv` 摘要。'
    key=next((x for x in ['stock_id','股票代號','_sid','code'] if x in FIN.columns),None)
    if key is None:return '財報資料缺少股票代碼欄位，未顯示財務比率。'
    mask=FIN[key].astype(str).str.extract(r'(\d{4,6})',expand=False).eq(code)
    match=FIN[mask].copy()
    if match.empty:return '財報摘要無此股票，無法顯示財務比率。'
    date_col=next((x for x in ['month','資料月份','date','資料日期'] if x in match),None)
    if date_col:match=match.sort_values(date_col)
    row=match.iloc[-1]
    mapping=[('三年平均ROE (%)',['roe_3y_mean','三年平均ROE']),('三年ROE標準差',['roe_3y_std']),('PE (倍)',['PE','pe']),('PB (倍)',['PB','pb']),('現金殖利率 (%)',['DY_pct','dy']),('CFO／資產',['cfo_assets','ttm_cfo_assets_ttm_pct','cfo_assets_3y_mean']),('自由現金流',['free_cash_flow']),('Score8_Raw（8分制輔助指標）',['Score8_Raw'])]
    vals=[]
    for label,fields in mapping:
        col=next((x for x in fields if x in row.index),None)
        if col is None or pd.isna(row[col]):continue
        v=row[col]
        try:v=f'{float(v):,.3g}'
        except (TypeError,ValueError):v=str(v)
        vals.append(f'- **{label}**：{v}')
    date_info=f'來源月份：{row[date_col]}。' if date_col else '來源月份未提供。'
    return '#### 財報摘要（非即時，未保證PIT）\n'+ '\n'.join(vals or ['目前未找到可顯示的指標。']) +f'\n\n{date_info} Score8_Raw不是Piotroski 9分制F-Score，也不是五維度分數。'


def stock_charts(code,period,rf):
    code = re.sub(r'[^0-9]','',str(code or ''))
    if not re.fullmatch(r'\d{4}', code):
        return '請輸入四碼台灣股票代號，例如1817或7765。', None, pd.DataFrame(), '等待有效股票代號。'
    if yf is None:
        return '尚未安裝yfinance；請確認Hugging Face Space的requirements.txt。',None,pd.DataFrame(),''
    frame=None;symbol=None
    error_msg=''
    for sym in (code+'.TW',code+'.TWO'):
        try:
            h=yf.Ticker(sym).history(period=period, auto_adjust=False, actions=False)
            if h is not None and len(h)>=30 and 'Close' in h.columns:
                p=h[['Close','Volume']].copy().dropna(subset=['Close'])
                if len(p)>=30 and (p['Close']>0).all():frame=p;symbol=sym;break
        except Exception as exc:
            error_msg=type(exc).__name__
    if frame is None:
        return f'股票 {code} 目前無法取得足夠的公開歷史行情（Yahoo Finance；{error_msg or "資料不足"}）。',None,pd.DataFrame(),find_financial(code)
    frame.index=pd.to_datetime(frame.index).tz_localize(None).normalize()
    close=frame['Close'].astype(float)
    cum=(close.iloc[-1]/close.iloc[0]-1)*100
    curve=close / close.cummax() - 1
    mdd=curve.min()*100
    last=str(close.index[-1].date())
    fig=make_subplots(rows=2,cols=1,row_heights=[.58,.42],vertical_spacing=.19,subplot_titles=('個股歷史收盤價（未含股利）','CAPM／SML：同期實現報酬與理論報酬'))
    fig.add_trace(go.Scatter(x=close.index,y=close,mode='lines',line=dict(color='#0e8d85',width=2.7),name='未還原Close'),row=1,col=1)
    info=[f'### {symbol}｜個股動態查詢',f'**最新可得收盤**：{close.iloc[-1]:,.2f}元（{last}）',f'**區間股價報酬**：{cum:+.2f}%（不含股利）　**最大回撤**：{mdd:.2f}%']
    try:
        market=yf.Ticker('^TWII').history(period=period,auto_adjust=False,actions=False)
        market.index=pd.to_datetime(market.index).tz_localize(None).normalize()
        both=pd.concat([close.rename('stock'),market['Close'].astype(float).rename('market')],axis=1).dropna()
        n=len(both)
        if n<30:raise ValueError('共同交易日不足30日')
        daily=both.pct_change().dropna()
        v=daily['market'].var()
        if not np.isfinite(v) or v<=0:raise ValueError('大盤報酬變異數不足')
        beta=daily['stock'].cov(daily['market'])/v
        stock_realized=(both['stock'].iloc[-1]/both['stock'].iloc[0]-1)*100
        mr=(both['market'].iloc[-1]/both['market'].iloc[0]-1)*100
        rf=float(rf)
        if rf<=-99 or rf>100:raise ValueError('年化無風險利率超出適當範圍')
        rf_pct=((1+rf/100)**((n-1)/252)-1)*100
        capm=rf_pct+beta*(mr-rf_pct)
        delta=stock_realized-capm
        lo=min(0,beta-.5);hi=max(2,beta+.5)
        x=np.linspace(lo,hi,80)
        fig.add_trace(go.Scatter(x=x,y=rf_pct+x*(mr-rf_pct),mode='lines',line=dict(color='#4B7083',dash='dash'),name='SML理論線'),row=2,col=1)
        fig.add_trace(go.Scatter(x=[beta],y=[stock_realized],mode='markers+text',text=[code],textposition='top center',marker=dict(color='#DD6E55',size=13),name='實際股價報酬'),row=2,col=1)
        info.append(f'**CAPM Beta**：{beta:.3f}（{n-1}期共同日報酬）　**同期台灣加權指數**：{mr:+.2f}%')
        info.append(f'**CAPM理論報酬**：{capm:+.2f}%　**事後理論偏離**：{delta:+.2f}個百分點')
        info.append('注意：上述理論偏離**不是迴歸Jensen Alpha，亦未經HAC顯著性檢定**；實現市場報酬作為溢酬代理，僅供描述性研究。')
    except Exception as exc:
        fig.add_annotation(text='大盤同期資料不足，暫不計算CAPM',x=.5,y=.19,xref='paper',yref='paper',showarrow=False)
        info.append(f'CAPM／SML暫不可計算：{type(exc).__name__}。')
    fig.update_xaxes(title_text='交易日期',row=1,col=1)
    fig.update_yaxes(title_text='收盤價（元）',row=1,col=1)
    fig.update_xaxes(title_text='Beta β',row=2,col=1)
    fig.update_yaxes(title_text='區間股價報酬（%）',row=2,col=1)
    fig.update_layout(height=750,template='plotly_white',margin=dict(l=45,r=18,t=60,b=45),legend=dict(orientation='h',y=-.12),hovermode='closest')
    recent=frame.tail(10).reset_index().rename(columns={'Date':'交易日期','Close':'收盤價','Volume':'成交股數'})
    recent=recent.rename(columns={recent.columns[0]:'交易日期'})
    recent['交易日期']=recent['交易日期'].dt.strftime('%Y-%m-%d')
    recent['收盤價']=recent['收盤價'].round(2)
    recent=recent[['交易日期','收盤價','成交股數']]
    info.append('**行情來源**：Yahoo Finance，可能延遲或缺漏；股價與大盤皆用未還原Close比較，沒有納入股利。')
    return '\n\n'.join(info),fig,recent,find_financial(code)


MODELS=[
    ('M1｜CAPM／SML', '01_Model1_CAPM_SML.png','Beta與實現股價報酬之關係；SML解讀需使用同期間、同報酬口徑。'),
    ('M2｜四因子／CNN', '02_Model2_MultiFactor_CNN.png','四因子與動態權重研究；CNN調整值在未核證來源前不作正式訊號。'),
    ('M3｜CAN SLIM × F-Score','03_Model3_Momentum_FScore.png','成長與財務品質矩陣；8分制Score8不可冒稱正式9分制F-Score。'),
    ('M4｜Markowitz／CAL', '04_Model4_Markowitz_CAL.png','效率前緣與資本配置線；樣本內最佳化不等於樣本外績效。'),
    ('M5｜VIX壓力測試', '05_Model5_VIX_Stress_Test.png','VIX風險情境為歷史條件統計，不能解讀成當時可事前知道的訊號。'),
    ('M6｜台美AI／資安12檔','', '採用12檔研究範圍的分類示意圖，不虛構尚未核證的個股報酬。')
]


def m6_universe_figure():
    """No performance values: categorical visualization of user's earlier 12-symbol case study."""
    groups={
        '美股資安': ['PANW','CRWD','FTNT','NET'],
        '美股AI': ['MSFT','GOOGL'],
        '台股資安': ['7765','6690','3029','2480'],
        '台股AI': ['3693','6922'],
    }
    fig=go.Figure()
    colors=['#147E85','#326884','#E19855','#675DB1']
    for (category,codes),color in zip(groups.items(),colors):
        fig.add_trace(go.Scatter(x=[category]*len(codes),y=list(range(1,len(codes)+1)),
            text=codes,mode='markers+text',textposition='middle right',name=category,
            marker=dict(size=14,color=color),hovertemplate='%{text}｜'+category+'<extra></extra>'))
    fig.update_layout(template='plotly_white',height=360,
        title='台美AI／資安研究範圍（僅股票名單，非績效）',
        yaxis=dict(visible=False,range=[0,5]), xaxis_title='標的研究分類',
        margin=dict(l=30,r=30,t=65,b=40),showlegend=False)
    return fig


METHOD_NOTE = r'''
### 研究母體、資料日期與限制

- **QMLR（Stage4G28）**：有完整因子分數的股票池1,603檔；60交易日平均成交額百分位大於50%的合格池813檔。A/B各25檔；C/D分別沿用A/B股票名單，改採分數立方加權。**2026-12-18為最新選股快照，而非PIT認證的歷史回測。**
- **五維度（Stage4G33）**：研究母體1,902檔，依ROE穩定度25%、EPS成長力20%、現金流品質20%、股利15%、估值20%評分。舊版研究報告列453檔安全候選；但`pass_cash`是否確實採用`FCF > 0`硬門檻仍待核對，因此**453檔和其前20名是舊版輸出，尚未宣稱符合修訂後FCF硬門檻**。
- **固定10檔**：3＋4＋3目的性分層個案樣本，不是五維度自動前10名。與ABCD41檔交集1817凱撒衛，去重50檔；50檔不是同一個有權重的投資組合。
- **不同日期不得混用**：Stage4G33財務來源月份為2026-11；QMLR快照為2026-12-18；本頁股價查詢的資料日由行情源決定。

### 設計重疊檢討：FCF同時作為評分與硬門檻

在1,902檔全樣本評分中，現金流品質分數為 `50%×CFO／資產百分位 + 50%×FCF正值二元分數`，整個現金流維度占總分20%。因此FCF正值在**其他評分相同**時提供**10分**，且在綜合分數中只計入一次。

| 項目 | V1預設安全門檻 | 全樣本評分權重 | 安全池內的效果（前提：FCF門檻真正套用） |
|---|---|---|---|
| FCF>0 | 必須為正 | 現金流20%的一半＝總分10分 | 所有合格者均有10分，成為固定常數，不改變池內名次 |
| 三年ROE均值 | ≥10% | ROE穩定度25%中的50% | 仍可比較10%以上公司的ROE百分位 |
| PE | 0<PE≤25 | 估值20%中的50% | 仍可比較合格股票的估值高低 |

**數學解釋**：若合格池全體FCF>0，其綜合分數為 `0.25×ROE + 0.20×EPS + 0.10×CFO／資產百分位 + 0.15×股利 + 0.20×估值 + 10`。這10分是固定底分，池內可區辨分數合計90分；FCF在入選資格上仍有「一票否決」效果。

**V2研究方向（尚未實作）**：保留FCF硬門檻，將原10分換成FCF／市值殖利率等連續指標，或三年FCF正值年數等離散多期指標；須另外檢驗不同產業及樣本外表現，不預設新模型一定較佳。

### 資料授權與模型成熟度

網站資料只含研究者提供的示範性彙整與既有圖表；正式公開前需逐一確認原研究圖、FinLab、TEJ、行情等使用與再散布授權。**請勿上傳TEJ原始明細資料或未授權的完整價格序列。** 所有六模型舊圖僅用於展示研究方向，不能當作已核證的當期樣本外實證圖；本網站不構成投資建議。
'''


with gr.Blocks(title='投資學｜量化選股與六模型研究') as demo:
    gr.HTML('<section class="hero"><h1>投資學｜量化選股與六大金融模型研究平台</h1><p>QMLR四因子 × 五維度3＋4＋3分層樣本 × 六模型視覺化｜研究成果與資料限制分開呈現</p></section>')
    gr.HTML('<div class="metric-grid"><div class="metric"><strong>4</strong><small>ABCD選股與權重方案</small></div><div class="metric"><strong>41</strong><small>原研究ABCD聯集</small></div><div class="metric"><strong>10</strong><small>固定個案樣本</small></div><div class="metric"><strong>50</strong><small>兩套名單去重後（原稽核）</small></div></div>')
    gr.Markdown('**資料狀態提醒**：'+ABCD_STATUS+'　'+INDEX50_STATUS+'　**網站沒有使用1001、1002等測試股票填補正式研究名單。**')
    with gr.Tabs():
        with gr.Tab('研究總覽'):
            gr.HTML(CARD)
            gr.Markdown('''### 研究架構與資料版本
**主軸一｜QMLR量化選股**：以ROE、120交易日動能、120交易日低波動、月營收YoY形成排名，A/B為兩種候選股池，C/D為加權方式比較。

**主軸二｜五維度長期選股**：1,902檔共同研究母體，五維度排名與安全資格篩選；另選3＋4＋3目的性10檔，作為跨產業、跨品質層級的個案研究。

**主軸三｜六大金融模型**：每個模型一張原有研究圖，分別呈現模型定位與各自適用樣本。*此處提供封存圖，尚非一致口徑重繪的正式圖。*''')
        with gr.Tab('QMLR｜ABCD正式選股'):
            gr.HTML(CARD)
            selector=gr.Radio(choices=[('A｜有效股池 × 等權重','A'),('B｜流動性股池 × 等權重','B'),('C｜有效股池 × 分數立方加權','C'),('D｜流動性股池 × 分數立方加權','D')],value='B',label='選擇ABCD方案')
            a,b,c=make_qmlr('B')
            q_note=gr.Markdown(c)
            q_plot=gr.Plot(value=b,label='持股權重圖')
            q_tbl=gr.Dataframe(value=a,interactive=False,label='正式股票名單（須先提供CSV）')
            selector.change(make_qmlr,inputs=selector,outputs=[q_tbl,q_plot,q_note])
            gr.Markdown('**正式檔案位置**：`data/abcd_100.csv`。必須通過100筆、41檔、A/C與B/D同名單及各組權重加總100%的驗收。')
        with gr.Tab('五維度｜原候選前20'):
            gr.Markdown('### Stage4G33 原安全候選前20名（2026-11資料）\n本表保留原先研究輸出，**未證實其453檔候選池已採修訂後FCF>0硬門檻**。因此不能據此宣稱已完成新規則的安全股票重選。')
            gr.Dataframe(value=TOP20,interactive=False,label='原始五維度排名摘要')
            gr.Markdown('**資料缺值規則**：任何完整維度缺值則總分NA，不列入正式前20；百分位的研究母體為1,902檔，但各因子實際有效筆數可能較少。')
        with gr.Tab('3＋4＋3固定10檔'):
            gr.Markdown('固定10檔是跨產業及不同品質層級的**目的性個案樣本**，不是五維度機械排序前10名。')
            gr.Dataframe(value=FIXED,interactive=False,label='研究個案與安全組別（原始口徑）')
        with gr.Tab('六大模型圖表'):
            gr.Markdown('**M1～M5沿用原有 `Six_Models_Charts` 五張封存圖，M6以12檔研究分類示意呈現。** 圖上樣本、期間及統計口徑與最新QMLR不一定一致；請勿將歷史點位解釋成最新25檔的正式回測。')
            with gr.Tabs():
                for title,image_name,explain in MODELS:
                    with gr.Tab(title):
                        gr.Markdown(f'### {title}\n{explain}')
                        if title.startswith('M6'):
                            gr.Plot(value=m6_universe_figure(),label='台美AI／資安12檔研究範圍（類別示意，非報酬圖）')
                            gr.Markdown('本圖僅標示原先網頁中的12檔研究標的與類別；**尚未提供相同期間、同報酬口徑且可核證的台美比較CSV**，故不畫績效長條圖。')
                        else:
                            p=ASSETS/image_name
                            if p.is_file():
                                gr.Image(value=str(p),show_label=False,interactive=False)
                            else:
                                gr.Markdown('尚未取得本模型原始圖片，不能顯示假圖。')
                        gr.Markdown('**來源狀態**：封存探索性研究圖／或研究名單示意；正式教授簡報請重新核對資料日期、股票集合及統計估計方法。')
        with gr.Tab('50檔研究股票總覽'):
            with gr.Row():
                sub=gr.Dropdown(['全部50檔','QMLR聯集41檔','固定10檔'],value='全部50檔',label='研究來源')
                query=gr.Textbox(label='搜尋股票代號或名稱',placeholder='例如1817')
            ix,note=get_universe('全部50檔','')
            union_note=gr.Markdown(note)
            union_table=gr.Dataframe(value=ix,interactive=False)
            sub.change(get_universe,inputs=[sub,query],outputs=[union_table,union_note])
            query.change(get_universe,inputs=[sub,query],outputs=[union_table,union_note])
        with gr.Tab('個股動態分析'):
            gr.Markdown('### 每日收盤價 × 同期大盤 × CAPM／SML × 可用財報摘要\n**注意**：此處是以公開歷史行情按需查詢，並非即時交易報價，也非原先的TEJ CAPM正式迴歸。')
            with gr.Row():
                stock_id=gr.Textbox(label='台股四碼股票代號',value='1817')
                span=gr.Dropdown(choices=['3mo','6mo','1y','2y'],value='6mo',label='歷史區間')
                rf=gr.Number(value=0.82,label='年化無風險利率（%）：使用者假設')
                btn=gr.Button('查詢並計算',variant='primary')
            report=gr.Markdown()
            live_chart=gr.Plot(label='每日收盤價＋CAPM／SML')
            last10=gr.Dataframe(label='近10個交易日行情（成交股數依Yahoo來源）',interactive=False)
            fin_info=gr.Markdown()
            btn.click(stock_charts,inputs=[stock_id,span,rf],outputs=[report,live_chart,last10,fin_info])
            stock_id.submit(stock_charts,inputs=[stock_id,span,rf],outputs=[report,live_chart,last10,fin_info])
        with gr.Tab('研究說明與限制'):
            gr.Markdown(METHOD_NOTE)
            gr.Markdown('#### 完整網站資料載入狀況\n- **ABCD**：'+ABCD_STATUS+'\n- **50檔主表**：'+INDEX50_STATUS+'\n- **財報摘要**：'+('已找到，可於個股查詢中使用。' if not FIN.empty else '尚未提供。'))
    gr.Markdown('---\n研究與課堂展示用途｜資料來源與授權須個別核對｜不是即時行情、交易訊號或經認證的樣本外策略績效。')

if __name__=='__main__':
    demo.launch(css=CSS,theme=gr.themes.Soft(primary_hue='teal'))
