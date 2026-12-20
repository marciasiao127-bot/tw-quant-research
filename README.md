---
title: 台股量化選股與六大模型研究
emoji: 📊
colorFrom: teal
colorTo: blue
sdk: gradio
sdk_version: 6.5.1
app_file: app.py
python_version: '3.11'
fullWidth: true
short_description: QMLR、五維度選股與六大金融模型研究展示
---

# 投資學｜量化選股與六大模型研究網站

這是課堂研究展示網站，不構成投資建議。M1～M5圖片為先前研究的封存版本；M6提供台美12檔名單示意，不應視為最新、PIT認證或樣本外結果。

## 正式研究資料檔案

- `data/fixed_10.csv`：已核對3＋4＋3目的性固定10檔。
- `data/five_dimension_top20.csv`：Stage4G33原研究前20名計分摘要（原安全門檻口徑未完成FCF逐筆稽核）。
- `data/abcd_100_TEMPLATE.csv`：僅有表頭的格式範本，**沒有正式數據**。用真實Stage6B的`ABCD_正式100筆.csv`另存為`data/abcd_100.csv`後上傳，網站會自動讀取與驗證。不能拿範本更名當正式資料。
- `data/stocks_50_TEMPLATE.csv`：僅有表頭的格式範本，**沒有正式數據**。用真實Stage6D的`02_50檔研究股票主表.csv`另存為`data/stocks_50.csv`後上傳，網站會自動讀取與驗證。
- 選用：`data/LongTerm_Holding_Model_All.csv`：只能上傳已確認有再散布權限的**研究摘要**，不可直接上傳TEJ原始明細。此檔未隨專案提供。

## 核對規則

正式ABCD必須100筆，A/B/C/D每組25檔，A/C與B/D各自名單一致，各組權重加總100%，股票聯集41檔；與固定10檔交集僅1817凱撒衛，去重50檔。驗證不符時網站顯示警示，絕不自動生成假股票或偽造權重。

## 模型範圍

QMLR(1,603/813股票池)與五維度(1,902研究母體，原453候選)是**不同研究**。五維度3＋4＋3的10檔也不是自動前10名。M6美台AI資安12檔是獨立主題研究，不等於50檔聯集。

## 資料授權與研究誠信

`assets/`的原始圖片來自研究者提供之圖包，M1～M5僅作封存研究展示；第六張報酬/MDD圖保留原始檔但不冒充M6台美12檔比較，圖上不同樣本／日期／評估口徑不會冒稱同一策略。任何未經核證的CNN、F-Score 9分制、HAC及PIT績效均不得標為正式結論。請遵守TEJ、FinLab、Yahoo等資料再利用或公開授權；網站不附帶任何TEJ原始明細。

## Hugging Face Spaces 上傳

將本資料夾解壓縮後，**上傳資料夾內的內容到Space檔案根目錄**，保持`data/`與`assets/`兩個子資料夾路徑。僅上傳ZIP本身不會讓Space自動解壓縮並執行。
