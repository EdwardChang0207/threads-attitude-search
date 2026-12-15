# Attitude-aware Social Media Search System: A Case Study on Threads

「資訊檢索與應用」課程期末專題。在 4,616 篇 Threads 公開貼文上做搜尋,並把每篇貼文分成四類態度
(讚賞 admiring、諷刺 sarcastic、批評 critical、客觀 objective),讓使用者可以依態度篩選與比較查詢結果。

## 功能

- **檢索**:布林查詢、片語與鄰近查詢、萬用字元、容錯與同音字修正;排序模型有 TF-IDF、BM25、
  查詢概似語言模型、BIM、LSI、詞向量稠密檢索與混合檢索
- **態度分類**:Naive Bayes、Rocchio、kNN、線性 SVM,並和本機 LLM 的 zero-shot 分類在同一批資料上比較
- **結果分析**:態度分布與篩選、各態度的代表詞、分群、時間趨勢、hashtag 與表情符號
- **回饋與擴展**:Rocchio 相關回饋、擬相關回饋、查詢擴展
- **評估**:20 個查詢的 P@10、MAP、NDCG@10,以及判斷者之間的 kappa
- **介面**:中英雙語的搜尋頁,以及人工標註頁(態度標註、相關性判斷)
- **AI 摘要回答**(選用):用本機 Ollama 做檢索增強生成

## 快速開始

需要 Python 3.11 以上。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python build.py      # 從 data/ 建索引、訓練分類器、算評估,輸出到 index/
python server.py     # http://127.0.0.1:8765
```

- 搜尋頁:<http://127.0.0.1:8765/>
- 標註頁:<http://127.0.0.1:8765/annotate>

`index/` 是建置產物,沒有放進版本控制,第一次使用要先執行 `python build.py`。

### 選用:本機 LLM

「AI 摘要回答」和 zero-shot 態度分類要用 [Ollama](https://ollama.com) 與 `gemma3:4b` 模型:

```bash
ollama serve
ollama pull gemma3:4b
python build.py zeroshot   # 重跑 zero-shot 分類;結果已經存在 data/labels_llm.json,通常不用重跑
```

沒有開 Ollama 時,其他功能照常運作。

## 常用指令

| 指令 | 作用 |
|---|---|
| `python build.py` | 全部重建 |
| `python build.py classify` | 只重訓態度分類器(新增人工標註之後) |
| `python build.py pool` | 產生待判斷相關性的文件池 |
| `python build.py eval` | 只重算檢索評估(新增相關性判斷之後) |
| `python -m pytest` | 執行測試(要先建好 `index/`) |

## 目錄

```
build.py        離線建置
server.py       後端 API 與前端頁面(FastAPI)
ir/             檢索、分類、評估等模組
web/            搜尋頁 index.html、標註頁 annotate.html
tests/          測試
data/           語料、標註、查詢與相關性判斷
scraper/        Threads 公開貼文爬蟲(需另外安裝 Playwright)
```

## 資料說明

- `data/posts.json`:兩批爬蟲輸出(3,000 + 1,616 篇)合併成的語料。爬蟲只讀未登入就看得到的公開頁面,
  不登入、不繞過登入牆或任何驗證。資料僅供課程研究使用。
- `data/labels_silver.json`:語言模型暫代的態度標註。人工標註(`data/labels_manual.json`)滿 200 筆之後,
  `build.py` 會改用人工標註當參考答案;在那之前,分類的評估數字都是暫時的。
- `data/qrels.json` 是語言模型的相關性判斷,`data/qrels_manual.json` 是人工判斷,同一筆以人工為準。
- `data/userdict.txt`:人名與網路暱稱的自訂詞典。
