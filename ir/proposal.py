"""專題提案(Attitude-aware Social Media Search System)的承諾和目前實作的對照,系統資訊頁會顯示。

status:done 已照提案完成;partial 做了一部分;changed 做法和提案不同;pending 要等人工作業。
"""


def _row(status, item, promised, now, item_en, promised_en, now_en):
    return {"status": status, "item": item, "promised": promised, "now": now,
            "item_en": item_en, "promised_en": promised_en, "now_en": now_en}


PROPOSAL_MAP = [
    _row("changed", "資料收集", "透過 Threads API 取得可搜尋的公開內容,至少 1,000 篇,最好 3,000 篇以上",
         "4,616 篇。沒有使用官方 API,改抓不必登入就能瀏覽的公開頁面(首頁熱門與主題搜尋頁),並標明每篇的來源",
         "Data collection", "Searchable public content through the Threads API; at least 1,000 posts, ideally 3,000 or more",
         "4,616 posts. The official API is not used; posts come from public pages viewable without logging in "
         "(home feed and topic search pages), and each post records its source"),
    _row("done", "索引", "延伸 HW1 的位置倒排索引",
         "位置倒排索引,SPIMI 分塊建置,可變位元組壓縮",
         "Indexing", "Extend the positional inverted index from HW1",
         "Positional inverted index built with SPIMI and compressed with variable-byte codes"),
    _row("done", "中文斷詞", "CKIP Transformers 或 jieba,加上人名與網路暱稱的自訂詞典",
         "jieba;主題名稱自動加入詞典,另有人工整理的人名與暱稱詞典(data/userdict.txt)",
         "Chinese segmentation", "CKIP Transformers or jieba, plus a custom dictionary of names and online nicknames",
         "jieba; topic names are added automatically, plus a curated dictionary of names and nicknames (data/userdict.txt)"),
    _row("done", "hashtag 與表情符號", "和內文分開處理",
         "各自存成欄位索引,可以用 #標籤 或表情符號直接查詢與篩選;表情符號也是分類特徵",
         "Hashtags and emoji", "Handled separately from the body text",
         "Stored as separate field indexes; #tags and emoji can be queried and used as filters; emoji are also classifier features"),
    _row("done", "查詢", "關鍵字、布林、片語查詢",
         "三種都有,另有萬用字元、鄰近查詢、欄位條件",
         "Queries", "Keyword, Boolean and phrase queries",
         "All three, plus wildcard, proximity and field queries"),
    _row("done", "檢索與排序", "以 TF-IDF 餘弦相似度為基準,和 BM25 比較;結果標示查詢詞",
         "兩者都有並做了評估比較;結果標示查詢詞",
         "Retrieval and ranking", "TF-IDF with cosine similarity as the baseline, compared with BM25; query terms highlighted",
         "Both are implemented and compared in the evaluation; query terms are highlighted"),
    _row("done", "態度類別", "四類:admiring、sarcastic、critical、objective",
         "四類:讚賞、諷刺、批評、客觀",
         "Attitude classes", "Four classes: admiring, sarcastic, critical, objective",
         "The same four classes"),
    _row("pending", "人工標註", "人工標註約 800 篇",
         "標註頁面已備妥(/annotate)。人工標註累積到 200 篇以前,暫時以語言模型的標註當參考答案",
         "Manual annotation", "Manually annotate about 800 posts",
         "The annotation page is ready (/annotate). Until 200 posts are labeled by hand, labels from a language model "
         "stand in as the reference"),
    _row("partial", "分類方法比較", "Naive Bayes(加一平滑)對 LLM zero-shot,用同一份評估資料",
         "兩者都已實作,並用同一份資料比較。參考答案換成人工標註之後,數字才算正式結果",
         "Classifier comparison", "Naive Bayes with Laplace smoothing against LLM zero-shot classification on the same evaluation data",
         "Both are implemented and compared on the same data. The numbers become final once the reference labels are manual"),
    _row("changed", "網頁介面", "Flask 網頁介面,可依態度篩選,顯示 TF-IDF 代表詞",
         "後端用 FastAPI,不是 Flask。可依態度篩選,並列出各態度的 TF-IDF 代表詞",
         "Web interface", "A Flask-based interface with attitude filtering and TF-IDF representative terms",
         "The backend is FastAPI, not Flask. Results can be filtered by attitude, with TF-IDF representative terms per attitude"),
    _row("done", "選做功能", "查詢擴展、擬相關回饋、結果分群、貼文量趨勢圖",
         "四項都有",
         "Optional extensions", "Query expansion, pseudo-relevance feedback, search-result clustering, post-volume trend charts",
         "All four are implemented"),
    _row("partial", "檢索評估", "20 個查詢,人工判斷相關性,計算 P@10、MAP、nDCG",
         "20 個查詢與三項指標都有。人工判斷在 /annotate 進行,判斷過的優先採用;還沒判斷到的暫時用語言模型的判斷",
         "Retrieval evaluation", "Manually judge relevance for 20 queries; report P@10, MAP and nDCG",
         "The 20 queries and all three metrics are in place. Manual judging is done on /annotate and takes precedence; "
         "pairs not yet judged by hand fall back on a language model's judgment"),
    _row("done", "分類評估", "precision、recall、F1 與混淆矩陣",
         "都有,並列出諷刺類的錯誤案例",
         "Classification evaluation", "Precision, recall, F1 and a confusion matrix",
         "All reported, along with error cases for the sarcastic class"),
    _row("changed", "斷詞錯誤的對策", "自訂詞典,並以字元 bigram 補索引",
         "自訂詞典之外,改用複合詞比對(查「推薦」也會比對「超推薦」);字元 bigram 用在分類特徵,沒有進索引",
         "Segmentation errors", "A custom dictionary, and character bigrams added to the index",
         "Besides the dictionary, compound matching is used instead (a query for one word also matches longer words "
         "containing it); character bigrams are classifier features, not index terms"),
]
