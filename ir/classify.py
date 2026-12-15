"""文本分類:Naive Bayes、Rocchio、kNN、SVM 與特徵選擇(IIR 第 13、14、15 章)。

NB、Rocchio、kNN、卡方特徵選擇都是自己實作;線性 SVM 用 scikit-learn。
每個模型用同一個介面:fit(特徵串列, 標籤) / predict(特徵串列) -> (標籤, 信心)。
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse


# --------------------------------------------------------------------------- 向量化
class Vectorizer:
    def __init__(self, min_df: int = 2):
        self.min_df = min_df
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, docs: list[list[str]]) -> "Vectorizer":
        df = Counter(f for doc in docs for f in set(doc))
        self.vocab = {f: i for i, f in enumerate(sorted(f for f, c in df.items() if c >= self.min_df))}
        n = len(docs)
        self.idf = np.array([math.log(n / df[f]) + 1.0 for f in self.vocab])
        return self

    def counts(self, docs: list[list[str]]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for r, doc in enumerate(docs):
            for f, c in Counter(f for f in doc if f in self.vocab).items():
                rows.append(r)
                cols.append(self.vocab[f])
                vals.append(c)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocab)), dtype=np.float64)

    def tfidf(self, counts: sparse.csr_matrix) -> sparse.csr_matrix:
        x = counts.copy()
        x.data = 1.0 + np.log(x.data)
        x = x.multiply(self.idf).tocsr()
        norms = np.sqrt(x.multiply(x).sum(axis=1)).A1
        norms[norms == 0] = 1.0
        return sparse.diags(1.0 / norms) @ x


def chi2_select(counts: sparse.csr_matrix, y: np.ndarray, k: int) -> np.ndarray:
    """卡方特徵選擇:對每個類別算 χ²(特徵, 類別),取各特徵的最大值排名(IIR 式 13.18)。"""
    present = (counts > 0).astype(np.float64)
    n = present.shape[0]
    n1_ = np.asarray(present.sum(axis=0)).ravel()  # 含該特徵的文件數
    best = np.zeros(present.shape[1])
    for c in np.unique(y):
        mask = (y == c).astype(np.float64)
        n_1 = mask.sum()  # 該類別的文件數
        n11 = np.asarray(present.T @ mask).ravel()
        n10 = n1_ - n11
        n01 = n_1 - n11
        n00 = n - n11 - n10 - n01
        denom = (n11 + n01) * (n11 + n10) * (n10 + n00) * (n01 + n00)
        with np.errstate(divide="ignore", invalid="ignore"):
            chi = np.where(denom > 0, n * (n11 * n00 - n10 * n01) ** 2 / denom, 0.0)
        best = np.maximum(best, chi)
    k = min(k, len(best))
    return np.sort(np.argsort(-best)[:k])


# --------------------------------------------------------------------------- 分類器
class _Base:
    use_tfidf = True

    def __init__(self, n_features: int = 3000):
        self.n_features = n_features

    def fit(self, docs: list[list[str]], labels: list[str]):
        self.classes = sorted(set(labels))
        y = np.array([self.classes.index(label) for label in labels])
        self.vec = Vectorizer().fit(docs)
        counts = self.vec.counts(docs)
        self.selected = chi2_select(counts, y, self.n_features)
        x = self._matrix(counts)
        self._fit(x, y)
        return self

    def _matrix(self, counts):
        x = self.vec.tfidf(counts) if self.use_tfidf else counts
        return x[:, self.selected]

    def predict(self, docs: list[list[str]]) -> tuple[list[str], list[float]]:
        proba = self._proba(self._matrix(self.vec.counts(docs)))
        idx = proba.argmax(axis=1)
        return [self.classes[i] for i in idx], [float(proba[r, i]) for r, i in enumerate(idx)]


class NaiveBayes(_Base):
    """多項式 Naive Bayes,加一平滑(IIR 圖 13.2)。"""
    name = "Naive Bayes"
    use_tfidf = False

    def _fit(self, x, y):
        n_classes = len(self.classes)
        self.log_prior = np.log(np.bincount(y, minlength=n_classes) / len(y))
        tc = np.vstack([np.asarray(x[y == c].sum(axis=0)).ravel() for c in range(n_classes)])
        self.log_cond = np.log((tc + 1.0) / (tc.sum(axis=1, keepdims=True) + x.shape[1]))

    def _proba(self, x):
        log_post = x @ self.log_cond.T + self.log_prior
        log_post = log_post - log_post.max(axis=1, keepdims=True)
        p = np.exp(log_post)
        return p / p.sum(axis=1, keepdims=True)

    def top_features(self, n: int = 12) -> dict[str, list[str]]:
        """各類別最具代表性的特徵:log P(t|c) 減去其他類別的平均。"""
        names = np.array(sorted(self.vec.vocab, key=self.vec.vocab.get))[self.selected]
        out = {}
        for c, label in enumerate(self.classes):
            others = np.delete(self.log_cond, c, axis=0).mean(axis=0)
            shown: list[str] = []
            for i in np.argsort(-(self.log_cond[c] - others)):
                # 詞和它的字元 bigram 去掉前綴後可能同名,只留一次
                name = str(names[i]).replace("c2:", "").replace("emo:", "").replace("p:", "")
                if name not in shown:
                    shown.append(name)
                if len(shown) == n:
                    break
            out[label] = shown
        return out


class Rocchio(_Base):
    """質心分類(IIR 圖 14.4):分到餘弦相似度最高的類別質心。"""
    name = "Rocchio"

    def _fit(self, x, y):
        cents = np.vstack([np.asarray(x[y == c].mean(axis=0)).ravel() for c in range(len(self.classes))])
        norms = np.linalg.norm(cents, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.centroids = cents / norms

    def _proba(self, x):
        return _softmax(np.asarray(x @ self.centroids.T) * 10.0)


class KNN(_Base):
    """k 近鄰(IIR 圖 14.7):用餘弦相似度加權投票。"""
    name = "kNN"

    def __init__(self, n_features: int = 3000, k: int = 15):
        super().__init__(n_features)
        self.k = k

    def _fit(self, x, y):
        self.train_x, self.train_y = x.tocsr(), y

    def _proba(self, x):
        sims = np.asarray((x @ self.train_x.T).todense())
        k = min(self.k, sims.shape[1])
        votes = np.zeros((sims.shape[0], len(self.classes)))
        nearest = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for r in range(sims.shape[0]):
            for j in nearest[r]:
                votes[r, self.train_y[j]] += sims[r, j]
        totals = votes.sum(axis=1, keepdims=True)
        prior = np.bincount(self.train_y, minlength=len(self.classes)) / len(self.train_y)
        return np.where(totals > 0, votes / np.where(totals > 0, totals, 1.0), prior)


class LinearSVM(_Base):
    """線性 SVM(IIR 第 15 章),一對多;類別權重依樣本數平衡。"""
    name = "線性 SVM"

    def _fit(self, x, y):
        from sklearn.svm import LinearSVC
        self.model = LinearSVC(C=0.5, class_weight="balanced").fit(x, y)

    def _proba(self, x):
        margin = self.model.decision_function(x)
        if margin.ndim == 1:
            margin = np.column_stack([-margin, margin])
        return _softmax(margin * 2.0)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


MODEL_CLASSES = (NaiveBayes, Rocchio, KNN, LinearSVM)


# --------------------------------------------------------------------------- 評估
def prf(y_true: list[str], y_pred: list[str], classes) -> dict:
    """classes 決定 per_class 與混淆矩陣的順序;沒有樣本的類別 P/R/F1 記 0,仍算進 macro 平均。"""
    classes = list(classes)
    per_class, f1s, ps, rs = {}, [], [], []
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[c] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
        ps.append(precision)
        rs.append(recall)
        f1s.append(f1)
    confusion = [[sum(t == a and p == b for t, p in zip(y_true, y_pred)) for b in classes] for a in classes]
    return {
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / max(len(y_true), 1),
        "macro_precision": sum(ps) / len(ps),
        "macro_recall": sum(rs) / len(rs),
        "macro_f1": sum(f1s) / len(f1s),
        "per_class": per_class,
        "confusion": confusion,
        "classes": classes,
    }


def stratified_folds(labels: list[str], k: int = 5, seed: int = 0) -> list[list[int]]:
    by_class = defaultdict(list)
    for i, label in enumerate(labels):
        by_class[label].append(i)
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for members in by_class.values():
        rng.shuffle(members)
        for j, i in enumerate(members):
            folds[j % k].append(i)
    return folds


def cv_predict(docs: list[list[str]], labels: list[str], k: int = 5, seed: int = 0) -> dict[str, list[str]]:
    """分層 k 折交叉驗證的逐篇預測:{模型名稱: 每篇在「自己不在訓練集」那一折得到的預測}。

    特徵選擇在每一折的訓練資料上各自做,避免資訊外洩。
    逐篇預測留下來,才能和 LLM 在同一批貼文上比較、列出錯誤案例。
    """
    folds = stratified_folds(labels, k, seed)
    out_all = {}
    for cls in MODEL_CLASSES:
        pred = [None] * len(labels)
        for held in folds:
            held_set = set(held)
            train = [i for i in range(len(labels)) if i not in held_set]
            model = cls().fit([docs[i] for i in train], [labels[i] for i in train])
            out, _ = model.predict([docs[i] for i in held])
            for i, label in zip(held, out):
                pred[i] = label
        out_all[cls.name] = pred
    majority = Counter(labels).most_common(1)[0][0]
    out_all["多數類別基準"] = [majority] * len(labels)
    return out_all


def cross_validate(docs: list[list[str]], labels: list[str], k: int = 5, seed: int = 0,
                   classes=None, pred: dict[str, list[str]] | None = None) -> dict:
    """各模型交叉驗證的 PRF。classes 固定類別順序(某類沒出現也照列);pred 可傳入已算好的 cv_predict 結果。"""
    classes = list(classes) if classes else sorted(set(labels))
    pred = pred or cv_predict(docs, labels, k, seed)
    return {name: prf(labels, p, classes) for name, p in pred.items()}
