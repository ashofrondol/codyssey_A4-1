"""문서 검색 엔진.

- TF-IDF + 코사인 유사도 (기본, 전체 스캔): 모든 문서와 유사도를 계산하고 상위 k개를 고른다.
- 역색인 (보너스 3): 단어 → [(문서 번호, 가중치)] 목록. 검색어 단어가 들어 있는 문서만 계산한다.
- BM25 (보너스 2): 단어 빈도의 포화와 문서 길이 보정을 넣은 점수.

함수 형태 (명세 안 B)
    search(query: str, topk: int = 5) -> list[tuple[float, str, str]]   # (점수, 문서 ID, 스니펫)
"""

from collections import defaultdict

import numpy as np

from .preprocess import get_tokenizer
from .similarity import cosine_similarity, l2_norm
from .tfidf import TfidfNumpy, build_vocab, count_matrix

SNIPPET_LEN = 40


def snippet(text: str, n: int = SNIPPET_LEN) -> str:
    return text if len(text) <= n else text[:n] + "…"


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """점수가 0보다 큰 문서 중 상위 k개의 번호. 같은 점수면 문서 번호가 작은 쪽이 먼저."""
    if k < 1:
        raise ValueError(f"k는 1 이상이어야 한다: {k}")
    idx = np.flatnonzero(scores > 0)
    if len(idx) == 0:
        return idx
    order = np.lexsort((idx, -scores[idx]))  # 1순위: 점수 내림차순, 2순위: 번호 오름차순
    return idx[order[:k]]


class BM25:
    """BM25 (Okapi). NumPy로 직접 구현.

    score(q, d) = Σ_{t∈q} idf(t) × tf(t,d) × (k1 + 1) / ( tf(t,d) + k1 × (1 - b + b × |d| / avgdl) )
    idf(t)      = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )      (Lucene식, 항상 0보다 크다)

    k1: 같은 단어가 여러 번 나올 때 점수가 얼마나 빨리 포화되는가 (클수록 천천히)
    b : 문서 길이 보정 강도 (0이면 보정 없음, 1이면 길이에 정비례해 깎음)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def fit(self, docs: list[list[str]]):
        self.vocab_ = build_vocab(docs)
        self.counts_ = count_matrix(docs, self.vocab_)          # (N, V)
        self.doc_len_ = self.counts_.sum(axis=1)                 # |d|
        self.avgdl_ = float(self.doc_len_.mean())
        n = len(docs)
        df = (self.counts_ > 0).sum(axis=0)
        self.idf_ = np.log((n - df + 0.5) / (df + 0.5) + 1.0)
        # 문서마다 고정인 분모 항 k1 × (1 - b + b × |d| / avgdl)
        self.len_norm_ = self.k1 * (1 - self.b + self.b * self.doc_len_ / self.avgdl_)
        return self

    def score(self, query_tokens: list[str]) -> np.ndarray:
        cols = sorted({self.vocab_[t] for t in query_tokens if t in self.vocab_})
        if not cols:
            return np.zeros(self.counts_.shape[0])
        tf = self.counts_[:, cols]                                       # (N, q)
        part = tf * (self.k1 + 1) / (tf + self.len_norm_[:, None])       # (N, q)
        return part @ self.idf_[cols]                                     # (N,)


class InvertedIndex:
    """역색인: 단어 번호 → (그 단어가 있는 문서 번호 배열, 그 문서에서의 TF-IDF 가중치 배열)."""

    def __init__(self, doc_matrix: np.ndarray):
        self.n_docs = doc_matrix.shape[0]
        postings = defaultdict(lambda: ([], []))
        rows, cols = np.nonzero(doc_matrix)
        for i, j in zip(rows.tolist(), cols.tolist()):
            postings[j][0].append(i)
            postings[j][1].append(doc_matrix[i, j])
        self.postings = {
            j: (np.array(d, dtype=np.int64), np.array(w, dtype=doc_matrix.dtype))
            for j, (d, w) in postings.items()
        }

    def score(self, query_vec: np.ndarray) -> tuple[np.ndarray, int]:
        """검색어에 있는 단어의 목록만 훑어 내적을 더한다. (점수, 실제로 건드린 칸 수)."""
        scores = np.zeros(self.n_docs, dtype=query_vec.dtype)
        touched = 0
        for j in np.flatnonzero(query_vec):
            if j in self.postings:
                docs, w = self.postings[j]
                scores[docs] += query_vec[j] * w
                touched += len(docs)
        return scores, touched


class SearchEngine:
    """문서 묶음으로 색인을 만들고 search()로 검색한다."""

    def __init__(self, ids, texts, tokens, tokenizer="okt", tf_mode="raw",
                 smooth_idf=True, norm="l2", bm25_k1=1.5, bm25_b=0.75, build_index=True):
        self.ids = list(ids)
        self.texts = list(texts)
        self.tokens = tokens
        self.tokenize = get_tokenizer(tokenizer)
        self.vectorizer = TfidfNumpy(tf_mode=tf_mode, smooth_idf=smooth_idf, norm=norm)
        self.doc_matrix = self.vectorizer.fit_transform(tokens)
        self.doc_norms = l2_norm(self.doc_matrix)  # 문서 길이는 색인할 때 한 번만 계산
        self.bm25 = BM25(bm25_k1, bm25_b).fit(tokens)
        # 역색인은 내적만 더한다. 문서·질의 벡터가 모두 길이 1(l2)일 때만 내적 = 코사인이다.
        if build_index and norm != "l2":
            raise ValueError("역색인(build_index=True)은 norm='l2'일 때만 코사인과 같은 점수를 낸다")
        self.index = InvertedIndex(self.doc_matrix) if build_index else None

    def query_vector(self, query: str | list[str]) -> np.ndarray:
        toks = self.tokenize(query) if isinstance(query, str) else query
        return self.vectorizer.transform([toks])[0]

    def scores(self, query, method="tfidf", use_index=False) -> np.ndarray:
        toks = self.tokenize(query) if isinstance(query, str) else query
        if method == "bm25":
            return self.bm25.score(toks)
        q = self.vectorizer.transform([toks])[0]
        if use_index:
            if self.index is None:
                raise ValueError("use_index=True를 쓰려면 SearchEngine(build_index=True)로 만들어야 한다")
            return self.index.score(q)[0]
        return cosine_similarity(q, self.doc_matrix, self.doc_norms)

    def search(self, query, topk=5, method="tfidf", use_index=False):
        """(점수, 문서 ID, 스니펫) 리스트. 겹치는 단어가 없어 점수가 0인 문서는 돌려주지 않는다."""
        s = self.scores(query, method, use_index)
        return [(float(s[i]), self.ids[i], snippet(self.texts[i])) for i in top_k(s, topk)]

    def search_indices(self, query, topk=5, method="tfidf", use_index=False):
        return top_k(self.scores(query, method, use_index), topk)


_default_engines: dict[str, SearchEngine] = {}


def get_default_engine(tokenizer="okt") -> SearchEngine:
    """KLUE YNAT 4,900건으로 만든 기본 검색 엔진 (토큰화 방식마다 처음 한 번만 만든다)."""
    if tokenizer not in _default_engines:
        from .data import get_corpus

        df, toks = get_corpus(tokenizer)
        _default_engines[tokenizer] = SearchEngine(df["id"], df["text"], toks, tokenizer=tokenizer)
    return _default_engines[tokenizer]


def search(query: str, topk: int = 5) -> list[tuple[float, str, str]]:
    """명세 안 B의 함수 형태. 예: search("손흥민 골") -> [(0.71, 'ynat-v1_train_...', '...'), ...]"""
    return get_default_engine().search(query, topk)
