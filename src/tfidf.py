"""NumPy로 직접 구현한 TF-IDF.

계산 순서 (각 단계가 함수 하나)
    1. build_vocab   : 모든 문서의 토큰을 모아 어휘 사전(단어 → 열 번호)을 만든다.
    2. count_matrix  : TF 원값. (문서 수 N, 어휘 크기 V) 행렬의 [i, j] = 문서 i에 단어 j가 나온 횟수
    3. tf_weight     : TF 변형 (raw, log, double, binary, freq)
    4. compute_idf   : IDF. df(t) = 단어 t가 나온 문서 수
                         smooth_idf=True  : idf(t) = ln((1 + N) / (1 + df(t))) + 1
                         smooth_idf=False : idf(t) = ln(N / df(t)) + 1
    5. TF-IDF        : X[i, j] = tf[i, j] × idf[j]
    6. normalize     : 행(문서)마다 길이를 1로 맞춘다 (l2) — 코사인 유사도를 내적 하나로 끝내기 위해

sklearn의 TfidfVectorizer와 같은 공식이다. 검증은 experiments/exp2_verify_tfidf.py.
"""

import numpy as np

TF_MODES = ("raw", "log", "double", "binary", "freq")


def build_vocab(docs: list[list[str]]) -> dict[str, int]:
    """어휘 사전. 단어를 가나다(유니코드) 순으로 정렬해 열 번호를 붙인다.

    sklearn도 정렬된 순서로 열 번호를 붙이므로, 같은 순서를 쓰면 행렬을 칸 단위로 비교할 수 있다.
    """
    terms = sorted({t for doc in docs for t in doc})
    return {t: j for j, t in enumerate(terms)}


def count_matrix(docs: list[list[str]], vocab: dict[str, int]) -> np.ndarray:
    """TF 원값 행렬. 사전에 없는 단어(검색어에만 있는 단어)는 버린다."""
    rows, cols = [], []
    for i, doc in enumerate(docs):
        for t in doc:
            j = vocab.get(t)
            if j is not None:
                rows.append(i)
                cols.append(j)
    counts = np.zeros((len(docs), len(vocab)), dtype=np.float64)
    # np.add.at은 같은 칸이 여러 번 나오면 그 횟수만큼 더한다 (단어 세기).
    np.add.at(counts, (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)), 1.0)
    return counts


def tf_weight(counts: np.ndarray, mode: str = "raw", k: float = 0.5) -> np.ndarray:
    """TF 변형.

    raw    : tf = count                                (sklearn 기본)
    log    : tf = 1 + ln(count)   (count > 0)           (sklearn sublinear_tf=True)
    double : tf = k + (1 - k) × count / max_count(문서)  (count > 0, 긴 문서 보정)
    binary : tf = 1                (count > 0)           (나왔는지만 본다)
    freq   : tf = count / 문서 길이                      (상대 빈도)
    """
    if mode == "raw":
        return counts.copy()
    present = counts > 0
    if mode == "log":
        out = np.zeros_like(counts)
        out[present] = 1.0 + np.log(counts[present])
        return out
    if mode == "binary":
        return present.astype(np.float64)
    if mode == "double":
        max_c = counts.max(axis=1, keepdims=True)
        max_c[max_c == 0] = 1.0
        return np.where(present, k + (1 - k) * counts / max_c, 0.0)
    if mode == "freq":
        length = counts.sum(axis=1, keepdims=True)
        length[length == 0] = 1.0
        return counts / length
    raise ValueError(f"mode는 {TF_MODES} 중 하나: {mode}")


def document_frequency(counts: np.ndarray) -> np.ndarray:
    """df(t): 단어 t가 한 번이라도 나온 문서 수."""
    return (counts > 0).sum(axis=0).astype(np.float64)


def compute_idf(df: np.ndarray, n_docs: int, smooth: bool = True) -> np.ndarray:
    """IDF. 로그를 씌워 '드문 단어일수록 크게, 그러나 너무 크지는 않게' 만든다.

    smooth=True는 분자·분모에 1을 더한다. 모든 문서에 한 번씩 더 나오는 가상의 문서가
    있다고 치는 것이라, df=0(학습 때 못 본 단어)이어도 0으로 나누지 않는다.
    끝의 +1은 모든 문서에 나오는 단어(idf가 0이 되는 단어)도 완전히 버리지 않기 위한 것이다.
    """
    if smooth:
        return np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    return np.log(n_docs / df) + 1.0


def normalize(x: np.ndarray, norm: str | None = "l2") -> np.ndarray:
    """행마다 길이를 1로 맞춘다. 길이가 0인 행(단어가 하나도 없는 문서)은 그대로 둔다."""
    if norm is None:
        return x
    if norm == "l2":
        length = np.sqrt((x * x).sum(axis=1, keepdims=True))
    elif norm == "l1":
        length = np.abs(x).sum(axis=1, keepdims=True)
    else:
        raise ValueError(norm)
    length[length == 0] = 1.0
    return x / length


class TfidfNumpy:
    """fit으로 어휘와 IDF를 배우고, transform으로 문서·검색어를 벡터로 바꾼다.

    sklearn 대응 관계
        tf_mode="raw"  ↔ sublinear_tf=False
        tf_mode="log"  ↔ sublinear_tf=True
        smooth_idf     ↔ smooth_idf
        norm           ↔ norm
    """

    def __init__(self, tf_mode="raw", smooth_idf=True, norm="l2", use_idf=True):
        if tf_mode not in TF_MODES:
            raise ValueError(tf_mode)
        self.tf_mode = tf_mode
        self.smooth_idf = smooth_idf
        self.norm = norm
        self.use_idf = use_idf

    def _fit_counts(self, docs):
        self.vocab_ = build_vocab(docs)
        self.terms_ = np.array(sorted(self.vocab_, key=self.vocab_.get))
        counts = count_matrix(docs, self.vocab_)  # 1단계 + 2단계
        self.df_ = document_frequency(counts)
        self.n_docs_ = len(docs)
        self.idf_ = compute_idf(self.df_, self.n_docs_, self.smooth_idf)  # 4단계
        return counts

    def fit(self, docs: list[list[str]]):
        self._fit_counts(docs)
        return self

    def _weight(self, counts):
        x = tf_weight(counts, self.tf_mode)  # 3단계
        if self.use_idf:
            x = x * self.idf_  # 5단계. (N, V) × (V,) : 열마다 같은 idf를 곱한다 (브로드캐스팅)
        return normalize(x, self.norm)  # 6단계

    def transform(self, docs: list[list[str]]) -> np.ndarray:
        return self._weight(count_matrix(docs, self.vocab_))

    def fit_transform(self, docs: list[list[str]]) -> np.ndarray:
        return self._weight(self._fit_counts(docs))

    @property
    def shape_info(self):
        return {"n_docs": self.n_docs_, "vocab_size": len(self.vocab_)}
