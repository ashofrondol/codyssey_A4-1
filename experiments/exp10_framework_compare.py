"""실험 10. 직접 만든 구현 vs 실제 라이브러리 → logs/10_framework_compare.log

같은 토큰(Okt, 4,900건)과 같은 질의(dev 350건)를 넣고 결과 차이, 메모리, 시간을 잰다.

    TF-IDF   : TfidfNumpy (밀집 행렬)        vs sklearn TfidfVectorizer (희소 CSR 행렬)
    코사인   : cosine_similarity (밀집)       vs sklearn.metrics.pairwise.cosine_similarity (희소)
    BM25     : BM25 (Lucene식 IDF)            vs rank_bm25.BM25Okapi (Okapi식 IDF)
    역색인   : InvertedIndex (dict + 반복문)  vs scipy.sparse CSC 열 꺼내기 (컴파일된 코드)

rank_bm25는 이 저장소의 의존성이 아니다. 측정할 때만 잠깐 설치해서 쓴다:
    uv run --with rank-bm25 python -m experiments.exp10_framework_compare
설치되어 있지 않으면 BM25 비교만 건너뛴다.

시간: CPU 코어 1개(threadpool_limits), 같은 일을 REPEAT번 해서 가장 빠른 값.
"""

import time
from importlib import metadata

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
from threadpoolctl import threadpool_limits

from src.data import get_corpus, get_queries
from src.search import BM25, InvertedIndex, top_k
from src.similarity import cosine_similarity, l2_norm
from src.tfidf import TfidfNumpy
from src.utils import Logger

REPEAT = 5


def best_time(fn):
    """fn()을 REPEAT번 실행해 가장 빠른 시간(초)과 마지막 결과를 돌려준다."""
    best, out = np.inf, None
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def mb(nbytes):
    return nbytes / 1e6


def csr_bytes(m):
    return m.data.nbytes + m.indices.nbytes + m.indptr.nbytes


def identity(x):
    return x


def top5_agree(A, B):
    """질의마다 Top 5 문서 번호(순서 포함)가 같은 비율."""
    return sum(np.array_equal(top_k(a, 5), top_k(b, 5)) for a, b in zip(A, B))


def main():
    log = Logger("10_framework_compare.log")
    _, docs = get_corpus("okt")
    _, queries = get_queries("okt")
    vers = {p: metadata.version(p) for p in ["numpy", "scipy", "scikit-learn"]}
    try:
        vers["rank-bm25"] = metadata.version("rank-bm25")
    except metadata.PackageNotFoundError:
        vers["rank-bm25"] = "없음 (uv run --with rank-bm25 로 실행하면 BM25도 비교)"
    log(f"입력: Okt 토큰 문서 {len(docs):,}건, dev 질의 {len(queries)}건")
    log("버전: " + ", ".join(f"{k} {v}" for k, v in vers.items()))
    log(f"시간: CPU 코어 1개, {REPEAT}번 중 가장 빠른 값\n")

    with threadpool_limits(limits=1):
        # ------------------------------------------------------------ 1. TF-IDF
        log("=== 1. TF-IDF: TfidfNumpy vs sklearn TfidfVectorizer ===")
        t_ours, ours = best_time(lambda: (lambda v: (v, v.fit_transform(docs)))(TfidfNumpy()))
        vec, X = ours
        sk = TfidfVectorizer(analyzer=identity, lowercase=False)
        t_sk, Xs = best_time(lambda: sk.fit_transform(docs))
        Xs = Xs.tocsr()
        log(f"기본값      : 직접 구현 smooth_idf=True, tf=raw, norm='l2' / sklearn 기본값도 smooth_idf=True, "
            f"sublinear_tf=False, norm='l2' (같다)")
        log(f"결과 차이   : 최대 {np.abs(X - Xs.toarray()).max():.2e}, 어휘 순서 일치 "
            f"{list(sk.get_feature_names_out()) == list(vec.terms_)}")
        log(f"저장 방식   : 직접 구현 밀집 {X.shape} float64 = {mb(X.nbytes):.1f} MB / "
            f"sklearn 희소 CSR, 0이 아닌 칸 {Xs.nnz:,}개 = {mb(csr_bytes(Xs)):.2f} MB "
            f"({X.nbytes / csr_bytes(Xs):,.0f}분의 1)")
        log(f"fit_transform 시간: 직접 구현 {t_ours * 1000:.1f} ms / sklearn {t_sk * 1000:.1f} ms "
            f"(sklearn이 {t_ours / t_sk:.1f}배 빠름)")

        # ------------------------------------------------------------ 2. 코사인 검색
        log("\n=== 2. 질의 350건 검색: 직접 구현 코사인(밀집) vs sklearn cosine_similarity(희소) ===")
        Q = vec.transform(queries)
        Qs = sk.transform(queries).tocsr()
        norms = l2_norm(X)
        t_c, ours_scores = best_time(lambda: [cosine_similarity(q, X, norms) for q in Q])
        t_s, sk_scores = best_time(lambda: sk_cosine(Qs, Xs))
        t_s1, _ = best_time(lambda: [sk_cosine(Qs[i], Xs) for i in range(Qs.shape[0])])
        diff = max(float(np.abs(a - b).max()) for a, b in zip(ours_scores, sk_scores))
        log(f"점수 최대 차이 {diff:.2e}, Top 5 일치 {top5_agree(ours_scores, sk_scores)}/{len(queries)}")
        n = len(queries)
        log(f"질의 하나당 시간: 직접 구현 {t_c / n * 1000:.3f} ms / sklearn 한 건씩 {t_s1 / n * 1000:.3f} ms / "
            f"sklearn 350건 한 번에 {t_s / n * 1000:.3f} ms")
        log("→ 직접 구현은 질의마다 4,900 × 9,623 칸을 모두 곱한다. sklearn은 희소 행렬이라 0이 아닌 칸만 곱한다.")

        # ------------------------------------------------------------ 3. 역색인
        log("\n=== 3. 역색인: 직접 구현(dict + 반복문) vs scipy.sparse CSC 열 꺼내기 ===")
        index = InvertedIndex(X)
        Xc = sparse.csc_matrix(X)

        def csc_score(q):
            cols = np.flatnonzero(q)
            return Xc[:, cols] @ q[cols]

        t_i, inv_scores = best_time(lambda: [index.score(q)[0] for q in Q])
        t_csc, csc_scores = best_time(lambda: [csc_score(q) for q in Q])
        diff = max(float(np.abs(a - b).max()) for a, b in zip(inv_scores, csc_scores))
        log(f"두 방식 점수 최대 차이 {diff:.2e}, 전체 스캔 코사인과 Top 5 일치 "
            f"{top5_agree(ours_scores, inv_scores)}/{n}")
        log(f"질의 하나당 시간: 직접 구현 역색인 {t_i / n * 1000:.3f} ms / scipy CSC {t_csc / n * 1000:.3f} ms")
        log("→ CSC(열 압축) 행렬은 '단어(열) → 그 단어가 있는 문서 번호와 값' 배열이라 구조가 역색인과 같다.")

        # ------------------------------------------------------------ 4. BM25
        log("\n=== 4. BM25: 직접 구현(Lucene식 IDF) vs rank_bm25.BM25Okapi ===")
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            log("rank_bm25가 설치되어 있지 않아 건너뛴다. uv run --with rank-bm25 python -m experiments.exp10_framework_compare")
            log.close()
            return
        ours_bm = BM25(k1=1.5, b=0.75).fit(docs)
        t_rb_fit, rb = best_time(lambda: BM25Okapi(docs, k1=1.5, b=0.75, epsilon=0.25))
        t_ob_fit, _ = best_time(lambda: BM25(k1=1.5, b=0.75).fit(docs))
        t_ob, ob_scores = best_time(lambda: [ours_bm.score(q) for q in queries])
        t_rb, rb_scores = best_time(lambda: [rb.get_scores(q) for q in queries])
        log("기본값: 직접 구현 k1=1.5, b=0.75 / rank_bm25 BM25Okapi 기본값도 k1=1.5, b=0.75, epsilon=0.25")
        log(f"점수 최대 차이 {max(float(np.abs(a - b).max()) for a, b in zip(ob_scores, rb_scores)):.3f}, "
            f"Top 5 일치 {top5_agree(ob_scores, rb_scores)}/{n}")

        # 차이의 원인 1: IDF 식. rank_bm25의 IDF를 넣어 직접 다시 계산해 본다.
        N = len(docs)
        df = (ours_bm.counts_ > 0).sum(axis=0)
        idf_lucene = np.log((N - df + 0.5) / (df + 0.5) + 1)
        idf_okapi = np.log(N - df + 0.5) - np.log(df + 0.5)
        terms = sorted(ours_bm.vocab_, key=ours_bm.vocab_.get)
        idf_rb = np.array([rb.idf[t] for t in terms])
        log(f"IDF 식: 직접 구현 ln((N - df + 0.5)/(df + 0.5) + 1), rank_bm25 ln((N - df + 0.5)/(df + 0.5))")
        log(f"  rank_bm25의 idf와 ln((N - df + 0.5)/(df + 0.5)) 최대 차이 {np.abs(idf_rb - idf_okapi).max():.2e} "
            f"(df가 N/2보다 큰 단어가 없어 epsilon 보정은 일어나지 않음, 최대 df {int(df.max())})")
        log(f"  예) '북한' df={int(df[ours_bm.vocab_['북한']])}: 직접 구현 {idf_lucene[ours_bm.vocab_['북한']]:.4f}, "
            f"rank_bm25 {idf_okapi[ours_bm.vocab_['북한']]:.4f}")

        # 차이의 원인 2: 같은 단어가 질의에 두 번 나오면 rank_bm25는 두 번 더하고, 직접 구현은 한 번만 더한다.
        dup = sum(len(q) != len(set(q)) for q in queries)
        swapped = BM25(k1=1.5, b=0.75).fit(docs)
        swapped.idf_ = idf_okapi

        def score_with_dups(m, q):
            cols = [m.vocab_[t] for t in q if t in m.vocab_]
            if not cols:
                return np.zeros(m.counts_.shape[0])
            tf = m.counts_[:, cols]
            return (tf * (m.k1 + 1) / (tf + m.len_norm_[:, None])) @ m.idf_[cols]

        re_scores = [score_with_dups(swapped, q) for q in queries]
        log(f"질의 안에 같은 단어가 두 번 이상 나오는 질의: {dup}건 (rank_bm25는 그 단어를 두 번 더한다)")
        log(f"직접 구현에 rank_bm25의 IDF와 '중복 단어도 더하기'를 넣으면: 점수 최대 차이 "
            f"{max(float(np.abs(a - b).max()) for a, b in zip(re_scores, rb_scores)):.2e}, "
            f"Top 5 일치 {top5_agree(re_scores, rb_scores)}/{n} → 나머지 식은 같다")
        log(f"색인 만들기: 직접 구현 {t_ob_fit * 1000:.1f} ms / rank_bm25 {t_rb_fit * 1000:.1f} ms")
        log(f"질의 하나당 시간: 직접 구현 {t_ob / n * 1000:.3f} ms / rank_bm25 {t_rb / n * 1000:.3f} ms "
            f"(rank_bm25는 질의 단어마다 Python으로 문서 4,900개를 돈다)")
    log.close()


if __name__ == "__main__":
    main()
