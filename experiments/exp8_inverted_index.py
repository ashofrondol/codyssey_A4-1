"""보너스 3. 역색인 vs 전체 스캔 → logs/08_inverted_index.log, figures/inverted_index_time.png

- 정확성: 역색인 점수 = 전체 스캔 점수 (같은 TF-IDF, 같은 순위)
- 시간: 문서 수 N을 늘려 가며 질의 하나당 평균 시간과 실제로 계산한 칸 수를 잰다.
    전체 스캔: 모든 문서 × 모든 어휘 칸 = N × V 번 곱셈 → O(N·V)
    역색인   : 질의 단어가 들어 있는 문서만 = Σ df(t) 번 곱셈 → O(Σ_{t∈q} df(t))
"""

import time

import numpy as np
from matplotlib.ticker import NullFormatter
from threadpoolctl import threadpool_limits

from src.data import get_corpus, get_queries
from src.search import InvertedIndex, top_k
from src.similarity import cosine_similarity, l2_norm
from src.tfidf import TfidfNumpy
from src.utils import FIG_DIR, Logger, plain_log_formatter, setup_matplotlib

POOL_PER_CLASS = 1200          # 7 × 1,200 = 8,400건 풀
SIZES = [500, 1000, 2000, 4000, 8000]
REPEAT = 5


def time_queries(fn, queries):
    """질의마다 REPEAT번 재서 가장 빠른 값을 고르고, 그 값을 질의 전체에 대해 평균 낸다 (ms).

    다른 프로그램이 CPU를 잠깐 차지해 느려진 회차는 최솟값을 고르면서 걸러진다.
    """
    per_query = []
    for q in queries:
        best = np.inf
        for _ in range(REPEAT):
            t0 = time.perf_counter()
            fn(q)
            best = min(best, time.perf_counter() - t0)
        per_query.append(best)
    return float(np.mean(per_query)) * 1000


def main():
    log = Logger("08_inverted_index.log")
    df, toks = get_corpus("okt", per_class=POOL_PER_CLASS)
    _, qtoks = get_queries("okt")
    log(f"문서 풀: KLUE YNAT train에서 카테고리마다 {POOL_PER_CLASS}건 = {len(df):,}건, 질의: dev 350건")
    log(f"시간: CPU 코어 1개, 질의마다 {REPEAT}번 재서 가장 빠른 값의 평균 (ms / 질의)")

    rows = []
    for n in SIZES:
        docs = toks[:n]
        vec = TfidfNumpy()
        X = vec.fit_transform(docs).astype(np.float32)
        norms = l2_norm(X)
        index = InvertedIndex(X)
        Q = vec.transform(qtoks).astype(np.float32)

        # 정확성: 두 방법의 점수와 Top 5가 같은지
        max_diff, same_top = 0.0, 0
        touched, mismatches = [], []
        for q in Q:
            full = cosine_similarity(q, X, norms)
            inv, t = index.score(q)
            touched.append(t)
            max_diff = max(max_diff, float(np.abs(full - inv).max()))
            a, b = top_k(full, 5), top_k(inv, 5)
            if np.array_equal(a, b):
                same_top += 1
            else:
                mismatches.append((full[a], inv[b], sorted(int(d) for d in set(a) ^ set(b)), full, inv))

        # 두 방법 모두 CPU 코어 하나로 잰다 (NumPy 행렬 곱이 여러 코어를 쓰면 공정한 비교가 아니다)
        with threadpool_limits(limits=1):
            t_full = time_queries(lambda q: cosine_similarity(q, X, norms), Q)
            t_inv = time_queries(lambda q: index.score(q), Q)
        V = X.shape[1]
        avg_post = np.mean([len(p[0]) for p in index.postings.values()])
        rows.append((n, V, n * V, float(np.mean(touched)), t_full, t_inv, max_diff, same_top, avg_post,
                     mismatches))
        del X, index

    log("\n=== 정확성 ===")
    for r in rows:
        log(f"N={r[0]:>5}: 점수 최대 차이 {r[6]:.2e}, Top 5 일치 {r[7]}/{len(qtoks)}")
        for fa, ib, diff_docs, full, inv in r[9]:
            log(f"  불일치 질의: 전체 스캔 Top5 점수 {[round(float(v), 8) for v in fa]}")
            log(f"               역색인   Top5 점수 {[round(float(v), 8) for v in ib]}")
            log(f"               서로 다른 문서 {diff_docs}의 점수: 전체 스캔 "
                f"{[float(full[d]) for d in diff_docs]}, 역색인 {[float(inv[d]) for d in diff_docs]}")
            log("               → 5등 자리에서 점수가 사실상 같은 두 문서가 float32 반올림 차이로 순서가 바뀐 것")

    log("\n=== 질의 하나당 비용 ===")
    log(f"{'N':>6}{'V':>7}{'전체 스캔 칸 수 N·V':>20}{'역색인 칸 수':>14}{'비율':>9}"
        f"{'전체 스캔 ms':>14}{'역색인 ms':>12}{'평균 목록 길이':>14}")
    for n, V, full_ops, inv_ops, tf, ti, _, _, ap, _ in rows:
        log(f"{n:>6}{V:>7}{full_ops:>20,}{inv_ops:>14,.1f}{full_ops / inv_ops:>9,.0f}"
            f"{tf:>14.3f}{ti:>12.3f}{ap:>14.2f}")
    a, b = rows[0], rows[-1]
    log(f"\nN이 {b[0] / a[0]:.0f}배 될 때: 어휘 V {b[1] / a[1]:.1f}배, 전체 스캔 칸 수 {b[2] / a[2]:.1f}배, "
        f"역색인 칸 수 {b[3] / a[3]:.1f}배")
    log(f"전체 스캔 시간 {b[4] / a[4]:.1f}배, 역색인 시간 {b[5] / a[5]:.1f}배")

    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ns = [r[0] for r in rows]
    axes[0].plot(ns, [r[2] for r in rows], "o-", label="전체 스캔 (N × V)")
    axes[0].plot(ns, [r[3] for r in rows], "s-", label="역색인 (Σ df)")
    axes[0].set_title("질의 하나당 곱셈 횟수")
    axes[1].plot(ns, [r[4] for r in rows], "o-", label="전체 스캔 (NumPy 행렬 곱)")
    axes[1].plot(ns, [r[5] for r in rows], "s-", label="역색인 (단어별 목록)")
    axes[1].set_title("질의 하나당 평균 시간 (ms)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.xaxis.set_major_formatter(plain_log_formatter())
        ax.xaxis.set_minor_formatter(NullFormatter())  # 2×10^3 같은 수식 보조 눈금 숨김
        ax.yaxis.set_major_formatter(plain_log_formatter())
        ax.set_xlabel("문서 수 N")
        ax.grid(True, which="major", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/inverted_index_time.png", dpi=130)
    log("\n[figures/inverted_index_time.png 저장]")
    log.close()


if __name__ == "__main__":
    main()
