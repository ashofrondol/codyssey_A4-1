"""거리·유사도 비교: 왜 검색에 코사인 유사도를 쓰나 → logs/12_distance_compare.log

같은 TF-IDF 벡터, 같은 dev 질의 350건으로 "무엇으로 가깝다고 볼까"만 바꿔 검색 품질을 잰다.
- 코사인 유사도 (이 저장소 기본, L2 정규화 후 내적)
- 내적 (정규화 안 함): 길이가 긴 벡터(단어가 많고 드문 단어가 많은 문서)가 유리하다
- 유클리드 거리 (정규화 안 함): 길이가 짧은 벡터가 유리하다. 질의와 겹치는 단어가 없어도 짧으면 가깝다
- 유클리드 거리 (L2 정규화 후): 거리² = 2 - 2 × 코사인이라 코사인과 같은 순위
- 맨해튼 거리 (정규화 안 함): 칸마다 차이의 절댓값 합
- 자카드 유사도 (토큰 집합): 겹친 단어 수 / 합친 단어 수. IDF가 없다
- 코사인 유사도 (IDF 없이 단어 수만): IDF의 몫을 보기 위해
- BM25 (보너스 2와 같은 설정)
분류에서도 같은 질문을 한다: 가장 가까운 문서 5개의 다수결(k-NN)로 주제를 맞히면 거리마다 정확도가 어떻게 다른가.
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from src.classify import split_indices
from src.data import get_corpus, get_queries
from src.search import SearchEngine
from src.tfidf import TfidfNumpy
from src.utils import Logger

K = 5


def rank(scores: np.ndarray, k: int) -> np.ndarray:
    """점수가 큰 순서로 k개 (같으면 문서 번호가 작은 쪽). 거리는 음수로 바꿔 넣는다."""
    return np.lexsort((np.arange(len(scores)), -scores))[:k]


def main():
    log = Logger("12_distance_compare.log")
    df, toks = get_corpus("okt")
    qdf, qtoks = get_queries("okt")
    lab = df["label"].to_numpy()
    qlab = qdf["label"].to_numpy()
    doc_len = np.array([len(t) for t in toks])

    raw = TfidfNumpy(norm=None)
    X = raw.fit_transform(toks)                      # TF-IDF, 길이 맞추지 않음
    Q = raw.transform(qtoks)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    cnt = TfidfNumpy(norm="l2", use_idf=False)
    C = cnt.fit_transform(toks)
    QC = cnt.transform(qtoks)
    sets = [set(t) for t in toks]
    df_count = {}
    for d in sets:
        for w in d:
            df_count[w] = df_count.get(w, 0) + 1
    eng = SearchEngine(df["id"], df["text"], toks, build_index=False)
    xlen = np.linalg.norm(X, axis=1)
    xsq, xl1 = xlen ** 2, X.sum(axis=1)  # 값이 모두 0 이상이라 L1 길이 = 합

    log(f"문서 {len(toks):,}건, 어휘 {X.shape[1]:,}개, dev 질의 {len(qtoks)}건 (같은 카테고리 = 관련 문서)")
    log(f"문서 토큰 수: 평균 {doc_len.mean():.2f}, 최소 {doc_len.min()}, 최대 {doc_len.max()}")
    log(f"정규화 전 TF-IDF 벡터 길이: 평균 {xlen.mean():.2f}, 최소 {xlen.min():.2f}, 최대 {xlen.max():.2f}")

    def search(name, q_i, qt):
        q, qn, qc = Q[q_i], Qn[q_i], QC[q_i]
        if name == "코사인 유사도 (기본)":
            s = Xn @ qn
        elif name == "내적 (정규화 안 함)":
            s = X @ q
        elif name == "유클리드 거리 (정규화 안 함)":
            # ‖x − q‖² = ‖x‖² + ‖q‖² − 2 x·q (9,623칸 빼기를 문서마다 하지 않으려고 펼친 식)
            s = -np.sqrt(np.maximum(xsq + q @ q - 2 * (X @ q), 0))
        elif name == "유클리드 거리 (L2 정규화 후)":
            s = -np.sqrt(np.maximum(2 - 2 * (Xn @ qn), 0))
        elif name == "맨해튼 거리 (정규화 안 함)":
            # 질의에 없는 칸은 |x − 0| = x라서, 질의가 가진 칸만 따로 고쳐 계산한다
            nz = np.flatnonzero(q)
            sub = X[:, nz]
            s = -(xl1 + q.sum() - (sub + q[nz] - np.abs(sub - q[nz])).sum(axis=1))
        elif name == "자카드 유사도 (토큰 집합)":
            qs = set(qt)
            s = np.array([len(qs & d) / len(qs | d) if (qs | d) else 0.0 for d in sets])
        elif name == "코사인 유사도 (IDF 없이 단어 수만)":
            s = C @ qc
        elif name == "BM25":
            s = eng.scores(qt, "bm25")
        return s

    names = ["코사인 유사도 (기본)", "내적 (정규화 안 함)", "유클리드 거리 (정규화 안 함)", "유클리드 거리 (L2 정규화 후)",
             "맨해튼 거리 (정규화 안 함)", "자카드 유사도 (토큰 집합)", "코사인 유사도 (IDF 없이 단어 수만)", "BM25"]
    log("\n=== 1. 검색: 무엇으로 가깝다고 볼까 (dev 질의 350건, 상위 5개) ===")
    log("방법 | P@5 | MRR@10 | 상위 5개 문서의 평균 토큰 수 | 상위 5개 중 질의와 겹치는 단어가 0개인 문서 비율 | 겹친 단어의 평균 df | 코사인 순위와 같은 질의")
    tops = {}
    for name in names:
        p5, rr, ln, zero, top_all, sdf = [], [], [], [], [], []
        for i, qt in enumerate(qtoks):
            s = search(name, i, qt)
            top = rank(s, 10)
            rel = lab[top] == qlab[i]
            p5.append(rel[:K].mean())
            hit = np.flatnonzero(rel)
            rr.append(1 / (hit[0] + 1) if len(hit) else 0.0)
            ln.append(doc_len[top[:K]].mean())
            qs = set(qt)
            zero.append(np.mean([len(qs & sets[j]) == 0 for j in top[:K]]))
            sdf += [df_count[w] for j in top[:K] for w in qs & sets[j]]
            top_all.append(tuple(top[:K]))
        tops[name] = top_all
        same = np.mean([a == b for a, b in zip(top_all, tops[names[0]])])
        log(f"{name} | {np.mean(p5):.3f} | {np.mean(rr):.3f} | {np.mean(ln):.2f} | {np.mean(zero) * 100:.1f}% | {np.mean(sdf):.1f} | {same * 100:.1f}%")
    log(f"(참고: 무작위로 고르면 P@5 = 1/7 = {1 / 7:.3f})")

    log("\n=== 2. 예시 질의 하나: 유클리드(정규화 안 함)가 짧은 문서를 고르는 모습 ===")
    qi = next(i for i, t in enumerate(qtoks) if len(t) >= 6)
    log(f"질의: \"{qdf['text'].iloc[qi]}\" → {qtoks[qi]} ({qlab[qi]})")
    for name in ["코사인 유사도 (기본)", "유클리드 거리 (정규화 안 함)", "내적 (정규화 안 함)"]:
        s = search(name, qi, qtoks[qi])
        log(f"  [{name}]")
        for j in rank(s, 3):
            log(f"    {s[j]:+.3f}  ({lab[j]}) 토큰 {len(toks[j])}개, 겹친 단어 {sorted(set(qtoks[qi]) & sets[j])}  \"{df['text'].iloc[j]}\"")

    log("\n=== 3. 분류: 가장 가까운 5개 문서의 다수결 (k-NN, Train 3,920 / Test 980, random_state 42) ===")
    tr, te = split_indices(lab)
    v = TfidfNumpy(norm=None)
    Xtr, Xte = v.fit_transform([toks[i] for i in tr]), v.transform([toks[i] for i in te])
    nrm = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    for name, A, B, metric in [("코사인 거리 (1 - 코사인)", Xtr, Xte, "cosine"),
                               ("유클리드 거리 (정규화 안 함)", Xtr, Xte, "euclidean"),
                               ("유클리드 거리 (L2 정규화 후)", nrm(Xtr), nrm(Xte), "euclidean"),
                               ("맨해튼 거리 (정규화 안 함)", Xtr, Xte, "manhattan")]:
        knn = KNeighborsClassifier(n_neighbors=K, metric=metric, algorithm="brute").fit(A, lab[tr])
        acc = (knn.predict(B) == lab[te]).mean()
        log(f"{name} | 정확도 {acc:.4f}")
    log("(참고: 로지스틱 회귀 정확도 0.7765, logs/04_classify.log)")

    log("\n=== 4. 정규화한 벡터에서 유클리드 거리² = 2 - 2 × 코사인 확인 ===")
    j = int(np.argsort(Xn[1:] @ Xn[0])[-1]) + 1  # 문서0과 코사인이 가장 큰 문서
    a, b = Xn[0], Xn[j]
    log(f"문서0·문서{j}: 코사인 {a @ b:.6f}, 2 - 2 × 코사인 = {2 - 2 * (a @ b):.6f}, 유클리드² = {np.sum((a - b) ** 2):.6f}")
    log.close()


if __name__ == "__main__":
    main()
