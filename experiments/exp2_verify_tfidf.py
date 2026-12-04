"""실험 2. NumPy TF-IDF 직접 구현 vs sklearn TfidfVectorizer 검증 → logs/02_verify_tfidf.log

- 숫자 예시: 문서 3개짜리 작은 말뭉치로 TF → DF → IDF → TF-IDF → L2 정규화 과정을 출력
- 본 검증: YNAT 4,900건, 기본 설정(smooth_idf=True, sublinear_tf=False, norm='l2')
- 추가 검증: smooth_idf × sublinear_tf × norm 8가지 조합 모두
"""

import itertools

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data import get_corpus
from src.tfidf import TfidfNumpy, build_vocab, compute_idf, count_matrix, document_frequency, normalize
from src.utils import Logger

TOL = 1e-6


def identity(tokens):
    """sklearn에 이미 토큰화한 리스트를 그대로 넘기기 위한 analyzer."""
    return tokens


def sklearn_tfidf(docs, smooth_idf, sublinear_tf, norm):
    vec = TfidfVectorizer(analyzer=identity, lowercase=False, smooth_idf=smooth_idf,
                          sublinear_tf=sublinear_tf, norm=norm, use_idf=True)
    x = vec.fit_transform(docs)
    return vec, x.toarray()


def compare(docs, smooth_idf, sublinear_tf, norm):
    ours = TfidfNumpy(tf_mode="log" if sublinear_tf else "raw", smooth_idf=smooth_idf, norm=norm)
    x_ours = ours.fit_transform(docs)
    vec, x_sk = sklearn_tfidf(docs, smooth_idf, sublinear_tf, norm)
    same_vocab = list(vec.get_feature_names_out()) == list(ours.terms_)
    err = np.abs(x_ours - x_sk)
    idf_err = float(np.abs(ours.idf_ - vec.idf_).max())
    return x_ours.shape, same_vocab, float(err.max()), float(err.mean()), idf_err


def toy_example(log):
    log("=== 숫자 예시: 문서 3개 ===")
    docs = [["축구", "경기", "골", "골"], ["축구", "감독"], ["주식", "경기", "하락"]]
    for i, d in enumerate(docs):
        log(f"문서{i}: {d}")
    vocab = build_vocab(docs)
    terms = sorted(vocab, key=vocab.get)
    counts = count_matrix(docs, vocab)
    log(f"\n어휘(열 순서): {terms}")
    log("TF(횟수) 행렬, shape = (문서 수 3, 어휘 크기 %d)" % len(terms))
    for i, row in enumerate(counts):
        log(f"  문서{i}: {row.astype(int).tolist()}")
    df = document_frequency(counts)
    log(f"DF(나온 문서 수): {df.astype(int).tolist()}")
    idf = compute_idf(df, len(docs), smooth=True)
    log("IDF = ln((1+N)/(1+df)) + 1, N=3")
    for t, d, v in zip(terms, df, idf):
        log(f"  {t}: ln(4/{1 + int(d)}) + 1 = {v:.4f}")
    x = counts * idf
    log("TF×IDF")
    for i, row in enumerate(x):
        log(f"  문서{i}: {np.round(row, 4).tolist()}")
    xn = normalize(x, "l2")
    log("L2 정규화 (행마다 길이 1)")
    for i, row in enumerate(xn):
        log(f"  문서{i}: {np.round(row, 4).tolist()}  길이={np.linalg.norm(row):.4f}")
    _, x_sk = sklearn_tfidf(docs, True, False, "l2")
    log(f"sklearn과 최대 오차: {np.abs(xn - x_sk).max():.2e}\n")


def main():
    log = Logger("02_verify_tfidf.log")
    toy_example(log)

    df, docs = get_corpus("okt")
    shape, same_vocab, emax, emean, idf_err = compare(docs, smooth_idf=True, sublinear_tf=False, norm="l2")
    log("=== TF-IDF 구현 검증 결과 ===")
    log(f"데이터: KLUE YNAT {len(docs):,}건, Okt 토큰화")
    log(f"TF-IDF 행렬 shape: {shape}  (문서 수, 어휘 크기)")
    log("[검증] 직접 구현 vs Scikit-learn")
    log(" - sklearn 설정: TfidfVectorizer(analyzer=identity, lowercase=False, "
        "smooth_idf=True, sublinear_tf=False, norm='l2', use_idf=True)")
    log(f" - 어휘(열 순서) 일치: {same_vocab}")
    log(f" - IDF 최대 오차: {idf_err:.2e}")
    log(f" - 최대 오차: {emax:.2e}")
    log(f" - 평균 오차: {emean:.2e}")
    log(f" - 결과: {'PASS' if emax <= TOL and same_vocab else 'FAIL'} (허용 오차 {TOL:g} 이내)")

    log("\n=== 설정 조합별 검증 (8가지) ===")
    log(f"{'smooth_idf':<11}{'sublinear_tf':<13}{'norm':<6}{'최대 오차':>12}{'평균 오차':>12}  결과")
    all_pass = True
    for smooth, sub, norm in itertools.product([True, False], [False, True], ["l2", None]):
        _, same, emax, emean, _ = compare(docs, smooth, sub, norm)
        ok = emax <= TOL and same
        all_pass &= ok
        log(f"{str(smooth):<11}{str(sub):<13}{str(norm):<6}{emax:>12.2e}{emean:>12.2e}  {'PASS' if ok else 'FAIL'}")
    log(f"\n전체 {'PASS' if all_pass else 'FAIL'}")
    log.close()


if __name__ == "__main__":
    main()
