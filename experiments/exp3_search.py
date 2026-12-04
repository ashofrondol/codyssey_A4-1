"""실험 3. 코사인 유사도 검색 → logs/03_search.log

- 코사인 유사도 계산 과정 (숫자를 넣은 식)
- 예시 질의 Top 5 (점수, 문서 ID, 스니펫, 실제 카테고리)
- 검색 품질 평가: dev 질의 350건, P@5, MRR@10
- "사과" 검색: 동음이의어 문제
- BoW 한계: 어순, 동음이의어, 동의어(표기만 다른 말)
"""

from collections import Counter

import numpy as np

from src.data import get_corpus, get_queries
from src.evaluate import evaluate_search
from src.preprocess import tokenize_okt
from src.search import SearchEngine
from src.similarity import cosine_pair
from src.utils import Logger

DEMO_QUERIES = [
    "북한 미사일 발사",
    "인공지능 반도체 개발",
    "손흥민 골",
    "금리 인상 주식 시장",
    "태풍 피해",
    "트럼프 대통령 무역 협상",
]


def show_vector(engine, vec, k=6):
    nz = np.flatnonzero(vec)
    nz = nz[np.argsort(-vec[nz])][:k]
    return ", ".join(f"{engine.vectorizer.terms_[j]}={vec[j]:.3f}" for j in nz)


def main():
    log = Logger("03_search.log")
    df, toks = get_corpus("okt")
    engine = SearchEngine(df["id"], df["text"], toks, tokenizer="okt")
    label_of = dict(zip(df["id"], df["label"]))
    V = engine.doc_matrix.shape[1]
    log(f"색인: KLUE YNAT {len(df):,}건, 어휘 {V:,}개, TF-IDF(smooth_idf=True, raw TF, l2)")

    # --- 1. 코사인 유사도 계산 예시
    q = "북한 미사일 발사"
    qv = engine.query_vector(q)
    best = engine.search_indices(q, 1)[0]
    dv = engine.doc_matrix[best]
    r = cosine_pair(qv, dv)
    log("\n=== 코사인 유사도 계산 예시 ===")
    log(f'Query: "{q}" → 토큰 {tokenize_okt(q)}')
    log(f"Query 벡터 ({V}차원 중 0이 아닌 칸): {show_vector(engine, qv)}")
    log(f'문서: "{df["text"][best]}" → 토큰 {toks[best]}')
    log(f"문서 벡터 (0이 아닌 칸): {show_vector(engine, dv, 10)}")
    common = np.flatnonzero((qv != 0) & (dv != 0))
    terms = " + ".join(f"{qv[j]:.3f}×{dv[j]:.3f}" for j in common)
    log(f"내적 Query·문서 = 겹치는 단어 칸끼리 곱해 더함 = {terms} = {r['dot']:.4f}")
    log(f"코사인 유사도 = (Query · 문서) / (||Query|| × ||문서||)")
    log(f"            = {r['dot']:.4f} / ({r['norm_a']:.4f} × {r['norm_b']:.4f}) = {r['cosine']:.4f}")
    log("(두 벡터 모두 L2 정규화되어 길이가 1이므로 코사인 = 내적)")

    # --- 2. 예시 질의
    log("\n=== 검색 결과 (TF-IDF + 코사인, Top 5) ===")
    for q in DEMO_QUERIES:
        log(f'\nQuery: "{q}"  토큰: {tokenize_okt(q)}')
        for rank, (s, did, snip) in enumerate(engine.search(q, 5), 1):
            log(f"{rank}. [{s:.3f}] {did} ({label_of[did]}) \"{snip}\"")

    # --- 3. 정량 평가
    qdf, qtoks = get_queries("okt")
    log("\n=== 검색 품질 평가 (dev 질의 350건, 관련 문서 = 같은 카테고리) ===")
    m = evaluate_search(engine, qtoks, qdf["label"], df["label"], k=5)
    for k, v in m.items():
        log(f"{k}: {v:.3f}")
    log("참고: 무작위로 5개를 고르면 P@5 기댓값 = 1/7 = 0.143")

    # --- 4. 사과
    log("\n=== '사과' 검색: 동음이의어 ===")
    for rank, (s, did, snip) in enumerate(engine.search("사과", 10), 1):
        log(f"{rank}. [{s:.3f}] ({label_of[did]}) \"{snip}\"")
    has = [i for i, t in enumerate(toks) if "사과" in t]
    log(f"'사과' 토큰이 있는 문서 {len(has)}건의 카테고리: {dict(Counter(df['label'][i] for i in has))}")
    apple = [i for i, t in enumerate(toks) if "애플" in t]
    log(f"(참고) 회사 '애플' 토큰이 있는 문서 {len(apple)}건: 이 말뭉치에서 '사과'로 애플을 가리킨 제목은 없다")

    # --- 5. BoW 한계
    log("\n=== BoW 한계 분석 ===")
    def cos(a, b):
        va, vb = engine.vectorizer.transform([tokenize_okt(a), tokenize_okt(b)])
        return cosine_pair(va, vb)["cosine"]

    log("[문제 1: 어순 무시]")
    a, b = "고양이가 쥐를 잡았다", "쥐가 고양이를 잡았다"
    log(f'"{a}" → {tokenize_okt(a)}')
    log(f'"{b}" → {tokenize_okt(b)}')
    log(f"→ 토큰 묶음이 같아 TF-IDF 벡터가 같다. 코사인 = {cos(a, b):.3f} (뜻은 정반대)")
    a, b = "한국이 일본을 이겼다", "일본이 한국을 이겼다"
    log(f'"{a}" vs "{b}" → 코사인 = {cos(a, b):.3f} (실제 뉴스 단어로도 같은 문제)')
    log("\n[문제 2: 동음이의어]")
    for t in ["배가 고프다", "배를 타다", "배 과수원"]:
        log(f'"{t}" → {tokenize_okt(t)}')
    log(f'"배가 고프다" vs "배를 타다" 코사인 = {cos("배가 고프다", "배를 타다"):.3f} '
        "(겹치는 단어는 '배'뿐인데 뜻이 다르다)")
    log("\n[문제 3: 동의어·다른 표기]")
    a, b = "휴대폰 신제품 공개", "스마트폰 새 모델 발표"
    log(f'"{a}" vs "{b}" 코사인 = {cos(a, b):.3f} (같은 뜻이지만 겹치는 단어가 없다)')
    hits = engine.search("휴대폰", 5)
    log(f"'휴대폰' 검색 결과 {len(hits)}건, '스마트폰' 검색 결과 {len(engine.search('스마트폰', 1000))}건 "
        "— 같은 대상을 다른 말로 쓴 문서는 찾지 못한다")
    log.close()


if __name__ == "__main__":
    main()
