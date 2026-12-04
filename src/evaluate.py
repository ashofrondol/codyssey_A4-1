"""검색 품질을 숫자로 재는 도구.

정답 문서 목록이 따로 없으므로 "질의 문서와 같은 카테고리의 문서 = 관련 문서"로 본다.
질의는 색인에 들어 있지 않은 dev 세트 제목이다 (자기 자신이 1등으로 나오는 일을 막는다).

- P@k (Precision at k): 상위 k개 결과 중 관련 문서의 비율. 결과가 k개보다 적으면 모자란 칸은 틀린 것으로 센다.
- MRR (Mean Reciprocal Rank): 처음 나온 관련 문서의 순위 r에 대해 1/r의 평균. (1등이면 1, 2등이면 0.5)
- 결과 없음 비율: 검색어 단어가 색인에 하나도 없어 결과가 0개인 질의의 비율.
"""

import numpy as np


def evaluate_search(engine, query_tokens, query_labels, doc_labels, k=5, method="tfidf",
                    mrr_depth=10):
    doc_labels = np.asarray(doc_labels)
    p_at_k, rr, empty = [], [], 0
    for toks, lab in zip(query_tokens, query_labels):
        top = engine.search_indices(toks, topk=max(k, mrr_depth), method=method)
        if len(top) == 0:
            empty += 1
        rel = doc_labels[top] == lab
        p_at_k.append(rel[:k].sum() / k)
        hit = np.flatnonzero(rel[:mrr_depth])
        rr.append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
    return {
        f"P@{k}": float(np.mean(p_at_k)),
        "MRR@10": float(np.mean(rr)),
        "결과 없음 비율": empty / len(query_tokens),
    }
