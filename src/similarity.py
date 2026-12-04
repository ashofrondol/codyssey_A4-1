"""코사인 유사도를 NumPy 벡터 연산으로 직접 계산한다 (라이브러리 함수 사용 안 함).

    cos(q, d) = (q · d) / (‖q‖ × ‖d‖)
              = Σ q_j d_j / ( sqrt(Σ q_j²) × sqrt(Σ d_j²) )
"""

import numpy as np


def l2_norm(x: np.ndarray) -> np.ndarray:
    """벡터(또는 행렬의 각 행)의 길이 ‖x‖ = sqrt(Σ x_j²)."""
    return np.sqrt((x * x).sum(axis=-1))


def cosine_similarity(query: np.ndarray, docs: np.ndarray, doc_norms: np.ndarray | None = None) -> np.ndarray:
    """검색어 벡터 하나(V,)와 문서 행렬(N, V) 사이의 코사인 유사도 (N,).

    doc_norms: 문서 길이 ‖d‖를 미리 계산해 두었으면 넘긴다 (질의마다 다시 계산하지 않게).
    길이가 0인 벡터(겹치는 단어가 하나도 없음)와의 유사도는 0으로 둔다.
    """
    if doc_norms is None:
        doc_norms = l2_norm(docs)
    dots = docs @ query                       # (N,) 각 문서와의 내적
    denom = doc_norms * l2_norm(query)        # (N,) 길이의 곱
    out = np.zeros_like(dots)
    nz = denom > 0
    out[nz] = dots[nz] / denom[nz]
    return out


def cosine_pair(a: np.ndarray, b: np.ndarray) -> dict:
    """벡터 두 개의 코사인 유사도를 계산 과정(내적, 길이)과 함께 돌려준다. 설명용."""
    dot = float(a @ b)
    na, nb = float(l2_norm(a)), float(l2_norm(b))
    cos = dot / (na * nb) if na > 0 and nb > 0 else 0.0
    return {"dot": dot, "norm_a": na, "norm_b": nb, "cosine": cos}
