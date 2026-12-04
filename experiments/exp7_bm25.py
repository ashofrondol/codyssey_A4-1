"""보너스 2. BM25 vs TF-IDF 검색 비교 → logs/07_bm25.log, figures/bm25_grid.png

- 같은 질의의 Top 5를 나란히 비교
- dev 질의 350건 정량 비교 (P@5, MRR@10)
- k1, b 값에 따른 변화
"""

import numpy as np

from src.data import get_corpus, get_queries
from src.evaluate import evaluate_search
from src.search import SearchEngine
from src.utils import FIG_DIR, Logger, setup_matplotlib

from .exp3_search import DEMO_QUERIES

QUERIES = DEMO_QUERIES + ["삼성 갤럭시 출시", "류현진 등판", "사과"]
K1_GRID = [0.5, 1.2, 1.5, 2.0]
B_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def set_bm25(engine, k1, b):
    bm = engine.bm25
    bm.k1, bm.b = k1, b
    bm.len_norm_ = k1 * (1 - b + b * bm.doc_len_ / bm.avgdl_)


def main():
    log = Logger("07_bm25.log")
    df, toks = get_corpus("okt")
    qdf, qtoks = get_queries("okt")
    eng = SearchEngine(df["id"], df["text"], toks, build_index=False)
    lab = df["label"].to_numpy()
    bm = eng.bm25
    log(f"BM25 (k1={bm.k1}, b={bm.b}), 평균 문서 길이 avgdl = {bm.avgdl_:.2f} 토큰, "
        f"문서 길이 범위 {bm.doc_len_.min():.0f} ~ {bm.doc_len_.max():.0f}")

    log("\n=== 같은 질의, TF-IDF vs BM25 Top 5 ===")
    overlaps = []
    for q in QUERIES:
        a = eng.search_indices(q, 5, "tfidf")
        b = eng.search_indices(q, 5, "bm25")
        ov = len(set(a) & set(b))
        overlaps.append(ov)
        sa, sb = eng.scores(q, "tfidf"), eng.scores(q, "bm25")
        log(f'\nQuery: "{q}"  (겹치는 문서 {ov}/5)')
        for r in range(5):
            left = f"[{sa[a[r]]:.3f}] ({lab[a[r]]}) {df['text'][a[r]][:28]}" if r < len(a) else ""
            right = f"[{sb[b[r]]:.2f}] ({lab[b[r]]}) {df['text'][b[r]][:28]}" if r < len(b) else ""
            log(f"  {r + 1}. TF-IDF {left}")
            log(f"     BM25   {right}")
    log(f"\n예시 질의 {len(QUERIES)}개의 Top 5 평균 겹침: {np.mean(overlaps):.2f}개")

    log("\n=== 정량 비교 (dev 질의 350건, 관련 = 같은 카테고리) ===")
    mt = evaluate_search(eng, qtoks, qdf["label"], df["label"], method="tfidf")
    mb = evaluate_search(eng, qtoks, qdf["label"], df["label"], method="bm25")
    log(f"{'방법':<22}{'P@5':>8}{'MRR@10':>8}")
    log(f"{'TF-IDF + 코사인':<22}{mt['P@5']:>8.4f}{mt['MRR@10']:>8.4f}")
    log(f"{'BM25 (k1=1.5, b=0.75)':<22}{mb['P@5']:>8.4f}{mb['MRR@10']:>8.4f}")

    log("\n=== k1, b에 따른 BM25 P@5 ===")
    grid = np.zeros((len(K1_GRID), len(B_GRID)))
    log("k1 \\ b " + "".join(f"{b:>8g}" for b in B_GRID))
    for i, k1 in enumerate(K1_GRID):
        for j, b in enumerate(B_GRID):
            set_bm25(eng, k1, b)
            grid[i, j] = evaluate_search(eng, qtoks, qdf["label"], df["label"], method="bm25")["P@5"]
        log(f"{k1:<7g}" + "".join(f"{v:>8.4f}" for v in grid[i]))
    bi, bj = np.unravel_index(grid.argmax(), grid.shape)
    log(f"가장 높은 값: k1={K1_GRID[bi]}, b={B_GRID[bj]} → P@5 {grid.max():.4f} "
        "(dev 질의로 고른 값이라 낙관적인 추정이다)")

    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(grid, cmap="viridis")
    ax.set_xticks(range(len(B_GRID)), [str(b) for b in B_GRID])
    ax.set_yticks(range(len(K1_GRID)), [str(k) for k in K1_GRID])
    ax.set_xlabel("b (문서 길이 보정 강도)")
    ax.set_ylabel("k1 (TF 포화 속도)")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", color="white", fontsize=9)
    ax.set_title(f"BM25 P@5 (dev 질의 350건). TF-IDF+코사인 = {mt['P@5']:.3f}")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/bm25_grid.png", dpi=130)
    log("\n[figures/bm25_grid.png 저장]")
    log.close()


if __name__ == "__main__":
    main()
