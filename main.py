"""문서 검색 CLI (명세 안 A).

예)
    uv run python main.py --query "북한 미사일 발사" --topk 5
    uv run python main.py --query "손흥민 골" --method bm25
    uv run python main.py --query "손흥민 골" --explain          # 코사인 계산 과정도 출력
    uv run python main.py --csv my.csv --id-col id --text-col body --label-col cat --query "..."

기본 색인은 KLUE YNAT 4,900건(카테고리 7개 × 700건)이다. 처음 실행할 때 Okt 토큰화 결과를
data/cache/에 저장하므로 두 번째부터 빨라진다.
"""

import argparse
import sys

import numpy as np

from src.search import SearchEngine
from src.similarity import cosine_pair


def build_engine(args) -> tuple[SearchEngine, dict]:
    if args.csv:
        from src.data import clean_rows, load_csv, tokenize_frame

        df, _ = clean_rows(load_csv(args.csv, args.id_col, args.text_col, args.label_col))
        toks = tokenize_frame(df, args.tokenizer)
    else:
        from src.data import get_corpus

        df, toks = get_corpus(args.tokenizer)
    engine = SearchEngine(df["id"], df["text"], toks, tokenizer=args.tokenizer,
                          tf_mode=args.tf, build_index=args.index)
    return engine, dict(zip(df["id"], df["label"]))


def main():
    p = argparse.ArgumentParser(description="TF-IDF / BM25 문서 검색")
    p.add_argument("--query", required=True, help="검색어")
    p.add_argument("--topk", type=int, default=5, help="돌려줄 문서 수 (기본 5)")
    p.add_argument("--method", choices=["tfidf", "bm25"], default="tfidf")
    p.add_argument("--tokenizer", choices=["okt", "whitespace"], default="okt")
    p.add_argument("--tf", choices=["raw", "log", "double", "binary", "freq"], default="raw",
                   help="TF 계산 방식 (tfidf 방법에만 적용)")
    p.add_argument("--index", action="store_true", help="역색인으로 검색 (결과는 전체 스캔과 같다)")
    p.add_argument("--explain", action="store_true", help="1등 문서의 코사인 유사도 계산 과정 출력")
    p.add_argument("--csv", help="다른 데이터셋 CSV 경로 (지정하지 않으면 KLUE YNAT)")
    p.add_argument("--id-col", default="id")
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="label", help="라벨 열 (없으면 '-'로 표시)")
    args = p.parse_args()
    if args.topk < 1:
        p.error("--topk는 1 이상이어야 한다")
    if args.index and args.method == "bm25":
        p.error("--index는 tfidf 방법에만 쓴다 (BM25는 역색인을 쓰지 않는다)")

    try:
        engine, label_of = build_engine(args)
    except (FileNotFoundError, KeyError, ValueError) as e:
        # 데이터가 아직 없거나(git clone 직후), CSV 경로·열 이름이 틀린 경우: traceback 대신 이유만 보여 준다
        msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
        print(f"오류: {msg}", file=sys.stderr)
        sys.exit(1)
    q_tokens = engine.tokenize(args.query)
    print(f'Query: "{args.query}"  → 토큰 {q_tokens}')
    print(f"색인: {len(engine.ids):,}건, 어휘 {len(engine.vectorizer.vocab_):,}개, 방법: {args.method}")
    results = engine.search(args.query, args.topk, args.method, use_index=args.index)
    if not results:
        print("결과 없음: 검색어의 단어가 색인 어휘에 하나도 없다.")
        return
    more = f" (겹치는 단어가 있는 문서가 {len(results)}개뿐)" if len(results) < args.topk else ""
    print(f"Top {len(results)} 결과:{more}")
    for rank, (score, doc_id, snip) in enumerate(results, 1):
        print(f"{rank}. [{score:.3f}] {doc_id} ({label_of[doc_id]}) \"{snip}\"")

    if args.explain and args.method == "tfidf":
        qv = engine.query_vector(args.query)
        i = engine.ids.index(results[0][1])
        dv = engine.doc_matrix[i]
        r = cosine_pair(qv, dv)
        common = np.flatnonzero((qv != 0) & (dv != 0))
        terms = engine.vectorizer.terms_
        print("\n=== 코사인 유사도 계산 (1등 문서) ===")
        for j in common:
            print(f"  '{terms[j]}': Query {qv[j]:.4f} × 문서 {dv[j]:.4f} = {qv[j] * dv[j]:.4f}")
        print(f"  코사인 = {r['dot']:.4f} / ({r['norm_a']:.4f} × {r['norm_b']:.4f}) = {r['cosine']:.4f}")


if __name__ == "__main__":
    main()
