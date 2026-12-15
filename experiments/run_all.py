"""모든 실험을 순서대로 실행한다: uv run python -m experiments.run_all

결과: logs/01~09_*.log, logs/12_distance_compare.log, logs/13_svm_vs_logreg.log, figures/*.png (exp11은 계보 그림 figures/text_lineage.png만 그린다). (exp10 라이브러리 비교는 README 2.9절의 명령으로 따로 실행) 전체 약 8~11분 (컴퓨터에 따라 다르고, Okt 토큰화 캐시가 있으면 조금 빠르다).
"""

import importlib
import time

STEPS = [
    "exp1_preprocess",
    "exp2_verify_tfidf",
    "exp3_search",
    "exp4_classify",
    "exp5_tokenizer_compare",
    "exp6_tf_variants",
    "exp7_bm25",
    "exp8_inverted_index",
    "exp9_architecture",
    "exp11_lineage",
    "exp12_distance_compare",
    "exp13_svm_vs_logreg",
]

if __name__ == "__main__":
    for name in STEPS:
        t0 = time.time()
        print(f"\n########## {name} ##########", flush=True)
        importlib.import_module(f"experiments.{name}").main()
        print(f"[{name}: {time.time() - t0:.0f}초]", flush=True)
