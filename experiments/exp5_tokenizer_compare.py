"""실험 5. 형태소 분석(Okt) vs 공백 토큰화 → logs/05_tokenizer_compare.log, figures/tokenizer_compare.png

명세: 형태소 분석기 대신 공백 토큰화를 쓰면 "성능이 왜 달라지는지" 분석한다.
여기서는 두 방법을 같은 조건(같은 정제, 같은 불용어, 같은 분할, 같은 C)으로 모두 돌려 비교한다.
"""

import numpy as np

from src.classify import run_classification
from src.data import get_corpus, get_queries
from src.evaluate import evaluate_search
from src.search import SearchEngine
from src.utils import FIG_DIR, Logger, setup_matplotlib

C = 1.0  # exp4에서 교차 검증으로 고른 값


def main():
    log = Logger("05_tokenizer_compare.log")
    rows = {}
    for name in ["okt", "whitespace"]:
        df, toks = get_corpus(name)
        qdf, qtoks = get_queries(name)
        vocab = {t for d in toks for t in d}
        q_all = [t for d in qtoks for t in d]
        oov = np.mean([t not in vocab for t in q_all])
        q_no_match = np.mean([all(t not in vocab for t in d) for d in qtoks])
        res = run_classification(toks, df["label"], C=C)
        test_tokens = [t for i in res.test_idx for t in toks[i]]
        test_oov = np.mean([t not in res.vectorizer.vocab_ for t in test_tokens])
        engine = SearchEngine(df["id"], df["text"], toks, tokenizer=name, build_index=False)
        m = evaluate_search(engine, qtoks, qdf["label"], df["label"], k=5)
        rows[name] = {
            "어휘 크기": len(vocab),
            "문서당 평균 토큰": np.mean([len(d) for d in toks]),
            "Test 토큰 중 Train 어휘에 없는 비율": test_oov,
            "질의 토큰 중 색인 어휘에 없는 비율": oov,
            "질의 전체가 색인에 없는 비율": q_no_match,
            "분류 정확도": res.accuracy,
            "분류 F1(macro)": res.f1_macro,
            "검색 P@5": m["P@5"],
            "검색 MRR@10": m["MRR@10"],
        }

    log("=== 형태소 분석(Okt) vs 공백 토큰화 ===")
    log("같은 정제·불용어·분할(8:2, random_state=42)·C=1, 질의는 dev 350건")
    log(f"{'지표':<36}{'Okt':>10}{'공백':>10}")
    for k in rows["okt"]:
        a, b = rows["okt"][k], rows["whitespace"][k]
        fmt = "{:>10,.0f}" if k == "어휘 크기" else "{:>10.4f}"
        log(f"{k:<36}" + fmt.format(a) + fmt.format(b))

    # 공백 토큰화가 놓친 예: 같은 단어가 조사 때문에 다른 토큰이 되는 경우
    _, ws = get_corpus("whitespace")
    _, ok = get_corpus("okt")
    log("\n같은 제목의 두 토큰화 비교 (조사·어미가 붙어 다른 단어가 되는 예)")
    shown = 0
    for a, b in zip(ok, ws):
        if len(set(b) - set(a)) >= 3 and shown < 5:
            log(f"  Okt : {a}")
            log(f"  공백: {b}")
            shown += 1

    plt = setup_matplotlib()
    keys = ["분류 정확도", "분류 F1(macro)", "검색 P@5", "검색 MRR@10"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for off, name, lab in [(-0.2, "okt", "Okt 형태소"), (0.2, "whitespace", "공백")]:
        vals = [rows[name][k] for k in keys]
        bars = ax.bar(x + off, vals, 0.4, label=lab)
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, keys)
    ax.set_ylim(0, 1)
    ax.set_title("토큰화 방법에 따른 분류·검색 성능 (KLUE YNAT 4,900건)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/tokenizer_compare.png", dpi=130)
    log("\n[figures/tokenizer_compare.png 저장]")
    log.close()


if __name__ == "__main__":
    main()
