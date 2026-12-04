"""보너스 1. TF 변형 비교 → logs/06_tf_variants.log, figures/tf_variants.png

raw / log / double(K=0.5) / binary / freq 다섯 가지 TF로 같은 분류·검색 실험을 돌린다.
"""

import numpy as np

from src.classify import run_classification
from src.data import get_corpus, get_queries
from src.evaluate import evaluate_search
from src.search import SearchEngine
from src.tfidf import TF_MODES, build_vocab, count_matrix, tf_weight
from src.utils import FIG_DIR, Logger, setup_matplotlib

C = 1.0
DESC = {
    "raw": "count",
    "log": "1 + ln(count)",
    "double": "0.5 + 0.5 × count / max",
    "binary": "1 (나오면)",
    "freq": "count / 문서 길이",
}


def main():
    log = Logger("06_tf_variants.log")
    df, toks = get_corpus("okt")
    qdf, qtoks = get_queries("okt")

    counts = count_matrix(toks, build_vocab(toks))
    nz = counts[counts > 0]
    log("=== 말뭉치의 TF 분포 (TF 변형이 얼마나 차이를 낼 수 있는지) ===")
    for c in [1, 2, 3]:
        log(f"count = {c}{'' if c < 3 else ' 이상'}인 칸 비율: "
            f"{(nz == c).mean() if c < 3 else (nz >= 3).mean():.2%}")
    log(f"한 문서 안에서 같은 단어가 2번 이상 나오는 문서 비율: {(counts.max(axis=1) >= 2).mean():.2%}")
    del counts

    log("\n숫자 예시: 문서 ['5g','5g','가입자'] 의 TF")
    ex = np.array([[2.0, 1.0]])
    for mode in TF_MODES:
        log(f"  {mode:<7} ({DESC[mode]}): 5g = {tf_weight(ex, mode)[0, 0]:.3f}, 가입자 = {tf_weight(ex, mode)[0, 1]:.3f}")

    log("\n=== TF 변형별 성능 (IDF: smooth, 정규화: l2, C=1) ===")
    log(f"{'TF':<8}{'식':<26}{'정확도':>8}{'F1':>8}{'P@5':>8}{'MRR@10':>8}")
    rows = {}
    for mode in TF_MODES:
        res = run_classification(toks, df["label"], tf_mode=mode, C=C)
        eng = SearchEngine(df["id"], df["text"], toks, tf_mode=mode, build_index=False)
        m = evaluate_search(eng, qtoks, qdf["label"], df["label"], k=5)
        rows[mode] = (res.accuracy, res.f1_macro, m["P@5"], m["MRR@10"])
        log(f"{mode:<8}{DESC[mode]:<26}" + "".join(f"{v:>8.4f}" for v in rows[mode]))

    accs = [r[0] for r in rows.values()]
    p5s = [r[2] for r in rows.values()]
    log(f"\n정확도 범위: {min(accs):.4f} ~ {max(accs):.4f} (차이 {max(accs) - min(accs):.4f}, "
        f"Test 980건 기준 {round((max(accs) - min(accs)) * 980)}건)")
    log(f"P@5 범위: {min(p5s):.4f} ~ {max(p5s):.4f} (차이 {max(p5s) - min(p5s):.4f})")

    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(TF_MODES))
    for k, (name, off) in enumerate([("분류 정확도", -0.3), ("분류 F1", -0.1), ("검색 P@5", 0.1), ("검색 MRR@10", 0.3)]):
        vals = [rows[m][k] for m in TF_MODES]
        ax.bar(x + off, vals, 0.2, label=name)
    ax.set_xticks(x, [f"{m}\n{DESC[m]}" for m in TF_MODES], fontsize=8)
    ax.set_ylim(0.4, 0.85)
    ax.set_title("TF 계산 방식에 따른 성능 (세로축은 0.4부터)")
    ax.legend(ncol=4, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/tf_variants.png", dpi=130)
    log("\n[figures/tf_variants.png 저장]")
    log.close()


if __name__ == "__main__":
    main()
