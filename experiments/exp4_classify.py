"""실험 4. TF-IDF 벡터 기반 분류 → logs/04_classify.log, figures/confusion_matrix.png

- Train/Test 8:2 (stratify, random_state=42). IDF는 Train으로만 계산.
- 규제 강도 C는 Train 안에서 5겹 교차 검증으로 고른다 (Test를 보고 고르면 성적이 부풀려진다).
- Logistic Regression (명세 기본선) + Linear SVM (참고)
- 혼동 행렬 그림, 오분류 사례 (자신 있게 틀린 순서) + 단어별 근거
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold

from src.classify import run_classification, word_contributions
from src.data import get_corpus
from src.tfidf import TfidfNumpy
from src.utils import FIG_DIR, SEED, Logger, setup_matplotlib

C_GRID = [0.1, 1.0, 10.0, 100.0]
N_CASES = 10


def cv_select_C(tokens, labels, train_idx, log):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    y = labels[train_idx]
    log(f"{'C':>6}  5겹 평균 정확도")
    best = None
    for C in C_GRID:
        accs = []
        for a, b in skf.split(train_idx, y):
            vec = TfidfNumpy()
            xa = vec.fit_transform([tokens[train_idx[i]] for i in a])
            xb = vec.transform([tokens[train_idx[i]] for i in b])
            clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(xa, y[a])
            accs.append(accuracy_score(y[b], clf.predict(xb)))
        m = float(np.mean(accs))
        log(f"{C:>6g}  {m:.4f} (±{np.std(accs):.4f})")
        if best is None or m > best[1]:
            best = (C, m)
    return best[0]


def plot_cm(res, path):
    plt = setup_matplotlib()
    cm = res.cm
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for ax, mat, title, fmt in [
        (axes[0], cm, "혼동 행렬 (개수)", "{:d}"),
        (axes[1], norm, "혼동 행렬 (행 기준 비율 = 재현율)", "{:.2f}"),
    ]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(res.labels)), res.labels, rotation=45, ha="right")
        ax.set_yticks(range(len(res.labels)), res.labels)
        ax.set_xlabel("예측 카테고리")
        ax.set_ylabel("실제 카테고리")
        ax.set_title(title)
        th = mat.max() / 2
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                        color="white" if mat[i, j] > th else "black", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Logistic Regression + TF-IDF(직접 구현), Test {cm.sum()}건, "
                 f"정확도 {res.accuracy:.3f}, F1(macro) {res.f1_macro:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    log = Logger("04_classify.log")
    df, toks = get_corpus("okt")
    labels = df["label"].to_numpy()

    from src.classify import split_indices

    tr, te = split_indices(labels)
    log(f"데이터: KLUE YNAT {len(df):,}건, 카테고리 {df['label'].nunique()}개, "
        f"Train {len(tr):,} / Test {len(te):,} (8:2, stratify, random_state={SEED})")
    log("특성: 직접 구현 TF-IDF (smooth_idf=True, raw TF, l2), IDF는 Train으로만 계산\n")
    log("=== 규제 강도 C 선택 (Train 안 5겹 교차 검증) ===")
    C = cv_select_C(toks, labels, tr, log)
    log(f"선택: C = {C:g}\n")

    res = run_classification(toks, labels, C=C)
    log("=== 분류 성능 평가 ===")
    log("모델: Logistic Regression (lbfgs, 다중 클래스 softmax)")
    log(f"데이터: Train {len(res.train_idx):,} / Test {len(res.test_idx):,}")
    log(f"TF-IDF 어휘 크기(Train 기준): {len(res.vectorizer.vocab_):,}")
    log(f"정확도: {res.accuracy:.4f}")
    log(f"F1-Score (macro): {res.f1_macro:.4f}")
    log("참고: 가장 많은 카테고리 하나만 찍으면 정확도 = 1/7 = 0.1429")
    log("\n카테고리별 지표")
    log(classification_report(res.y_test, res.y_pred, digits=4))
    log("혼동 행렬 (행 = 실제, 열 = 예측), 순서: " + ", ".join(res.labels))
    for lab, row in zip(res.labels, res.cm):
        log(f"  {lab:<6} {row.tolist()}")

    svm = run_classification(toks, labels, C=C, model="svm")
    log(f"\n(참고) Linear SVM (C={C / 10:g}): 정확도 {svm.accuracy:.4f}, F1(macro) {svm.f1_macro:.4f}")

    plot_cm(res, f"{FIG_DIR}/confusion_matrix.png")
    log("\n[figures/confusion_matrix.png 저장]")

    # --- 오분류 사례
    wrong = np.flatnonzero(res.y_test != res.y_pred)
    log(f"\n=== 오분류 케이스 분석 (전체 {len(wrong)}건 중 모델이 가장 자신 있게 틀린 {N_CASES}건) ===")
    conf = res.proba[wrong].max(axis=1)
    order = wrong[np.argsort(-conf)][:N_CASES]
    orig = df["original_category"].to_numpy()
    for n, r in enumerate(order, 1):
        doc = res.test_idx[r]
        pred, true = res.y_pred[r], res.y_test[r]
        log(f"\n[케이스 {n}] {df['id'][doc]}")
        log(f"예측: {pred} ({res.proba[r].max():.2f}) / 실제: {true} / 언론사 원래 분류: {orig[doc]}")
        log(f"문서: \"{df['text'][doc]}\"")
        log(f"토큰: {toks[doc]}")
        unseen = [t for t in toks[doc] if t not in res.vectorizer.vocab_]
        if unseen:
            log(f"Train에 없던 토큰(벡터에서 사라짐): {unseen}")
        log("예측 쪽 근거 단어: " + ", ".join(f"{w}({v:+.2f})" for w, v in word_contributions(res, r, pred)))
        log("정답 쪽 근거 단어: " + ", ".join(f"{w}({v:+.2f})" for w, v in word_contributions(res, r, true)))

    # 오분류와 '원래 분류' 불일치의 관계
    te_docs = res.test_idx
    disagree = df["label"].to_numpy()[te_docs] != orig[te_docs]
    is_wrong = res.y_test != res.y_pred
    log("\n=== 라벨 자체의 애매함 ===")
    log(f"Test 중 label ≠ 언론사 원래 분류인 문서: {disagree.sum()}건, 그중 오분류 {is_wrong[disagree].sum()}건 "
        f"({is_wrong[disagree].mean():.1%})")
    log(f"label = 원래 분류인 문서: {(~disagree).sum()}건, 그중 오분류 {is_wrong[~disagree].sum()}건 "
        f"({is_wrong[~disagree].mean():.1%})")
    pred_eq_orig = (res.y_pred == orig[te_docs]) & is_wrong
    log(f"오분류 {is_wrong.sum()}건 중 예측이 언론사 원래 분류와 같은 경우: {pred_eq_orig.sum()}건")
    log.close()


if __name__ == "__main__":
    main()
