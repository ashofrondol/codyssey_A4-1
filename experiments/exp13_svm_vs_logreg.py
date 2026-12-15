"""로지스틱 회귀 vs 선형 SVM을 같은 조건에서 비교 → logs/13_svm_vs_logreg.log

exp4는 선형 SVM을 "참고"로 한 번만 돌렸다(C를 로지스틱 회귀의 C ÷ 10으로 정해, 따로 고르지 않음).
여기서는 두 모델에 똑같은 기회를 준다.

1. 같은 5겹(Train 안)으로 두 모델 각자의 C를 고른다. 겹마다 IDF를 그 겹의 학습 부분으로만 다시 계산한다.
2. 고른 C로 같은 Train 3,920건에서 학습해 같은 Test 980건에서 정확도, F1(macro), 카테고리별 F1, 학습·예측 시간을 잰다.
3. 두 모델이 같은 문서를 맞히고 틀렸는지 표로 나누고, 차이가 우연인지 McNemar 정확 검정과 부트스트랩으로 본다.
4. 두 모델이 배운 단어 가중치가 얼마나 닮았는지 본다.
5. 두 벌점(로그 손실, 힌지 손실)을 같은 점수 z에서 계산해 차이를 숫자로 보여 준다.
"""

import time

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from src.classify import split_indices
from src.data import get_corpus
from src.tfidf import TfidfNumpy
from src.utils import SEED, Logger

C_GRID = {"로지스틱 회귀": [0.01, 0.1, 1, 10, 100], "선형 SVM": [0.001, 0.01, 0.1, 1, 10]}
N_BOOT = 2000


def make(name, C):
    if name == "로지스틱 회귀":
        return LogisticRegression(C=C, max_iter=2000, random_state=SEED)
    return LinearSVC(C=C, random_state=SEED)


def main():
    log = Logger("13_svm_vs_logreg.log")
    df, toks = get_corpus("okt")
    labels = df["label"].to_numpy()
    tr, te = split_indices(labels)
    y_tr, y_te = labels[tr], labels[te]
    log(f"데이터: Train {len(tr):,} / Test {len(te):,} (exp4와 같은 분할, random_state={SEED})")
    log("특성: 직접 구현 TF-IDF (smooth_idf=True, raw TF, l2). 겹마다 IDF를 그 겹의 학습 부분으로만 계산")
    log("로지스틱 회귀: lbfgs, 7개 카테고리를 softmax 하나로 / 선형 SVM: LinearSVC(liblinear), 카테고리마다 '이것 vs 나머지' 7개")

    # --- 1. 같은 5겹으로 각자 C 고르기
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = []
    for a, b in skf.split(tr, y_tr):
        vec = TfidfNumpy()
        xa = vec.fit_transform([toks[tr[i]] for i in a])
        xb = vec.transform([toks[tr[i]] for i in b])
        folds.append((xa, y_tr[a], xb, y_tr[b]))
    log("\n=== 1. 규제 강도 C 고르기 (같은 5겹, Train 안) ===")
    best = {}
    for name, grid in C_GRID.items():
        log(f"[{name}]  C | 5겹 평균 정확도 (± 표준편차) | 겹당 학습 시간")
        for C in grid:
            accs, secs = [], []
            for xa, ya, xb, yb in folds:
                t0 = time.perf_counter()
                clf = make(name, C).fit(xa, ya)
                secs.append(time.perf_counter() - t0)
                accs.append(accuracy_score(yb, clf.predict(xb)))
            m = float(np.mean(accs))
            log(f"  {C:>6g} | {m:.4f} (±{np.std(accs):.4f}) | {np.mean(secs):.2f}초")
            if name not in best or m > best[name][1]:
                best[name] = (C, m)
        log(f"  → 선택 C = {best[name][0]:g}")
    log("(C가 클수록 규제가 약하다. 두 모델은 벌점의 모양이 달라 같은 C라도 뜻이 다르므로 각자 고른다)")

    # --- 2. Test 비교
    vec = TfidfNumpy()
    X_tr = vec.fit_transform([toks[i] for i in tr])
    X_te = vec.transform([toks[i] for i in te])
    log("\n=== 2. Test 980건 비교 (각자 고른 C) ===")
    log("모델 | C | 정확도 | F1(macro) | 학습 시간 | 980건 예측 시간")
    models, preds = {}, {}
    for name in C_GRID:
        C = best[name][0]
        t0 = time.perf_counter()
        clf = make(name, C).fit(X_tr, y_tr)
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = clf.predict(X_te)
        t_pred = time.perf_counter() - t0
        models[name], preds[name] = clf, p
        log(f"{name} | {C:g} | {accuracy_score(y_te, p):.4f} | {f1_score(y_te, p, average='macro'):.4f} | "
            f"{t_fit:.2f}초 | {t_pred * 1000:.1f}ms")
    old = make("선형 SVM", 0.1).fit(X_tr, y_tr).predict(X_te)
    log(f"(참고: exp4에서 쓴 선형 SVM C=0.1은 정확도 {accuracy_score(y_te, old):.4f})")

    classes = list(models["로지스틱 회귀"].classes_)
    log("\n카테고리별 F1 | 로지스틱 회귀 | 선형 SVM | 차이(SVM − 로지스틱)")
    f_lr = f1_score(y_te, preds["로지스틱 회귀"], average=None, labels=classes)
    f_sv = f1_score(y_te, preds["선형 SVM"], average=None, labels=classes)
    for c, a, b in zip(classes, f_lr, f_sv):
        log(f"  {c:<6} | {a:.4f} | {b:.4f} | {b - a:+.4f}")

    # --- 3. 같은 문서를 맞혔나, 차이는 우연인가
    ok_lr = preds["로지스틱 회귀"] == y_te
    ok_sv = preds["선형 SVM"] == y_te
    both, only_lr, only_sv, none = (ok_lr & ok_sv).sum(), (ok_lr & ~ok_sv).sum(), (~ok_lr & ok_sv).sum(), (~ok_lr & ~ok_sv).sum()
    same_pred = (preds["로지스틱 회귀"] == preds["선형 SVM"]).mean()
    log("\n=== 3. 두 모델이 같은 문서를 맞히고 틀렸나 (Test 980건) ===")
    log(f"둘 다 맞힘 {both} | 로지스틱만 맞힘 {only_lr} | SVM만 맞힘 {only_sv} | 둘 다 틀림 {none}")
    log(f"두 모델의 예측이 같은 문서: {same_pred * 100:.1f}%")
    n = only_lr + only_sv
    pval = binomtest(int(only_lr), int(n), 0.5).pvalue if n else 1.0
    log(f"McNemar 정확 검정: 한쪽만 맞힌 {n}건이 {only_lr} : {only_sv}로 나뉠 확률(차이가 없다고 볼 때) p = {pval:.3f}")
    rng = np.random.default_rng(SEED)
    diff = ok_sv.astype(float) - ok_lr.astype(float)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    log(f"부트스트랩 {N_BOOT}회: 정확도 차이(SVM − 로지스틱) {diff.mean():+.4f}, 95% 구간 [{lo:+.4f}, {hi:+.4f}]")

    # --- 4. 배운 가중치 비교
    log("\n=== 4. 두 모델이 배운 단어 가중치 ===")
    W_lr, W_sv = models["로지스틱 회귀"].coef_, models["선형 SVM"].coef_
    terms = vec.terms_
    cors = [np.corrcoef(W_lr[i], W_sv[i])[0, 1] for i in range(len(classes))]
    log("카테고리별 가중치 상관계수: " + ", ".join(f"{c} {r:.3f}" for c, r in zip(classes, cors)))
    for cname in ["스포츠", "경제"]:
        i = classes.index(cname)
        top_lr = [str(terms[j]) for j in np.argsort(-W_lr[i])[:8]]
        top_sv = [str(terms[j]) for j in np.argsort(-W_sv[i])[:8]]
        log(f"[{cname}] 로지스틱 상위 8: {top_lr}")
        log(f"[{cname}] SVM 상위 8:     {top_sv}  (겹침 {len(set(top_lr) & set(top_sv))}/8)")

    # --- 5. 두 벌점을 숫자로
    log("\n=== 5. 같은 점수 z에서 두 벌점 (z = 정답 쪽 점수 − 다른 쪽 점수, 2개 카테고리로 단순화) ===")
    log("z | 로그 손실 ln(1 + e^(−z)) | 힌지 손실 max(0, 1 − z)")
    for z in [-2, -1, 0, 0.5, 1, 2, 4]:
        log(f"{z:>4} | {np.log1p(np.exp(-z)):.3f} | {max(0.0, 1 - z):.3f}")

    # --- 6. 확신도: 로지스틱은 확률, SVM은 점수
    log("\n=== 6. 확신도와 정답률 (Test 980건) ===")
    proba = models["로지스틱 회귀"].predict_proba(X_te).max(axis=1)
    for lo_, hi_ in [(0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        m = (proba >= lo_) & (proba < hi_)
        log(f"로지스틱 확률 {lo_:.1f}~{min(hi_, 1):.1f}: {m.sum()}건, 실제 정답률 {ok_lr[m].mean():.3f}, 평균 확률 {proba[m].mean():.3f}")
    dec = np.sort(models["선형 SVM"].decision_function(X_te), axis=1)
    gap = dec[:, -1] - dec[:, -2]
    qs = np.quantile(gap, [0, 0.25, 0.5, 0.75, 1.0])
    for k in range(4):
        m = (gap >= qs[k]) & (gap <= qs[k + 1])
        log(f"SVM 1등과 2등 점수 차 {qs[k]:.2f}~{qs[k + 1]:.2f} (하위 {25 * k}~{25 * (k + 1)}%): {m.sum()}건, 정답률 {ok_sv[m].mean():.3f}")
    log("(SVM 점수는 확률이 아니라서 '몇 %'로 읽을 수 없다. 순서로만 쓸 수 있다)")
    log.close()


if __name__ == "__main__":
    main()
