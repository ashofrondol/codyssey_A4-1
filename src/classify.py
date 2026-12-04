"""TF-IDF 벡터로 카테고리를 맞히는 분류 실험.

- 특성(입력): 직접 구현한 TfidfNumpy 벡터. IDF는 학습 데이터로만 계산한다(평가 데이터 정보가 새지 않게).
- 모델: Logistic Regression (명세 기본선). sklearn은 분류 모델과 평가 지표에만 쓴다.
- 분할: Train/Test 8:2, stratify(카테고리 비율 유지), random_state=42
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from .tfidf import TfidfNumpy
from .utils import SEED


@dataclass
class ClassifyResult:
    labels: list
    vectorizer: TfidfNumpy
    model: LogisticRegression
    train_idx: np.ndarray
    test_idx: np.ndarray
    y_test: np.ndarray
    y_pred: np.ndarray
    proba: np.ndarray
    X_test: np.ndarray
    accuracy: float
    f1_macro: float
    f1_per_class: np.ndarray
    cm: np.ndarray


def split_indices(labels, test_size=0.2, seed=SEED):
    idx = np.arange(len(labels))
    return train_test_split(idx, test_size=test_size, random_state=seed, stratify=labels)


def run_classification(tokens, labels, tf_mode="raw", smooth_idf=True, norm="l2",
                       C=1.0, seed=SEED, model="logreg") -> ClassifyResult:
    labels = np.asarray(labels)
    tr, te = split_indices(labels, seed=seed)
    vec = TfidfNumpy(tf_mode=tf_mode, smooth_idf=smooth_idf, norm=norm)
    X_tr = vec.fit_transform([tokens[i] for i in tr])
    X_te = vec.transform([tokens[i] for i in te])
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
    elif model == "svm":
        from sklearn.svm import LinearSVC

        clf = LinearSVC(C=C / 10, random_state=seed)
    else:
        raise ValueError(model)
    clf.fit(X_tr, labels[tr])
    pred = clf.predict(X_te)
    proba = clf.predict_proba(X_te) if hasattr(clf, "predict_proba") else None
    classes = list(clf.classes_)
    return ClassifyResult(
        labels=classes, vectorizer=vec, model=clf, train_idx=tr, test_idx=te,
        y_test=labels[te], y_pred=pred, proba=proba, X_test=X_te,
        accuracy=accuracy_score(labels[te], pred),
        f1_macro=f1_score(labels[te], pred, average="macro"),
        f1_per_class=f1_score(labels[te], pred, average=None, labels=classes),
        cm=confusion_matrix(labels[te], pred, labels=classes),
    )


def word_contributions(res: ClassifyResult, row: int, cls: str, k: int = 5):
    """테스트 문서 row가 클래스 cls 쪽으로 받은 점수를 단어별로 나눈다 (가중치 × TF-IDF 값).

    로지스틱 회귀의 점수는 Σ_j w[cls, j] × x[j] + b 이므로, 단어 j의 몫은 w[cls, j] × x[j]다.
    """
    c = res.labels.index(cls)
    x = res.X_test[row]
    contrib = res.model.coef_[c] * x
    nz = np.flatnonzero(x)
    order = nz[np.argsort(-contrib[nz])]
    terms = res.vectorizer.terms_
    return [(str(terms[j]), float(contrib[j])) for j in order[:k]]
