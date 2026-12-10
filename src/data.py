"""데이터 준비: KLUE YNAT 읽기, 결측치·중복 제거, 카테고리별 같은 수 표본 추출, 토큰 캐시.

다른 데이터셋에 쓰려면 load_csv()로 (id, text, label) 세 열만 맞춰 주면 된다.
나머지 단계(전처리, TF-IDF, 검색, 분류)는 이 세 열만 본다.
"""

import json
import os
import pickle

import pandas as pd

from .preprocess import get_tokenizer
from .utils import CACHE_DIR, DATA_DIR, SEED

YNAT_DIR = os.path.join(DATA_DIR, "ynat")
YNAT_FILES = {
    "train": "ynat-v1.1_train.json",
    "dev": "ynat-v1.1_dev.json",
}
YNAT_URL = "https://raw.githubusercontent.com/KLUE-benchmark/KLUE/main/klue_benchmark/ynat-v1.1/"

# 기본 실험 규모: 카테고리 7개 × 700건 = 4,900건 (검색 대상이자 분류 데이터)
PER_CLASS = 700
# 검색 품질 평가용 질의: 색인에 없는 dev 세트에서 카테고리마다 50건 = 350건
QUERY_PER_CLASS = 50


def load_ynat(split: str) -> pd.DataFrame:
    """YNAT JSON을 (id, text, label, original_category) 표로 읽는다."""
    path = os.path.join(YNAT_DIR, YNAT_FILES[split])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"데이터 파일이 없다: {path}\nREADME '설치와 실행'의 데이터 내려받기 명령으로 받는다:\n"
            f"  curl -L -o {path} {YNAT_URL}{YNAT_FILES[split]}"
        )
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    df = pd.DataFrame(
        {
            "id": [r["guid"] for r in rows],
            "text": [r["title"] for r in rows],
            "label": [r["label"] for r in rows],
            # 언론사가 붙인 원래 분류. label(사람 3명이 다시 판단한 값)과 다를 때가 있다.
            "original_category": [r["predefined_news_category"] for r in rows],
        }
    )
    return df


def load_csv(path: str, id_col: str, text_col: str, label_col: str | None = None) -> pd.DataFrame:
    """임의의 CSV를 같은 (id, text, label) 형식으로 읽는다. 다른 데이터셋 적용용.

    검색만 할 때는 라벨이 필요 없으므로, 라벨 열이 없으면 label을 "-"로 채운다.
    """
    raw = pd.read_csv(path)
    for col in (id_col, text_col):
        if col not in raw.columns:
            raise KeyError(f"CSV에 '{col}' 열이 없다. 있는 열: {list(raw.columns)}")
    if label_col and label_col in raw.columns:
        label = raw[label_col].astype(str)
    else:
        label = "-"
    return pd.DataFrame({"id": raw[id_col].astype(str), "text": raw[text_col], "label": label})


def clean_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """결측치(빈 본문)와 본문 중복을 지운다. 지운 개수를 함께 돌려준다."""
    n0 = len(df)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip() != ""]
    n1 = len(df)
    df = df.drop_duplicates(subset="text")
    n2 = len(df)
    return df.reset_index(drop=True), {"원본": n0, "결측 제거 후": n1, "중복 제거 후": n2}


def sample_per_class(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """카테고리마다 n건씩 같은 수로 뽑는다. 클래스 불균형이 결과를 흐리지 않게 한다."""
    parts = [g.sample(n=n, random_state=seed) for _, g in df.groupby("label", sort=True)]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def tokenize_frame(df: pd.DataFrame, tokenizer: str) -> list[list[str]]:
    tok = get_tokenizer(tokenizer)
    return [tok(t) for t in df["text"]]


def _cached(name, build):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    obj = build()
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return obj


def get_corpus(tokenizer: str = "okt", per_class: int = PER_CLASS):
    """검색·분류에 쓰는 기본 말뭉치 (표, 토큰 리스트). 토큰화 결과는 data/cache에 저장한다."""

    def build():
        df, _ = clean_rows(load_ynat("train"))
        df = sample_per_class(df, per_class)
        return df, tokenize_frame(df, tokenizer)

    return _cached(f"corpus_{tokenizer}_{per_class}.pkl", build)


def get_queries(tokenizer: str = "okt", per_class: int = QUERY_PER_CLASS):
    """검색 품질 평가용 질의: dev 세트(색인에 없는 문서)의 제목을 질의로 쓴다."""

    def build():
        df, _ = clean_rows(load_ynat("dev"))
        df = sample_per_class(df, per_class)
        return df, tokenize_frame(df, tokenizer)

    return _cached(f"queries_{tokenizer}_{per_class}.pkl", build)
