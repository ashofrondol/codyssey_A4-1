"""실험 1. 데이터 준비와 전처리 점검 → logs/01_preprocess.log

- 결측치·중복 제거 결과, 표본 크기, 카테고리 분포
- 개인정보 점검 (이메일, 전화번호 형태가 있는지)
- 토큰화 예시 (Okt vs 공백)
- 불용어 선정 근거: 자주 나오는 토큰의 카테고리 엔트로피
"""

import re
import time
from collections import Counter, defaultdict

import numpy as np

from src.data import clean_rows, get_corpus, load_ynat
from src.preprocess import STOPWORDS, clean, tokenize_okt, tokenize_whitespace
from src.utils import Logger



def eu_ro(word: str) -> str:
    """조사 '으로/로': 마지막 글자에 받침이 있으면 '으로', 없거나 받침이 ㄹ이면 '로'."""
    code = ord(word[-1]) - 0xAC00
    if not 0 <= code < 11172:
        return "로"
    final = code % 28
    return "으로" if final not in (0, 8) else "로"

def category_entropy(counter: Counter, n_classes: int) -> float:
    """카테고리 분포의 정규화 엔트로피 (0 = 한 카테고리에만 나옴, 1 = 모든 카테고리에 똑같이 나옴)."""
    p = np.array(list(counter.values()), dtype=float)
    p = p / p.sum()
    h = -(p * np.log(p)).sum()
    return float(h / np.log(n_classes))


def main():
    log = Logger("01_preprocess.log")
    log("=== 1. 데이터 준비 ===")
    raw = load_ynat("train")
    cleaned, stats = clean_rows(raw)
    log("데이터셋: KLUE YNAT v1.1 train (연합뉴스 기사 제목, CC BY-SA 4.0)")
    for k, v in stats.items():
        log(f"  {k}: {v:,}건")
    log(f"  빈 제목 수: {(raw['text'].str.strip() == '').sum()}, 라벨 결측: {raw['label'].isna().sum()}")

    df, toks = get_corpus("okt")
    _, ws_toks = get_corpus("whitespace")
    log(f"\n표본: 카테고리마다 같은 수를 random_state=42로 추출 → {len(df):,}건")
    for lab, n in df["label"].value_counts().sort_index().items():
        log(f"  {lab}: {n}")
    diff = (df["label"] != df["original_category"]).mean()
    log(f"사람이 다시 붙인 label과 언론사 원래 분류가 다른 비율: {diff:.1%}")

    log("\n=== 2. 개인정보 점검 ===")
    email = df["text"].str.contains(r"[\w.]+@[\w.]+", regex=True).sum()
    phone = df["text"].str.contains(r"\d{2,3}-\d{3,4}-\d{4}", regex=True).sum()
    log(f"이메일 형태: {email}건, 전화번호 형태: {phone}건")
    log("제목에 나오는 이름은 기사 속 공인(정치인, 선수 등)이고, 연락처·건강정보 같은 식별 정보는 없다.")

    log("\n=== 3. 전처리 단계별 예시 ===")
    examples = [
        "北 미사일 발사에 美 대응…靑 긴급회의 소집종합",
        "5G 스마트폰 출시…SKT 3분기 영업이익 52% ↑",
        "삼성전자가 갤럭시 신제품을 공개했다",
    ]
    for t in examples:
        log(f"원문      : {t}")
        log(f"정제      : {clean(t)}")
        log(f"공백 토큰 : {tokenize_whitespace(t)}")
        log(f"Okt 토큰  : {tokenize_okt(t)}")
        log("")
    log("말뭉치 앞 5건")
    for i in range(5):
        log(f"  {df['text'][i]}")
        log(f"    Okt : {toks[i]}")
        log(f"    공백: {ws_toks[i]}")

    log("\n=== 4. 토큰 통계 ===")
    for name, tk in [("okt", toks), ("whitespace", ws_toks)]:
        vocab = Counter(t for d in tk for t in d)
        lens = [len(d) for d in tk]
        log(f"[{name}] 어휘 크기 {len(vocab):,}, 문서당 평균 토큰 {np.mean(lens):.2f}, "
            f"토큰 0개 문서 {sum(l == 0 for l in lens)}건, 한 번만 나온 단어 비율 "
            f"{sum(1 for c in vocab.values() if c == 1) / len(vocab):.1%}")
    ws_vocab = {t for d in ws_toks for t in d}
    for stem in ["북한", "삼성전자", "트럼프"]:
        forms = sorted(t for t in ws_vocab if t.startswith(stem))
        log(f"공백 토큰화에서 '{stem}'{eu_ro(stem)} 시작하는 서로 다른 토큰 {len(forms)}개: {forms}")

    log("\n=== 5. 불용어 선정 근거: 불용어 제거 전 문서 빈도(df) 상위 40개 ===")
    log("엔트로피: 0 = 한 카테고리에만 나옴, 1 = 7개 카테고리에 똑같이 나옴")
    t0 = time.perf_counter()
    raw_toks = [tokenize_okt(t, remove_stopwords=False) for t in df["text"]]
    okt_ms = (time.perf_counter() - t0) / len(df) * 1000
    dfreq = Counter(t for d in raw_toks for t in set(d))
    by_cat = defaultdict(Counter)
    for d, lab in zip(raw_toks, df["label"]):
        for t in set(d):
            by_cat[t][lab] += 1
    n_cls = df["label"].nunique()
    log(f"{'토큰':<10}{'df':>6}{'엔트로피':>10}  {'최다 카테고리':<10} 불용어")
    for t, c in dfreq.most_common(40):
        top_cat, top_n = by_cat[t].most_common(1)[0]
        ent = category_entropy(by_cat[t], n_cls)
        log(f"{t:<10}{c:>6}{ent:>10.2f}  {top_cat}({top_n / c:.0%})   {'O' if t in STOPWORDS else ''}")
    removed = sum(len(a) - len(b) for a, b in zip(raw_toks, toks))
    total = sum(len(a) for a in raw_toks)
    log(f"\n불용어 {len(STOPWORDS)}개로 지운 토큰: {removed:,} / {total:,} ({removed / total:.1%})")
    log("\n=== 6. Okt 토큰화 속도 ===")
    log(f"위 5절에서 제목 {len(df):,}건을 Okt로 다시 토큰화한 시간: 1건에 평균 {okt_ms:.2f} ms "
        f"(Okt 첫 호출의 Java 준비 시간은 3절에서 이미 지나감, 한 건씩 차례로)")
    log(f"→ 같은 속도라면 100만 건은 약 {okt_ms * 1e6 / 1000 / 60:.0f}분")
    log(f"[logs/01_preprocess.log 저장]")
    log.close()


if __name__ == "__main__":
    main()
