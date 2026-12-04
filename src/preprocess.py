"""전처리: 정제 → 토큰화 → 동의어 통일 → 불용어 제거.

설계 기준 (README "전처리 기준과 근거" 절에 근거를 자세히 적었다)
1. 유니코드 NFKC 정규화: 전각 문자와 단위 기호를 보통 글자로 바꾼다. (％ → %, ㎜ → mm, ① → 1)
2. 한자 약어 치환: 뉴스 제목은 美·北·中 같은 한자 한 글자 약어를 많이 쓴다.
   특수문자를 지우기 전에 "미국·북한·중국"으로 바꿔야 정보가 사라지지 않는다.
3. 소문자 변환: "KT"와 "kt"를 같은 단어로 센다.
4. 특수문자 제거 범위: 한글 음절(가-힣), 영문 소문자, 숫자만 남기고 나머지는 모두 공백으로 바꾼다.
   (… · % → 같은 기호, 치환표에 없는 한자는 제거)
5. 토큰화: Okt 형태소 분석(기본) 또는 공백 토큰화(비교용).
   Okt 모드에서는 영문·숫자 덩어리(5g, lg, skt)를 Okt에 넣지 않고 통째로 토큰으로 쓴다.
   Okt는 "5g"를 "5"(숫자)와 "g"로 쪼개 버리기 때문이다.
   또 Okt가 "삼성전자"를 "삼/성(관형사) + 전자"로 잘못 나누므로, 분석 전에 "삼성 전자"로 띄워 준다(USER_SPLIT).
   "인공지능"처럼 쪼개면 뜻이 흐려지는 복합 명사는 Okt에 넣기 전에 통째로 꺼낸다(PROTECTED_NOUNS).
6. 품사 필터(Okt): 명사, 동사, 형용사만 남긴다. 조사·어미·숫자·문장부호·관형사·부사는 버린다.
7. 숫자 토큰 제거: 숫자만 있거나 숫자 뒤에 한글 단위만 붙은 토큰(2016, 3분기, 52시간, 5천원)을 버린다.
   날짜, 점수, 금액은 주제를 가르는 데 거의 쓸모가 없다. 5g, 3d처럼 영문이 붙은 것은 남긴다.
8. 동의어 통일: 같은 대상을 가리키는 표기("ai"/"인공지능", "북"/"북한")를 하나로 합친다.
9. 불용어 제거: 어느 카테고리에나 고르게 나오는 기능어와 뉴스 상투어.
"""

import os
import re
import unicodedata

# ---------------------------------------------------------------------------
# 2. 한자 약어 치환표: 국가·기관처럼 뜻이 하나로 정해지는 것만 넣는다.
#    朴·文·安·黃 같은 성씨 약어는 누구를 가리키는지 제목마다 달라서 넣지 않는다(제거됨).
HANJA_MAP = {
    "美": "미국", "北": "북한", "中": "중국", "日": "일본", "韓": "한국",
    "英": "영국", "獨": "독일", "佛": "프랑스", "伊": "이탈리아", "露": "러시아",
    "亞": "아시아", "靑": "청와대", "與": "여당", "野": "야당", "檢": "검찰",
    "軍": "군", "株": "주식", "銀": "은행", "企": "기업", "車": "자동차",
}

# 8. 동의어 통일 (토큰 단위, 소문자 기준)
SYNONYMS = {
    "ai": "인공지능",
    "북": "북한",
    "핸드폰": "휴대폰",
    "휴대전화": "휴대폰",
}

# 9. 불용어 목록
#    (1) 기능어: 뜻보다 문법 역할이 큰 말
#    (2) 뜻이 약한 한 글자 명사: 수량·시간 단위, 의존 명사
#    (3) 뉴스 상투어: 기사 형식을 나타낼 뿐 주제와 상관없는 말 (예: "…종합", "2보")
#    (4) 공백 토큰화에서 자주 나오는 조사 붙은 기능어
#    목록은 logs/01_preprocess.log의 "자주 나오는 토큰과 카테고리 분포"를 보고
#    7개 카테고리에 고르게 퍼진(엔트로피가 높은) 말 위주로 골랐다.
STOPWORDS = set(
    """
    하다 되다 있다 없다 않다 이다 아니다 같다 보다 주다 받다 나오다 오다 가다 들다 내다 말다
    것 등 수 중 및 위 더 때 곳 개 명 건 년 월 일 날 번 점 측 속 후 전 내 초 말 당 그 이 저 또 뒤 앞 만
    첫 제 안 돼다 천
    위해 대한 관련 대해 통해 따른 따라 위한 의 를 을 에 가 는 은 도 와 과 로 으로 에서 까지 부터
    종합 속보 보 2보 3보 1보 단독 포토 사진 영상 그래픽 일문일답 이모저모 vs
    """.split()
)

# Okt에서 남길 품사
KEEP_POS = {"Noun", "Verb", "Adjective"}

# Okt 사전이 잘못 나누는 복합어를 미리 띄워 준다 (KoNLPy Okt는 사용자 사전을 쉽게 추가할 수 없다).
USER_SPLIT = {"삼성전자": "삼성 전자"}
# 반대로 Okt가 쪼개 버리지만 한 단어로 써야 뜻이 사는 복합 명사는 Okt에 넣기 전에 통째로 꺼낸다.
# ("인공지능" → "인공" + "지능"이 되면 동의어 "ai"와 합칠 수 없다)
PROTECTED_NOUNS = ["인공지능", "빅데이터", "가상화폐", "미세먼지"]

_NON_TOKEN = re.compile(r"[^가-힣a-z0-9]+")
_ALNUM = re.compile(r"[a-z0-9]+")
_HAS_ALPHA = re.compile(r"[a-z]")
_DIGITS = re.compile(r"^[0-9]+[가-힣]*$")

_okt = None


def _get_okt():
    """Okt는 Java 위에서 돈다. jdk4py가 pip로 설치한 Java 런타임 경로를 알려 준다."""
    global _okt
    if _okt is None:
        if "JAVA_HOME" not in os.environ:
            import jdk4py

            os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)
        from konlpy.tag import Okt

        _okt = Okt()
    return _okt


def clean(text: str) -> str:
    """1~4단계: 정규화, 한자 약어 치환, 소문자, 특수문자 제거."""
    text = unicodedata.normalize("NFKC", text)
    for h, k in HANJA_MAP.items():
        text = text.replace(h, f" {k} ")
    text = text.lower()
    text = _NON_TOKEN.sub(" ", text)
    return " ".join(text.split())


def _finish(tokens, remove_stopwords=True):
    """7~9단계: 숫자 토큰 제거, 동의어 통일, 불용어 제거."""
    out = []
    for t in tokens:
        if _DIGITS.match(t):
            continue
        t = SYNONYMS.get(t, t)
        if remove_stopwords and t in STOPWORDS:
            continue
        out.append(t)
    return out


def tokenize_whitespace(text: str, remove_stopwords: bool = True) -> list[str]:
    """공백 토큰화: 정제한 글을 띄어쓰기로만 자른다. 조사가 붙은 채로 남는다."""
    return _finish(clean(text).split(), remove_stopwords)


def tokenize_okt(text: str, remove_stopwords: bool = True) -> list[str]:
    """형태소 토큰화: Okt로 품사를 붙이고, 원형(stem)으로 바꾼 뒤 품사 필터를 건다."""
    text = clean(text)
    for k, v in USER_SPLIT.items():
        text = text.replace(k, v)
    # 영문이 들어간 영문·숫자 덩어리는 그대로 토큰으로 (숫자만 있는 덩어리는 버림)
    protected = []
    for w in PROTECTED_NOUNS:
        protected += [w] * text.count(w)
        text = text.replace(w, " ")
    # 숫자+단위 덩어리(3분기, 5천원)는 공백 토큰화와 똑같이 통째로 버린다 (7단계와 같은 기준)
    text = " ".join(w for w in text.split() if not _DIGITS.match(w))
    alnum = [t for t in _ALNUM.findall(text) if _HAS_ALPHA.search(t)]
    korean = _ALNUM.sub(" ", text)
    pos = _get_okt().pos(korean, norm=True, stem=True)
    return _finish(protected + alnum + [w for w, p in pos if p in KEEP_POS], remove_stopwords)


TOKENIZERS = {"okt": tokenize_okt, "whitespace": tokenize_whitespace}


def get_tokenizer(name: str):
    if name not in TOKENIZERS:
        raise ValueError(f"tokenizer는 {list(TOKENIZERS)} 중 하나여야 한다: {name}")
    return TOKENIZERS[name]
