"""A4-1 문서 검색·분류 시스템 패키지.

모듈 구성 (한 모듈 = 한 단계)
- data.py        : 데이터 읽기, 표본 추출, 결측치·중복 제거
- preprocess.py  : 정제(정규화, 한자 약어 치환, 특수문자 제거), 토큰화, 불용어 제거
- tfidf.py       : NumPy TF-IDF 직접 구현 (TF 변형 포함)
- similarity.py  : NumPy 코사인 유사도
- search.py      : 검색 엔진 (TF-IDF 전체 스캔, BM25, 역색인)
- classify.py    : 분류 모델 학습과 평가
- utils.py       : 로그, 그림 공용 도구
"""
