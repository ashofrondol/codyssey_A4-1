"""실험 11. 텍스트 검색·분류 방법의 계보 그림 → figures/text_lineage.png

새로 계산하는 결과는 없다. README "텍스트 검색과 분류의 계보" 절에 넣을 그림 한 장을 그린다.
연도는 원문(또는 원문 서지)에서 확인한 것만 숫자로 적고, 확인하지 못한 것은 "1990년대"처럼 대략으로 적는다.
빨간 테두리 + 굵은 글씨 = 이 저장소가 직접 구현했거나 실제로 쓴 방법.

실행: uv run python -m experiments.exp11_lineage
"""

from matplotlib import patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.utils import FIG_DIR, setup_matplotlib

HL = "#d62728"  # 이 과제가 쓰는 기술의 강조색


def xpos(year: float) -> float:
    """연도 → 가로 위치. 2000년 이후는 방법이 많아 1년을 2.5배 너비로 그린다."""
    return year - 1955 if year < 2000 else 45 + (year - 2000) * 2.5


# (키, 가로 위치에 쓸 연도, 세로 위치, 글, 이 과제 기술인가, 칸 색)
# 글상자가 겹치지 않게 가로 위치를 1~2년 옮긴 것이 있다. 정확한 연도는 글 안의 숫자를 본다.
RETRIEVAL = "#e8f0fb"
CLASSIFY = "#eaf6ea"
BOTH = "#fff4e0"
NODES = [
    # ---- 검색 갈래 (위)
    ("luhn", 1957, 9.0, "Luhn 1957\n단어 빈도 = 중요도\n(TF의 출발점)", True, RETRIEVAL),
    ("bool", 1962, 6.9, "불리언 검색 + 역색인\nAND/OR/NOT\n(1990년대 초까지\n상용 검색의 주류)", True, RETRIEVAL),
    ("idf", 1972, 9.0, "Spärck Jones 1972\nIDF", True, RETRIEVAL),
    ("vsm", 1975, 6.9, "Salton 외 1975\n벡터 공간 모델\nTF×IDF, 코사인", True, RETRIEVAL),
    ("sb", 1988, 9.0, "Salton & Buckley 1988\nTF 변형, 길이 정규화", True, RETRIEVAL),
    ("lsa", 1990, 6.9, "LSA 1990\nSVD로 '숨은 주제'\n(동의어 문제)", False, RETRIEVAL),
    ("bm25", 1993, 4.8, "BM25 (Okapi, 1990년대)\n확률 모형\nRobertson & Zaragoza\n2009 정리", True, RETRIEVAL),
    ("lda", 2003, 6.9, "LDA 2003\n문서 = 주제의 섞임\n(확률 주제 모형)", False, RETRIEVAL),
    ("w2v", 2012.6, 6.9, "word2vec 2013\n단어 → 밀집 벡터", False, RETRIEVAL),
    ("ft", 2015.6, 9.0, "fastText 2016\n글자 n-gram\n(처음 보는 단어)", False, RETRIEVAL),
    ("sbert", 2019, 6.9, "Sentence-BERT 2019\n문장 벡터 + 코사인", False, RETRIEVAL),
    ("dpr", 2020.2, 9.0, "DPR 2020\n밀집 검색\n(질문·문단 벡터)", False, RETRIEVAL),
    ("colbert", 2021.4, 4.8, "ColBERT 2020\n토큰별 벡터\n늦은 상호작용", False, RETRIEVAL),
    # ---- 두 갈래가 만나는 곳
    ("bert", 2018, 2.75, "BERT 2018\n문맥 임베딩\n(같은 단어도 문장마다\n다른 벡터)", False, BOTH),
    # ---- 분류 갈래 (아래)
    ("cox", 1958, 0.7, "로지스틱 회귀\nCox 1958*", True, CLASSIFY),
    ("nb", 1993, 0.7, "나이브 베이즈 분류\nMcCallum & Nigam 1998\n(두 사건 모형 비교)", False, CLASSIFY),
    ("svm", 1999, -1.4, "Joachims 1998\nSVM 텍스트 분류", True, CLASSIFY),
    ("liblinear", 2008, 0.7, "LIBLINEAR 2008\n큰 희소 데이터의\n로지스틱·선형 SVM", True, CLASSIFY),
    ("cnn", 2014, -1.4, "Kim 2014\nCNN 문장 분류\n(사전학습 단어 벡터)", False, CLASSIFY),
    ("klue", 2021.4, 0.7, "KLUE 2021\nYNAT 벤치마크\nKLUE-BERT 등", False, CLASSIFY),
]

# (시작, 끝, 실선이면 True: 앞 방법을 직접 고치거나 넓힘 / 점선: 문제의식·아이디어를 물려받음, 휘는 정도)
EDGES = [
    ("luhn", "idf", True, 0), ("idf", "vsm", True, 0), ("luhn", "vsm", False, 0), ("vsm", "sb", True, 0),
    ("bool", "vsm", False, 0), ("vsm", "lsa", True, 0), ("vsm", "bm25", False, 0.25),
    ("lsa", "lda", True, 0), ("lda", "w2v", False, 0), ("w2v", "ft", True, 0), ("w2v", "bert", False, 0),
    ("bert", "sbert", True, 0), ("sbert", "dpr", False, 0), ("bert", "colbert", True, 0),
    ("bm25", "colbert", False, 0),
    ("cox", "liblinear", True, -0.2), ("nb", "svm", False, 0), ("svm", "liblinear", True, 0),
    ("w2v", "cnn", True, 0), ("cnn", "bert", False, 0), ("bert", "klue", True, 0),
]

W, H = 9.8, 1.75  # 글상자 크기 (가로 위치 단위, 세로 위치 단위)


def main():
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(19, 9.4))

    # 갈래 배경
    ax.axhspan(3.9, 10.2, color="#f4f8fd", zorder=0)
    ax.axhspan(-2.5, 1.75, color="#f3faf3", zorder=0)
    ax.text(-4.5, 4.0, "검색 갈래: 질의와 문서를\n어떻게 맞춰 보나", fontsize=13, va="bottom", color="#1f4e8c")
    ax.text(-4.5, -2.35, "분류 갈래: 문서의 주제를 어떻게 맞히나", fontsize=13, va="bottom", color="#2c6b2c")

    # 시대 구분선
    for year, name in [(1955, "고전: 단어 세기와 가중치"), (1989, "통계·학습"), (2013, "신경망·사전학습")]:
        x = xpos(year)
        if year > 1955:
            ax.axvline(x - 0.8, color="#bbbbbb", lw=1, ls=":", zorder=0)
        ax.text(x - 0.4, 10.55, name, fontsize=11, color="#555555", va="bottom")

    centers = {}
    for key, year, y, text, mine, color in NODES:
        x = xpos(year)
        centers[key] = (x, y)
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H,
                                    boxstyle="round,pad=0.02,rounding_size=0.3",
                                    fc=color, ec=HL if mine else "#777777", lw=2.6 if mine else 1.0, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=9.3, zorder=4,
                color="#8b0000" if mine else "#222222", linespacing=1.25,
                # 한글 글꼴에 굵은체가 없는 경우가 많아, 글자 테두리를 같은 색으로 덧그려 굵게 보이게 한다
                path_effects=[pe.withStroke(linewidth=0.7, foreground="#8b0000")] if mine else None)

    for a, b, solid, rad in EDGES:
        (x1, y1), (x2, y2) = centers[a], centers[b]
        # 글상자 가장자리에서 시작·끝나도록 줄인다
        if abs(x2 - x1) * H > abs(y2 - y1) * W:
            sx = (W / 2 + 0.2) * (1 if x2 > x1 else -1)
            sy = sx * (y2 - y1) / (x2 - x1)
        else:
            sy = (H / 2 + 0.1) * (1 if y2 > y1 else -1)
            sx = sy * (x2 - x1) / (y2 - y1)
        ax.add_patch(FancyArrowPatch((x1 + sx, y1 + sy), (x2 - sx, y2 - sy), arrowstyle="-|>",
                                     mutation_scale=13, lw=1.3, color="#555555",
                                     linestyle="-" if solid else (0, (4, 3)), zorder=2,
                                     connectionstyle=f"arc3,rad={rad}"))

    # 가로축: 연도 눈금
    ticks = [1960, 1970, 1980, 1990, 2000, 2005, 2010, 2015, 2020]
    ax.set_xticks([xpos(t) for t in ticks])
    ax.set_xticklabels([str(t) for t in ticks], fontsize=11)
    ax.set_yticks([])
    ax.set_xlim(-5.5, xpos(2024.5))
    ax.set_ylim(-2.6, 11.2)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_xlabel("발표 연도 (2000년 이후는 1년을 2.5배 너비로 그림)", fontsize=11)
    ax.set_title("텍스트 표현·검색·분류의 계보: 빨간 테두리 + 굵은 글씨 = 이 과제가 쓰는 기술", fontsize=15, pad=28)
    ax.text(xpos(2024.5), -3.6, "* 원문 확인 못 함.  실선: 직접 고치거나 넓힘,  점선: 문제의식·아이디어를 물려받음",
            ha="right", va="top", fontsize=9.5, color="#555555")

    fig.tight_layout()
    path = f"{FIG_DIR}/text_lineage.png"
    fig.savefig(path, dpi=120)
    print(f"[{path} 저장]")


if __name__ == "__main__":
    main()
