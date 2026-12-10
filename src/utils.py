"""공용 도구: 경로, 시드, 화면과 파일에 함께 쓰는 Logger, matplotlib 한글 설정."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
LOG_DIR = os.path.join(ROOT, "logs")
FIG_DIR = os.path.join(ROOT, "figures")

SEED = 42

# 그림에 쓸 한글 글꼴 후보 (앞에서부터 설치된 것을 쓴다)
KOREAN_FONTS = ["AppleGothic", "Malgun Gothic", "NanumGothic", "NanumBarunGothic", "Noto Sans CJK KR"]


class Logger:
    """log("...")는 화면에 출력하고 logs/<이름>에도 같은 줄을 쓴다."""

    def __init__(self, name):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.path = os.path.join(LOG_DIR, name)
        self.f = open(self.path, "w", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def setup_matplotlib():
    """한글 글꼴을 쓰고, 그림 저장 폴더를 만든다.

    글꼴은 설치된 것 중 KOREAN_FONTS 순서로 첫 번째를 쓴다 (macOS AppleGothic, Windows 맑은 고딕,
    Linux 나눔고딕 등). 하나도 없으면 한글이 네모로 나오므로 경고를 낸다.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in KOREAN_FONTS if f in installed), None)
    if font is None:
        import warnings

        warnings.warn(f"한글 글꼴({', '.join(KOREAN_FONTS)})이 없어 그림의 한글이 깨질 수 있다. "
                      "Linux라면 fonts-nanum을 설치한다.")
    else:
        plt.rcParams["font.family"] = font
    # 수식 마이너스(U+2212)는 AppleGothic 등 한글 글꼴에 없어서 깨진다. 일반 하이픈을 쓴다.
    plt.rcParams["axes.unicode_minus"] = False
    os.makedirs(FIG_DIR, exist_ok=True)
    return plt


def plain_log_formatter():
    """로그 축 눈금을 10^3 같은 수식 대신 1000, 0.01 같은 일반 숫자로 쓴다.

    수식 표기는 마이너스 기호로 U+2212를 써서 AppleGothic에서 네모로 깨진다.
    """
    from matplotlib.ticker import FuncFormatter

    def fmt(x, _pos):
        if x >= 1:
            return f"{x:,.0f}"
        return f"{x:g}"

    return FuncFormatter(fmt)
