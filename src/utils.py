"""공용 도구: 경로, 시드, 화면과 파일에 함께 쓰는 Logger, matplotlib 한글 설정."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
LOG_DIR = os.path.join(ROOT, "logs")
FIG_DIR = os.path.join(ROOT, "figures")

SEED = 42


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
    """한글 글꼴(AppleGothic)을 쓰고, 그림 저장 폴더를 만든다."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "AppleGothic"
    # 수식 마이너스(U+2212)는 AppleGothic에 없어서 깨진다. 일반 하이픈을 쓴다.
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
