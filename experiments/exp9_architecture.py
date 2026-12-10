"""실험 9. 구조와 동작 원리를 실제 값으로 보여 준다 → logs/09_architecture.log, figures/*.png

새로 계산하는 결과는 없다. 이미 쓰는 검색 엔진과 분류 모델 안에서 실제로 오가는 숫자를 꺼내 그린다.

- figures/architecture.png      : 전체 구조. 문서 → 전처리 → 어휘 → TF-IDF 행렬 → 검색 / 분류 / 역색인
- figures/search_walkthrough.png : 실제 문서 4건으로 본 TF-IDF 칸 값, 코사인 계산, 역색인 목록
- figures/logreg_inside.png      : 로지스틱 회귀가 문서 하나를 분류하는 계산 (가중합 → softmax)
- figures/logreg_top_words.png   : 카테고리마다 가중치가 가장 큰 단어
"""

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.classify import run_classification
from src.data import get_corpus
from src.search import SearchEngine
from src.utils import FIG_DIR, Logger, setup_matplotlib

QUERY = "북한 미사일 발사"


def short(text: str, n: int) -> str:
    """그림에 넣을 제목을 n글자로 자르고, 잘렸으면 '…'를 붙인다."""
    return text if len(text) <= n else text[:n] + "…"


def pick_docs(engine, toks):
    """설명용 문서 4건: 질의 결과 1·2위, '북한'만 겹치는 문서, '발사'만 겹치는 문서 (말뭉치 앞에서부터 첫 번째)."""
    top = list(engine.search_indices(QUERY, 2))
    only_north = next(i for i, t in enumerate(toks) if "북한" in t and "미사일" not in t and "발사" not in t)
    only_launch = next(i for i, t in enumerate(toks) if "발사" in t and "북한" not in t and "미사일" not in t)
    return top + [only_north, only_launch]


# ---------------------------------------------------------------- 1. 전체 구조 그림
def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=color, ec="#444444", lw=1.2))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=12)
    ax.text(x + w / 2, y + h - 0.75, body, ha="center", va="top", fontsize=9.2, linespacing=1.45)


def arrow(ax, p, q, text=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.4, color="#333333"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, text, ha="center", va="bottom", fontsize=8.5,
                color="#333333")


def draw_architecture(plt, info):
    fig, ax = plt.subplots(figsize=(17, 7.6))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    c_in, c_mid, c_s, c_c = "#e8eef7", "#eef5e9", "#fdf1df", "#f6e6ef"

    y, h = 2.4, 2.6
    box(ax, 0.2, y, 2.9, h, "① 문서", f"KLUE YNAT 제목\n{info['n_docs']:,}건\n\n예) \"{info['raw']}\"", c_in)
    box(ax, 3.6, y, 2.9, h, "② 전처리", "정제 → Okt 형태소 분석\n→ 품사·숫자·불용어 거르기\n\n"
        f"{info['tokens']}", c_in)
    box(ax, 7.0, y, 2.9, h, "③ 어휘 + IDF", f"서로 다른 단어 {info['V']:,}개\n단어마다 열 번호와 IDF\n\n"
        f"{info['idf_text']}", c_mid)
    box(ax, 10.4, y, 3.0, h, "④ TF-IDF 행렬", f"shape ({info['n_docs']:,}, {info['V']:,})\n"
        f"행 = 문서, 열 = 단어\n0이 아닌 칸 {info['nnz_ratio']:.3f}%\n(문서당 약 {info['nnz_per_doc']:.1f}칸)", c_mid)

    box(ax, 13.9, 4.2, 3.0, 2.9, "⑤-A 검색", f"질의도 같은 ②③으로 벡터화\n코사인 = 내적 (길이 1)\n→ 점수 큰 순 Top 5\n\n"
        f"\"{QUERY}\"\n1위 {info['top_score']:.3f} {info['top_text']}", c_s)
    box(ax, 13.9, 0.3, 3.0, 3.1, "⑤-B 분류", f"로지스틱 회귀\n가중치 7 × {info['V_train']:,} + 절편 7\n"
        "점수 z = Σ w·x + b\n→ softmax 확률\n\n"
        f"예) \"{info['cls_text']}\"\n→ {info['cls_pred']} {info['cls_prob']:.2f}", c_c)
    box(ax, 7.0, 5.6, 6.4, 1.7, "역색인 (보너스 3)", "단어 → 그 단어가 있는 문서 번호와 가중치 목록\n"
        f"\"{QUERY}\" 세 단어의 목록 길이 {info['post_lens']}\n"
        f"→ {info['touched']}칸만 더한다 (전체 스캔은 {info['full_ops']:,}칸)", c_s)

    m = y + h / 2
    arrow(ax, (3.1, m), (3.6, m))
    arrow(ax, (6.5, m), (7.0, m), "fit")
    arrow(ax, (9.9, m), (10.4, m))
    arrow(ax, (13.4, m + 0.5), (13.9, 5.0))
    arrow(ax, (13.4, m - 0.5), (13.9, 2.4))
    arrow(ax, (11.9, y + h), (11.9, 5.6))
    ax.text(12.0, (y + h + 5.6) / 2, "0이 아닌 칸만\n단어별 목록으로", fontsize=8.5, va="center", color="#333333")
    arrow(ax, (13.4, 6.45), (13.9, 6.45))
    ax.text(0.2, 7.4, "검색기 전체 구조와 실제 값 (예: 질의 \"" + QUERY + "\")", fontsize=15, va="top")
    ax.text(0.2, 0.35, "fit: 어휘와 IDF는 색인 문서(분류는 Train 3,920건)로만 배운다.\n"
            "질의와 Test 문서는 같은 어휘·IDF로 transform만 한다.", fontsize=9.5, color="#333333")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/architecture.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- 2. 검색 과정 그림
def draw_search(plt, engine, df, toks, docs, log):
    vec = engine.vectorizer
    q_toks = engine.tokenize(QUERY)
    qv = engine.query_vector(QUERY)
    words = list(dict.fromkeys(q_toks + [w for d in docs for w in toks[d]]))
    cols = [vec.vocab_[w] for w in words]
    M = engine.doc_matrix[np.ix_(docs, cols)]
    counts = np.array([[toks[d].count(w) for w in words] for d in docs])
    scores = engine.scores(QUERY)[docs]

    log("=== 2. 실제 문서 4건으로 본 검색 ===")
    log(f"질의 \"{QUERY}\" → 토큰 {q_toks}")
    for w in q_toks:
        j = vec.vocab_[w]
        log(f"  '{w}': df = {int(vec.df_[j])}, idf = ln((1+4900)/(1+{int(vec.df_[j])})) + 1 = {vec.idf_[j]:.4f}, "
            f"질의 벡터 값 {qv[j]:.4f}")
    for k, d in enumerate(docs):
        nz = {w: round(float(engine.doc_matrix[d, vec.vocab_[w]]), 4) for w in toks[d]}
        log(f"D{k + 1} #{d} \"{df['text'][d]}\" → {nz}")
        common = [w for w in q_toks if w in toks[d]]
        parts = " + ".join(f"{qv[vec.vocab_[w]]:.4f}×{engine.doc_matrix[d, vec.vocab_[w]]:.4f}" for w in common)
        log(f"    코사인 = {parts if parts else '겹치는 단어 없음'} = {scores[k]:.4f}")

    fig = plt.figure(figsize=(17, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], width_ratios=[3.2, 1, 1.6], hspace=0.55, wspace=0.35)
    ax = fig.add_subplot(gs[0, :])
    im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0, vmax=max(0.9, M.max()))
    ax.set_xticks(range(len(words)), words, rotation=60, ha="right", fontsize=10)
    labels = [f"D{k + 1} {short(df['text'][d], 16)}" for k, d in enumerate(docs)]
    ax.set_yticks(range(len(docs)), labels, fontsize=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] > 0:
                txt = f"{M[i, j]:.2f}" + (f"\n(×{counts[i, j]})" if counts[i, j] > 1 else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                        color="white" if M[i, j] > 0.5 else "black")
    for j, w in enumerate(words):
        if w in q_toks:
            ax.get_xticklabels()[j].set_color("#c0392b")
    ax.set_title(f"TF-IDF 행렬에서 문서 4건 × 단어 {len(words)}개만 잘라 본 실제 값 "
                 f"(전체는 4,900 × {len(vec.vocab_):,}, 빈 칸 = 0, 빨간 글씨 = 질의 단어)", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axis("off")
    lines = [f"질의 \"{QUERY}\" → 질의 벡터 (길이 1):"]
    lines.append("   " + ",  ".join(f"{w} {qv[vec.vocab_[w]]:.3f}" for w in q_toks))
    lines.append("")
    lines.append("코사인 = 겹치는 단어 칸끼리 곱해 더한다 (두 벡터 모두 길이 1이라 나눗셈은 1로 나누기)")
    for k, d in enumerate(docs):
        common = [w for w in q_toks if w in toks[d]]
        parts = " + ".join(f"{qv[vec.vocab_[w]]:.3f}×{engine.doc_matrix[d, vec.vocab_[w]]:.3f}" for w in common)
        lines.append(f"   D{k + 1}: {parts if parts else '겹치는 단어 없음'} = {scores[k]:.3f}")
    lines.append("")
    lines.append("D1은 '발사'가 두 번 나와 그 칸이 크다. D3, D4는 질의 단어 하나만 겹쳐 점수가 낮다.")
    ax2.text(0, 1, "\n".join(lines), va="top", fontsize=10.5, linespacing=1.6)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.barh([f"D{k + 1}" for k in range(len(docs))][::-1], scores[::-1], color="#e67e22")
    for k, s in enumerate(scores[::-1]):
        ax3.text(s + 0.01, k, f"{s:.3f}", va="center", fontsize=10)
    ax3.set_xlim(0, 1.05)
    ax3.set_title("코사인 유사도", fontsize=12)

    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis("off")
    idx = engine.index
    lines = ["역색인: 질의 단어의 목록만 꺼낸다", ""]
    touched = set()
    for w in q_toks:
        d_ids, wts = idx.postings[vec.vocab_[w]]
        touched |= set(d_ids.tolist())
        head = ", ".join(f"#{a}" for a in d_ids[:4])
        lines.append(f"'{w}' (문서 {len(d_ids)}개): {head}, …")
    lines.append("")
    lines.append(f"세 목록을 더하면 {sum(len(idx.postings[vec.vocab_[w]][0]) for w in q_toks)}칸,")
    lines.append(f"점수가 생기는 문서 {len(touched)}개.")
    lines.append(f"나머지 {len(df) - len(touched):,}개는 계산하지 않는다 (0점).")
    ax4.text(0, 1, "\n".join(lines), va="top", fontsize=10.5, linespacing=1.6)

    fig.suptitle("검색 한 번의 실제 계산: 질의 → TF-IDF 벡터 → 코사인 → 순위", fontsize=15)
    fig.savefig(f"{FIG_DIR}/search_walkthrough.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    log(f"역색인: 질의 단어 목록 길이 {[len(idx.postings[vec.vocab_[w]][0]) for w in q_toks]}, "
        f"점수가 생기는 문서 {len(touched)}개 / {len(df):,}")
    return touched


# ---------------------------------------------------------------- 3. 분류 과정 그림
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def draw_logreg(plt, res, df, toks, log):
    W, b = res.model.coef_, res.model.intercept_
    classes = res.labels
    vec = res.vectorizer
    log("\n=== 3. 로지스틱 회귀 안의 계산 ===")
    log(f"가중치 W shape {W.shape} (카테고리 수, Train 어휘 크기), 절편 b shape {b.shape}")

    # 직접 계산한 확률과 sklearn predict_proba가 같은지 (Test 980건 전체)
    Z = res.X_test @ W.T + b
    P = np.exp(Z - Z.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    diff = float(np.abs(P - res.proba).max())
    log(f"직접 계산 softmax(XWᵀ + b) vs sklearn predict_proba: Test 980건 최대 차이 {diff:.2e}, "
        f"예측 일치 {int((np.array(classes)[P.argmax(1)] == res.y_pred).sum())}/980")

    # 설명용 문서: 맞힌 문서 중 확률 0.6~0.8, 토큰 5~7개, Test 순서상 첫 번째
    row = next(r for r in range(len(res.y_test))
               if res.y_test[r] == res.y_pred[r] and 0.6 <= res.proba[r].max() <= 0.8
               and 5 <= len(toks[res.test_idx[r]]) <= 7)
    d = res.test_idx[row]
    x = res.X_test[row]
    nz = np.flatnonzero(x)
    nz = nz[np.argsort(-x[nz])]
    words = [str(vec.terms_[j]) for j in nz]
    contrib = W[:, nz] * x[nz]                       # (7, 단어 수)
    z = contrib.sum(axis=1) + b
    p = softmax(z)
    log(f"\n예시 문서 #{d}: \"{df['text'][d]}\" (실제 {res.y_test[row]})")
    log(f"토큰 {toks[d]} → Train 어휘에 있는 단어의 TF-IDF 값: "
        + ", ".join(f"{w}={x[j]:.3f}" for w, j in zip(words, nz)))
    log(f"{'카테고리':<8}" + "".join(f"{w:>9}" for w in words) + f"{'절편 b':>9}{'점수 z':>9}{'확률 p':>9}")
    for c, cls in enumerate(classes):
        log(f"{cls:<8}" + "".join(f"{v:>+9.3f}" for v in contrib[c]) + f"{b[c]:>+9.3f}{z[c]:>+9.3f}{p[c]:>9.3f}")
    log(f"→ 가장 큰 점수 {classes[int(z.argmax())]}, sklearn 예측 {res.y_pred[row]} (확률 {res.proba[row].max():.3f})")

    fig = plt.figure(figsize=(17, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.6, 1, 1], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    lim = np.abs(contrib).max()
    im = ax.imshow(contrib, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(words)), [f"{w}\nx={x[j]:.2f}" for w, j in zip(words, nz)], fontsize=10)
    ax.set_yticks(range(len(classes)), classes, fontsize=10)
    for i in range(contrib.shape[0]):
        for j in range(contrib.shape[1]):
            ax.text(j, i, f"{contrib[i, j]:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(contrib[i, j]) > lim * 0.6 else "black")
    ax.set_title("① 단어별 몫 = 가중치 w × TF-IDF 값 x  (빨강 = 그 카테고리 쪽으로 민다)", fontsize=11.5)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    order = np.arange(len(classes))[::-1]
    ax2 = fig.add_subplot(gs[1])
    colors = ["#c0392b" if c == int(z.argmax()) else "#95a5a6" for c in order]
    ax2.barh([classes[c] for c in order], z[order], color=colors)
    for k, c in enumerate(order):
        ax2.text(z[c], k, f" {z[c]:+.2f}", va="center", ha="left" if z[c] >= 0 else "right", fontsize=9.5)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_title("② 점수 z = (①의 행 합) + 절편 b", fontsize=11.5)
    pad = (z.max() - z.min()) * 0.35
    ax2.set_xlim(z.min() - pad, z.max() + pad)

    ax3 = fig.add_subplot(gs[2])
    ax3.barh([classes[c] for c in order], p[order], color=colors)
    for k, c in enumerate(order):
        ax3.text(p[c] + 0.01, k, f"{p[c]:.3f}", va="center", fontsize=9.5)
    ax3.set_xlim(0, 1.05)
    ax3.set_title("③ softmax 확률 = e^z / Σ e^z", fontsize=11.5)

    fig.suptitle(f"로지스틱 회귀가 Test 문서 하나를 분류하는 계산: \"{df['text'][d]}\" "
                 f"(실제 {res.y_test[row]}, 예측 {classes[int(z.argmax())]} {p.max():.2f})", fontsize=14)
    fig.savefig(f"{FIG_DIR}/logreg_inside.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # 카테고리별 가장 큰 가중치 단어
    log("\n카테고리마다 가중치가 가장 큰 단어 8개 (이 단어가 나오면 그 카테고리 점수가 오른다)")
    fig, axes = plt.subplots(1, len(classes), figsize=(18, 4.8))
    for c, (cls, ax) in enumerate(zip(classes, axes)):
        top = np.argsort(-W[c])[:8]
        log(f"  {cls:<6}: " + ", ".join(f"{vec.terms_[j]}({W[c, j]:+.2f})" for j in top))
        ax.barh([str(vec.terms_[j]) for j in top][::-1], W[c, top][::-1], color="#2e86c1")
        ax.set_title(cls, fontsize=12)
        ax.tick_params(axis="y", labelsize=10)
        ax.set_xlim(0, W.max() * 1.1)
    fig.suptitle("카테고리마다 가중치가 가장 큰 단어 8개 (Train 3,920건으로 학습, C=1)", fontsize=14)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/logreg_top_words.png", dpi=120)
    plt.close(fig)
    return {"cls_pred": classes[int(z.argmax())], "cls_prob": float(p.max()), "cls_text": short(df["text"][d], 12)}


def main():
    log = Logger("09_architecture.log")
    df, toks = get_corpus("okt")
    engine = SearchEngine(df["id"], df["text"], toks, tokenizer="okt")
    vec = engine.vectorizer
    X = engine.doc_matrix
    nnz = int((X != 0).sum())
    log("=== 1. 전체 구조의 실제 크기 ===")
    log(f"문서 {len(df):,}건 → 어휘 {len(vec.vocab_):,}개 → TF-IDF 행렬 {X.shape}, "
        f"0이 아닌 칸 {nnz:,}개 ({nnz / X.size:.3%}, 문서당 {nnz / len(df):.2f}칸)")
    log(f"밀집 행렬 메모리: {X.nbytes / 1e6:.1f} MB (칸마다 8바이트 × {X.size:,}칸)")

    plt = setup_matplotlib()
    docs = pick_docs(engine, toks)
    touched = draw_search(plt, engine, df, toks, docs, log)

    res = run_classification(toks, df["label"].to_numpy(), C=1.0)
    cls_info = draw_logreg(plt, res, df, toks, log)

    q_toks = engine.tokenize(QUERY)
    post_lens = [len(engine.index.postings[vec.vocab_[w]][0]) for w in q_toks]
    top = docs[0]
    info = {
        "n_docs": len(df), "V": len(vec.vocab_), "V_train": len(res.vectorizer.vocab_),
        "raw": short(df["text"][top], 14), "tokens": str(toks[top][:4])[:-1] + ", …]",
        "idf_text": "\n".join(f"{w}: idf {vec.idf_[vec.vocab_[w]]:.2f}" for w in q_toks),
        "nnz_ratio": nnz / X.size * 100, "nnz_per_doc": nnz / len(df),
        "top_score": float(engine.scores(QUERY)[top]), "top_text": short(df["text"][top], 10),
        "post_lens": post_lens, "touched": sum(post_lens), "full_ops": X.shape[0] * X.shape[1],
        **cls_info,
    }
    draw_architecture(plt, info)
    log(f"\n역색인 목록 길이의 합 {sum(post_lens)}칸, 두 단어 이상 겹친 문서를 한 번씩 세면 {len(touched)}개")
    log("[figures/architecture.png, search_walkthrough.png, logreg_inside.png, logreg_top_words.png 저장]")
    log.close()


if __name__ == "__main__":
    main()
