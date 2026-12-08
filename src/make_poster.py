import argparse
import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import qrcode
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

from config import OUTPUTS

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/skku-2026-2-ds-capstone/gongi_repo"

for _f in glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Windows\Fonts\Pretendard-*.otf")) + \
        glob.glob(r"C:\Windows\Fonts\Pretendard-*.otf"):
    font_manager.fontManager.addfont(_f)
FONT = "Pretendard" if any("Pretendard" in f.name for f in font_manager.fontManager.ttflist) else "Malgun Gothic"

NAVY, TEAL, SLATE, INK, BOX, LINE, OWN = "#143D57", "#168C91", "#4A5F6B", "#16242E", "#ECEFF1", "#D8E2E8", "#B00020"
TEAL_L, TEAL_M, NAVY_L, NAVY_M, GRAY = "#A9D8D9", "#5FB3B6", "#C3CDD4", "#7D93A3", "#8B9CA8"
PAGE, SHADOW, GRID, TINT_T, TINT_N = "#F2F5F7", "#DDE5EA", "#E7EDF1", "#E6F3F3", "#E8EDF2"
WATERMARK = "#24506D"
W, H, M, G = 594, 841, 16, 9
TAGS = {"주 분석": NAVY, "확장": NAVY_M, "사후": TEAL, "탐색": GRAY, "한계": SLATE, "시사점": TEAL}


def house(ax, x0, top, size, K, color=WATERMARK):
    sc = size / 840
    P = lambda x, y: (x0 + (x - 1040) * sc, top - (y - 110) * sc)
    lw = lambda px: px * sc * 72 / 25.4 * K / (841 / 297)
    kw = dict(color=color, solid_capstyle="round", solid_joinstyle="round", zorder=1)
    roof = [P(*p) for p in [(1190, 785), (1190, 565), (1072, 565), (1072, 505), (1515, 135), (1765, 345)]]
    ax.plot(*zip(*roof), lw=lw(24), **kw)
    cx, cy = P(1412, 465)
    ax.add_patch(Circle((cx, cy), 110 * sc, fill=False, ec=color, lw=lw(22), zorder=1))
    ax.plot(*zip(P(1335, 545), P(1268, 612)), lw=lw(46), **kw)
    ax.plot(*zip(P(1412, 405), P(1412, 485)), lw=lw(30), color=color, solid_capstyle="butt", zorder=1)
    ax.add_patch(Circle(P(1412, 520), 12 * sc, fc=color, ec="none", zorder=1))
    for xa, ya, xb in [(1168, 812, 1275), (1376, 662, 1482), (1573, 515, 1680), (1778, 362, 1886)]:
        (ax_, ay), (bx_, by) = P(xa, 938), P(xb, ya)
        ax.add_patch(Rectangle((ax_, ay), bx_ - ax_, by - ay, fc=color, ec="none", zorder=1))


def build(sketch):
    K = 1.0 if sketch else 841 / 297
    pt = lambda x: x * K
    BODY, CAP, FIG_, HEAD_, LAB_ = 8.2, 7.8, 7.4, 13.4, 8.0
    FIGT, HEAD = pt(FIG_), pt(HEAD_)
    plt.rcParams.update({"font.family": FONT, "font.weight": "medium", "axes.unicode_minus": False, "font.size": FIGT,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                         "axes.linewidth": pt(0.9), "xtick.major.width": pt(0.9), "ytick.major.width": pt(0.9),
                         "xtick.major.size": pt(3.5), "ytick.major.size": pt(3.5), "axes.facecolor": "none",
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.labelsize": FIGT, "ytick.labelsize": FIGT, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8.27 * K, 11.69 * K))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, fc=PAGE, ec="none", zorder=0))
    line = lambda s: s * 1.42
    TOP = 47

    def sub(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    def rbox(x, y, w, h, fc=BOX, ec="none", lw=0.0, r=4):
        ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec,
                                    lw=pt(lw), mutation_aspect=1))

    def card(x, y, w, h, num, label, head, owner=None, fc="white", accent=TEAL):
        rbox(x + 1.0, y - 1.4, w, h, fc=SHADOW, r=5)
        rbox(x, y, w, h, fc=fc, r=5)
        ax.add_patch(Circle((x + 14, y + h - 12), 6.2, fc=accent, ec="none", zorder=2))
        ax.text(x + 14, y + h - 12.3, num, fontsize=pt(LAB_), fontweight="bold", color="white", ha="center", va="center",
                zorder=3)
        ax.text(x + 24, y + h - 12.3, label, fontsize=pt(LAB_), fontweight="bold", color=accent, va="center")
        ax.text(x + 8, y + h - 24, head, fontsize=HEAD, fontweight="bold", color=NAVY, va="top")
        if sketch and owner:
            ax.text(x + w - 5, y + 3, f"담당: {owner}", fontsize=pt(5.5), color=OWN, ha="right", va="bottom")

    def finding(x, y, w, s, color=NAVY):
        h = 15
        rbox(x, y - h, w, h, r=3)
        ax.add_patch(Rectangle((x, y - h + 3), 2.4, h - 6, fc=color, ec="none", zorder=2))
        ax.text(x + 8, y - h / 2, s, fontsize=pt(CAP), fontweight="bold", color=NAVY, va="center")
        return h

    def axfix(a):
        for t in a.get_xticklabels() + a.get_yticklabels():
            t.set_fontweight("semibold")
            t.set_color(INK)
        a.xaxis.label.set_fontweight("semibold")
        a.xaxis.label.set_color(SLATE)

    cv = pd.read_csv(OUTPUTS / "dong_lag_ladder.csv")
    cv = cv[cv.condition.str.startswith("기본")].set_index("model")
    ew = pd.read_csv(OUTPUTS / "dong_early_warning.csv")
    ew = ew[ew.condition.str.startswith("기본")].set_index("model")
    sens = pd.read_csv(OUTPUTS / "dong_early_warning_sens.csv")
    dense = sens[sens.check.str.startswith("b") & sens.period.str.startswith("급증 직전")].set_index("model")
    p0_after, m1_after = cv.loc["P0", "spearman"], cv.loc["M1", "spearman"]
    n_dense = int(dense.loc["P0", "n"])
    gu = pd.read_csv(OUTPUTS / "model_paired_diff.csv")
    gu = gu[gu.comparison.str.startswith("사다리") & (gu.jr == "jr_cell")].set_index("a")
    dn = pd.read_csv(OUTPUTS / "dong_paired_diff.csv").set_index("a")
    fe = pd.read_csv(OUTPUTS / "dong_fixed_effects.csv")
    feM = fe[fe.spec.str.startswith("주")].set_index("feature")
    feN = fe[fe.spec.str.contains("없음")].set_index("feature")
    jr = feM.loc["jr_cell"]
    vl = pd.read_csv(OUTPUTS / "dong_villa.csv")
    vl = vl[vl.check.str.startswith("주")].set_index("model")
    six = pd.read_csv(OUTPUTS / "rq1_six_test.csv")
    six_ns = six[(six.variable == "new_share") & six.comparison.str.startswith("주")].iloc[0]
    lagd = pd.read_csv(OUTPUTS / "dong_lag_diff.csv")
    pm_main = lagd[lagd.condition.str.startswith("기본") & (lagd.a == "P0+M1")].diff_spearman.iloc[0]
    vdf = pd.read_csv(OUTPUTS / "dong_villa_diff.csv")
    eth = pd.read_csv(OUTPUTS / "dong_ew_threshold.csv")
    pm_max = max(abs(pm_main), vdf[vdf.check.str.startswith("주") & (vdf.a == "P0+M1")].diff_spearman.abs().max(),
                 eth[eth.model == "P0+M1"].diff_spearman.abs().max())
    p0_sparse = eth[(eth.model == "P0") & (eth.check == "작년 3건 이상") & eth.period.str.startswith("급증 직전")].spearman.iloc[0]

    if sketch:
        ax.text(M, H - 5, "포스터 스케치 · 공.이. · 레이아웃 B+C 혼합 · A1 594×841mm 비율 · 글자 크기는 A1 인쇄 기준 "
                          "(본문 23pt, 그림 21pt)", fontsize=pt(5.8), color=SLATE, va="top")

    th = 104
    y0 = H - M - th
    rbox(M, y0, W - 2 * M, th, fc=NAVY, r=6)
    qs = 66
    qx = W - M - 12 - qs
    house(ax, qx - 92, y0 + th - 12, 84, K)
    ax.add_patch(Rectangle((M + 14, y0 + th - 9.5), 30, 1.6, fc=TEAL, ec="none", zorder=2))
    ax.text(M + 14, y0 + th - 13, "데이터사이언스캡스톤 2026-2  ·  서울 전세보증 사고 위험지역의 시장 특성 분석",
            fontsize=pt(8.0), color=TEAL_L, va="top", fontweight="bold")
    head_txt, num_txt = "작년 위험이 내년 위험의 가장 강한 신호였다", f"  ρ {p0_after:.2f} vs 시장 피처 {m1_after:.2f}"
    for size in np.arange(21, 15.4, -0.3):
        h1t = ax.text(M + 14, y0 + th - 27, head_txt, fontsize=pt(size), fontweight="bold", color="white", va="top")
        fig.canvas.draw()
        hb = h1t.get_window_extent().transformed(ax.transData.inverted())
        h2t = ax.text(hb.x1, y0 + th - 27, num_txt, fontsize=pt(size * 0.82), fontweight="bold", color=TEAL_L, va="top")
        fig.canvas.draw()
        if h2t.get_window_extent().transformed(ax.transData.inverted()).x1 <= qx - 10:
            break
        h1t.remove()
        h2t.remove()
    t1 = ax.text(M + 14, y0 + 40, "예측은 작년 값", fontsize=pt(13), fontweight="bold", color=TEAL_L, va="center")
    fig.canvas.draw()
    bb = t1.get_window_extent().transformed(ax.transData.inverted())
    ax.text(bb.x1 + 3, y0 + 40, "·  설명은 전세가율", fontsize=pt(13), fontweight="bold", color="white", va="center")
    ax.text(M + 14, y0 + 21, "타깃: 동별 임차권등기명령 비율 (HUG 사고율의 대리 지표, 구 단위 ρ 0.61~0.73)  ·  피처: 빌라 실거래",
            fontsize=pt(7.4), color="white", va="center")
    ax.text(M + 14, y0 + 9, "4조 공.이.  김상호 · 박채영 · 정다현 · 이예서", fontsize=pt(7.0), color=TEAL_L, va="center")
    rbox(qx - 4, y0 + 16, qs + 8, qs + 8, fc="white", r=4)
    ax.imshow(qrcode.make(REPO, border=1).convert("RGB"), extent=(qx, qx + qs, y0 + 20, y0 + 20 + qs), zorder=3)
    ax.text(qx + qs / 2, y0 + 9, "코드 · 재현", fontsize=pt(6.6), color=TEAL_L, ha="center", va="center", fontweight="bold")

    h1 = 146
    y1 = y0 - G - h1
    cw = (W - 2 * M - 2 * G) / 3
    x1, x2, x3 = M, M + cw + G, M + 2 * (cw + G)
    card(x1, y1, cw, h1, "1", "Question", "문제와 질문", owner="박채영")
    ax.text(x1 + 8, y1 + h1 - TOP, "서울 임차권등기명령\n2022 → 2023년 4배", fontsize=pt(BODY), va="top", linespacing=1.4)
    for i, (k, q) in enumerate([("RQ1", "위험 지역은 사고 전에\n어떤 시장이었나?"), ("RQ2", "시장 피처를 더하면\n위험 지역을 더 잘 고르나?")]):
        yy = y1 + h1 - TOP - 29 - i * 35
        rbox(x1 + 8, yy - 31, cw - 16, 31, r=3)
        rbox(x1 + 12, yy - 23, 24, 15, fc=TEAL, r=3)
        ax.text(x1 + 24, yy - 15.5, k, fontsize=pt(CAP), fontweight="bold", color="white", va="center", ha="center")
        ax.text(x1 + 41, yy - 15.5, q, fontsize=pt(CAP), color=INK, va="center", linespacing=1.3)

    card(x2, y1, cw, h1, "2", "Data", "자료 흐름", owner="김상호")
    flow = [("빌라 실거래 (국토부)", "105.3만 → 정제 100.6만 건"), ("피처 (동 × 연도)", "전세가율 · 가격 변화 · 신축"),
            ("분석 단위", "구 25개 · 동 144개")]
    fy = y1 + h1 - TOP
    for i, (a, b) in enumerate(flow):
        rbox(x2 + 8, fy - 28, cw - 16, 28, r=3)
        ax.add_patch(Rectangle((x2 + 8, fy - 25), 2.4, 22, fc=TEAL, ec="none", zorder=2))
        ax.text(x2 + 15, fy - 4, a, fontsize=pt(CAP), fontweight="bold", va="top", color=NAVY)
        ax.text(x2 + 15, fy - 16, b, fontsize=pt(CAP), va="top")
        if i < 2:
            ax.add_patch(FancyArrowPatch((x2 + cw / 2, fy - 28.5), (x2 + cw / 2, fy - 34), arrowstyle="-|>",
                                         mutation_scale=pt(8), color=SLATE, lw=pt(1.1)))
        fy -= 34.5

    card(x3, y1, cw, h1, "3", "Method", "방법: 모형 사다리", owner="정다현")
    lad = [("P0", "작년 등기명령 비율", TEAL), ("M0", "전세가율 (기준선)", GRAY),
           ("M1", "+ 가격 · 전세가율 변화", NAVY), ("M2", "+ 신축 비중", NAVY)]
    ly = y1 + h1 - TOP
    for k, lab, col in lad:
        rbox(x3 + 8, ly - 16, 27, 16, fc=col, r=2.5)
        ax.text(x3 + 21.5, ly - 8, k, fontsize=pt(CAP), color="white", ha="center", va="center", fontweight="bold")
        ax.text(x3 + 41, ly - 8, lab, fontsize=pt(CAP), va="center")
        ly -= 19
    ax.text(x3 + 8, ly - 3, "구를 통째로 빼는 교차검증\n최소 의미 차이 0.10 사전 고정", fontsize=pt(CAP), color=SLATE, va="top",
            linespacing=1.4)

    h2 = 286
    y2 = y1 - G - h2
    wa = (W - 2 * M - G) / 2
    xe = M + wa + G
    we = W - M - xe
    card(M, y2, wa, h2, "4", "예측 · 사후 (작년 값과 비교)", "예측: 작년 값이 가장 강한 신호", owner="정다현",
         fc="white", accent=TEAL)
    rows = [("P0", "작년 값만"), ("P0+M1", "작년 값\n+ 시장 피처"), ("M1", "시장 피처만")]
    fa = sub(M + 80, y2 + 64, wa - 92, h2 - TOP - 80)
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        p0 = k.startswith("P0")
        dark = TEAL
        for off, src, col in [(0.28, ew, TEAL_L), (0.0, dense, TEAL_M), (-0.28, cv, dark)]:
            v = src.loc[k, "spearman"]
            fa.barh(y + off, v, height=0.27, color=col)
            fa.plot([src.loc[k, "ci_spearman_lo"], src.loc[k, "ci_spearman_hi"]], [y + off] * 2, color=INK, lw=pt(0.8))
            light = col == TEAL_L
            fa.text(0.02, y + off, f"{v:.2f}", va="center", ha="left", fontsize=FIGT - pt(0.6),
                    color=INK if light else "white", fontweight="bold")
    fa.set_yticks(range(len(rows)), [r[1] for r in rows][::-1])
    fa.tick_params(axis="y", length=0)
    fa.spines["left"].set_visible(False)
    fa.grid(axis="x", color=GRID, lw=pt(0.8))
    fa.set_axisbelow(True)
    fa.set_xlim(0, 1.1)
    fa.set_xticks([0, 0.5, 1.0])
    fa.set_ylim(-0.6, len(rows) - 0.4)
    fa.set_xlabel("ρ: 예측 순위가 실제 순위와 비슷한 정도 (1 = 완벽)\n막대 안 숫자 = ρ · 가는 선 = 95% 구간", fontsize=FIGT - pt(0.3))
    leg = fa.legend(handles=[Patch(color=TEAL_L, label=f"급증 직전 (동 {int(ew.loc['P0', 'n'])})"),
                             Patch(color=TEAL_M, label=f"직전, 작년 6건+ (동 {n_dense})"),
                             Patch(color=TEAL, label=f"급증 이후 (동 {int(cv.loc['P0', 'n'])})")],
                    loc="lower left", bbox_to_anchor=(-0.34, 1.0), ncol=3, fontsize=FIGT - pt(0.6), frameon=False,
                    handlelength=0.9, columnspacing=0.7, handletextpad=0.35)
    for t in leg.get_texts():
        t.set_fontweight("semibold")
    axfix(fa)
    finding(M + 8, y2 + 23, wa - 16, "그림 A. 시장 피처가 작년 값을 넘는다는 근거 없음", TEAL)

    card(xe, y2, we, h2, "5", "설명 · 구 고정효과 (같은 구 안끼리)", "설명: 전세가율 높은 동일수록 위험", owner="이예서",
         fc="white", accent=NAVY)
    names = [("jr_cell", "전세가율"), ("jeonse_ppsqm_yoy", "전셋값 변화"), ("jr_cell_chg", "전세가율 변화"),
             ("new_share", "신축 비중")]
    ff = sub(xe + 74, y2 + 64, we - 92, h2 - TOP - 80)
    for i, (k, lab) in enumerate(names):
        y = len(names) - 1 - i
        for off, src, col, ms in [(0.16, feN, GRAY, 7), (-0.16, feM, NAVY if feM.loc[k, "explains"] else NAVY_M, 9)]:
            r = src.loc[k]
            ff.plot([r.ci_lo, r.ci_hi], [y + off] * 2, color=col, lw=pt(2.2), solid_capstyle="round")
            ff.plot(r.coef_per_sd, y + off, "o", color=col, ms=pt(ms * 0.62))
        r = feM.loc[k]
        ff.text(r.ci_hi + 0.03, y - 0.16, f"{r.coef_per_sd:+.2f}", va="center", fontsize=FIGT,
                color=NAVY if r.explains else NAVY_M, fontweight="bold")
    ff.axvline(0, color=INK, lw=pt(0.9))
    ff.set_yticks(range(len(names)), [n[1] for n in names][::-1])
    ff.tick_params(axis="y", length=0)
    ff.spines["left"].set_visible(False)
    ff.grid(axis="x", color=GRID, lw=pt(0.8))
    ff.set_axisbelow(True)
    ff.set_xlim(-0.4, 0.62)
    ff.set_xticks([-0.2, 0, 0.2, 0.4])
    ff.set_ylim(-0.6, len(names) - 0.4)
    ff.set_xlabel("1 표준편차당 계수 (0보다 크면 위험과 함께 높음)\n점 = 계수 · 선 = 95% 구간", fontsize=FIGT - pt(0.3))
    leg = ff.legend(handles=[plt.Line2D([], [], color=GRAY, marker="o", lw=pt(2.2), ms=pt(4.3), label="구 사이 포함"),
                             plt.Line2D([], [], color=NAVY, marker="o", lw=pt(2.2), ms=pt(5.6), label="같은 구 안 (주)")],
                    loc="lower left", bbox_to_anchor=(-0.3, 1.0), ncol=2, fontsize=FIGT - pt(0.6), frameon=False,
                    handlelength=1.4, columnspacing=1.0)
    for t in leg.get_texts():
        t.set_fontweight("semibold")
    axfix(ff)
    finding(xe + 8, y2 + 23, we - 16, "그림 B. 같은 구 안에서도 남은 것은 전세가율 하나", NAVY)

    y4 = M + (0 if sketch else 10)
    h4 = y2 - G - y4
    wr = 236
    xt = M + wr + G
    wt = W - M - xt
    card(M, y4, wr, h4, "6", "RQ1 · 탐색", "신축 비중: 4개 구에서만 차이", owner="이예서", accent=GRAY)
    g = pd.read_csv(OUTPUTS / "rq1_gu_halfyear.csv")
    halves = sorted(g.half.unique())
    w = g.pivot(index="half", columns="gu", values="new_share").reindex(halves)
    sep = g.drop_duplicates("half").set_index("half")["sep_new_share"].reindex(halves)
    fc = sub(M + 30, y4 + 44, wr - 62, h4 - TOP - 54)
    x = np.arange(len(halves))
    for xi in x[(sep == "high>low").to_numpy()]:
        fc.axvspan(xi - 0.5, xi + 0.5, color="#F1F5F7", lw=0, zorder=0)
    nudge = {"강서구": 0.02, "동작구": 0.03, "은평구": -0.04}
    for gname, col in [("강서구", NAVY), ("중랑구", "#3C78A8"), ("은평구", "#BB6C38"), ("동작구", "#E3A97F")]:
        fc.plot(x, w[gname], "-", color=col, lw=pt(2.2 if gname in ("강서구", "중랑구") else 1.9))
        fc.text(x[-1] + 0.4, w[gname].iloc[-1] + nudge.get(gname, 0), gname[:-1], color=col, fontsize=FIGT - pt(0.4),
                va="center", fontweight="bold")
    ticks = [i for i, h in enumerate(halves) if h.endswith("H1") and int(h[:4]) % 2 == 0]
    fc.set_xticks(ticks, [halves[i][:4] for i in ticks])
    fc.set_xlim(-0.5, len(halves) + 2.6)
    fc.grid(axis="y", color=GRID, lw=pt(0.8))
    fc.set_axisbelow(True)
    fc.set_title("신축 비중 · 남색 = 고위험 구 · 주황 = 저위험 구", loc="left", fontsize=FIGT - pt(0.3), fontweight="semibold", color=SLATE, pad=pt(4))
    fc.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axfix(fc)
    finding(M + 8, y4 + 23, wr - 16, "그림 C. 고위험 강서·중랑 > 저위험 은평·동작", GRAY)

    card(xt, y4, wt, h4, "7", "Conclusion · 수치는 이 표에만", "결론", owner="김상호", fc="white", accent=NAVY)
    gauc, dauc = gu.loc["M1/linear", "diff_auc"], dn.loc["M1/linear", "diff_auc"]
    table = [("사후", "예측", f"작년 값 ρ {p0_after:.2f} > 시장 피처 {m1_after:.2f}", TINT_T),
             ("주 분석", "RQ2 · 구 25개", f"개선 근거 없음 (AUC {gauc:+.2f}, 민감도에서 유지 안 됨)", None),
             ("확장", "빌라 동 56개", f"작년 값 {vl.loc['P0', 'spearman']:.2f} > 시장 피처 {vl.loc['M1', 'spearman']:.2f}", None),
             ("확장", "설명", f"같은 구 안에서 전세가율 {jr.coef_per_sd:+.2f} ({jr.ci_lo:.2f}~{jr.ci_hi:.2f})", TINT_N),
             ("탐색", "RQ1", f"4개 구 15/16 반기 · 6 대 6은 p = {six_ns.p_perm:.3f}".replace("p = 0.", "p = ."), None),
             ("한계", "범위", f"대리 타깃 · 빌라 피처 · 신청 드문 동 작년 값 {p0_sparse:.2f}", None),
             ("시사점", "활용", f"작년 값만 ρ {p0_after:.2f}, 피처 더한 개선 {pm_max:.2f} 이내", TINT_T)]
    top, bottom, gap = y4 + h4 - TOP + 2, y4 + 8, 2.2
    rh = (top - bottom - gap * (len(table) - 1)) / len(table)
    for i, (tag, k, v, fcol) in enumerate(table):
        yt = top - i * (rh + gap)
        rbox(xt + 8, yt - rh, wt - 16, rh, fc=fcol or BOX, r=3)
        rbox(xt + 12, yt - rh / 2 - 6.5, 30, 13, fc=TAGS[tag], r=3)
        ax.text(xt + 27, yt - rh / 2, tag, fontsize=pt(6.4), fontweight="bold", color="white", ha="center", va="center")
        ax.text(xt + 47, yt - rh / 2, k, fontsize=pt(CAP), fontweight="bold", color=NAVY, va="center")
        ax.text(xt + 104, yt - rh / 2, v, fontsize=pt(CAP), color=INK, va="center")

    if sketch:
        ax.text(M, 4, "읽는 순서 1→7  ·  3초: 제목  ·  30초: 그림 A·B 발견 한 줄  ·  3분: 상자 1~3, 결론 표  ·  담당은 보고서 역할 분담 기준",
                fontsize=pt(5.5), color=OWN, va="bottom")
    else:
        ax.text(M, M + 3, "자료: 국토교통부 실거래가 공개 API (공공데이터포털) · 법원 등기정보광장 임차권등기명령 · "
                          "주택도시보증공사 지역별 전세금반환보증 사고현황 (공공데이터포털 15134221)",
                fontsize=pt(5.0), color=SLATE, va="top")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketch", action="store_true", help="A4 스케치 (담당 표시)")
    args = ap.parse_args()
    out = REPO_ROOT / "materials" / "poster" / ("poster_sketch.pdf" if args.sketch else "poster_draft.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    build(args.sketch).savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
