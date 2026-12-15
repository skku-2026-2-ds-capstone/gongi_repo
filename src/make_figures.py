import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import EXTERNAL, OUTPUTS

FIG = OUTPUTS / "figures"
BLACK, DARK, MID, LIGHT = "#000000", "#404040", "#8C8C8C", "#C8C8C8"
plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 14, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def fig1_forest():
    gu = pd.read_csv(OUTPUTS / "model_paired_diff.csv")
    gu = gu[gu.comparison.str.startswith("사다리")].set_index("a")
    dn = pd.read_csv(OUTPUTS / "dong_paired_diff.csv").set_index("a")
    rows = [("구 25개 · M1", gu, "M1/linear"), ("구 25개 · M2", gu, "M2/linear"),
            ("동 144개 · M1", dn, "M1/linear"), ("동 144개 · M2", dn, "M2/linear")]
    ys = [3, 2, 0.6, -0.4]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for ax, (m, lab) in zip(axes, [("auc", "AUC 차이 (고위험 선별)"), ("spearman", "ρ 차이 (순위)")]):
        for y, (name, df, key) in zip(ys, rows):
            r = df.loc[key]
            col = BLACK if "M1" in name else MID
            ax.plot([r[f"ci_{m}_lo"], r[f"ci_{m}_hi"]], [y, y], color=col, lw=2.2)
            ax.plot(r[f"diff_{m}"], y, "o", color=col, ms=9)
            ax.text(r[f"diff_{m}"], y + 0.22, f"{r[f'diff_{m}']:+.2f}".replace("-0.00", "0.00"), ha="center",
                    va="bottom", fontsize=12.5, color=col, bbox=dict(fc="white", ec="none", pad=1))
        ax.axvline(0, color=BLACK, lw=1)
        for v in (-0.10, 0.10):
            ax.axvline(v, color="#B0B0B0", lw=1, ls="--")
        ax.set_xlim(-0.65, 0.75)
        ax.set_xlabel(lab)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys, [r[0] for r in rows])
    fig.tight_layout()
    fig.savefig(FIG / "fig1_forest.png", dpi=200)


def fig2_lag_ladder():
    cv = pd.read_csv(OUTPUTS / "dong_lag_ladder.csv")
    cv = cv[cv.condition.str.startswith("기본")].set_index("model")
    tm = pd.read_csv(OUTPUTS / "dong_temporal.csv")
    tm = tm[tm["sample"].str.startswith("b")]
    tm = tm.assign(key=tm.model.str.split(" ").str[0]).set_index("key")
    models = [("M0", "M0 전세가율", LIGHT), ("M1", "M1 + 시장 변화", MID),
              ("P0", "P0 작년 값", DARK), ("P0+M1", "P0 + 시장 변화", BLACK)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (cvm, tmm, lab) in zip(axes, [("spearman", "spearman_2026", "ρ (순위)"),
                                          ("auc", "auc_2026_top_quartile", "AUC (상위 사분위)")]):
        x = np.arange(2)
        for i, (k, name, col) in enumerate(models):
            vals = np.array([cv.loc[k, cvm], tm.loc[k, tmm]])
            m = "spearman" if cvm == "spearman" else "auc"
            lo = np.array([cv.loc[k, f"ci_{m}_lo"], tm.loc[k, f"ci_{m}_lo"]])
            hi = np.array([cv.loc[k, f"ci_{m}_hi"], tm.loc[k, f"ci_{m}_hi"]])
            b = ax.bar(x + (i - 1.5) * 0.2, vals, 0.19, color=col, label=name,
                       yerr=[vals - lo, hi - vals], error_kw=dict(ecolor="#E06000" if col == BLACK else BLACK, lw=1.2, capsize=3))
            for xi, v, h in zip(x + (i - 1.5) * 0.2, vals, hi):
                ax.text(xi, h + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=11.5)
        ax.set_xticks(x, [f"교차검증 2025 (n={int(cv.loc['P0', 'n'])})", f"시점 외 2026 (n={int(tm.loc['P0', 'n'])})"])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(lab)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=12.5, frameon=False)
    fig.text(0.99, 0.01, "막대 위 선: 구를 다시 뽑은 bootstrap 95% CI (2,000회)", ha="right", fontsize=11.5, color=DARK)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.savefig(FIG / "fig2_lag_ladder.png", dpi=200)


def fig3_rq1():
    gu = pd.read_csv(OUTPUTS / "rq1_gu_halfyear.csv")
    halves = sorted(gu.half.unique())
    panels = [("new_share", "신축 비중 (0~1)"), ("jr_cell", "전세가율 (전세÷매매)")]
    style = {"강서구": (BLACK, "-"), "중랑구": (BLACK, "--"), "은평구": (MID, "-"), "동작구": (MID, "--")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (v, lab) in zip(axes, panels):
        w = gu.pivot(index="half", columns="gu", values=v).reindex(halves)
        sep = gu.drop_duplicates("half").set_index("half")[f"sep_{v}"].reindex(halves)
        x = np.arange(len(halves))
        for xi in x[(sep == "high>low").to_numpy()]:
            ax.axvspan(xi - 0.5, xi + 0.5, color="#EDEDED", lw=0, zorder=0)
        for g, (col, ls) in style.items():
            ax.plot(x, w[g], ls, color=col, lw=2, marker="o", ms=3.5, label=g.replace("구", ""))
        hi, lo = w[["강서구", "중랑구"]].iloc[-1].mean(), w[["은평구", "동작구"]].iloc[-1].mean()
        ax.text(0.02, 0.03, f"2023H2 구 평균  고위험 {hi:.2f} · 저위험 {lo:.2f}", transform=ax.transAxes, fontsize=12,
                va="bottom", bbox=dict(fc="white", ec="none", pad=2))
        n = int((sep == "high>low").sum())
        ax.set_title(f"구 단위 완전 분리 {n}/{sep.notna().sum()} 반기 (음영)", fontsize=13.5, loc="left")
        ax.set_xticks(x[::2], [h for h in halves[::2]], rotation=45, fontsize=12)
        ax.set_xlim(-0.6, len(halves) - 0.4)
        ax.set_ylabel(lab)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, [f"{x} (고위험)" if x in ("강서", "중랑") else f"{x} (저위험)" for x in l], loc="upper center",
               ncol=4, fontsize=12.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig3_rq1.png", dpi=200)


def fig4_context():
    g = pd.read_csv(EXTERNAL / "lease_order_dong.csv")
    m = g.groupby("ym").n_aggregate.sum()
    m.index = pd.to_datetime(m.index)
    m = m[m.index >= "2020-01-01"]
    ev = pd.read_csv(EXTERNAL / "events.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(m.index, m.values, width=25, color=LIGHT)
    ax.set_ylabel("서울 임차권등기명령 (집합건물, 건/월)")
    top = m.max()
    lines = [f"{i}  {d:%Y.%m}  {lab}" for i, (d, lab) in enumerate(zip(ev.date, ev.label), 1)]
    groups = ev.assign(n=range(1, len(ev) + 1)).groupby("date").n.apply(lambda x: "·".join(map(str, x)))
    last = {}
    for d, lab in groups.items():
        level = next(k for k in range(4) if d - last.get(k, pd.Timestamp("1900-01-01")) > pd.Timedelta(days=55))
        last[level] = d
        ax.vlines(d, 0, top * (1.04 + 0.085 * level), color="#9A9A9A", lw=0.9, zorder=0.5)
        ax.text(d, top * (1.04 + 0.085 * level), lab, fontsize=12, ha="center", va="bottom", fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.25" if "·" not in lab else "round,pad=0.25", fc="white", ec=DARK, lw=0.8))
    ax.text(0.695, 0.97, "\n".join(lines), transform=ax.transAxes, fontsize=12.5, va="top", ha="left", linespacing=1.5,
            bbox=dict(fc="white", ec="none", pad=2), zorder=5)
    ax.set_ylim(0, top * 1.38)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_context.png", dpi=200)


def fig5_early_warning():
    ew = pd.read_csv(OUTPUTS / "dong_early_warning.csv")
    ew = ew[ew.condition.str.startswith("기본")].set_index("model")
    cv = pd.read_csv(OUTPUTS / "dong_lag_ladder.csv")
    cv = cv[cv.condition.str.startswith("기본")].set_index("model")
    rows = [("P0", "작년 값만"), ("P0+M1", "작년 값 + 시장 피처"), ("M1", "시장 피처만 (M1)"), ("M0", "전세가율만 (M0)")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        for off, src, col, name in [(0.2, ew, LIGHT, f"급증 직전: 2023년 위험 예측 (동 {int(ew.loc['P0', 'n'])}개)"),
                                    (-0.2, cv, BLACK, f"급증 이후: 2025년 위험 예측 (동 {int(cv.loc['P0', 'n'])}개)")]:
            v = src.loc[k, "spearman"]
            ax.barh(y + off, v, height=0.38, color=col, label=name if i == 0 else None)
            ax.plot([src.loc[k, "ci_spearman_lo"], src.loc[k, "ci_spearman_hi"]], [y + off] * 2, color="#E06000", lw=1.3)
            ax.text(src.loc[k, "ci_spearman_hi"] + 0.015, y + off, f"{v:.2f}", va="center", fontsize=12.5)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("예측 정확도 ρ (예측한 위험 순위가 실제와 맞는 정도, 1 = 완벽)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, fontsize=12.5, frameon=False)
    fig.text(0.99, 0.01, "주황 선: 구를 다시 뽑은 bootstrap 95% CI (2,000회)", ha="right", fontsize=11.5, color=DARK)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(FIG / "fig5_early_warning.png", dpi=200)


def fig6_feature_corr():
    fc = pd.read_csv(OUTPUTS / "dong_feature_corr.csv").set_index("feature")
    rows = [("lag_log", "작년 등기명령 비율 (참고)"), ("jr_cell", "전세가율"), ("jeonse_ppsqm_yoy", "㎡당 전세가 변화"),
            ("jr_cell_chg", "전세가율 변화"), ("new_share", "신축 비중")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        r = fc.loc[k]
        col = MID if k == "lag_log" else BLACK if r.ci_lo > 0 or r.ci_hi < 0 else LIGHT
        ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=2.4)
        ax.plot(r.spearman, y, "o", color=col, ms=10)
        ax.text(r.ci_hi + 0.03, y, f"{r.spearman:+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00"),
                va="center", fontsize=12.5, color=col if col != LIGHT else DARK)
    ax.axvline(0, color=BLACK, lw=1)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.7, 1.05)
    ax.set_xlabel("2025 등기명령 비율과의 Spearman ρ (동 144개)")
    fig.text(0.99, 0.01, "선: 구를 다시 뽑은 bootstrap 95% CI (2,000회) · 연한 색 = 구간이 0을 포함", ha="right",
             fontsize=11.5, color=DARK)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig6_feature_corr.png", dpi=200)


def fig7_data_flow():
    from config import PROCESSED, MIN_GU_N
    log = pd.read_csv(OUTPUTS / "cleaning_log.csv")
    first = log.groupby("dataset").apply(lambda x: x[x.rule == x.rule.iloc[0]].n_before.sum(), include_groups=False)
    last = log.groupby("dataset").apply(lambda x: x[x.rule == x.rule.iloc[-1]].n_after.sum(), include_groups=False)
    villa_raw, villa = first["trade"] + first["rent"], last["trade"] + last["rent"]
    other_raw, other = first["apt_rent"] + first["offi_rent"], last["apt_rent"] + last["offi_rent"]
    reg = pd.read_csv(EXTERNAL / "lease_order_dong.csv").assign(unit=lambda x: x.gu + " " + x.dong)
    d = pd.read_csv(PROCESSED / "dong_features.csv")
    both = reg.unit.isin(d.unit)
    y25 = reg.ym.str.startswith("2025")
    share = reg[y25 & both].n_aggregate.sum() / reg[y25].n_aggregate.sum()
    a = d.denom >= MIN_GU_N
    b = a & (d.n_jeonse_rh >= MIN_GU_N)
    val = pd.read_csv(OUTPUTS / "dong_target_validity.csv").rho_vs_hug_rate
    man = lambda n: f"{n / 1e4:,.1f}만"

    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(0, 47)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F2F2F2", ec=MID):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1))
        ax.text(x + 1.2, y + h - 1.4, title, fontsize=11.5, fontweight="bold", va="top", color=BLACK)
        ax.text(x + 1.2, y + h - 5.0, body, fontsize=10.5, va="top", color=DARK, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.1))

    box(0, 33, 30, 13, "① 실거래 (직접 수집)", "국토교통부 Open API\n빌라 매매 · 전월세\n아파트 · 오피스텔 전월세")
    box(35, 33, 30, 13, "정제 R1~R8", f"중복 · 해제 · 이상치 제거\n빌라 {man(villa_raw)} → {man(villa)}\n"
                                     f"아파트 · 오피스텔\n{man(other_raw)} → {man(other)}")
    box(0, 17, 30, 13, "② 임차권등기명령", "법원 등기정보광장 엑셀\n법정동 × 월, 집합건물\n2016.01~2026.09")
    box(35, 17, 30, 13, "구 합계 대조", "같은 통계 Open API(구)와\n서울 합계 비교\n2016~2025 일치")
    box(0, 1, 30, 13, "③ HUG 보증 사고율", "공공데이터포털 엑셀\n서울 25개 구\n2025 · 2026년 6~8월")
    box(35, 1, 30, 13, "대리 지표 확인", f"동 비율을 구로 합쳐 비교\nHUG와 ρ {val.min():.2f}~{val.max():.2f}")
    box(70, 24, 30, 22, "법정동 매칭", f"'구 + 법정동' 이름으로 연결\n등기 {reg.unit.nunique()}개 동 중 "
                                       f"{int(reg.unit[both].nunique())}개 연결\n(2025 신청의 {share:.0%})\n"
                                       "없는 동 = 신청 0건\n동 × 연 피처 · 분자 · 분모", fc="white", ec=DARK)
    box(70, 1, 30, 19, "분석 표본 (동)", f"빌라 거래가 있는 동 {len(d)}\n→ 분모 {MIN_GU_N}건 이상 {int(a.sum())}\n"
                                       f"→ 빌라 전세 {MIN_GU_N}건 이상 {int(b.sum())}\n→ 피처 모두 있음 {int(d.in_sample.sum())}",
        fc="white", ec=DARK)
    for y in (39.5, 23.5, 7.5):
        arrow(30, y, 35, y)
    arrow(65, 39.5, 70, 39.5)
    arrow(65, 23.5, 70, 29)
    arrow(85, 24, 85, 20)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig7_data_flow.png", dpi=200)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig1_forest, fig2_lag_ladder, fig3_rq1, fig4_context, fig5_early_warning, fig6_feature_corr,
              fig7_data_flow):
        f()
        print("saved", f.__name__)


if __name__ == "__main__":
    main()
