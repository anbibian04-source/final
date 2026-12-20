"""보고서 그림 만들기 → results/figures/. evaluate.py 결과(results/<exp>/)를 읽어서 그립니다.

실행: python scripts/make_figures.py
"""
import sys
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
from analyze_failure import lifts
from utils.common import ROOT, TEST_KP_DIR, TRAIN_KP_DIR, load_keypoints, load_segments, normalize, video_clips
from evaluate import load_model
from p4_predict import EDGES, frame_probs

OUT = ROOT / "results" / "figures"
NAMES = ["front_kick", "heel_kick", "side_lift"]
COLOR = {"front_kick": "#257de0", "heel_kick": "#f47230", "side_lift": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": next((f for f in ("Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic") if f in have), "DejaVu Sans"),
                     "axes.unicode_minus": False, "font.size": 12, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220})
EXPS = [("E0_baseline", "E0 교수님 MLP, 원본 좌표"), ("E1_normalize", "E1 + 정규화"), ("E2_2d_only", "E2 2D만 (z 제거)"),
        ("E3_mirror", "E3 + 좌우 반전"), ("E4_cnn", "E4 CNN (최종)"), ("E5_gru", "E5 GRU"), ("E7_speed_norm", "E7 CNN + 배속 보정"),
        ("E8_class_weight", "E8 CNN + 클래스 가중치"), ("E9_lower_body", "E9 GRU, 다리만"),
        ("E10_direction", "E10 GRU, 전신 + 방향 특징"), ("E11_direction_lower", "E11 GRU, 다리만 + 방향 특징"), ("E13_cnn_lower", "E13 CNN, 다리만")]


def clips(exp, seed):
    with open(ROOT / "results" / exp / f"seed{seed}_test_clips.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cm(exp):
    m = np.zeros((3, 3), int)
    for s in range(3):
        for r in clips(exp, s):
            m[NAMES.index(r["true"]), NAMES.index(r["pred"])] += 1
    return m


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_experiments():
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    for i, (e, lab) in enumerate(EXPS):
        acc = [np.mean([r["true"] == r["pred"] for r in clips(e, s)]) for s in range(3)]
        c = "#257de0" if e == "E4_cnn" else "#a9c8ee"
        ax.barh(i, np.mean(acc), height=.55, color=c, zorder=2)
        for k, a in enumerate(acc):
            ax.plot(a, i + (k - 1) * .16, "o", ms=5, color=INK, mec="white", mew=.8, zorder=3, clip_on=False)
        ax.text(1.04, i, f"{np.mean(acc):.2f}", va="center", fontweight="bold" if e == "E4_cnn" else "normal")
    ax.set_yticks(range(len(EXPS)), [l for _, l in EXPS]); ax.invert_yaxis()
    ax.set_xlim(0, 1.0); ax.set_xlabel("테스트 정확도 (막대 = 시드 3개 평균, 점 = 시드별)")
    ax.grid(axis="x", color=GRID, zorder=0); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
    save(fig, "experiments")


def fig_cms(name, exps):
    fig, axes = plt.subplots(1, len(exps), figsize=(3.55 * len(exps), 3.5))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f3f7fd", "#257de0"])
    for k, (ax, (e, lab)) in enumerate(zip(axes, exps)):
        m = cm(e); tot = m.sum(1, keepdims=True)
        ax.imshow(m / tot, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=17, fontweight="bold" if i == j else "normal",
                        color="white" if m[i, j] / tot[i, 0] > .6 else (INK if m[i, j] else "#b5b5b5"))
        ax.set_xticks(range(3), ["front", "heel", "side"]); ax.set_yticks(range(3), ["front", "heel", "side"] if k == 0 else [""] * 3)
        ax.set_title(f"{lab}\n{np.trace(m)}/15", fontsize=13); ax.set_xlabel("예측")
        if k == 0:
            ax.set_ylabel("정답")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(.5, 2), minor=True); ax.set_yticks(np.arange(.5, 2), minor=True)
        ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    save(fig, name)


def fig_curves():
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1))
    for s in range(3):
        with open(ROOT / "results" / "E5_gru" / f"seed{s}_history.csv") as f:
            h = list(csv.DictReader(f))
        ep = [int(float(r["epoch"])) for r in h]
        axes[0].plot(ep, [float(r["train_loss"]) for r in h], color="#257de0", lw=1.6, alpha=.9, label="학습" if s == 0 else None)
        axes[0].plot(ep, [float(r["val_loss"]) for r in h], color="#f47230", lw=1.6, alpha=.9, label="검증" if s == 0 else None)
        f1 = [float(r["val_f1"]) for r in h]; b = load_model(ROOT / "checkpoints" / "E5_gru" / f"seed{s}.pth")[1]["best_epoch"] - 1
        axes[1].plot(ep, f1, color="#f47230", lw=1.6, alpha=.9)
        axes[1].plot(ep[b], f1[b], "o", ms=8, color=INK, mec="white", label="저장한 시점" if s == 0 else None, zorder=4)
    axes[0].set_title("손실 (시드 3개)"); axes[1].set_title("검증 macro-F1 (시드 3개)"); axes[1].set_ylim(0, 1.03)
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(axis="y", color=GRID); ax.legend(frameon=False); ax.tick_params(length=0)
    fig.tight_layout(); save(fig, "curves_E5")


def fig_timeline(seed=1):
    model, meta = load_model(ROOT / "checkpoints" / "E4_cnn" / f"seed{seed}.pth")
    frames, motion = load_keypoints(TEST_KP_DIR / "mixed" / "self_popoff.npz")
    p = frame_probs(model, meta, frames, motion, len(frames)); t = np.arange(len(p)) / 24
    fig, ax = plt.subplots(figsize=(11, 3))
    for n in NAMES:
        ax.plot(t, p[:, meta["labels"][n]], color=COLOR[n], lw=1.8, label=n)
    for s, e, lab in load_segments()["self_popoff"]:
        ax.axvspan(s / 24, e / 24, color=COLOR[lab], alpha=.22, lw=0)
        ax.plot([s / 24, e / 24], [1.07, 1.07], color=COLOR[lab], lw=6, solid_capstyle="butt", clip_on=False)
    ax.set_xlim(1, 39); ax.set_ylim(0, 1.1); ax.set_yticks([0, .5, 1]); ax.set_xlabel("영상 시간 (초)"); ax.set_ylabel("확신도")
    ax.grid(axis="y", color=GRID); ax.tick_params(length=0); ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.04))
    save(fig, "timeline_self")


def fig_lift():
    train, test = lifts(); rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for i, n in enumerate(NAMES):
        v = np.array(train[n])
        ax.plot(v, i + rng.uniform(-.13, .13, len(v)), "o", ms=7, color="#b9bec6", mec="white", mew=.8, label="학습 구간" if i == 0 else None)
        w = [x for c, x in test if c == n]
        ax.plot(w, [i + .3] * len(w), "D", ms=9, color=COLOR[n], mec="white", label=None)
    ax.plot([], [], "D", ms=9, color=INK, mec="white", label="직접 촬영 테스트")
    ax.set_yticks(range(3), NAMES); ax.invert_yaxis(); ax.set_xlim(0, 3.2); ax.set_xlabel("발을 든 높이 (몸통 길이 = 1)")
    ax.grid(axis="x", color=GRID); ax.tick_params(length=0); ax.legend(frameon=False, loc="lower right"); ax.spines["left"].set_visible(False)
    save(fig, "foot_lift")


def fig_labels():
    """라벨이 붙은 12개 영상에서, 발이 가장 높은 순간의 뼈대를 동작별로 나란히 (라벨이 같은 동작인지 확인용)."""
    segs = load_segments()
    paths = [p for p in sorted((TRAIN_KP_DIR / "mixed").glob("*.npz")) if p.stem in segs]
    fig, axes = plt.subplots(3, len(paths), figsize=(17.6, 6.3))
    for j, p in enumerate(paths):
        first = {}
        for lab, _, _, clip in video_clips(p, *load_keypoints(p), segs):
            first.setdefault(lab, clip)
        for i, n in enumerate(NAMES):
            m = normalize(first[n]); d = m[:, 27, 1] - m[:, 28, 1]; t = int(np.abs(d).argmax()); q = m[t]
            ax = axes[i, j]; up = {25, 27, 29, 31} if d[t] > 0 else {26, 28, 30, 32}
            for a, b in EDGES:
                hot = a in up or b in up
                ax.plot(q[[a, b], 0], q[[a, b], 1], color=COLOR[n] if hot else "#9aa3ad", lw=3.4 if hot else 2, solid_capstyle="round")
            ax.plot(*q[[7, 8, 0], :2].mean(0), "o", ms=10, color="#9aa3ad")
            ax.set_xlim(-1.6, 1.6); ax.set_ylim(-2.1, 1.9); ax.set_aspect("equal"); ax.axis("off")
            if i == 0:
                ax.set_title(f"영상 {j + 1}", fontsize=13, color=MUTED)
    fig.subplots_adjust(0, 0, 1, .95, .02, .02); save(fig, "label_check")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_experiments()
    fig_cms("cm_story", [("E0_baseline", "E0 기본 MLP"), ("E1_normalize", "E1 + 정규화"), ("E3_mirror", "E3 + 좌우 반전"), ("E4_cnn", "E4 CNN (최종)")])
    fig_cms("cm_legs", [("E5_gru", "E5 전신"), ("E9_lower_body", "E9 다리만"), ("E10_direction", "E10 전신 + 방향"), ("E11_direction_lower", "E11 다리만 + 방향")])
    fig_curves(); fig_timeline(); fig_lift(); fig_labels()
    print("저장: results/figures/")
