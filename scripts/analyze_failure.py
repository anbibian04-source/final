"""틀린 원인 확인: (1) 24fps → 30fps 보정, (2) 발 높이를 학습 구간과 비교, (3) 가만히 서 있을 때의 확신도,
(4) heel_kick 과 side_lift 의 허벅지 벌림 각도 차이.

모델은 다시 학습하지 않습니다. 출력: results/failure_analysis.txt
실행: python scripts/analyze_failure.py          (최종 모델 E4)
      python scripts/analyze_failure.py E5_gru   (다른 실험)
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
from utils.common import ROOT, TEST_KP_DIR, TRAIN_KP_DIR, body_frame, leg_direction_features, load_keypoints, load_segments, make_windows, prepare, resample_speed, video_clips
from evaluate import load_model, predict_windows
from p4_predict import frame_probs

EXP, TEST, TEST_FPS = "E4_cnn", "self_popoff", 24


def foot_lift(clip):
    """두 발목 높이 차이의 최댓값 / 몸통 길이 = 발을 얼마나 높이 들었는지."""
    torso = np.linalg.norm((clip[:, 11] + clip[:, 12]) / 2 - (clip[:, 23] + clip[:, 24]) / 2, axis=1).mean()
    return float((np.abs(clip[:, 27, 1] - clip[:, 28, 1]) / torso).max())


def lifts():
    segs, train = load_segments(), {}
    for p in sorted((TRAIN_KP_DIR / "mixed").glob("*.npz")):
        for c, _, _, clip in video_clips(p, *load_keypoints(p), segs):
            train.setdefault(c, []).append(foot_lift(clip))
    p = TEST_KP_DIR / "mixed" / f"{TEST}.npz"
    return train, [(c, foot_lift(clip)) for c, _, _, clip in video_clips(p, *load_keypoints(p), segs)]


def abduction(clip):
    """발이 가장 높은 순간, 든 다리의 허벅지가 바깥으로 벌어진 각도(도)."""
    d = clip[:, 27, 1] - clip[:, 28, 1]
    t = int(np.abs(d).argmax())
    return float(np.degrees(leg_direction_features(body_frame(clip))[t, 0 if d[t] > 0 else 5]))


def main():
    out = []
    p = TEST_KP_DIR / "mixed" / f"{TEST}.npz"
    frames, motion = load_keypoints(p)
    clips = video_clips(p, frames, motion, load_segments())
    out.append("(1) fps 보정: 구간마다 정답 확률 (원본 24fps → 30fps 로 보간)")
    for seed in range(3):
        model, meta = load_model(ROOT / "checkpoints" / EXP / f"seed{seed}.pth")
        for c, s, e, clip in clips:
            q = []
            for x in (clip, resample_speed(clip, 30 / TEST_FPS)):
                pr = predict_windows(model, meta, make_windows(prepare(x, meta["data_cfg"]), meta["seq_len"], meta["data_cfg"]["stride"])).mean(0)
                q.append(f"{pr[meta['labels'][c]]:.2f} {'O' if pr.argmax() == meta['labels'][c] else 'X'}")
            out.append(f"  seed{seed} {s}-{e} {c}: {q[0]} → {q[1]}")
    train, test = lifts()
    out.append("(2) 발 높이 (몸통 길이 = 1)")
    for c, v in train.items():
        out.append(f"  학습 {c}: 최소 {min(v):.2f} 중앙 {np.median(v):.2f} 최대 {max(v):.2f} (n={len(v)})")
    out += [f"  테스트 {c}: {v:.2f}" for c, v in test]
    out.append("(3) 가만히 서 있는 프레임(1.7~2.4초)의 최대 확률")
    for seed in range(3):
        model, meta = load_model(ROOT / "checkpoints" / EXP / f"seed{seed}.pth")
        pr = frame_probs(model, meta, frames, motion, int(frames[-1]) + 1)[40:58]
        names = {v: k for k, v in meta["labels"].items()}
        out.append(f"  seed{seed}: {names[int(pr.mean(0).argmax())]} {pr.mean(0).max():.2f}")
    out.append("(3-1) 라벨이 없는 춤 구간에서 최대 확률이 0.9 를 넘는 프레임 비율")
    free = np.ones(int(frames[-1]) + 1, bool); free[:29] = False
    for _, s, e, _ in clips:
        free[s:e + 30] = False
    for seed in range(3):
        model, meta = load_model(ROOT / "checkpoints" / EXP / f"seed{seed}.pth")
        pr = frame_probs(model, meta, frames, motion, len(free))[free]
        out.append(f"  seed{seed}: {np.nanmean(pr.max(1) > .9):.2f}")
    out.append("(4) 허벅지 벌림 각도 평균 (학습·검증 구간, 바깥 = +)")
    ang = {}
    for q in sorted((TRAIN_KP_DIR / "mixed").glob("*.npz")):
        for c, _, _, clip in video_clips(q, *load_keypoints(q), load_segments()):
            ang.setdefault(c, []).append(abduction(clip))
    out += [f"  {c}: {np.mean(ang[c]):.1f}도 (n={len(ang[c])})" for c in ("heel_kick", "side_lift")]
    txt = "\n".join(out)
    (ROOT / "results" / ("failure_analysis.txt" if EXP == "E4_cnn" else f"failure_analysis_{EXP}.txt")).write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    EXP = sys.argv[1] if len(sys.argv) > 1 else EXP
    main()
