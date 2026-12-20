"""p4. 예측 + 데모 영상 만들기. (교수님 p4_predict.py 를 확장)

1) 키포인트로 실행 (영상 필요 없음, 레포만 있으면 됨)
   test_keypoints 의 관절 좌표로 막대 사람이 춤추고, 순간마다 예측한 동작을 함께 보여 줌.
   동작 구간마다 정답과 예측도 글자로 출력.
     python scripts/p4_predict.py            → MP4 저장
     python scripts/p4_predict.py --show     → 창을 띄워 바로 재생 (q 로 닫기)
2) 영상으로 실행 (한 사람의 전신이 나오는 내 영상)
     python scripts/p4_predict.py --video 내영상.mp4

화면: 예측 라벨, 클래스별 확신도 막대, 스켈레톤. 정답(segments.csv)이 있는 구간은 맞으면 초록, 틀리면 빨강 + WRONG, 없으면 회색
출력: results/demo/<이름>_<exp>.mp4, .csv (프레임별 확률). GitHub 에는 올리지 않음
"""
import sys
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
from utils.common import ROOT, load_keypoints, load_segments, make_windows, prepare, video_clips
from evaluate import load_model, predict_windows

EDGES = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]
COLORS = [(66, 135, 245), (245, 150, 66), (80, 190, 90), (200, 80, 200), (60, 60, 220)]


NO_KICK = "no kick"


def ankle_motion(motion, k=15):
    """최근 k프레임 동안 발목(골반 기준)이 움직인 범위 / 몸통 길이 → (T,).

    모델에는 '동작 외' 클래스가 없어서 가만히 서 있어도 셋 중 하나를 높은 확률로 답함.
    확률로는 걸러지지 않아서, 발이 거의 안 움직인 때를 따로 표시하는 데 씀(화면 표시용, 정확도 계산에는 안 씀).
    """
    pelvis = (motion[:, 23] + motion[:, 24]) / 2
    torso = np.linalg.norm((motion[:, 11] + motion[:, 12]) / 2 - pelvis, axis=1)
    out = np.zeros(len(motion))
    for i in range(len(motion)):
        a = max(0, i - k + 1)
        ank = (motion[a:i + 1][:, [27, 28]] - pelvis[a:i + 1, None]) / max(torso[a:i + 1].mean(), 1e-6)
        out[i] = np.linalg.norm(ank.max(0) - ank.min(0), axis=1).max()
    return out


def extract_with_2d(video_path):
    """프레임마다 3D(world) 와 화면용 2D 를 같이 뽑음."""
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(model_complexity=2, smooth_landmarks=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames, kp3d, kp2d, idx = [], [], {}, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        r = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if r.pose_world_landmarks:
            frames.append(idx)
            kp3d.append([[l.x, -l.y, l.z] for l in r.pose_world_landmarks.landmark])
            kp2d[idx] = [(l.x, l.y) for l in r.pose_landmarks.landmark]
        idx += 1
    cap.release()
    return fps, np.array(frames), np.array(kp3d, np.float32), kp2d


def frame_probs(model, meta, frames, motion, n_total, step=1):
    """창의 마지막 프레임 시점에 예측을 붙임 → 각 프레임의 '방금 30프레임' 예측."""
    L = meta["seq_len"]
    x = prepare(motion, meta["data_cfg"])
    probs = np.full((n_total, len(meta["labels"])), np.nan, np.float32)
    ends = list(range(L - 1, len(x), step))
    if not ends:
        return probs
    windows = np.stack([x[e - L + 1:e + 1] for e in ends])
    p = predict_windows(model, meta, windows)
    for e, pe in zip(ends, p):
        probs[frames[e]] = pe
    # 사이 프레임은 직전 예측 유지
    last = None
    for i in range(n_total):
        if np.isnan(probs[i, 0]):
            if last is not None:
                probs[i] = last
        else:
            last = probs[i]
    return probs


def draw_overlay(fr, p, names, true, scale):
    """예측 라벨, 확신도 막대, 틀림 표시를 프레임에 그림."""
    H, W = fr.shape[:2]
    if p is not None and not np.isnan(p[0]):
        k = int(p.argmax())
        wrong = true is not None and names[k] != true
        color = (0, 0, 255) if wrong else (0, 200, 0) if true else (200, 200, 200)   # 빨강 틀림, 초록 맞음, 회색 정답 없는 구간
        cv2.rectangle(fr, (0, 0), (W - 1, H - 1), color, max(4, int(10 * scale)) if wrong else 2)
        cv2.putText(fr, f"{names[k]}  {p[k]*100:.0f}%", (int(20 * scale), int(60 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6 * scale, color, max(2, int(4 * scale)))
        if wrong:
            cv2.putText(fr, f"WRONG (true: {true})", (int(20 * scale), int(110 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0 * scale, (0, 0, 255), max(2, int(3 * scale)))
        for j, n in enumerate(names):          # 클래스별 확신도 막대
            y0 = int((150 + j * 45) * scale)
            cv2.rectangle(fr, (int(20 * scale), y0), (int((20 + 300 * p[j]) * scale), y0 + int(30 * scale)),
                          COLORS[j % len(COLORS)], -1)
            cv2.putText(fr, f"{n} {p[j]:.2f}", (int(330 * scale), y0 + int(24 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255), max(1, int(2 * scale)))


def run_keypoints(args, model, meta, names):
    """레포에 있는 키포인트만으로 예측하고, 막대 사람 영상을 만듦 (정면에서 본 모습)."""
    path = Path(args.keypoints)
    path = path if path.exists() else ROOT / path
    frames, motion = load_keypoints(path)
    if len(frames) == 0:
        raise RuntimeError(f"키포인트를 읽을 수 없습니다: {args.keypoints}")
    n_total = int(frames[-1]) + 1
    probs = frame_probs(model, meta, frames, motion, n_total)
    segs = load_segments()
    truth = [None] * n_total
    print(f"\n입력: {path.name} ({len(frames)}프레임)  모델: {args.exp} seed{args.seed}")
    if path.stem in segs:
        print("동작 구간별 예측 (구간 안 모든 창의 평균)")
        for lab, s, e, clip in video_clips(path, frames, motion, segs):
            avg = predict_windows(model, meta, make_windows(prepare(clip, meta["data_cfg"]), meta["seq_len"], meta["data_cfg"]["stride"])).mean(0)
            k = int(avg.argmax())
            print(f"  {s:>4}~{e:<4}  정답 {lab:<10}  예측 {names[k]:<10}  확신도 {avg[k]:.2f}  {'O' if names[k] == lab else 'X'}")
            truth[s:e + 1] = [lab] * (e + 1 - s)

    W, H, unit = 720, 960, 300          # 화면 크기, 1 m 를 몇 픽셀로 그릴지
    out_mp4 = ROOT / "results" / "demo" / f"{path.stem}_keypoints_{args.exp}.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    index = {int(f): i for i, f in enumerate(frames)}
    show = args.show
    for t in range(n_total):
        fr = np.full((H, W, 3), 24, np.uint8)
        if t in index:
            pts = [(int(W / 2 + x * unit), int(620 - y * unit)) for x, y, _ in motion[index[t]]]
            for a, b in EDGES:
                cv2.line(fr, pts[a], pts[b], (60, 170, 255) if a >= 23 and b >= 25 else (235, 235, 235), 6, cv2.LINE_AA)
            head = pts[0]
            cv2.circle(fr, head, 26, (235, 235, 235), 4, cv2.LINE_AA)
        draw_overlay(fr, probs[t], names, truth[t], 0.96)
        writer.write(fr)
        if show:
            cv2.imshow("p4_predict (q: quit)", fr)
            show = (cv2.waitKey(max(1, int(1000 / args.fps))) & 0xFF) != ord("q")
            if not show:
                cv2.destroyAllWindows()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"저장: {out_mp4.relative_to(ROOT)}")


def main(args):
    ckpt = ROOT / "checkpoints" / args.exp / f"seed{args.seed}.pth"
    model, meta = load_model(ckpt)
    names = [k for k, _ in sorted(meta["labels"].items(), key=lambda kv: kv[1])]

    if not args.video:
        return run_keypoints(args, model, meta, names)

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"영상을 찾을 수 없습니다: {video}")
    fps, frames, motion, kp2d = extract_with_2d(video)
    cap = cv2.VideoCapture(str(video))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    probs = frame_probs(model, meta, frames, motion, n_total)

    # 정답 (있으면): segments.csv 구간의 label (비면 --true 또는 폴더 이름), 구간 밖 = 정답 없음
    default_cls = args.true or video.parent.name
    segs = load_segments().get(video.stem, [])
    if not segs and default_cls in names:
        segs = [(0, n_total - 1, default_cls)]
    truth = [None] * n_total
    for s, e, lab in segs:
        lab = lab or default_cls
        if lab in names:
            for i in range(max(0, s), min(n_total, e + 1)):
                truth[i] = lab

    out_dir = ROOT / "results" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{video.stem}_{args.exp}.mp4"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    scale = max(W, H) / 1000
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in kp2d:
            pts = [(int(x * W), int(y * H)) for x, y in kp2d[i]]
            for a, b in EDGES:
                cv2.line(fr, pts[a], pts[b], (255, 255, 255), max(2, int(3 * scale)))
        draw_overlay(fr, probs[i] if i < len(probs) else None, names, truth[i], scale)
        writer.write(fr)
        i += 1
    writer.release()
    cap.release()

    with open(out_dir / f"{video.stem}_{args.exp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "true", "pred"] + [f"p_{n}" for n in names])
        for t in range(n_total):
            if not np.isnan(probs[t, 0]):
                w.writerow([t, truth[t] or "", names[int(probs[t].argmax())]] + [f"{v:.3f}" for v in probs[t]])
    print(f"저장: {out_mp4.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", default="data/test_keypoints/mixed/self_popoff.npz", help="키포인트 .npz (--video 가 없을 때 사용)")
    ap.add_argument("--show", action="store_true", help="키포인트로 실행할 때 창을 띄워 재생")
    ap.add_argument("--fps", type=float, default=24, help="키포인트 영상의 초당 프레임")
    ap.add_argument("--video", help="내 영상 경로")
    ap.add_argument("--exp", default="E4_cnn", help="checkpoints/<exp>/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--true", default=None, help="정답 클래스 (생략하면 영상의 폴더 이름)")
    main(ap.parse_args())
