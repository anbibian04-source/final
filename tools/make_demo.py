"""데모 영상 만들기: 직접 촬영한 테스트 영상에 예측을 그려 results/demo/demo.mp4 로 저장.

왼쪽 = 원본 영상(얼굴은 흐리게) + 스켈레톤, 오른쪽 = 예측 라벨과 클래스별 확신도.
  - 라벨이 있는 동작 구간: 느리게 재생하고 evaluate.py 와 같은 구간 예측을 정답과 비교 (CORRECT / WRONG)
  - 가만히 서 있는 구간(STILL): 정답은 'no kick' 인데 모델에는 '동작 없음' 클래스가 없어서 항상 틀림 → 실패 장면
  - 그 밖의 춤: 방금 지난 30프레임으로 한 실시간 예측 (정답 라벨이 없는 구간이라고 표시)
키포인트는 저장된 npz 를 쓰고, 원본 영상은 화면에만 씁니다(영상은 레포에 없음).

실행: python tools/make_demo.py --exp E4_cnn --seed 1
"""
import sys
from pathlib import Path
import argparse

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from utils.common import ROOT, DATA, load_keypoints, load_segments, make_windows, prepare, video_clips
from evaluate import load_model, predict_windows
from p4_predict import EDGES, extract_with_2d, frame_probs, NO_KICK

W, H, FPS, SLOW = 1280, 720, 30, 6.0
STILL = (30, 62)   # 가만히 서 있는 프레임 (1.3~2.6초)
BG, INK, MUTED = (28, 24, 22), (245, 245, 245), (165, 160, 155)
GREEN, RED = (110, 200, 90), (70, 70, 235)
BAR = {"front_kick": (230, 150, 60), "heel_kick": (70, 160, 245), "side_lift": (150, 190, 60)}
VIDEO = DATA / "test_videos/mixed/self_popoff.mp4"


def text(img, s, x, y, size=0.8, color=INK, thick=2):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, color, thick, cv2.LINE_AA)


def blur_face(frame, pts):
    """얼굴 관절(0~10번)을 기준으로 얼굴을 타원으로 덮어 흐리게 함. 화면에만 적용하고 키포인트는 그대로."""
    h, w = frame.shape[:2]
    p = np.array(pts) * (w, h)
    c = (p[:11].min(0) + p[:11].max(0)) / 2
    shoulder = np.linalg.norm(p[11] - p[12])
    size = max(np.ptp(p[:11, 0]), shoulder * 0.45, np.linalg.norm(p[11:13].mean(0) - p[23:25].mean(0)) * 0.3)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (int(c[0]), int(c[1] - size * 0.1)), (int(size * 0.75), int(size * 0.95)), 0, 0, 360, 255, -1)
    k = max(1, int(size / 5))
    small = cv2.resize(frame, (w // k, h // k), interpolation=cv2.INTER_AREA)
    soft = cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), k)
    frame[mask > 0] = soft[mask > 0]


def render(frame, pts, source, label, probs, names, truth, slow):
    img = np.full((H, W, 3), BG, np.uint8)
    if pts is not None:
        fh, fw = frame.shape[:2]
        p = [(int(x * fw), int(y * fh)) for x, y in pts]
        for a, b in EDGES:
            cv2.line(frame, p[a], p[b], (255, 255, 255), max(2, fw // 240), cv2.LINE_AA)
    s = min(H / frame.shape[0], 540 / frame.shape[1])
    f = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    y0, x0 = (H - f.shape[0]) // 2, (540 - f.shape[1]) // 2
    img[y0:y0 + f.shape[0], x0:x0 + f.shape[1]] = f
    X = 590
    text(img, source, X, 50, 0.62, MUTED, 1)
    ok = truth is None or label == truth
    text(img, "PREDICTION", X, 120, 0.6, MUTED, 1)
    text(img, label, X, 185, 1.7, MUTED if label == NO_KICK else INK, 3)
    if probs is not None:
        for j, n in enumerate(names):
            y = 250 + j * 62
            text(img, n, X, y + 24, 0.72, INK, 1)
            cv2.rectangle(img, (X + 180, y), (X + 530, y + 30), (60, 55, 52), -1)
            cv2.rectangle(img, (X + 180, y), (X + 180 + int(350 * probs[j]), y + 30), BAR[n], -1)
            text(img, f"{probs[j] * 100:.0f}%", X + 545, y + 24, 0.72, INK, 1)
    if truth is not None:
        c = GREEN if ok else RED
        text(img, f"TRUE LABEL: {truth}", X, 500, 0.85, INK, 2)
        cv2.rectangle(img, (X, 530), (X + 330, 600), c, -1)
        text(img, "CORRECT" if ok else "WRONG", X + 25, 580, 1.4, (20, 20, 20) if ok else INK, 3)
        if not ok:
            cv2.rectangle(img, (0, 0), (W - 1, H - 1), RED, 12)
    elif probs is not None:
        text(img, "other dance move (no label)", X, 500, 0.75, MUTED, 1)
    if slow:
        text(img, "slow motion", X, 670, 0.65, MUTED, 1)
    return img


def title(names):
    img = np.full((H, W, 3), BG, np.uint8)
    text(img, "Leg action recognition", 90, 200, 1.9, INK, 3)
    for j, (n, d) in enumerate(zip(names, ("kick the straight leg forward", "bend the knee, kick the heel back", "lift the leg to the side"))):
        cv2.rectangle(img, (90, 300 + j * 90), (120, 330 + j * 90), BAR[n], -1)
        text(img, n, 145, 327 + j * 90, 1.1, INK, 2)
        text(img, d, 470, 327 + j * 90, 0.85, MUTED, 1)
    return img


def main(args):
    model, meta = load_model(ROOT / "checkpoints" / args.exp / f"seed{args.seed}.pth")
    names = [k for k, _ in sorted(meta["labels"].items(), key=lambda kv: kv[1])]
    segs_all = load_segments()
    out = ROOT / "results" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    (out / "shots").mkdir(exist_ok=True)
    vw = cv2.VideoWriter(str(out / "demo.mp4"), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    n_out = 0
    for _ in range(FPS * 4):
        vw.write(title(names)); n_out += 1
    for video in [VIDEO]:
        source = "self-filmed test video (never used in training)"
        npz = DATA / "test_keypoints" / "mixed" / f"{video.stem}.npz"
        frames, motion = load_keypoints(npz)
        fps, _, _, kp2d = extract_with_2d(video)
        clips = []
        for cls, s, e, clip in video_clips(npz, frames, motion, segs_all):
            w = make_windows(prepare(clip, meta["data_cfg"]), meta["seq_len"], meta["data_cfg"]["stride"])
            clips.append((s, e, cls, predict_windows(model, meta, w).mean(0)))
            print(f"{video.stem[:40]} {s}-{e} 정답 {cls} 예측 {names[int(clips[-1][3].argmax())]} {clips[-1][3].max():.2f}")
        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        live = frame_probs(model, meta, frames, motion, total)
        face = None   # 사람을 못 찾은 프레임은 직전 위치를 가림
        t = 0.0   # 아직 못 쓴 출력 프레임 수
        for i in range(total):
            ok, fr = cap.read()
            if not ok:
                break
            face = kp2d.get(i, face)
            if face is not None:
                blur_face(fr, face)
            # 구간 + 끝난 뒤 잠깐까지 판정 유지 (다음 구간이 시작되면 바뀜)
            cur = [c for c in clips if c[0] <= i <= c[1] + int(0.35 * fps)]
            cur = cur[-1] if cur else None
            if cur:
                label, probs, truth = names[int(cur[3].argmax())], cur[3], cur[2]
            else:
                probs = None if np.isnan(live[i, 0]) else live[i]
                label = "..." if probs is None else names[int(probs.argmax())]
                truth = NO_KICK if STILL[0] <= i <= STILL[1] else None
            img = render(fr, kp2d.get(i), source, label, probs, names, truth, bool(cur) or truth is not None)
            t += FPS / fps * (SLOW if cur else 3 if truth else 1)
            while t >= 1:
                vw.write(img); t -= 1; n_out += 1
            if i == (STILL[0] + STILL[1]) // 2:
                cv2.imwrite(str(out / "shots" / "no_kick.png"), img)
            for k, c in enumerate(clips):
                if i == (c[0] + c[1]) // 2:
                    cv2.imwrite(str(out / "shots" / f"{k}_{c[2]}.png"), img)
        cap.release()
    vw.release()
    print(f"저장: results/demo/demo.mp4 ({n_out / FPS:.0f}초)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E4_cnn")
    ap.add_argument("--seed", type=int, default=1)
    main(ap.parse_args())
