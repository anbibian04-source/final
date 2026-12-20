"""라벨 보조: 기준 영상에서 직접 정한 동작 구간을 같은 안무를 추는 다른 영상에서 찾기.

방법
  1) 각 영상 키포인트를 정규화(common.normalize)하고 하체 위주 관절 16개만 사용
  2) 영상 배속·fps 로 '안무 시간' 기준 초당 10프레임으로 다시 샘플링
  3) 기준 구간(앞뒤 1초 포함)을 각 영상 위에서 밀어 가며 평균 거리 계산
     (원본/좌우반전 × 속도 배율 0.75~1.3 모두 시도)
  4) 거리가 가장 작은 위치 후보를 출력 → 영상 전체 시간 흐름과 맞는 후보를 고르고 프레임 이미지로 확인

결과(data/label_matches.json)는 후보일 뿐이고, 최종 라벨은 data/segments.csv 에 사람이 확인해서 적습니다.
실행: python tools/align_labels.py
"""
import sys
from pathlib import Path
import json

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from utils.common import ROOT, DATA, TRAIN_KP_DIR, TEST_KP_DIR, MIXED, load_keypoints, normalize, mirror, load_speeds

REF = "12_xWGnBDQh4fg"
REF_SEGMENTS = [  # 계획서 예시 시간 기준: heel 6.0초, front 13.4초, side 19.1초 근처 (기준 영상 0.6x, 30fps)
    (160, 200, "heel_kick"), (392, 423, "front_kick"),
    (528, 546, "side_lift"), (572, 590, "side_lift"), (594, 612, "side_lift")]
JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
WEIGHT = np.array([.5, .5, .5, .5, .5, .5, 1, 1, 2, 2, 3, 3, 2, 2, 2, 2])   # 다리(무릎·발목·발)에 더 큰 가중치
HZ = 10          # 안무 시간 기준 초당 샘플 수
CONTEXT = 1.0    # 기준 구간 앞뒤로 붙이는 문맥(초)
SCALES = [0.75, 0.85, 1.0, 1.15, 1.3]


def resample(x, n):
    src = np.linspace(0, len(x) - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (src - i0)[:, None, None]
    return (1 - w) * x[i0] + w * x[i1]


def video_fps(stem):
    for d in (DATA / "raw_videos" / MIXED, DATA / "test_videos" / MIXED):
        p = d / f"{stem}.mp4"
        if p.exists():
            fps = cv2.VideoCapture(str(p)).get(cv2.CAP_PROP_FPS)
            if fps and fps > 1:
                return fps
    return 30.0


def load(path, speeds):
    _, m = load_keypoints(path)
    rate = speeds.get(path.stem, 1.0) / video_fps(path.stem) * HZ   # 영상 1프레임 = 안무 몇 샘플
    return m, rate


def main():
    speeds = load_speeds()
    ref_m, ref_rate = load(TRAIN_KP_DIR / MIXED / f"{REF}.npz", speeds)
    ref_x = resample(normalize(ref_m)[:, JOINTS], int(len(ref_m) * ref_rate))
    out = []
    paths = sorted((TRAIN_KP_DIR / MIXED).glob("*.npz")) + sorted((TEST_KP_DIR / MIXED).glob("*.npz"))
    for p in paths:
        m, rate = load(p, speeds)
        if len(m) < 10:
            continue
        variants = {"orig": normalize(m)[:, JOINTS], "mirror": normalize(mirror(m))[:, JOINTS]}
        for s, e, lab in REF_SEGMENTS:
            a = int(max(0, s * ref_rate - CONTEXT * HZ))
            b = int(min(len(ref_x), e * ref_rate + CONTEXT * HZ))
            q = ref_x[a:b]
            cands = []
            for vn, f in variants.items():
                for sc in SCALES:
                    n = int(len(f) * rate * sc)
                    if n < len(q) + 2:
                        continue
                    x = resample(f, n)
                    d = np.array([(np.linalg.norm(x[o:o + len(q)] - q, axis=2) * WEIGHT).mean()
                                  for o in range(n - len(q) + 1)])
                    for o in range(len(d)):   # 2초 안에서 가장 작은 지점만 후보로
                        if d[o] == d[max(0, o - 2 * HZ):o + 2 * HZ].min():
                            cs = (o + (s * ref_rate - a)) / (rate * sc)
                            ce = (o + (e * ref_rate - a)) / (rate * sc)
                            cands.append((round(float(d[o]), 3), vn, sc, int(round(cs)), int(round(ce))))
            cands.sort()
            out.append({"video": p.stem, "ref": [s, e], "label": lab, "candidates": cands[:6]})
        print(f"done: {p.stem}")
    dst = DATA / "label_matches.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
