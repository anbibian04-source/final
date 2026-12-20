"""라벨링 보조: 키포인트에서 '한쪽 다리가 들린 구간'을 자동으로 찾아 후보 목록을 만듭니다.

정답을 정하는 도구가 아닙니다. 후보 구간과 '추측 라벨'을 주면, 사람이 영상(또는 프레임)을 보고
맞는 것만 segments.csv 에 옮깁니다. 이 과정은 보고서 '데이터 구축'에 쓸 수 있습니다.

판단 기준 (골반 중심 좌표, 단위 m, y 위쪽)
  - 들린 다리: 두 발목 높이 차이 > --lift (기본 0.12 m) 가 --min-len 프레임 이상
  - 추측 라벨 (들린 순간의 최고점에서):
      side_lift  : 발목이 골반 폭 바깥으로 옆으로 많이 나감 (|x| 큼)
      heel_kick  : 무릎이 많이 굽고(각도 작음) 발목이 몸 뒤쪽(z +)
      front_kick : 그 외 (무릎이 펴지고 발목이 몸 앞쪽)
실행: python tools/find_leg_lifts.py data/raw_keypoints/mixed
출력: data/lift_candidates.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from utils.common import ROOT, load_keypoints

L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def smooth(x, k=5):
    return np.convolve(np.pad(x, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def find(path, lift=0.12, min_len=4, gap=3, pad=6):
    frames, m = load_keypoints(path)
    if len(m) < 10:
        return []
    pelvis = (m[:, L_HIP] + m[:, R_HIP]) / 2
    m = m - pelvis[:, None]
    dy = smooth(m[:, L_ANK, 1] - m[:, R_ANK, 1])         # + 이면 왼발이 더 높음
    up = np.abs(dy) > lift
    # 짧은 끊김 메우기
    idx = np.where(up)[0]
    runs = []
    if len(idx):
        s = p = idx[0]
        for i in idx[1:]:
            if i - p > gap:
                runs.append((s, p)); s = i
            p = i
        runs.append((s, p))
    hip_w = np.linalg.norm(m[:, L_HIP] - m[:, R_HIP], axis=1).mean()
    out = []
    for s, e in runs:
        if e - s + 1 < min_len:
            continue
        seg = slice(s, e + 1)
        k = s + int(np.argmax(np.abs(dy[seg])))
        left = dy[k] > 0
        hip, knee, ank = (L_HIP, L_KNEE, L_ANK) if left else (R_HIP, R_KNEE, R_ANK)
        knee_ang = float(angle(m[k, hip], m[k, knee], m[k, ank]))
        ax, az = float(m[k, ank, 0]), float(m[k, ank, 2])
        side = abs(ax) > 1.8 * hip_w
        if side:
            guess = "side_lift"
        elif knee_ang < 110 and az > 0:
            guess = "heel_kick"
        else:
            guess = "front_kick"
        out.append({"video": Path(path).stem, "start": int(frames[max(0, s - pad)]), "end": int(frames[min(len(frames) - 1, e + pad)]),
                    "peak": int(frames[k]), "leg": "L" if left else "R", "lift_m": round(float(abs(dy[k])), 3),
                    "knee_deg": round(knee_ang, 1), "ankle_x": round(ax, 3), "ankle_z": round(az, 3), "guess": guess})
    return out


def main(dirs):
    rows = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.npz")):
            r = find(p)
            print(f"{p.name}: 후보 {len(r)}개")
            rows += r
    out = ROOT / "data" / "lift_candidates.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "start", "end", "peak", "leg", "lift_m", "knee_deg", "ankle_x", "ankle_z", "guess"])
        w.writeheader(); w.writerows(rows)
    print(f"저장: {out.relative_to(ROOT)} ({len(rows)}개)")


if __name__ == "__main__":
    main(sys.argv[1:] or [ROOT / "data" / "raw_keypoints" / "mixed", ROOT / "data" / "test_keypoints" / "mixed"])
