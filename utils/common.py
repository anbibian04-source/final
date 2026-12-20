"""공통 함수: 키포인트 읽기, 동작 구간 자르기, 전처리, 창(window) 만들기, 모델.

scripts/ 의 p2(데이터셋) · p3(학습) · p4(예측) · evaluate(평가)가 모두 이 파일을 씁니다.
모든 경로는 이 프로젝트 폴더(ROOT) 기준의 상대경로입니다.
"""
from pathlib import Path
import csv

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN_KP_DIR = DATA / "raw_keypoints"     # data/raw_keypoints/<class>/*.npz  (학습·검증)
TEST_KP_DIR = DATA / "test_keypoints"     # data/test_keypoints/<class>/*.npz (테스트, 학습에 절대 안 씀)
SEGMENTS_CSV = DATA / "segments.csv"      # 동작 구간 라벨 (없으면 영상 전체 사용)
SPEED_CSV = DATA / "video_speed.csv"      # 영상 재생 배속 (video,speed). 없으면 1.0

# BlazePose 33 관절 번호
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
# 좌우 짝 (좌우 반전 증강에 사용)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
            (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
FLIP_INDEX = np.arange(33)
for a, b in LR_PAIRS:
    FLIP_INDEX[a], FLIP_INDEX[b] = b, a


# ---------------------------------------------------------------------------
# 1. 읽기
# ---------------------------------------------------------------------------
def load_keypoints(path):
    """npz(교수님 p1 형식, (T*33, 6)) 또는 npy((T,33,3)) → (frames(T,), motion(T,33,3))."""
    path = Path(path)
    if path.suffix == ".npy":
        motion = np.load(path).astype(np.float32)
        return np.arange(len(motion)), motion
    try:
        data = np.load(path, allow_pickle=True)["data"]
    except Exception as e:   # 다운로드 실패로 0바이트·깨진 파일 → 빈 결과 (호출하는 쪽에서 건너뜀)
        print(f"[skip] 키포인트 파일을 읽을 수 없음: {path.name} ({e.__class__.__name__})")
        return np.zeros(0, dtype=int), np.zeros((0, 33, 3), dtype=np.float32)
    if len(data) == 0:
        print(f"[skip] 키포인트가 비어 있음: {path.name}")
        return np.zeros(0, dtype=int), np.zeros((0, 33, 3), dtype=np.float32)
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    df = df.astype({"frame": int, "landmark": int})
    frames, seq = [], []
    for f, g in df.groupby("frame"):
        g = g.sort_values("landmark")
        if len(g) != 33:
            continue
        frames.append(f)
        seq.append(g[["x", "y", "z"]].values.astype(np.float32))
    return np.asarray(frames), np.asarray(seq, dtype=np.float32)


MIXED = "mixed"   # 한 영상에 여러 동작이 섞인 영상(춤 영상)을 넣는 폴더: 라벨은 segments.csv 에서만 가져옴


def load_segments():
    """segments.csv → {파일 이름(확장자 없음): [(start, end, label), ...]}  (프레임 번호, end 포함).

    label 이 비어 있으면 그 영상의 폴더 이름을 라벨로 씀.
    """
    seg = {}
    if not SEGMENTS_CSV.exists():
        return seg
    with open(SEGMENTS_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = (row.get("video") or "").strip()
            if not v or v.startswith("#"):
                continue
            seg.setdefault(v, []).append((int(row["start"]), int(row["end"]), (row.get("label") or "").strip()))
    return seg


def video_clips(path, frames, motion, segments):
    """한 영상 → [(label, start, end, clip)].

    - segments.csv 에 이 영상 구간이 있으면: 그 구간들만, 라벨은 구간의 label (비면 폴더 이름)
    - 없으면: 영상 전체를 폴더 이름 라벨로 (단, mixed 폴더 영상은 구간이 없으면 쓰지 않음)
    """
    folder = Path(path).parent.name
    if len(frames) == 0:
        return []
    ranges = segments.get(Path(path).stem)
    if not ranges:
        if folder == MIXED:
            return []
        return [(folder, int(frames[0]), int(frames[-1]), motion)]
    out = []
    for s, e, lab in ranges:
        m = (frames >= s) & (frames <= e)
        if m.sum() > 0:
            out.append((lab or folder, s, e, motion[m]))
    return out


def all_labels(*base_dirs):
    """폴더 이름(mixed 제외) + segments.csv 의 라벨 → 정렬된 클래스 목록."""
    names = set()
    for b in base_dirs:
        if Path(b).exists():
            names |= {p.name for p in Path(b).iterdir() if p.is_dir() and p.name != MIXED}
    for ranges in load_segments().values():
        names |= {lab for _, _, lab in ranges if lab}
    return sorted(names)


def list_class_videos(base_dir):
    """base_dir/<class>/*.npz|*.npy → {class: [paths]} (폴더 이름 = 라벨)."""
    out = {}
    for d in sorted(p for p in Path(base_dir).iterdir() if p.is_dir()):
        paths = sorted(list(d.glob("*.npz")) + list(d.glob("*.npy")))
        if paths:
            out[d.name] = paths
    return out


# ---------------------------------------------------------------------------
# 2. 전처리
# ---------------------------------------------------------------------------
def normalize(motion):
    """골반 중심 이동 + 몸통 길이로 크기 맞춤 + 몸이 바라보는 방향을 정면으로 회전.

    해결하려는 문제: 사람 위치·키·카메라 각도에 따라 같은 동작도 좌표가 달라짐.
    """
    m = motion.copy()
    pelvis = (m[:, L_HIP] + m[:, R_HIP]) / 2
    m -= pelvis[:, None, :]
    shoulder = (m[:, L_SHOULDER] + m[:, R_SHOULDER]) / 2
    torso = np.linalg.norm(shoulder, axis=1).mean()
    m /= max(torso, 1e-6)
    # 첫 프레임들의 골반 좌→우 벡터가 x축이 되도록 y축 기준 회전 (클립 전체에 같은 각도)
    hip_vec = (m[:, R_HIP] - m[:, L_HIP]).mean(axis=0)
    ang = np.arctan2(hip_vec[2], hip_vec[0])
    c, s = np.cos(ang), np.sin(ang)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    return (m @ rot.T).astype(np.float32)


def load_speeds():
    sp = {}
    if SPEED_CSV.exists():
        with open(SPEED_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                v = (row.get("video") or "").strip()
                if v and not v.startswith("#"):
                    sp[v] = float(row["speed"])
    return sp


def resample_speed(motion, speed):
    """느린 영상(예: 0.6배속)을 1배속으로 맞춤: 프레임 수를 speed 배로 줄여 선형 보간.

    해결하려는 문제: 같은 30프레임 창이라도 0.6배속 영상에서는 동작의 60%만 담김.
    """
    if abs(speed - 1.0) < 1e-6 or len(motion) < 2:
        return motion
    T = len(motion)
    n = max(2, int(round(T * speed)))
    src = np.linspace(0, T - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (src - i0)[:, None, None]
    return ((1 - w) * motion[i0] + w * motion[i1]).astype(np.float32)


def mirror(motion):
    """좌우 반전: x 부호를 바꾸고 왼쪽·오른쪽 관절 번호를 맞바꿈 (왼발 차기 ↔ 오른발 차기)."""
    m = motion[:, FLIP_INDEX].copy()
    m[..., 0] *= -1
    return m


def body_frame(motion):
    """프레임마다 몸 기준 좌표계로 바꿈 (몸 중심 좌표계).

    x = 왼쪽 골반 → 오른쪽 골반 (좌우), y = 골반 → 어깨 (위), z = x와 y에 수직 (앞뒤).
    normalize() 는 클립 전체에 같은 각도로 한 번 돌리지만, 이건 매 프레임 돌려서
    춤 도중 몸을 옆으로 돌려도 '몸 기준으로 발이 뒤(z)로 갔는지 옆(x)으로 갔는지'를 볼 수 있게 함.
    """
    m = motion - ((motion[:, L_HIP] + motion[:, R_HIP]) / 2)[:, None, :]
    up = (m[:, L_SHOULDER] + m[:, R_SHOULDER]) / 2
    torso = np.linalg.norm(up, axis=1, keepdims=True)
    up = up / np.maximum(torso, 1e-6)
    x = m[:, R_HIP] - m[:, L_HIP]
    x = x - (x * up).sum(1, keepdims=True) * up
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    z = np.cross(x, up)
    R = np.stack([x, up, z], axis=1)                      # (T,3,3) 행 = 새 축
    out = np.einsum("tij,tkj->tki", R, m) / max(float(torso.mean()), 1e-6)
    return out.astype(np.float32)


LEGS = [(L_HIP, 25, 27, -1), (R_HIP, 26, 28, 1)]   # (골반, 무릎, 발목, 바깥쪽 x 부호)


def leg_direction_features(bm):
    """몸 기준 좌표(body_frame 결과)에서 다리 방향 특징 (T, 10). 다리마다 5개:
    허벅지 벌림(옆으로, side_lift↑), 허벅지 앞으로 듦(front_kick↑), 무릎 굽힘,
    정강이 옆 방향(바깥+), 정강이 앞뒤 방향(뒤로 차면 −, heel_kick).
    """
    feats = []
    for hip, knee, ank, out in LEGS:
        th = bm[:, knee] - bm[:, hip]
        th = th / np.maximum(np.linalg.norm(th, axis=1, keepdims=True), 1e-6)
        sh = bm[:, ank] - bm[:, knee]
        sh = sh / np.maximum(np.linalg.norm(sh, axis=1, keepdims=True), 1e-6)
        abd = np.arcsin(np.clip(th[:, 0] * out, -1, 1))
        flex = np.arcsin(np.clip(th[:, 2], -1, 1))
        bend = np.arccos(np.clip((th * sh).sum(1), -1, 1))
        feats += [abd, flex, bend, sh[:, 0] * out, sh[:, 2]]
    return np.stack(feats, axis=1).astype(np.float32)


def to_features(motion, features):
    """(T,33,3) → (T,F). features: 'xyz'(99) | 'xy'(66, 깊이 z 제거) | 'lower'(하체 23~32번만, 30) | 'dir'(몸 기준 좌표 99 + 다리 방향 10) | 'dir_lower'(하체 몸 기준 좌표 30 + 다리 방향 10).

    'lower' 는 팔·상체를 빼고 다리만 보게 해서, 모델이 다리 방향으로 구분하는지 팔 동작에 기대는지 확인하는 용도.
    """
    if features in ("dir", "dir_lower"):   # 몸 기준 좌표(99, 하체만이면 30) + 다리 방향 특징(10)
        bm = body_frame(motion)
        coords = bm[:, 23:33] if features == "dir_lower" else bm
        return np.concatenate([coords.reshape(len(bm), -1), leg_direction_features(bm)], axis=1)
    if features == "lower":
        motion = motion[:, 23:33]
    if features == "xy":
        motion = motion[..., :2]
    return motion.reshape(len(motion), -1)


def make_windows(x, seq_len, stride):
    """(T,F) → (N, seq_len, F). 구간이 seq_len 보다 짧으면 마지막 프레임을 반복해 채움."""
    if len(x) == 0:
        return np.zeros((0, seq_len, x.shape[1]), np.float32)
    if len(x) < seq_len:
        pad = np.repeat(x[-1:], seq_len - len(x), axis=0)
        return np.concatenate([x, pad])[None].astype(np.float32)
    return np.stack([x[s:s + seq_len] for s in range(0, len(x) - seq_len + 1, stride)]).astype(np.float32)


def prepare(motion, cfg):
    """전처리 설정(cfg dict)대로 motion → (T,F)."""
    if cfg.get("normalize"):
        motion = normalize(motion)
    return to_features(motion, cfg.get("features", "xyz"))


# ---------------------------------------------------------------------------
# 3. 모델
# ---------------------------------------------------------------------------
class ActionMLP(nn.Module):
    """교수님 베이스라인 MLP 그대로 (Flatten → 128 → 64 → classes)."""

    def __init__(self, seq_len, n_feat, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * n_feat, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    """1D-CNN: 시간축으로 합성곱 → 짧은 움직임 패턴(무릎 굽힘 → 차기 순서)을 봄."""

    def __init__(self, seq_len, n_feat, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_feat, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):            # x: (B, T, F)
        return self.net(x.transpose(1, 2))


class ActionGRU(nn.Module):
    """GRU: 프레임을 순서대로 읽어 마지막 상태로 분류."""

    def __init__(self, seq_len, n_feat, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


MODELS = {"mlp": ActionMLP, "cnn": ActionCNN, "gru": ActionGRU}


def build_model(name, seq_len, n_feat, num_classes):
    return MODELS[name](seq_len, n_feat, num_classes)
