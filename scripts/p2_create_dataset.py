"""p2. 키포인트 → 학습/검증 데이터셋. (교수님 p2 를 확장)

바뀐 점
  - 클래스는 data/raw_keypoints/ 아래 폴더 이름 + segments.csv 의 label 로 자동 결정
  - data/segments.csv 에 구간이 있으면 그 구간만 잘라 씀 (튜토리얼의 말하는 부분 등 제외)
  - 춤 영상처럼 한 영상에 여러 동작이 있으면 data/raw_keypoints/mixed/ 에 넣고
    segments.csv 에 구간마다 label 을 적음 (예: 01_CTwr1JLOdFs,120,150,front_kick)
  - 전처리 옵션: --normalize (골반 중심·크기·방향 정규화), --features xy (깊이 z 제거), --mirror (좌우 반전 증강, 학습 세트만)
  - --speed-norm: 느린 튜토리얼 영상(0.6x 등)을 data/video_speed.csv 의 배속대로 1배속으로 보간
  - --exclude-self: 직접 찍은 학습 영상(me_*.npz) 제외 → 직접 촬영 데이터의 효과 비교
  - 학습/검증은 교수님 코드처럼 '영상 단위'로 분할 (같은 영상의 창이 양쪽에 섞이지 않음)

실행 예:
  python scripts/p2_create_dataset.py --name raw
  python scripts/p2_create_dataset.py --name norm --normalize
출력: data/dataset/<name>/ (X_train, y_train, X_val, y_val, labels.json, config.json, split.csv)
"""
import sys
import argparse
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
from utils.common import (MIXED, DATA, TRAIN_KP_DIR, load_keypoints, load_segments, video_clips, all_labels, load_speeds, resample_speed,
                    list_class_videos, prepare, mirror, make_windows)


def split_videos(paths, rng, val_ratio):
    paths = list(paths)
    rng.shuffle(paths)
    if len(paths) < 2:
        raise ValueError("클래스마다 영상이 2개 이상 있어야 영상 단위로 나눌 수 있습니다.")
    n_val = min(max(1, round(len(paths) * val_ratio)), len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def build(args):
    cfg = {"speed_norm": args.speed_norm, "exclude_self": args.exclude_self, "features": args.features, "normalize": args.normalize, "mirror": args.mirror,
           "seq_len": args.seq_len, "stride": args.stride, "val_ratio": args.val_ratio, "seed": args.seed}
    out_dir = DATA / "dataset" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = list_class_videos(TRAIN_KP_DIR)
    if args.exclude_self:   # 직접 찍은 학습 영상(파일 이름이 me_ 로 시작) 빼고 → 있을 때/없을 때 비교용
        videos = {c: [p for p in ps if not p.name.startswith("me_")] for c, ps in videos.items()}
    if not videos:
        raise RuntimeError(f"키포인트가 없습니다: {TRAIN_KP_DIR}/<class 또는 mixed>/*.npz")
    segments = load_segments()
    # mixed 폴더에서 구간 라벨이 하나도 없는 영상(제외한 영상)은 분할 전에 뺌 → 검증셋이 빈 영상으로 채워지지 않게
    for c in list(videos):
        if c == MIXED:
            dropped = [p.name for p in videos[c] if p.stem not in segments]
            videos[c] = [p for p in videos[c] if p.stem in segments]
            if dropped:
                print(f"  [제외] 구간 라벨 없는 영상 {len(dropped)}개: " + ", ".join(dropped))
    speeds = load_speeds()
    labels = {c: i for i, c in enumerate(all_labels(TRAIN_KP_DIR))}
    rng = np.random.default_rng(args.seed)

    X = {"train": [], "val": []}
    y = {"train": [], "val": []}
    split_rows = []
    # 폴더(클래스 폴더 또는 mixed)마다 영상 단위로 train/val 분할
    for folder, paths in videos.items():
        tr, va = split_videos(paths, rng, args.val_ratio)
        for split, sel in (("train", tr), ("val", va)):
            for p in sel:
                frames, motion = load_keypoints(p)
                clips = video_clips(p, frames, motion, segments)
                if not clips:
                    print(f"  [건너뜀] {folder}/{p.name}: segments.csv 에 구간이 없음")
                for lab, s, e, clip in clips:
                    if args.speed_norm:
                        clip = resample_speed(clip, speeds.get(p.stem, 1.0))
                    variants = [clip, mirror(clip)] if (args.mirror and split == "train") else [clip]
                    n_win = 0
                    for v in variants:
                        w = make_windows(prepare(v, cfg), args.seq_len, args.stride)
                        X[split].append(w)
                        y[split].extend([labels[lab]] * len(w))
                        n_win += len(w)
                    split_rows.append(f"{split},{lab},{p.name},{s},{e},{n_win}")
        print(f"{folder:>14}: train {len(tr)} videos / val {len(va)} videos")

    for split in ("train", "val"):
        Xs = np.concatenate(X[split]).astype(np.float32)
        ys = np.asarray(y[split], dtype=np.int64)
        np.save(out_dir / f"X_{split}.npy", Xs)
        np.save(out_dir / f"y_{split}.npy", ys)
        counts = {c: int((ys == i).sum()) for c, i in labels.items()}
        print(f"X_{split}: {Xs.shape}  windows per class: {counts}")

    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "split.csv").write_text("split,class,video,start,end,windows\n" + "\n".join(split_rows) + "\n",
                                       encoding="utf-8")
    print(f"저장: data/dataset/{args.name}/")


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="raw", help="데이터셋 이름 (data/dataset/<name>)")
    ap.add_argument("--features", choices=["xyz", "xy", "lower", "dir", "dir_lower"], default="xyz")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--speed-norm", action="store_true", help="video_speed.csv 배속대로 1배속으로 맞춤")
    ap.add_argument("--exclude-self", action="store_true", help="파일 이름이 me_ 로 시작하는 직접 촬영 학습 영상 제외")
    ap.add_argument("--seq-len", type=int, default=30)
    ap.add_argument("--stride", type=int, default=5,
                    help="창 간격. 춤 동작 구간이 0.5~1.5초로 짧아서 15 대신 5 (구간당 창 수 확보)")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42, help="영상 분할 시드 (실험끼리 같은 분할을 쓰도록 고정)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    build(parse())
