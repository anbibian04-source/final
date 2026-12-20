"""영상 하나씩 빼고 검증 (leave-one-video-out) → results/cross_val.csv, results/cross_val_summary.csv.

왜: 고정 검증 영상이 2개뿐이라 검증 점수로 모델을 비교하기 어려움.
방법: 라벨이 있는 학습·검증 영상 12개에서 1개를 빼고 나머지 11개로 학습 → 뺀 영상의 구간을 맞힘. 12번 반복, 시드 3개.
  - 설정은 run_experiments.py 의 실험과 같고, 뺀 영상으로 epoch 를 고르지 않도록 항상 30 epoch 마지막 모델을 사용
  - 테스트 영상(직접 촬영)은 전혀 쓰지 않음

실행: python scripts/cross_validate.py            (실험 12개 전부)
      python scripts/cross_validate.py E4 E5      (일부만)
"""
from pathlib import Path
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
import p2_create_dataset as p2
import p3_train as p3
from utils.common import ROOT, TRAIN_KP_DIR, all_labels, build_model, list_class_videos, load_keypoints, load_segments, \
    load_speeds, make_windows, mirror, prepare, resample_speed, video_clips
from utils.metrics import f1_score
from run_experiments import EXPERIMENTS, SEEDS


def load_clips(speed_norm):
    segs, speeds, out = load_segments(), load_speeds(), []
    for paths in list_class_videos(TRAIN_KP_DIR).values():
        for p in paths:
            if p.stem in segs:
                for lab, s, e, clip in video_clips(p, *load_keypoints(p), segs):
                    out.append((p.stem, lab, s, e, resample_speed(clip, speeds.get(p.stem, 1.0)) if speed_norm else clip))
    return out


def run(job):
    """한 실험 × 한 시드의 12겹 전부."""
    torch.set_num_threads(1)
    name, data_args, train_args, seed = job
    d, t = p2.parse(data_args), p3.parse(train_args)
    cfg = {"features": d.features, "normalize": d.normalize, "mirror": d.mirror}
    labels = all_labels(TRAIN_KP_DIR)
    clips = load_clips(d.speed_norm)
    win = lambda c: make_windows(prepare(c, cfg), d.seq_len, d.stride)
    rows = []
    for held in sorted({c[0] for c in clips}):
        X, y = [], []
        for v, lab, _, _, clip in clips:
            if v != held:
                for c in ([clip, mirror(clip)] if d.mirror else [clip]):
                    w = win(c); X.append(w); y += [labels.index(lab)] * len(w)
        X, y = np.concatenate(X).astype(np.float32), np.array(y)
        p3.set_seed(seed)
        model = build_model(t.model, d.seq_len, X.shape[2], len(labels))
        weight = None
        if t.class_weight:
            cnt = np.bincount(y, minlength=len(labels)).astype(np.float32)
            weight = torch.tensor(cnt.sum() / (len(labels) * cnt))
        loss = nn.CrossEntropyLoss(weight=weight)
        opt = torch.optim.Adam(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
        loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=t.batch, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        for _ in range(t.epochs):
            p3.run_epoch(model, loader, loss, "cpu", opt)
        model.eval()
        for v, lab, s, e, clip in clips:
            if v == held:
                with torch.no_grad():
                    p = torch.softmax(model(torch.tensor(win(clip), dtype=torch.float32)), 1).numpy().mean(0)
                rows.append([name, seed, held, s, e, lab, labels[int(p.argmax())], round(float(p[labels.index(lab)]), 3)])
    return rows


def main(selected):
    exps = [x for x in EXPERIMENTS if not selected or any(x[0].split("_")[0] == s for s in selected)]
    jobs = [(n, d, t, s) for n, d, t, _ in exps for s in SEEDS]
    with ProcessPoolExecutor(4) as ex:
        rows = [r for out in ex.map(run, jobs) for r in out]
    with open(ROOT / "results" / "cross_val.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["exp", "seed", "video", "start", "end", "true", "pred", "p_true"]); w.writerows(rows)
    labels = all_labels(TRAIN_KP_DIR)
    with open(ROOT / "results" / "cross_val_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["exp", "acc", "acc_std", "macro_f1", "macro_f1_std"] + [f"recall_{n}" for n in labels])
        for n, *_ in exps:
            R = [r for r in rows if r[0] == n]
            by = [[r for r in R if r[1] == s] for s in SEEDS]
            acc = [np.mean([r[5] == r[6] for r in b]) for b in by]
            f1 = [f1_score(np.array([labels.index(r[5]) for r in b]), np.array([labels.index(r[6]) for r in b]), average="macro") for b in by]
            rec = [np.mean([r[6] == c for r in R if r[5] == c]) for c in labels]
            line = [n] + [f"{v:.3f}" for v in (np.mean(acc), np.std(acc), np.mean(f1), np.std(f1), *rec)]
            w.writerow(line); print(*line)


if __name__ == "__main__":
    main(sys.argv[1:])
