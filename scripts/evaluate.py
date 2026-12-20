"""테스트 평가: 직접 찍은 테스트 영상(data/test_keypoints/<class>/)으로만 평가.

두 단위로 셉니다.
  - window : 30프레임 창 하나하나의 예측
  - clip   : 동작 구간(segments.csv 한 줄, 없으면 영상 전체; mixed 폴더는 구간만) 안 창들의 확률 평균 → 1개 예측
저장 (results/<exp>/):
  seed*_test_cm.png                      동작 구간(clip) 혼동 행렬 (시드별)
  test_report.txt                        창·구간 단위 정밀도·재현율·F1
  seed*_test_clips.csv                   클립별 정답·예측·확신도 → 틀린 클립 다시 보기용
그리고 results/summary.csv 에 한 줄 추가.

실행: python scripts/evaluate.py --exp E4_cnn   (해당 실험의 모든 시드)
"""
import sys
from pathlib import Path
import argparse
import csv
import json

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
from utils.metrics import confusion_matrix, plot_confusion, classification_report, f1_score

from utils.common import ROOT, TEST_KP_DIR, load_keypoints, load_segments, video_clips, list_class_videos, load_speeds, resample_speed, \
    prepare, make_windows, build_model


def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = ck["meta"]
    model = build_model(m["model"], m["seq_len"], m["n_feat"], len(m["labels"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, m


def predict_windows(model, meta, windows):
    mean, std = np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32)
    with torch.no_grad():
        x = torch.tensor((windows - mean) / std, dtype=torch.float32)
        return torch.softmax(model(x), 1).numpy()


def evaluate_ckpt(ckpt_path):
    model, meta = load_model(ckpt_path)
    cfg = meta["data_cfg"]
    labels = meta["labels"]
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    segments = load_segments()
    speeds = load_speeds()
    win_true, win_pred, clip_rows = [], [], []
    test = list_class_videos(TEST_KP_DIR)
    if not test:
        raise RuntimeError(f"테스트 키포인트가 없습니다: {TEST_KP_DIR}/<class>/*.npz")
    for folder, paths in test.items():
        for p in paths:
            frames, motion = load_keypoints(p)
            for cls, s, e, clip in video_clips(p, frames, motion, segments):
                if cls not in labels:
                    print(f"  [건너뜀] 학습에 없는 라벨: {cls} ({p.name})")
                    continue
                if cfg.get("speed_norm"):
                    clip = resample_speed(clip, speeds.get(p.stem, 1.0))
                w = make_windows(prepare(clip, cfg), meta["seq_len"], cfg["stride"])
                prob = predict_windows(model, meta, w)
                win_true += [labels[cls]] * len(w)
                win_pred += list(prob.argmax(1))
                avg = prob.mean(0)
                clip_rows.append({"video": p.name, "start": s, "end": e, "true": cls,
                                  "pred": names[int(avg.argmax())], "confidence": round(float(avg.max()), 3),
                                  **{f"p_{n}": round(float(avg[i]), 3) for i, n in enumerate(names)},
                                  "windows": len(w)})
    return meta, names, np.array(win_true), np.array(win_pred), clip_rows


def save_cm(y_true, y_pred, names, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    plot_confusion(cm, names)
    plt.title(title); plt.xticks(rotation=20); plt.tight_layout()
    plt.savefig(path, dpi=130); plt.close()
    return cm


def main(args):
    ckpts = sorted((ROOT / "checkpoints" / args.exp).glob("seed*.pth"))
    if not ckpts:
        raise RuntimeError(f"checkpoints/{args.exp}/seed*.pth 가 없습니다. p3_train.py 를 먼저 실행하세요.")
    res = ROOT / "results" / args.exp
    res.mkdir(parents=True, exist_ok=True)
    report_lines, accs = [], {"win_acc": [], "win_f1": [], "clip_acc": [], "clip_f1": []}
    for ck in ckpts:
        tag = ck.stem
        meta, names, wt, wp, clips = evaluate_ckpt(ck)
        ct = np.array([names.index(r["true"]) for r in clips])
        cp = np.array([names.index(r["pred"]) for r in clips])
        accs["win_acc"].append((wt == wp).mean()); accs["win_f1"].append(f1_score(wt, wp, average="macro"))
        accs["clip_acc"].append((ct == cp).mean()); accs["clip_f1"].append(f1_score(ct, cp, average="macro"))
        cm = save_cm(ct, cp, names, f"{args.exp} test acc={accs['clip_acc'][-1]:.3f}", res / f"{tag}_test_cm.png")
        with open(res / f"{tag}_test_clips.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(clips[0].keys()) + ["correct"])
            w.writeheader()
            for r in clips:
                w.writerow({**r, "correct": int(r["true"] == r["pred"])})
        report_lines += [f"===== {tag} =====", "[window]",
                         classification_report(wt, wp, labels=list(range(len(names))), target_names=names, zero_division=0),
                         "[clip]", classification_report(ct, cp, labels=list(range(len(names))), target_names=names, zero_division=0),
                         "clip confusion matrix (행=정답, 열=예측):", str(cm), ""]
        print(f"{tag}: window acc {accs['win_acc'][-1]:.3f} f1 {accs['win_f1'][-1]:.3f} | clip acc {accs['clip_acc'][-1]:.3f} f1 {accs['clip_f1'][-1]:.3f}")

    (res / "test_report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    summ = {k: (float(np.mean(v)), float(np.std(v))) for k, v in accs.items()}
    line = {"exp": args.exp, "model": meta["model"], "data": meta["data"], "seeds": len(ckpts),
            **{k: f"{m:.3f}±{s:.3f}" for k, (m, s) in summ.items()}}
    sp = ROOT / "results" / "summary.csv"
    rows = []
    if sp.exists():
        with open(sp, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["exp"] != args.exp]
    rows.append(line)
    rows.sort(key=lambda r: r["exp"])
    with open(sp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(line.keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n{args.exp} 평균±표준편차: " + ", ".join(f"{k} {v}" for k, v in line.items() if "±" in str(v)))
    print("저장: results/summary.csv, results/%s/" % args.exp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    main(ap.parse_args())
