"""p3. 학습. (교수님 p3_train_mlp.py 를 확장)

바뀐 점
  - num_classes 는 labels.json 에서 자동 (교수님 코드의 num_classes=2/3 고정 문제 해결)
  - --model mlp | cnn | gru  (mlp = 교수님 베이스라인 구조 그대로)
  - --seed 로 반복 실행 (시드 3개 평균±표준편차 비교용)
  - 학습 곡선, 검증 혼동 행렬, 설정을 results/<exp>/ 에 저장

실행 예:
  python scripts/p3_train.py --data raw --model mlp --exp E0_baseline
출력: checkpoints/<exp>/seed<k>.pth, results/<exp>/seed<k>_*.png|csv
"""
import sys
from pathlib import Path
import argparse
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
from utils.metrics import confusion_matrix, plot_confusion, f1_score

from utils.common import ROOT, DATA, build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, preds, trues = 0.0, [], []
    with torch.set_grad_enabled(train):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            tot_loss += loss.item() * len(y)
            preds.append(logits.argmax(1).cpu())
            trues.append(y.cpu())
    p, t = torch.cat(preds).numpy(), torch.cat(trues).numpy()
    return tot_loss / len(t), (p == t).mean(), p, t


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ddir = DATA / "dataset" / args.data
    labels = json.loads((ddir / "labels.json").read_text(encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    data_cfg = json.loads((ddir / "config.json").read_text())

    Xtr, ytr = np.load(ddir / "X_train.npy"), np.load(ddir / "y_train.npy")
    Xva, yva = np.load(ddir / "X_val.npy"), np.load(ddir / "y_val.npy")
    _, seq_len, n_feat = Xtr.shape

    # 표준화 통계는 학습 세트로만 계산 (검증·테스트 정보가 새지 않게)
    mean = Xtr.reshape(-1, n_feat).mean(0)
    std = Xtr.reshape(-1, n_feat).std(0) + 1e-6
    if not args.standardize:
        mean, std = np.zeros_like(mean), np.ones_like(std)
    f = lambda a: torch.tensor((a - mean) / std, dtype=torch.float32)

    g = torch.Generator().manual_seed(args.seed)
    tr_loader = DataLoader(TensorDataset(f(Xtr), torch.tensor(ytr)), batch_size=args.batch, shuffle=True, generator=g)
    va_loader = DataLoader(TensorDataset(f(Xva), torch.tensor(yva)), batch_size=args.batch)

    model = build_model(args.model, seq_len, n_feat, len(labels)).to(device)
    if args.class_weight:
        # 클래스 불균형 보정: 적은 클래스(front_kick)의 오차에 더 큰 가중치 (전체 수 / (클래스 수 × 그 클래스 수))
        cnt = np.bincount(ytr, minlength=len(labels)).astype(np.float32)
        w = cnt.sum() / (len(labels) * np.maximum(cnt, 1))
        print("  class weight:", {n: round(float(x), 2) for n, x in zip(names, w)})
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32).to(device))
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    exp_res = ROOT / "results" / args.exp
    exp_ckpt = ROOT / "checkpoints" / args.exp
    exp_res.mkdir(parents=True, exist_ok=True)
    exp_ckpt.mkdir(parents=True, exist_ok=True)
    tag = f"seed{args.seed}"

    hist, best, best_state = [], (-1, 1e9), None
    for ep in range(1, args.epochs + 1):
        tl, ta, _, _ = run_epoch(model, tr_loader, criterion, device, optimizer)
        vl, va, vp, vt = run_epoch(model, va_loader, criterion, device)
        vf1 = f1_score(vt, vp, average="macro")
        hist.append([ep, tl, ta, vl, va, vf1])
        print(f"Epoch {ep:02d}/{args.epochs} | train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} acc {va:.3f} f1 {vf1:.3f}")
        if (vf1, -vl) > (best[0], -best[1]):          # 검증 macro-F1 최고 (동점이면 loss 낮은 것)
            best = (vf1, vl)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ep = ep

    meta = {"exp": args.exp, "model": args.model, "data": args.data, "data_cfg": data_cfg,
            "labels": labels, "seq_len": seq_len, "n_feat": n_feat, "seed": args.seed,
            "epochs": args.epochs, "class_weight": args.class_weight, "lr": args.lr, "batch": args.batch, "weight_decay": args.weight_decay,
            "best_epoch": best_ep, "mean": mean.tolist(), "std": std.tolist(),
            "n_params": sum(p.numel() for p in model.parameters())}
    torch.save({"state_dict": best_state, "meta": meta}, exp_ckpt / f"{tag}.pth")

    # 기록 저장
    np.savetxt(exp_res / f"{tag}_history.csv", np.array(hist), delimiter=",",
               header="epoch,train_loss,train_acc,val_loss,val_acc,val_f1", comments="", fmt="%.5f")
    h = np.array(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(h[:, 0], h[:, 1], label="train"); ax[0].plot(h[:, 0], h[:, 3], label="val"); ax[0].set_title("loss")
    ax[1].plot(h[:, 0], h[:, 2], label="train"); ax[1].plot(h[:, 0], h[:, 4], label="val"); ax[1].set_title("accuracy")
    for a in ax:
        a.axvline(best_ep, color="gray", ls="--", lw=0.8); a.legend(); a.set_xlabel("epoch")
    fig.suptitle(f"{args.exp} ({args.model}, {tag})"); fig.tight_layout()
    fig.savefig(exp_res / f"{tag}_curve.png", dpi=120); plt.close(fig)

    model.load_state_dict(best_state)
    _, va, vp, vt = run_epoch(model, va_loader, criterion, device)
    cm = confusion_matrix(vt, vp, labels=list(range(len(names))))
    plot_confusion(cm, names)
    plt.title(f"{args.exp} val (window) acc={va:.3f}"); plt.tight_layout()
    plt.savefig(exp_res / f"{tag}_val_cm.png", dpi=120); plt.close()
    print(f"\n최고 epoch {best_ep}: val acc {va:.3f}, val macro-F1 {best[0]:.3f}")
    print(f"저장: checkpoints/{args.exp}/{tag}.pth, results/{args.exp}/")
    return meta


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="raw", help="data/dataset/<data>")
    ap.add_argument("--model", choices=["mlp", "cnn", "gru"], default="mlp")
    ap.add_argument("--exp", default="E0_baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--class-weight", action="store_true", help="클래스 수에 반비례하는 손실 가중치 (불균형 보정)")
    ap.add_argument("--standardize", action="store_true", help="특징별 평균0·표준편차1 (학습 세트 통계)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    main(parse())
